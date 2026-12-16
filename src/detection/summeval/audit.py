"""Leakage and integrity audit for SummEval detection (Milestone 6E).

Every check returns ``{"ok": bool, ...}``. The strongest check re-runs every
decision with the TEST labels permuted: feature sets, rule features and
cut-offs, LR hyper-parameters, coefficients and thresholds, and the scores on
all test rows must be identical, i.e. test labels influence nothing but the
final metrics.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.detection.features import forbidden_reason as qasper_forbidden
from src.observability.summeval.features import PROVENANCE_COLUMNS, RUNTIME_QUALITY_ALLOWLIST, forbidden_reason

from .data import Dataset, Task
from .experiment import Settings, _masks, decisions, fit_all
from .models import LogReg

MAX_EXAMPLES = 5


def _check(v: list[Any], **extra) -> dict[str, Any]:
    return {"ok": not v, "violations": len(v), "examples": v[:MAX_EXAMPLES], **extra}


def check_feature_matrix(ds: Dataset, fit: dict[str, Any]) -> dict[str, Any]:
    bad = []
    if list(ds.X.columns) != RUNTIME_QUALITY_ALLOWLIST:
        bad.append("X columns differ from the 6D allowlist")
    leaked = [c for c in ds.X.columns if c in PROVENANCE_COLUMNS or forbidden_reason(c) or qasper_forbidden(c)]
    bad += [f"forbidden column in X: {c}" for c in leaked]
    for (task, fs, name), mdl in fit["fitted"].items():
        feats = getattr(mdl, "used_features", None) or getattr(mdl, "features", None) or []
        extra = [f for f in feats if f not in RUNTIME_QUALITY_ALLOWLIST or forbidden_reason(f)]
        if extra:
            bad.append(f"{task}|{fs}|{name} uses {extra}")
        if fs in ("full", "conservative"):
            allowed = set(fit["feature_sets"][task][fs])
            if not set(feats) <= allowed:
                bad.append(f"{task}|{fs}|{name} uses features outside its feature set")
    return _check(bad, x_columns=len(ds.X.columns))


def check_matrix_matches_6d_table(ds: Dataset) -> dict[str, Any]:
    """Hard check: X must be exactly the allowlisted columns of the verified 6D table (re-read from
    disk), row for row by case_id. Anything injected into X (e.g. a label under a feature name) fails."""
    import pandas as _pd
    from src.observability.summeval.run import TABLE_FILE
    table = _pd.read_csv(Path(ds.provenance["observability_run_dir"]) / TABLE_FILE, keep_default_na=True,
                         float_precision="round_trip").set_index("case_id")
    ref = table.loc[ds.meta["case_id"], RUNTIME_QUALITY_ALLOWLIST].astype(float).to_numpy()
    same = np.array_equal(np.nan_to_num(ref, nan=-9e99), np.nan_to_num(ds.X.to_numpy(dtype=float), nan=-9e99))
    return _check([] if same and list(ds.X.columns) == RUNTIME_QUALITY_ALLOWLIST else ["X differs from the 6D table"])


def check_no_feature_equals_target(ds: Dataset, tasks: list[Task]) -> dict[str, Any]:
    """Diagnostic (not a failure by itself): features that reproduce a task target exactly on its
    eligible rows. A runtime feature can legitimately separate a mechanical transformation perfectly;
    smuggled labels are caught by ``check_matrix_matches_6d_table``. Reported for interpretation."""
    bad = []
    for t in tasks:
        el = t.eligible(ds.dtype).to_numpy()
        y = t.target(ds.dtype).to_numpy()[el].astype(float)
        for f in ds.X.columns:
            v = ds.X[f].to_numpy()[el]
            if np.array_equal(v, y) or np.array_equal(v, 1 - y):
                bad.append(f"{t.name}: {f}")
    return {"ok": True, "diagnostic_only": True, "exact_target_reproductions": bad}


def _scores_on_all_test(ds: Dataset, fit: dict[str, Any]) -> dict[str, np.ndarray]:
    te = (ds.meta["split"] == "test").to_numpy()
    out = {}
    for key, mdl in fit["fitted"].items():
        if not isinstance(mdl, dict):
            out["|".join(key)] = np.round(np.asarray(mdl.score(ds.X[te]), dtype=float), 12)
    return out


def check_test_labels_do_not_influence_decisions(ds: Dataset, tasks: list[Task], fit: dict[str, Any],
                                                 st: Settings, seed: int = 12345) -> dict[str, Any]:
    te = (ds.meta["split"] == "test").to_numpy()
    perm = ds.dtype.copy()
    vals = perm[te].to_numpy()
    perm.loc[te] = np.random.default_rng(seed).permutation(vals)
    changed = int((perm != ds.dtype).sum())
    ds2 = replace(ds, dtype=perm)
    fit2 = fit_all(ds2, tasks, st)
    d1, d2 = decisions(fit), decisions(fit2)
    bad = []
    if d1["feature_sets"] != d2["feature_sets"]:
        bad.append("feature sets changed")
    for k in d1["models"]:
        if d1["models"][k] != d2["models"].get(k):
            bad.append(f"decision changed: {k}")
    s1, s2 = _scores_on_all_test(ds, fit), _scores_on_all_test(ds, fit2)
    bad += [f"test scores changed: {k}" for k in s1 if not np.array_equal(s1[k], s2.get(k))]
    return _check(bad, test_labels_permuted=changed, models_compared=len(d1["models"]))


def check_reproducible(ds: Dataset, tasks: list[Task], fit: dict[str, Any], st: Settings) -> dict[str, Any]:
    fit2 = fit_all(ds, tasks, st)
    bad = []
    if decisions(fit) != decisions(fit2):
        bad.append("decisions differ between two identical runs")
    s1, s2 = _scores_on_all_test(ds, fit), _scores_on_all_test(ds, fit2)
    bad += [k for k in s1 if not np.array_equal(s1[k], s2.get(k))]
    return _check(bad)


def check_preprocessing_fitted_on_train(ds: Dataset, tasks: list[Task], fit: dict[str, Any]) -> dict[str, Any]:
    bad, n = [], 0
    for t in tasks:
        m = _masks(ds, t)
        for fs in ("full", "conservative"):
            mdl = fit["fitted"].get((t.name, fs, "logistic_regression"))
            if not isinstance(mdl, LogReg):
                continue
            n += 1
            Xtr = ds.X.loc[m["train"], mdl.used_features]
            imp = mdl.pipeline.named_steps["impute"]
            if not np.allclose(imp.statistics_, np.nanmedian(Xtr.to_numpy(), axis=0), equal_nan=True):
                bad.append(f"{t.name}|{fs}: imputer statistics are not the train medians")
            sc = mdl.pipeline.named_steps["scale"]
            if not np.allclose(sc.mean_, imp.transform(Xtr).mean(axis=0)):
                bad.append(f"{t.name}|{fs}: scaler mean is not the train mean")
            if int(mdl.pipeline.named_steps["clf"].n_features_in_) != imp.transform(Xtr).shape[1]:
                bad.append(f"{t.name}|{fs}: classifier input width mismatch")
    return _check(bad, models_checked=n)


def check_thresholds_from_validation(ds: Dataset, tasks: list[Task], fit: dict[str, Any]) -> dict[str, Any]:
    bad, n = [], 0
    for t in tasks:
        m = _masks(ds, t)
        n_val = int(m["validation"].sum())
        for fs in ("full", "conservative"):
            for name in ("single_feature_rule", "apriori_rules", "logistic_regression"):
                mdl = fit["fitted"].get((t.name, fs, name))
                if isinstance(mdl, dict) or mdl is None:
                    continue
                n += 1
                sel = mdl.threshold_selection
                if sel.get("selected_on") != "validation" or sel.get("validation_n") != n_val:
                    bad.append(f"{t.name}|{fs}|{name}")
    return _check(bad, thresholds_checked=n)


def check_document_groups(ds: Dataset) -> dict[str, Any]:
    per_doc = ds.meta.groupby("document_id")["split"].nunique()
    bad = [f"{d}: in several splits" for d in per_doc[per_doc > 1].index]
    docs = {s: set(ds.meta.loc[ds.meta["split"] == s, "document_id"]) for s in ("train", "validation", "test")}
    if docs["train"] & docs["validation"] or docs["train"] & docs["test"] or docs["validation"] & docs["test"]:
        bad.append("a document appears in two splits")
    by_source = ds.meta.groupby("source_sha256")["split"].nunique()
    bad += [f"source article in several splits: {s[:12]}" for s in by_source[by_source > 1].index]
    by_text = ds.meta.groupby("text_sha256")["split"].nunique()
    bad += [f"identical summary text in several splits: {s[:12]}" for s in by_text[by_text > 1].index]
    return _check(bad, documents={k: len(v) for k, v in docs.items()})


def check_accounting(ds: Dataset, tasks: list[Task], expected_total: int | None) -> dict[str, Any]:
    bad, per = [], {}
    if expected_total is not None and len(ds.dtype) != expected_total:
        bad.append(f"{len(ds.dtype)} cases, expected {expected_total}")
    for t in tasks:
        m = _masks(ds, t)
        el = int(t.eligible(ds.dtype).sum())
        split_sum = int(sum(v.sum() for v in m.values()))
        if split_sum != el:
            bad.append(f"{t.name}: split rows {split_sum} != eligible {el}")
        per[t.name] = {"eligible": el, **{s: int(v.sum()) for s, v in m.items()}}
    return _check(bad, total_cases=int(len(ds.dtype)), per_task=per)


def check_ambiguity(ambiguity: dict[str, Any], expected_mixed: int | None) -> dict[str, Any]:
    bad = []
    if ambiguity["text_identical_across_splits"] or ambiguity["source_article_across_splits"]:
        bad.append("identical content spans splits")
    if expected_mixed is not None and ambiguity["groups_with_mixed_injected_types"] != expected_mixed:
        bad.append(f"mixed-label groups {ambiguity['groups_with_mixed_injected_types']} != 6D {expected_mixed}")
    return _check(bad, mixed_label_groups=ambiguity["groups_with_mixed_injected_types"],
                  expected_from_6d=expected_mixed)
