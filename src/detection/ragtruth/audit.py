"""Leakage and integrity audit for RAGTruth detection (Milestone 7C)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.detection.features import forbidden_reason as qasper_forbidden
from src.observability.ragtruth import integrity as OI
from src.observability.ragtruth.features import (
    ALL_FEATURES,
    ALL_TASKS,
    ANNOTATION_FIELDS,
    COMMON_ALLOWLIST,
    IDENTIFIER_FIELDS,
    OFFLINE_FIELDS,
    PROVENANCE_COLUMNS,
    TASK_ALLOWLISTS,
    features_for_task,
    forbidden_reason,
)
from src.observability.ragtruth.run import TABLE_FILE, build_table

from .data import META_COLUMNS, Dataset, make_split, read_jsonl
from .experiment import EXPERIMENTS, Settings, decisions, fit_all, masks, test_rows
from .models import HALLUCINATION_RULES, HallucinationRules, LogReg

MAX_EXAMPLES = 5


def _check(v: list[Any], **extra) -> dict[str, Any]:
    return {"ok": not v, "violations": len(v), "examples": v[:MAX_EXAMPLES], **extra}


def _model_features(mdl) -> list[str]:
    if isinstance(mdl, LogReg):
        return list(mdl.features)
    return list(getattr(mdl, "features", None) or [])


def check_feature_matrix(ds: Dataset, fit: dict[str, Any]) -> dict[str, Any]:
    bad = []
    if list(ds.X.columns) != ALL_FEATURES:
        bad.append("X columns differ from the 7B allowlist")
    banned = (set(ds.labels.columns) | set(META_COLUMNS) | set(PROVENANCE_COLUMNS) | {"split7c"}
              | {f.name for f in ANNOTATION_FIELDS + IDENTIFIER_FIELDS + OFFLINE_FIELDS})
    bad += [f"forbidden column in X: {c}" for c in ds.X.columns
            if c in banned or forbidden_reason(c) or qasper_forbidden(c)]
    n = 0
    for (exp, task, fs, name), mdl in fit["fitted"].items():
        if isinstance(mdl, dict):
            continue
        n += 1
        feats = _model_features(mdl)
        if not set(feats) <= set(features_for_task(task)):
            bad.append(f"{exp}|{task}|{fs}|{name} uses features outside the {task} allowlist")
        if fs != "none" and not set(feats) <= set(fit["families"][task]["families"][fs]):
            bad.append(f"{exp}|{task}|{fs}|{name} uses features outside its family")
        if fs == "none" and feats:
            bad.append(f"{exp}|{task}|{name}: a baseline has features")
    return _check(bad, x_columns=len(ds.X.columns), models_checked=n)


def check_matrix_matches_7b_table(ds: Dataset) -> dict[str, Any]:
    table = pd.read_csv(Path(ds.provenance["observability_run_dir"]) / TABLE_FILE, keep_default_na=True,
                        float_precision="round_trip", dtype={"response_id": str, "source_id": str}).set_index("response_id")
    ref = table.loc[ds.meta["response_id"], ALL_FEATURES].astype(float).to_numpy()
    same = np.array_equal(np.nan_to_num(ref, nan=-9e99), np.nan_to_num(ds.X.to_numpy(dtype=float), nan=-9e99))
    return _check([] if same else ["X differs from the 7B table"])


def check_task_allowlists(fit: dict[str, Any]) -> dict[str, Any]:
    bad = []
    for task in ALL_TASKS:
        f = fit["families"][task]["families"]
        if f["full"] != features_for_task(task) or f["common"] != COMMON_ALLOWLIST or f["task_specific"] != TASK_ALLOWLISTS[task]:
            bad.append(f"{task}: families differ from the 7B allowlists")
        others = {x for t in ALL_TASKS if t != task for x in TASK_ALLOWLISTS[t]}
        for name, fs in f.items():
            if set(fs) & others:
                bad.append(f"{task}|{name} contains another task's features")
            if not set(fs) <= set(f["full"]):
                bad.append(f"{task}|{name} is not a subset of the task allowlist")
    return _check(bad)


def check_label_derivation(ds: Dataset) -> dict[str, Any]:
    r = ds.labels["ineligible_reason"].fillna("")
    bad = ds.labels.loc[r.str.contains("disagrees"), "response_id"].tolist()
    return _check(bad, recomputed_with="src.data.ragtruth.labels.derive_response_labels",
                  ineligible_strict=int((~ds.labels["eligible_strict"]).sum()),
                  ineligible_excluding_implicit_true=int((~ds.labels["eligible_excluding_implicit_true"]).sum()))


def check_source_groups(ds: Dataset, st: Settings) -> dict[str, Any]:
    bad = []
    m = ds.meta
    per = m.groupby("source_id")["split7c"].nunique()
    bad += [f"source {s} in several splits" for s in per[per > 1].index]
    off = m.groupby("source_id")["split"].first()
    new = m.groupby("source_id")["split7c"].first()
    if not ((off == "test") == (new == "test")).all():
        bad.append("official test sources changed")
    if not new[off == "train"].isin(["train", "validation"]).all():
        bad.append("an official train source left train/validation")
    ctx = m.drop_duplicates("source_id").groupby("context_sha256")["split7c"].nunique()
    bad += [f"identical context in several splits: {c[:12]}" for c in ctx[ctx > 1].index]
    again, _ = make_split(m.drop(columns=["split7c"]), st.seed, st.validation_fraction)
    if not again.sort_index().equals(new.sort_index()):
        bad.append("split is not reproducible from the seed")
    sizes = m.groupby("source_id").size()
    dup = ds.split_manifest.get("duplicates", {}).get("identical_response_and_context", {})
    if dup.get("groups_crossing_splits"):
        bad.append(f"{dup['groups_crossing_splits']} identical response+context groups cross splits")
    return _check(bad, sources=int(len(per)), sources_without_six_responses=int((sizes != 6).sum()),
                  response_text_groups_crossing_splits_reported=ds.split_manifest.get("duplicates", {})
                  .get("identical_response_text_different_sources", {}).get("groups_crossing_splits"))


def check_preprocessing_fitted_on_train(ds: Dataset, fit: dict[str, Any]) -> dict[str, Any]:
    bad, n = [], 0
    for (exp, task, fs, name), mdl in fit["fitted"].items():
        if not isinstance(mdl, LogReg):
            continue
        n += 1
        Xtr = ds.X.loc[masks(ds, task, exp)["train"], mdl.used_features]
        imp = mdl.pipeline.named_steps["impute"]
        if not np.allclose(imp.statistics_, np.nanmedian(Xtr.to_numpy(), axis=0), equal_nan=True):
            bad.append(f"{exp}|{task}|{fs}: imputer statistics are not the train medians")
        sc = mdl.pipeline.named_steps["scale"]
        if not np.allclose(sc.mean_, imp.transform(Xtr).mean(axis=0)):
            bad.append(f"{exp}|{task}|{fs}: scaler mean is not the train mean")
    return _check(bad, models_checked=n)


def check_thresholds_from_validation(ds: Dataset, fit: dict[str, Any]) -> dict[str, Any]:
    bad, n = [], 0
    for key, mdl in fit["fitted"].items():
        if isinstance(mdl, dict) or not hasattr(mdl, "threshold_selection"):
            continue
        exp, task = key[0], key[1]
        n_val = int(masks(ds, task, exp)["validation"].sum())
        for which, sel in (("primary", mdl.threshold_selection), ("secondary", fit["scores"][key]["secondary"])):
            n += 1
            if sel.get("selected_on") != "validation" or sel.get("validation_n") != n_val:
                bad.append(f"{'|'.join(key)} ({which})")
    return _check(bad, thresholds_checked=n)


def _scores_all_test(ds: Dataset, fit: dict[str, Any]) -> dict[str, np.ndarray]:
    return {"|".join(k): np.round(v["test_score_all"], 12) for k, v in fit["scores"].items()}


def _compare(fit, fit2, ds) -> list[str]:
    d1, d2 = decisions(fit), decisions(fit2)
    bad = []
    if d1["families"] != d2["families"] or d1["top_features"] != d2["top_features"]:
        bad.append("feature families / top features changed")
    bad += [f"decision changed: {k}" for k in d1["models"] if d1["models"][k] != d2["models"].get(k)]
    s1, s2 = _scores_all_test(ds, fit), _scores_all_test(ds, fit2)
    bad += [f"test scores changed: {k}" for k in s1 if not np.array_equal(s1[k], s2.get(k))]
    return bad


def check_test_labels_do_not_influence_decisions(ds: Dataset, fit: dict[str, Any], st: Settings,
                                                 seed: int = 12345) -> dict[str, Any]:
    """Permute EVERY annotation-derived column among the test rows (targets, eligibility, quality),
    refit everything: decisions, thresholds and test scores must be identical."""
    te = (ds.meta["split7c"] == "test").to_numpy()
    lab = ds.labels.copy()
    perm = np.random.default_rng(seed).permutation(np.flatnonzero(te))
    cols = [c for c in lab.columns if c != "response_id"]
    lab.loc[te, cols] = lab.iloc[perm][cols].to_numpy()
    changed = int((lab.loc[te, "strict"] != ds.labels.loc[te, "strict"]).sum())
    fit2 = fit_all(replace(ds, labels=lab), fit["families"], st)
    bad = _compare(fit, fit2, ds)
    return _check(bad, test_labels_changed=changed, models_compared=len(fit["fitted"]))


def check_reproducible(ds: Dataset, fit: dict[str, Any], st: Settings) -> dict[str, Any]:
    return _check(_compare(fit, fit_all(ds, fit["families"], st), ds))


def check_annotation_invariance(ds: Dataset, processed_dir: Path, every: int = 20) -> dict[str, Any]:
    """Rebuild the 7B features for a deterministic sample of responses whose annotations were all
    changed (7B adversarial perturbation): the features must equal X."""
    sources = {s["source_id"]: s for s in read_jsonl(Path(processed_dir) / "ragtruth_sources.jsonl")}
    responses = read_jsonl(Path(processed_dir) / "ragtruth_responses.jsonl")
    sample = responses[::every]
    perturbed = OI.perturb_annotations(sample)
    flipped = sum(a.get("derived_hallucination") != b["derived_hallucination"] for a, b in zip(sample, perturbed))
    rebuilt = build_table(perturbed, sources).set_index("response_id")[ALL_FEATURES].astype(float)
    pos = ds.meta.reset_index(drop=True).reset_index().set_index("response_id")["index"]
    ref = ds.X.iloc[pos.loc[rebuilt.index].to_numpy()].to_numpy(dtype=float)
    a = np.nan_to_num(ref, nan=-9e99)
    b = np.nan_to_num(rebuilt.to_numpy(dtype=float), nan=-9e99)
    bad = [] if np.allclose(a, b, rtol=0, atol=1e-12) else ["features changed when annotations changed"]
    return _check(bad, rows_rebuilt=len(rebuilt), labels_flipped=flipped,
                  note="the detection matrix X is read from the 7B table only; labels live in a separate frame")


def check_accounting(ds: Dataset, expected_total: int | None) -> dict[str, Any]:
    from .experiment import eligible
    bad, per = [], {}
    if expected_total is not None and len(ds.X) != expected_total:
        bad.append(f"{len(ds.X)} rows, expected {expected_total}")
    for exp in EXPERIMENTS:
        el = eligible(ds, exp)
        for task in ALL_TASKS:
            m = masks(ds, task, exp)
            tot = int((el & (ds.meta["task_type"] == task).to_numpy()).sum())
            if sum(int(v.sum()) for v in m.values()) != tot:
                bad.append(f"{exp}|{task}: split rows != eligible")
            per[f"{exp}|{task}"] = {"eligible": tot, **{s: int(v.sum()) for s, v in m.items()},
                                    "excluded": int(((ds.meta["task_type"] == task).to_numpy() & ~el).sum())}
    return _check(bad, total_rows=int(len(ds.X)), per_experiment_task=per)


def check_no_feature_equals_target(ds: Dataset) -> dict[str, Any]:
    from .experiment import eligible, target
    hits = []
    for exp in EXPERIMENTS:
        el, y = eligible(ds, exp), target(ds, exp)
        for task in ALL_TASKS:
            k = el & (ds.meta["task_type"] == task).to_numpy()
            for f in features_for_task(task):
                v = ds.X.loc[k, f].to_numpy(dtype=float)
                if np.array_equal(v, y[k]) or np.array_equal(v, 1 - y[k]):
                    hits.append(f"{exp}|{task}|{f}")
    # Diagnostic (as in 6E/7B): a runtime feature can legitimately separate a label perfectly; a label
    # smuggled into X is caught by check_matrix_matches_7b_table. Reported for interpretation.
    return {"ok": True, "diagnostic_only": True, "exact_target_reproductions": hits}


def check_test_scored_without_labels(ds: Dataset, fit: dict[str, Any]) -> dict[str, Any]:
    """Every model scored ALL test rows of its task (eligible or not), i.e. what is scored does not
    depend on test labels or eligibility."""
    bad = []
    for (exp, task, fs, name), sc in fit["scores"].items():
        if len(sc["test_score_all"]) != int(test_rows(ds, task).sum()):
            bad.append(f"{exp}|{task}|{fs}|{name}")
    return _check(bad)


def run_audit(ds: Dataset, fit: dict[str, Any], st: Settings, processed_dir: Path, expected_total: int | None) -> dict[str, Any]:
    checks = {
        "inputs_verified": {"ok": True, "detail": "7B manifest re-hashed and its audit passed; processed 7A files equal "
                                                  "the 7B run inputs; 7B table columns pass the allowlist audit"},
        "feature_matrix_allowlist_only": check_feature_matrix(ds, fit),
        "feature_matrix_equals_verified_7b_table": check_matrix_matches_7b_table(ds),
        "task_allowlists_respected": check_task_allowlists(fit),
        "labels_recomputed_with_7a_rule": check_label_derivation(ds),
        "source_groups_in_one_split": check_source_groups(ds, st),
        "preprocessing_fitted_on_train_only": check_preprocessing_fitted_on_train(ds, fit),
        "thresholds_selected_on_validation": check_thresholds_from_validation(ds, fit),
        "test_rows_scored_label_free": check_test_scored_without_labels(ds, fit),
        "test_labels_do_not_influence_decisions": check_test_labels_do_not_influence_decisions(ds, fit, st),
        "reproducible": check_reproducible(ds, fit, st),
        "annotation_changes_do_not_change_features": check_annotation_invariance(ds, processed_dir),
        "all_records_accounted": check_accounting(ds, expected_total),
        "exact_target_reproduction (diagnostic)": check_no_feature_equals_target(ds),
        "no_operational_features": {"ok": not any(c.startswith(("op_", "o_")) for c in ds.X.columns),
                                    "detail": "RAGTruth has no generation telemetry; no operational or hybrid detector"},
        "rules_use_only_family_features": _check([
            "|".join(k) for k, m in fit["fitted"].items()
            if isinstance(m, HallucinationRules) and not all(
                HALLUCINATION_RULES[r][0] in m.features for r in m.rules)]),
    }
    return checks
