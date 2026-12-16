"""Fit and evaluate all SummEval detectors (Milestone 6E).

``fit_all`` makes every decision (feature sets, rule features and cut-offs,
LR hyper-parameters, thresholds) from TRAIN and VALIDATION rows only, and
scores the test rows without looking at their labels. ``evaluate_all`` then
uses the test labels once. The audit re-runs ``fit_all`` with permuted test
labels and requires identical decisions and test scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .data import CATEGORIES, ORIGINAL, Dataset, Task, ambiguous_mask, dedupe_mask
from .evaluate import document_bootstrap, evaluate, paired_ap_difference
from .featuresets import build_feature_sets, univariate_auc
from .models import AprioriRules, ConstantBaseline, LogReg, RandomBaseline, SingleFeatureRule, ThresholdCfg

FEATURE_MODELS = ("single_feature_rule", "apriori_rules", "logistic_regression")
BASELINES = ("majority", "always_positive", "random")


@dataclass
class Settings:
    seed: int = 42
    C_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
    class_weights: tuple[Any, ...] = (None, "balanced")
    fence_k: float = 3.0
    threshold: ThresholdCfg = field(default_factory=ThresholdCfg)
    conservative_low: float = 0.10
    conservative_high: float = 0.90
    n_boot: int = 1000
    min_eval_per_class: int = 10


def _masks(ds: Dataset, task: Task) -> dict[str, np.ndarray]:
    el = task.eligible(ds.dtype).to_numpy()
    return {s: el & (ds.meta["split"] == s).to_numpy() for s in ("train", "validation", "test")}


def fit_all(ds: Dataset, tasks: list[Task], st: Settings) -> dict[str, Any]:
    train = (ds.meta["split"] == "train").to_numpy()
    fsets = build_feature_sets(ds.X[train], ds.dtype[train], tasks, st.conservative_low, st.conservative_high)
    fitted: dict[tuple[str, str, str], Any] = {}
    test_scores: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
    for t in tasks:
        m = _masks(ds, t)
        y = t.target(ds.dtype).to_numpy()
        Xtr, Xva, Xte = ds.X[m["train"]], ds.X[m["validation"]], ds.X[m["test"]]
        ytr, yva = y[m["train"]], y[m["validation"]]
        models: dict[tuple[str, str], Any] = {
            ("none", "majority"): ConstantBaseline("majority"),
            ("none", "always_positive"): ConstantBaseline("always_positive"),
            ("none", "random"): RandomBaseline(seed=st.seed),
        }
        for fs in ("full", "conservative"):
            feats = fsets[t.name][fs]
            models[(fs, "single_feature_rule")] = SingleFeatureRule(feats, st.threshold)
            models[(fs, "apriori_rules")] = AprioriRules(feats, st.fence_k, st.threshold)
            models[(fs, "logistic_regression")] = LogReg(feats, st.seed, st.C_grid, st.class_weights, st.threshold)
        for (fs, name), mdl in models.items():
            try:
                mdl.fit(Xtr, ytr, Xva, yva)
            except ValueError as e:  # e.g. no a-priori rule input left in a conservative set
                fitted[(t.name, fs, name)] = {"not_fitted": str(e)}
                continue
            fitted[(t.name, fs, name)] = mdl
            test_scores[(t.name, fs, name)] = {"score": np.asarray(mdl.score(Xte), dtype=float),
                                               "pred": np.asarray(mdl.predict(Xte), dtype=int),
                                               "val_score": np.asarray(mdl.score(Xva), dtype=float),
                                               "val_pred": np.asarray(mdl.predict(Xva), dtype=int)}
    return {"feature_sets": fsets, "fitted": fitted, "test_scores": test_scores}


def decisions(fit: dict[str, Any]) -> dict[str, Any]:
    """Everything that was chosen (for the permuted-test-label audit and the outputs)."""
    out: dict[str, Any] = {"feature_sets": {k: {"full": v["full"], "conservative": v["conservative"]}
                                            for k, v in fit["feature_sets"].items()}, "models": {}}
    for key, mdl in fit["fitted"].items():
        k = "|".join(key)
        if isinstance(mdl, dict):
            out["models"][k] = mdl
        elif isinstance(mdl, LogReg):
            out["models"][k] = {"C": mdl.C, "class_weight": mdl.class_weight, "threshold": mdl.threshold,
                                "used": mdl.used_features,
                                "coef": np.round(mdl.pipeline.named_steps["clf"].coef_[0], 10).tolist()}
        elif isinstance(mdl, SingleFeatureRule):
            out["models"][k] = {"feature": mdl.feature, "sign": mdl.sign, "threshold": mdl.threshold}
        elif isinstance(mdl, AprioriRules):
            out["models"][k] = {"rules": mdl.rules, "fences": mdl.fences, "min_rules": mdl.min_rules}
        else:
            out["models"][k] = mdl.describe()
    return out


def evaluate_all(ds: Dataset, tasks: list[Task], fit: dict[str, Any], st: Settings) -> dict[str, Any]:
    rows, boot_rows, cms = [], [], {}
    for t in tasks:
        m = _masks(ds, t)
        y = t.target(ds.dtype).to_numpy()
        yte, yva = y[m["test"]], y[m["validation"]]
        docs = ds.meta.loc[m["test"], "document_id"].to_numpy()
        for (tn, fs, name), sc in fit["test_scores"].items():
            if tn != t.name:
                continue
            mdl = fit["fitted"][(tn, fs, name)]
            ev = evaluate(yte, sc["pred"], sc["score"], st.min_eval_per_class)
            vev = evaluate(yva, sc["val_pred"], sc["val_score"], st.min_eval_per_class)
            sel = getattr(mdl, "threshold_selection", {}) or {}
            row = {"task": t.name, "task_kind": t.kind, "category": t.category, "feature_set": fs, "model": name,
                   "n_features": len(getattr(mdl, "used_features", None) or getattr(mdl, "features", []) or []),
                   **{k: ev[k] for k in ("n", "n_positive", "n_negative", "prevalence", "average_precision",
                                         "roc_auc", "precision", "recall", "f1", "specificity",
                                         "false_positive_rate", "predicted_positive_rate",
                                         "all_positive_f1_baseline", "adequate")},
                   **{f"cm_{k}": ev["confusion_matrix"][k] for k in ("tn", "fp", "fn", "tp")},
                   "validation_average_precision": vev["average_precision"], "validation_precision": vev["precision"],
                   "validation_recall": vev["recall"], "threshold_target_achieved": sel.get("target_achieved"),
                   "model_detail": _short(mdl)}
            rows.append(row)
            cms[f"{t.name}|{fs}|{name}"] = {**ev["confusion_matrix"], "n": ev["n"]}
            if name in FEATURE_MODELS:
                b = document_bootstrap(yte, sc["pred"], sc["score"], docs, st.n_boot, st.seed)
                for metric, ci in b["ci95"].items():
                    boot_rows.append({"task": t.name, "feature_set": fs, "model": name, "metric": metric,
                                      "estimate": ev.get(metric), "ci_low": None if ci is None else ci[0],
                                      "ci_high": None if ci is None else ci[1], "n_cases": ev["n"],
                                      "n_documents": b["n_documents"], "n_boot": st.n_boot,
                                      "skipped_single_class": b["skipped_single_class_resamples"]})
    return {"results": pd.DataFrame(rows), "bootstrap": pd.DataFrame(boot_rows), "confusion": cms}


def _short(mdl) -> str:
    if isinstance(mdl, LogReg):
        return f"C={mdl.C}, class_weight={mdl.class_weight or 'none'}, threshold={mdl.threshold:.4f}"
    if isinstance(mdl, SingleFeatureRule):
        return mdl.describe()["rule"]
    if isinstance(mdl, AprioriRules):
        return f"{len(mdl.rules)} rules, flag if >= {mdl.min_rules} fire"
    return mdl.describe()["type"]


def paired_comparisons(ds: Dataset, tasks: list[Task], fit: dict[str, Any], st: Settings) -> pd.DataFrame:
    pairs = [(("full", "logistic_regression"), ("conservative", "logistic_regression"), "full_vs_conservative_LR"),
             (("full", "logistic_regression"), ("full", "single_feature_rule"), "LR_vs_single_feature_full"),
             (("conservative", "logistic_regression"), ("conservative", "single_feature_rule"),
              "LR_vs_single_feature_conservative"),
             (("full", "logistic_regression"), ("full", "apriori_rules"), "LR_vs_apriori_rules_full")]
    rows = []
    for t in tasks:
        m = _masks(ds, t)
        y = t.target(ds.dtype).to_numpy()[m["test"]]
        docs = ds.meta.loc[m["test"], "document_id"].to_numpy()
        for a, b, label in pairs:
            sa, sb = fit["test_scores"].get((t.name, *a)), fit["test_scores"].get((t.name, *b))
            if sa is None or sb is None:
                rows.append({"task": t.name, "comparison": label, "note": "a model was not fitted"})
                continue
            d = paired_ap_difference(y, sa["score"], sb["score"], docs, st.n_boot, st.seed)
            rows.append({"task": t.name, "comparison": label, "a": "|".join(a), "b": "|".join(b),
                         "metric": "average_precision", "a_value": d["value_a"], "b_value": d["value_b"],
                         "difference": d["difference_a_minus_b"],
                         "ci_low": None if d["ci95"] is None else d["ci95"][0],
                         "ci_high": None if d["ci95"] is None else d["ci95"][1],
                         "ci_excludes_zero": d["ci_excludes_zero"], "n_cases": int(len(y)),
                         "n_documents": int(len(set(docs))), "n_boot_used": d["n_boot_used"]})
    return pd.DataFrame(rows)


def per_category_of_primary(ds: Dataset, fit: dict[str, Any], primary: Task) -> pd.DataFrame:
    """How the PRIMARY detectors flag each category on test (recall), with false positives on originals."""
    m = _masks(ds, primary)
    dt = ds.dtype[m["test"]].to_numpy()
    rows = []
    for (tn, fs, name), sc in fit["test_scores"].items():
        if tn != primary.name or name not in FEATURE_MODELS:
            continue
        pred = sc["pred"]
        fp, n0 = int(pred[dt == ORIGINAL].sum()), int((dt == ORIGINAL).sum())
        for c in CATEGORIES:
            sel = dt == c
            tp = int(pred[sel].sum())
            prec = tp / (tp + fp) if tp + fp else None
            rec = tp / int(sel.sum()) if sel.sum() else None
            rows.append({"analysis": "primary_detector_by_category", "task": tn, "feature_set": fs, "model": name,
                         "category": c, "n_category": int(sel.sum()), "flagged": tp, "recall": rec,
                         "originals": n0, "originals_flagged": fp,
                         "precision_vs_originals": prec,
                         "f1_vs_originals": (2 * prec * rec / (prec + rec)) if prec and rec else (0.0 if tp == 0 else None)})
    return pd.DataFrame(rows)


def sensitivity(ds: Dataset, tasks: list[Task], fit: dict[str, Any], st: Settings) -> pd.DataFrame:
    """Test metrics of the fitted (unchanged) models on (a) all eligible cases, (b) without
    conflicting-target duplicate groups, (c) one row per identical text+article+target."""
    rows = []
    for t in tasks:
        m = _masks(ds, t)
        y_all = t.target(ds.dtype)
        el = t.eligible(ds.dtype)
        amb = ambiguous_mask(ds.meta, y_all, el).to_numpy()[m["test"]]
        ded = dedupe_mask(ds.meta, y_all, el).to_numpy()[m["test"]]
        y = y_all.to_numpy()[m["test"]]
        for variant, keep in (("all_eligible", np.ones_like(amb)), ("exclude_conflicting_groups", ~amb),
                              ("deduplicated_text_article_target", ded)):
            for (tn, fs, name), sc in fit["test_scores"].items():
                if tn != t.name or name not in FEATURE_MODELS:
                    continue
                ev = evaluate(y[keep], sc["pred"][keep], sc["score"][keep], st.min_eval_per_class)
                rows.append({"task": t.name, "variant": variant, "feature_set": fs, "model": name, "n": ev["n"],
                             "removed": int((~keep.astype(bool)).sum()), "prevalence": ev["prevalence"],
                             "average_precision": ev["average_precision"], "roc_auc": ev["roc_auc"],
                             "precision": ev["precision"], "recall": ev["recall"], "f1": ev["f1"],
                             "specificity": ev["specificity"]})
    return pd.DataFrame(rows)


def feature_importance(ds: Dataset, tasks: list[Task], fit: dict[str, Any], redundant: list[list[str]]) -> pd.DataFrame:
    """LR standardised coefficients with the TRAIN/VALIDATION univariate AUC and direction."""
    group_of = {f: i for i, g in enumerate(redundant) for f in g}
    rows = []
    for t in tasks:
        m = _masks(ds, t)
        y = t.target(ds.dtype)
        uni = {}
        for f in ds.X.columns:
            tr = univariate_auc(ds.X.loc[m["train"], f], y[m["train"]])
            va = univariate_auc(ds.X.loc[m["validation"], f], y[m["validation"]])
            uni[f] = (tr, va)
        for fs in ("full", "conservative"):
            mdl = fit["fitted"].get((t.name, fs, "logistic_regression"))
            coefs = mdl.coefficients().set_index("term")["coefficient_standardised"] if isinstance(mdl, LogReg) else None
            for f in fit["feature_sets"][t.name][fs]:
                tr, va = uni[f]
                c = None if coefs is None or f not in coefs.index else float(coefs[f])
                ind = None if coefs is None else coefs.get(f"missingindicator_{f}")
                direction = tr["direction"]
                rows.append({
                    "task": t.name, "feature_set": fs, "feature": f, "lr_coefficient_standardised": c,
                    "lr_missing_indicator_coefficient": None if ind is None else float(ind),
                    "lr_dropped": None if not isinstance(mdl, LogReg) else mdl.dropped_features.get(f),
                    "train_auc": tr["auc"], "train_oriented_auc": tr["oriented_auc"], "train_direction": direction,
                    "validation_auc": va["auc"], "train_missing_rate": tr["missing_rate"],
                    "auc_below_0_5_inverse_relationship": bool(tr["auc"] is not None and tr["auc"] < 0.5),
                    "coefficient_sign_agrees_with_univariate": (
                        None if c is None or tr["auc"] is None or tr["auc"] == 0.5 or c == 0
                        else bool((c > 0) == (tr["auc"] > 0.5))),
                    "redundancy_group_train": group_of.get(f),
                })
    return pd.DataFrame(rows)


def redundancy_groups(X_train: pd.DataFrame, threshold: float = 0.9) -> list[list[str]]:
    corr = X_train.corr(method="spearman", min_periods=30)
    adj: dict[str, set[str]] = {}
    cols = list(X_train.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = corr.loc[a, b]
            if pd.notna(r) and abs(r) >= threshold:
                adj.setdefault(a, set()).add(b)
                adj.setdefault(b, set()).add(a)
    seen, groups = set(), []
    for s in sorted(adj):
        if s in seen:
            continue
        stack, comp = [s], []
        while stack:
            x = stack.pop()
            if x not in seen:
                seen.add(x)
                comp.append(x)
                stack.extend(adj[x] - seen)
        groups.append(sorted(comp))
    return groups
