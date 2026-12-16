"""Fit and evaluate RAGTruth detectors (Milestone 7C).

Experiments (each run separately per task; never pooled across tasks):

* ``primary_strict``: strict target (any annotated span, implicit_true included), all eligible responses.
* ``sensitivity_excluding_implicit_true``: target ignores spans marked implicit_true.
* ``sensitivity_quality_good``: strict target, refitted on ``quality == good`` responses only
  (the official baseline subset).

``fit_all`` makes every decision (feature choice and direction, rule cut-offs, LR
hyper-parameters, thresholds) from TRAIN and VALIDATION rows; test rows are only
scored. ``evaluate_all`` then uses the test labels once.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.detection.metrics import _prf, select_threshold
from src.detection.summeval.evaluate import document_bootstrap, evaluate, paired_ap_difference, paired_metric_difference
from src.detection.summeval.featuresets import univariate_auc
from src.observability.ragtruth.features import ALL_TASKS

from .data import Dataset
from .featuresets import PRIMARY_FAMILIES, SENSITIVITY_FAMILIES
from .models import ConstantBaseline, HallucinationRules, LogReg, RandomBaseline, RTLogReg, RTSingleFeatureRule, ThresholdCfg

PRIMARY = "primary_strict"
EXPERIMENTS: dict[str, dict[str, Any]] = {
    PRIMARY: {"target": "strict", "population": "all_eligible", "families": PRIMARY_FAMILIES,
              "description": "strict RAGTruth label (>= 1 annotated span, implicit_true included); all eligible responses"},
    "sensitivity_excluding_implicit_true": {
        "target": "excluding_implicit_true", "population": "all_eligible", "families": SENSITIVITY_FAMILIES,
        "description": "positive only if >= 1 span is NOT implicit_true (implicit-only responses become negative)"},
    "sensitivity_quality_good": {
        "target": "strict", "population": "quality_good", "families": SENSITIVITY_FAMILIES,
        "description": "strict label; fitted, tuned and tested on quality == good responses only (official baseline subset)"},
}
FEATURE_MODELS = ("single_feature_rule", "hallucination_rules", "logistic_regression")
OPS = ("precision_target", "validation_f1")


@dataclass
class Settings:
    seed: int = 42
    validation_fraction: float = 0.2
    C_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
    class_weights: tuple[Any, ...] = (None, "balanced")
    rule_quantile: float = 0.90
    threshold: ThresholdCfg = field(default_factory=ThresholdCfg)
    secondary_method: str = "f1"
    top_k_single_features: int = 5
    n_boot: int = 1000
    min_eval_per_class: int = 10
    lomo: bool = True


# ---------------------------------------------------------------------------
# Rows, targets
# ---------------------------------------------------------------------------
def eligible(ds: Dataset, exp: str) -> np.ndarray:
    e = EXPERIMENTS[exp]
    el = ds.labels[f"eligible_{e['target']}"].to_numpy(dtype=bool)
    if e["population"] == "quality_good":
        el = el & (ds.labels["quality"] == "good").to_numpy()
    return el


def target(ds: Dataset, exp: str) -> np.ndarray:
    return ds.labels[EXPERIMENTS[exp]["target"]].to_numpy(dtype=float)


def masks(ds: Dataset, task: str, exp: str) -> dict[str, np.ndarray]:
    el = eligible(ds, exp) & (ds.meta["task_type"] == task).to_numpy()
    return {s: el & (ds.meta["split7c"] == s).to_numpy() for s in ("train", "validation", "test")}


def test_rows(ds: Dataset, task: str) -> np.ndarray:
    """ALL test rows of a task (eligible or not): what is scored, label-free."""
    return ((ds.meta["task_type"] == task) & (ds.meta["split7c"] == "test")).to_numpy()


def _secondary(y_val, s_val, mdl, st: Settings) -> dict[str, Any]:
    cands = list(range(1, len(mdl.rules) + 1)) if isinstance(mdl, HallucinationRules) else None
    return select_threshold(np.asarray(y_val).astype(int), np.asarray(s_val, dtype=float), st.secondary_method,
                            st.threshold.target_precision, st.threshold.fallback, candidates=cands)


def top_features(X_train: pd.DataFrame, y_train: np.ndarray, feats: list[str], k: int) -> list[dict[str, Any]]:
    y = pd.Series(y_train, index=X_train.index)
    ranked = []
    for f in feats:
        a = univariate_auc(X_train[f], y)
        if a["auc"] is not None:
            ranked.append((-a["oriented_auc"], f, a["auc"]))
    ranked.sort()
    return [{"feature": f, "train_auc": auc} for _, f, auc in ranked[:k]]


# ---------------------------------------------------------------------------
# Fit
# ---------------------------------------------------------------------------
def fit_all(ds: Dataset, fam: dict[str, Any], st: Settings) -> dict[str, Any]:
    fitted: dict[tuple, Any] = {}
    scores: dict[tuple, dict[str, Any]] = {}
    topk: dict[str, list] = {}
    for exp, spec in EXPERIMENTS.items():
        y_all = target(ds, exp)
        for task in ALL_TASKS:
            m = masks(ds, task, exp)
            te_all = test_rows(ds, task)
            Xtr, Xva, Xte = ds.X[m["train"]], ds.X[m["validation"]], ds.X[te_all]
            ytr, yva = y_all[m["train"]].astype(int), y_all[m["validation"]].astype(int)
            models: dict[tuple[str, str], Any] = {("none", "majority"): ConstantBaseline("majority"),
                                                  ("none", "random"): RandomBaseline(seed=st.seed)}
            for fs in spec["families"]:
                feats = fam[task]["families"][fs]
                models[(fs, "single_feature_rule")] = RTSingleFeatureRule(feats, st.threshold)
                models[(fs, "hallucination_rules")] = HallucinationRules(feats, st.rule_quantile, st.threshold)
                models[(fs, "logistic_regression")] = RTLogReg(feats, st.seed, st.C_grid, st.class_weights, st.threshold)
            if exp == PRIMARY:
                topk[task] = top_features(Xtr, ytr, fam[task]["families"]["full"], st.top_k_single_features)
                for i, t in enumerate(topk[task], 1):
                    models[("full", f"single_feature_top{i}:{t['feature']}")] = RTSingleFeatureRule([t["feature"]], st.threshold)
            for (fs, name), mdl in models.items():
                key = (exp, task, fs, name)
                try:
                    mdl.fit(Xtr, ytr, Xva, yva)
                except ValueError as e:
                    fitted[key] = {"not_fitted": str(e)}
                    continue
                fitted[key] = mdl
                vs = np.asarray(mdl.score(Xva), dtype=float)
                rec = {"val_score": vs, "val_pred": np.asarray(mdl.predict(Xva), dtype=int),
                       "test_score_all": np.asarray(mdl.score(Xte), dtype=float),
                       "test_pred_all": np.asarray(mdl.predict(Xte), dtype=int)}
                if hasattr(mdl, "threshold_selection"):
                    sec = _secondary(yva, vs, mdl, st)
                    rec["secondary"] = sec
                    thr = sec["threshold"]
                    rec["val_pred_secondary"] = (vs >= thr).astype(int) if thr is not None else np.zeros(len(vs), int)
                    rec["test_pred_all_secondary"] = ((rec["test_score_all"] >= thr).astype(int) if thr is not None
                                                      else np.zeros(len(rec["test_score_all"]), int))
                scores[key] = rec
    return {"families": fam, "fitted": fitted, "scores": scores, "top_features": topk}


def decisions(fit: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"families": {t: v["families"] for t, v in fit["families"].items()},
                           "top_features": fit["top_features"], "models": {}}
    for key, mdl in fit["fitted"].items():
        k = "|".join(key)
        sec = (fit["scores"].get(key) or {}).get("secondary", {}) or {}
        if isinstance(mdl, dict):
            out["models"][k] = mdl
        elif isinstance(mdl, LogReg):
            out["models"][k] = {"C": mdl.C, "class_weight": mdl.class_weight, "threshold": mdl.threshold,
                                "used": mdl.used_features, "secondary_threshold": sec.get("threshold"),
                                "coef": np.round(mdl.pipeline.named_steps["clf"].coef_[0], 10).tolist()}
        elif isinstance(mdl, RTSingleFeatureRule):
            out["models"][k] = {"feature": mdl.feature, "sign": mdl.sign, "threshold": mdl.threshold,
                                "secondary_threshold": sec.get("threshold")}
        elif isinstance(mdl, HallucinationRules):
            out["models"][k] = {"rules": mdl.rules, "cutoffs": mdl.cutoffs, "min_rules": mdl.min_rules,
                                "secondary_threshold": sec.get("threshold")}
        else:
            out["models"][k] = mdl.describe()
    return out


# ---------------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------------
def _short(mdl) -> str:
    if isinstance(mdl, LogReg):
        return f"C={mdl.C}, class_weight={mdl.class_weight or 'none'}, {len(mdl.used_features)} used features"
    if isinstance(mdl, RTSingleFeatureRule):
        return f"{mdl.feature} ({'higher' if mdl.sign > 0 else 'lower'} in positives, train AUC {mdl.train_auc:.3f})"
    if isinstance(mdl, HallucinationRules):
        return f"{len(mdl.rules)} rules: {', '.join(mdl.rules)}"
    return mdl.describe()["type"]


def _row(ev, base: dict[str, Any]) -> dict[str, Any]:
    return {**base, **{k: ev[k] for k in ("n", "n_positive", "n_negative", "prevalence", "average_precision",
                                          "roc_auc", "precision", "recall", "f1", "specificity",
                                          "false_positive_rate", "predicted_positive_rate", "adequate")},
            "ap_minus_prevalence": None if ev["average_precision"] is None else ev["average_precision"] - ev["prevalence"],
            **{f"cm_{k}": ev["confusion_matrix"][k] for k in ("tn", "fp", "fn", "tp")}}


def _ops(mdl, sc) -> list[tuple[str, dict, np.ndarray, np.ndarray]]:
    """(operating point, selection info, test predictions over ALL test rows, validation predictions)."""
    if not hasattr(mdl, "threshold_selection"):
        return [("constant", {}, sc["test_pred_all"], sc["val_pred"])]
    return [("precision_target", mdl.threshold_selection, sc["test_pred_all"], sc["val_pred"]),
            ("validation_f1", sc["secondary"], sc["test_pred_all_secondary"], sc["val_pred_secondary"])]


def evaluate_all(ds: Dataset, fit: dict[str, Any], st: Settings) -> dict[str, Any]:
    rows, boot, cms, curves = [], [], {}, {}
    for (exp, task, fs, name), sc in fit["scores"].items():
        mdl = fit["fitted"][(exp, task, fs, name)]
        m = masks(ds, task, exp)
        y_all = target(ds, exp)
        te_all = test_rows(ds, task)
        sel = m["test"][te_all]  # eligible test rows within all test rows of the task
        yte, yva = y_all[m["test"]].astype(int), y_all[m["validation"]].astype(int)
        score = sc["test_score_all"][sel]
        src = ds.meta.loc[m["test"], "source_id"].to_numpy()
        n_feat = len(getattr(mdl, "used_features", None) or getattr(mdl, "features", None) or [])
        for op, info, pred_all, vpred in _ops(mdl, sc):
            pred = pred_all[sel]
            ev = evaluate(yte, pred, score, st.min_eval_per_class)
            vp, vr, vf, _ = _prf(yva, vpred)
            rows.append(_row(ev, {
                "experiment": exp, "task": task, "feature_family": fs, "model": name, "operating_point": op,
                "n_sources": int(len(set(src))), "n_features_used": n_feat,
                "threshold": info.get("threshold"), "threshold_method": info.get("method"),
                "threshold_target_precision": info.get("target_precision"),
                "threshold_target_achieved": info.get("target_achieved"), "threshold_fallback_reason": info.get("fallback_reason"),
                "validation_precision_at_threshold": vp, "validation_recall_at_threshold": vr, "validation_f1_at_threshold": vf,
                "validation_average_precision": evaluate(yva, vpred, sc["val_score"], st.min_eval_per_class)["average_precision"],
                "model_detail": _short(mdl)}))
            cms[f"{exp}|{task}|{fs}|{name}|{op}"] = {**ev["confusion_matrix"], "n": ev["n"]}
        if name in FEATURE_MODELS or name.startswith("single_feature_top"):
            b = document_bootstrap(yte, sc["test_pred_all"][sel], score, src, st.n_boot, st.seed)
            for metric, ci in b["ci95"].items():
                est = rows[-2][metric] if len(_ops(mdl, sc)) == 2 else rows[-1][metric]
                boot.append({"experiment": exp, "task": task, "feature_family": fs, "model": name,
                             "operating_point": "precision_target (threshold metrics); ranking metrics are threshold-free",
                             "metric": metric, "estimate": est, "ci_low": None if ci is None else ci[0],
                             "ci_high": None if ci is None else ci[1], "n_responses": int(len(yte)),
                             "n_sources": b["n_documents"], "n_boot": st.n_boot, "bootstrap_unit": "source_id",
                             "skipped_single_class_resamples": b["skipped_single_class_resamples"],
                             "ci_reported": ci is not None})
            if exp == PRIMARY:
                curves[f"{task}|{fs}|{name}"] = {"y": yte, "score": score}
    return {"results": pd.DataFrame(rows), "bootstrap": pd.DataFrame(boot), "confusion": cms, "curves": curves}


def prior_scores(ds: Dataset, task: str) -> tuple[pd.Series, np.ndarray]:
    """Generator train prevalence (primary target) and the resulting score for each eligible test row."""
    y_all = target(ds, PRIMARY)
    m = masks(ds, task, PRIMARY)
    prior = pd.Series(y_all[m["train"]], index=ds.meta.loc[m["train"], "model"].to_numpy()).groupby(level=0).mean()
    return prior, ds.meta.loc[m["test"], "model"].map(prior).to_numpy(dtype=float)


def generator_prior(ds: Dataset, st: Settings) -> pd.DataFrame:
    """DIAGNOSTIC ONLY (not a detector, uses the model provenance column): score each test response
    with its generator's TRAIN prevalence. Shows how much a model-identity shortcut alone ranks."""
    rows = []
    y_all = target(ds, PRIMARY)
    for task in ALL_TASKS:
        m = masks(ds, task, PRIMARY)
        prior, sc = prior_scores(ds, task)
        yte = y_all[m["test"]].astype(int)
        src = ds.meta.loc[m["test"], "source_id"].to_numpy()
        ev = evaluate(yte, np.zeros(len(yte), int), sc, st.min_eval_per_class)
        b = document_bootstrap(yte, np.zeros(len(yte), int), sc, src, st.n_boot, st.seed)
        rows.append({"experiment": PRIMARY, "task": task, "feature_family": "diagnostic_generator_identity_not_a_detector",
                     "model": "generator_train_prevalence", "n": ev["n"], "n_sources": int(len(set(src))),
                     "prevalence": ev["prevalence"], "average_precision": ev["average_precision"], "roc_auc": ev["roc_auc"],
                     "ap_minus_prevalence": ev["average_precision"] - ev["prevalence"],
                     "ap_ci_low": (b["ci95"]["average_precision"] or [None])[0],
                     "ap_ci_high": (b["ci95"]["average_precision"] or [None, None])[1],
                     "train_prevalence_by_generator": {k: round(float(v), 4) for k, v in prior.items()}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Per generator, leave-one-model-out
# ---------------------------------------------------------------------------
PER_MODEL_FAMILIES = ("full", "full_minus_model_identifying", "common")


def per_model(ds: Dataset, fit: dict[str, Any], st: Settings) -> pd.DataFrame:
    rows = []
    y_all = target(ds, PRIMARY)
    for task in ALL_TASKS:
        m = masks(ds, task, PRIMARY)
        te_all = test_rows(ds, task)
        sel = m["test"][te_all]
        gen = ds.meta.loc[m["test"], "model"].to_numpy()
        src = ds.meta.loc[m["test"], "source_id"].to_numpy()
        yte = y_all[m["test"]].astype(int)
        for fs in PER_MODEL_FAMILIES:
            for name in FEATURE_MODELS:
                key = (PRIMARY, task, fs, name)
                sc, mdl = fit["scores"].get(key), fit["fitted"].get(key)
                if sc is None:
                    continue
                score = sc["test_score_all"][sel]
                for op, _info, pred_all, _ in _ops(mdl, sc):
                    pred = pred_all[sel]
                    tp_total = int(((pred == 1) & (yte == 1)).sum())
                    fp_total = int(((pred == 1) & (yte == 0)).sum())
                    for g in sorted(set(gen)):
                        k = gen == g
                        ev = evaluate(yte[k], pred[k], score[k], st.min_eval_per_class)
                        r = _row(ev, {"experiment": PRIMARY, "task": task, "feature_family": fs, "model": name,
                                      "operating_point": op, "generator_model": g, "n_sources": int(len(set(src[k])))})
                        r["share_of_all_true_positives"] = (ev["confusion_matrix"]["tp"] / tp_total) if tp_total else None
                        r["share_of_all_false_positives"] = (ev["confusion_matrix"]["fp"] / fp_total) if fp_total else None
                        if op == "precision_target" and name == "logistic_regression" and fs in ("full", "full_minus_model_identifying"):
                            b = document_bootstrap(yte[k], pred[k], score[k], src[k], st.n_boot, st.seed)
                            ci = b["ci95"]["average_precision"]
                            r["ap_ci_low"], r["ap_ci_high"] = (None, None) if ci is None else tuple(ci)
                        rows.append(r)
    return pd.DataFrame(rows)


def leave_one_model_out(ds: Dataset, fit: dict[str, Any], st: Settings) -> pd.DataFrame:
    """EXPLORATORY. Train/validate on five generators (train/validation sources), test on the
    held-out generator's responses to the official test sources. No source overlap with training."""
    rows = []
    y_all = target(ds, PRIMARY)
    gen_all = ds.meta["model"].to_numpy()
    for task in ALL_TASKS:
        m = masks(ds, task, PRIMARY)
        for g in sorted(set(gen_all[(ds.meta["task_type"] == task).to_numpy()])):
            tr, va, te = m["train"] & (gen_all != g), m["validation"] & (gen_all != g), m["test"] & (gen_all == g)
            yte = y_all[te].astype(int)
            src = ds.meta.loc[te, "source_id"].to_numpy()
            for fs in ("full", "full_minus_model_identifying"):
                feats = fit["families"][task]["families"][fs]
                for name, mdl in (("logistic_regression", RTLogReg(feats, st.seed, st.C_grid, st.class_weights, st.threshold)),
                                  ("single_feature_rule", RTSingleFeatureRule(feats, st.threshold))):
                    mdl.fit(ds.X[tr], y_all[tr].astype(int), ds.X[va], y_all[va].astype(int))
                    score = np.asarray(mdl.score(ds.X[te]), dtype=float)
                    ev = evaluate(yte, mdl.predict(ds.X[te]), score, st.min_eval_per_class)
                    b = document_bootstrap(yte, mdl.predict(ds.X[te]), score, src, st.n_boot, st.seed)
                    ci = b["ci95"]["average_precision"]
                    # the in-distribution primary model on exactly the same test rows
                    key = (PRIMARY, task, fs, name)
                    sel = m["test"][test_rows(ds, task)]
                    gsel = gen_all[m["test"]] == g
                    ind = fit["scores"][key]["test_score_all"][sel][gsel]
                    ev_in = evaluate(yte, np.zeros(len(yte), int), ind, st.min_eval_per_class)
                    rows.append(_row(ev, {"experiment": "exploratory_leave_one_model_out", "task": task, "held_out_model": g,
                                          "feature_family": fs, "model": name, "operating_point": "precision_target",
                                          "n_train": int(tr.sum()), "n_validation": int(va.sum()),
                                          "n_sources": int(len(set(src))),
                                          "ap_ci_low": None if ci is None else ci[0], "ap_ci_high": None if ci is None else ci[1],
                                          "in_distribution_average_precision_same_rows": ev_in["average_precision"],
                                          "model_detail": _short(mdl)}))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Paired comparisons
# ---------------------------------------------------------------------------
PAIRS_PRIMARY = [
    (("full", "logistic_regression"), ("none", "majority"), "LR_full_vs_prevalence_baseline"),
    (("full", "logistic_regression"), ("full", "single_feature_rule"), "LR_full_vs_single_feature_rule"),
    (("full", "logistic_regression"), ("full", "hallucination_rules"), "LR_full_vs_hallucination_rules"),
    (("full", "logistic_regression"), ("common", "logistic_regression"), "LR_full_vs_LR_common"),
    (("full", "logistic_regression"), ("task_specific", "logistic_regression"), "LR_full_vs_LR_task_specific"),
    (("full", "logistic_regression"), ("full_minus_model_identifying", "logistic_regression"), "LR_full_vs_LR_minus_model_identifying"),
    (("full", "logistic_regression"), ("full_minus_task_identifying", "logistic_regression"), "LR_full_vs_LR_minus_task_identifying"),
    (("full", "logistic_regression"), ("full_minus_input_only", "logistic_regression"), "LR_full_vs_LR_minus_input_only"),
]
PAIRS_SENS = [
    (("full", "logistic_regression"), ("none", "majority"), "LR_full_vs_prevalence_baseline"),
    (("full", "logistic_regression"), ("common", "logistic_regression"), "LR_full_vs_LR_common"),
]


def paired_comparisons(ds: Dataset, fit: dict[str, Any], st: Settings) -> pd.DataFrame:
    rows = []
    for exp in EXPERIMENTS:
        pairs = PAIRS_PRIMARY if exp == PRIMARY else PAIRS_SENS
        y_all = target(ds, exp)
        for task in ALL_TASKS:
            m = masks(ds, task, exp)
            sel = m["test"][test_rows(ds, task)]
            y = y_all[m["test"]].astype(int)
            src = ds.meta.loc[m["test"], "source_id"].to_numpy()
            for a, b, label in pairs:
                sa, sb = fit["scores"].get((exp, task, *a)), fit["scores"].get((exp, task, *b))
                if sa is None or sb is None:
                    rows.append({"experiment": exp, "task": task, "comparison": label, "note": "a model was not fitted"})
                    continue
                metrics = [("average_precision", None)]
                if b[1] != "majority":
                    metrics.append(("f1_at_validation_f1_threshold", "f1"))
                for metric, kind in metrics:
                    if kind is None:
                        d = paired_ap_difference(y, sa["test_score_all"][sel], sb["test_score_all"][sel], src, st.n_boot, st.seed)
                    else:
                        d = paired_metric_difference(y, sa["test_pred_all_secondary"][sel], sb["test_pred_all_secondary"][sel],
                                                     src, lambda yy, pp: _prf(yy, pp)[2], metric, st.n_boot, st.seed)
                    rows.append({"experiment": exp, "task": task, "comparison": label, "a": "|".join(a), "b": "|".join(b),
                                 "metric": metric, "a_value": d["value_a"], "b_value": d["value_b"],
                                 "difference_a_minus_b": d["difference_a_minus_b"],
                                 "ci_low": None if d["ci95"] is None else d["ci95"][0],
                                 "ci_high": None if d["ci95"] is None else d["ci95"][1],
                                 "ci_excludes_zero": d["ci_excludes_zero"], "n_responses": int(len(y)),
                                 "n_sources": int(len(set(src))), "n_boot_used": d["n_boot_used"],
                                 "bootstrap_unit": "source_id"})
            if exp == PRIMARY:  # DIAGNOSTIC: detector vs the generator-identity shortcut (not a detector)
                _, prior = prior_scores(ds, task)
                for fs in ("full", "full_minus_model_identifying"):
                    sa = fit["scores"].get((exp, task, fs, "logistic_regression"))
                    if sa is None:
                        continue
                    d = paired_ap_difference(y, sa["test_score_all"][sel], prior, src, st.n_boot, st.seed)
                    rows.append({"experiment": exp, "task": task,
                                 "comparison": f"LR_{fs}_vs_generator_identity_prior (diagnostic)",
                                 "a": f"{fs}|logistic_regression", "b": "generator_train_prevalence (uses model id)",
                                 "metric": "average_precision", "a_value": d["value_a"], "b_value": d["value_b"],
                                 "difference_a_minus_b": d["difference_a_minus_b"],
                                 "ci_low": None if d["ci95"] is None else d["ci95"][0],
                                 "ci_high": None if d["ci95"] is None else d["ci95"][1],
                                 "ci_excludes_zero": d["ci_excludes_zero"], "n_responses": int(len(y)),
                                 "n_sources": int(len(set(src))), "n_boot_used": d["n_boot_used"],
                                 "bootstrap_unit": "source_id"})
    return pd.DataFrame(rows)


def primary_on_quality_subsets(ds: Dataset, fit: dict[str, Any], st: Settings) -> pd.DataFrame:
    """Primary (unchanged) models evaluated on the test responses with quality == good vs the rest."""
    rows = []
    y_all = target(ds, PRIMARY)
    q = ds.labels["quality"].to_numpy()
    for task in ALL_TASKS:
        m = masks(ds, task, PRIMARY)
        sel = m["test"][test_rows(ds, task)]
        yte = y_all[m["test"]].astype(int)
        qte = q[m["test"]]
        for subset, k in (("quality_good", qte == "good"), ("quality_not_good", qte != "good")):
            for fs in ("full",):
                for name in FEATURE_MODELS:
                    key = (PRIMARY, task, fs, name)
                    sc = fit["scores"].get(key)
                    if sc is None:
                        continue
                    for op, _i, pred_all, _ in _ops(fit["fitted"][key], sc):
                        ev = evaluate(yte[k], pred_all[sel][k], sc["test_score_all"][sel][k], st.min_eval_per_class)
                        rows.append(_row(ev, {"experiment": "primary_models_evaluated_on_test_quality_subset", "task": task,
                                              "quality_subset": subset, "feature_family": fs, "model": name,
                                              "operating_point": op}))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Feature analysis
# ---------------------------------------------------------------------------
def feature_analysis(ds: Dataset, fit: dict[str, Any], ident: dict[str, Any], redundancy) -> pd.DataFrame:
    from src.observability.ragtruth.features import REGISTRY
    rows = []
    y_all = target(ds, PRIMARY)
    for task in ALL_TASKS:
        m = masks(ds, task, PRIMARY)
        info = fit["families"][task]
        groups = {f: i for i, g in enumerate(redundancy[task]) for f in g}
        coefs = {}
        for exp, fs in ((PRIMARY, "full"), (PRIMARY, "full_minus_model_identifying"),
                        ("sensitivity_excluding_implicit_true", "full"), ("sensitivity_quality_good", "full")):
            mdl = fit["fitted"].get((exp, task, fs, "logistic_regression"))
            coefs[(exp, fs)] = (mdl.coefficients().set_index("term")["coefficient_standardised"]
                                if isinstance(mdl, LogReg) else None)
        top = {t["feature"] for t in fit["top_features"].get(task, [])}
        for f in info["families"]["full"]:
            tr = univariate_auc(ds.X.loc[m["train"], f], pd.Series(y_all[m["train"]], index=ds.X.index[m["train"]]))
            va = univariate_auc(ds.X.loc[m["validation"], f], pd.Series(y_all[m["validation"]], index=ds.X.index[m["validation"]]))
            te = univariate_auc(ds.X.loc[m["test"], f], pd.Series(y_all[m["test"]], index=ds.X.index[m["test"]]))
            row = {"task": task, "feature": f, "group": REGISTRY[f].group,
                   "family_common": f in info["families"]["common"], "family_task_specific": f in info["families"]["task_specific"],
                   "input_only_source_level": REGISTRY[f].input_only,
                   "model_identifying_7b": f in ident["model_identifying"][task],
                   "task_identifying_7b": f in ident["task_identifying"],
                   "unusable_in_train": info["unusable_in_train"].get(f),
                   "train_missing_rate": tr["missing_rate"], "train_auc": tr["auc"], "train_direction": tr["direction"],
                   "validation_auc": va["auc"], "test_auc_descriptive_not_used_for_selection": te["auc"],
                   "selected_top_single_feature_on_train": f in top, "redundancy_group_train": groups.get(f)}
            for (exp, fs), c in coefs.items():
                col = f"lr_coef_{exp}_{fs}"
                row[col] = None if c is None or f not in c.index else float(c[f])
                ind = None if c is None else c.get(f"missingindicator_{f}")
                row[f"{col}_missing_indicator"] = None if ind is None else float(ind)
            c = row[f"lr_coef_{PRIMARY}_full"]
            row["coef_sign_agrees_with_univariate_train"] = (None if c is None or tr["auc"] in (None, 0.5) or c == 0
                                                             else bool((c > 0) == (tr["auc"] > 0.5)))
            rows.append(row)
    return pd.DataFrame(rows)


def label_statistics(ds: Dataset) -> pd.DataFrame:
    rows = []
    lab, meta = ds.labels, ds.meta
    for exp, spec in EXPERIMENTS.items():
        el = eligible(ds, exp)
        y = target(ds, exp)
        for task in ALL_TASKS:
            for s in ("train", "validation", "test", "all"):
                k = (meta["task_type"] == task).to_numpy() & ((meta["split7c"] == s).to_numpy() if s != "all" else True)
                ke = k & el
                rows.append({"analysis": "class_counts", "experiment": exp, "target": spec["target"],
                             "population": spec["population"], "task": task, "split": s,
                             "responses": int(k.sum()), "eligible": int(ke.sum()), "excluded": int((k & ~el).sum()),
                             "sources": int(meta.loc[ke, "source_id"].nunique()),
                             "positive": int(np.nansum(y[ke])), "negative": int(ke.sum() - np.nansum(y[ke])),
                             "prevalence": float(np.nanmean(y[ke])) if ke.any() else None})
    y = target(ds, PRIMARY)
    for task in ALL_TASKS:
        for s in ("train", "validation", "test"):
            for g in sorted(meta["model"].unique()):
                k = ((meta["task_type"] == task) & (meta["split7c"] == s) & (meta["model"] == g)).to_numpy() & eligible(ds, PRIMARY)
                rows.append({"analysis": "strict_prevalence_by_generator", "experiment": PRIMARY, "task": task, "split": s,
                             "generator_model": g, "eligible": int(k.sum()), "positive": int(np.nansum(y[k])),
                             "prevalence": float(np.nanmean(y[k])) if k.any() else None})
        kt = (meta["task_type"] == task).to_numpy()
        for s in ("train", "validation", "test"):
            ks = kt & (meta["split7c"] == s).to_numpy()
            ct = pd.crosstab(lab.loc[ks, "quality"], lab.loc[ks, "strict"])
            ca = pd.crosstab(lab.loc[ks, "quality"], lab.loc[ks, "excluding_implicit_true"])
            for qv in ct.index:
                rows.append({"analysis": "quality_vs_labels", "task": task, "split": s, "quality": qv,
                             "responses": int(ct.loc[qv].sum()), "strict_positive": int(ct.loc[qv].get(1.0, 0)),
                             "strict_negative": int(ct.loc[qv].get(0.0, 0)),
                             "excluding_implicit_true_positive": int(ca.loc[qv].get(1.0, 0)) if qv in ca.index else None})
        # source-level dependence: positives among the six responses of each source (train + validation)
        kt2 = kt & (meta["split7c"] != "test").to_numpy() & eligible(ds, PRIMARY)
        per_src = pd.Series(y[kt2], index=meta.loc[kt2, "source_id"].to_numpy()).groupby(level=0)
        counts = per_src.sum().astype(int).value_counts().sort_index()
        tot = per_src.size()
        r = pd.Series(y[kt2]).groupby(meta.loc[kt2, "source_id"].to_numpy()).transform("mean").to_numpy()
        between = float(np.sum((r - y[kt2].mean()) ** 2) / np.sum((y[kt2] - y[kt2].mean()) ** 2))
        for n_pos, n_src in counts.items():
            rows.append({"analysis": "positives_per_source_train_validation", "task": task, "positives_of_source": int(n_pos),
                         "sources": int(n_src), "responses_per_source_mode": int(tot.mode().iloc[0]),
                         "share_of_label_variance_between_sources": between})
    return pd.DataFrame(rows)


def excluded_records(ds: Dataset) -> pd.DataFrame:
    rows = []
    for exp in EXPERIMENTS:
        el = eligible(ds, exp)
        for i in np.flatnonzero(~el):
            lab = ds.labels.iloc[i]
            reason = lab["ineligible_reason"] or ("quality != good (excluded from the quality_good subset)"
                                                  if EXPERIMENTS[exp]["population"] == "quality_good" else "not eligible")
            rows.append({"experiment": exp, "response_id": ds.meta.iloc[i]["response_id"],
                         "source_id": ds.meta.iloc[i]["source_id"], "task": ds.meta.iloc[i]["task_type"],
                         "generator_model": ds.meta.iloc[i]["model"], "split7c": ds.meta.iloc[i]["split7c"],
                         "reason": reason, "quality": lab["quality"], "strict_label": lab["strict"],
                         "excluding_implicit_true_label": lab["excluding_implicit_true"]})
    cols = ["experiment", "response_id", "source_id", "task", "generator_model", "split7c", "reason", "quality",
            "strict_label", "excluding_implicit_true_label"]
    return pd.DataFrame(rows, columns=cols)
