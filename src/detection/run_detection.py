"""Comparative failure detection on controlled QASPER cases (CLI + runner).

Example (mock fault runs; no API call)::

    python -m src.detection.run_detection --kind mock
    python -m src.detection.run_detection --kind mock --train-run <id> --validation-run <id> --test-run <id>

Design
------
* Data: one fault-injection run per OFFICIAL split (train / validation / test).
  All variants of a question are in its split, so groups never cross splits.
* Tasks: ``binary`` (Task A: injected vs normal) and the failure-family tasks
  ``semantic_vs_normal`` / ``operational_vs_normal`` (Task B), plus a
  per-category analysis of every detector. No multiclass model is forced.
* Detectors: quality_only / operational_only / hybrid (allowlists in features.py).
* Models: transparent rules and logistic regression.
* Regimes: ``common`` (identical cases for all detectors: a response was
  received) and ``full`` (each detector's own eligible cases).
* Train -> fit; validation -> C, thresholds, minimum fired rules; test -> scored
  once at the end. Labels come only from the injection process.

Output (never overwritten)::

    results/detection/qasper/<mock|real>/<detection_run_id>/
        run_metadata.json, feature_manifest.json, leakage_audit.json, dataset_summary.json
        binary/<regime>/<detector>/<rules|logreg>/          Task A
        failure_family/<semantic_vs_normal|operational_vs_normal>/<regime>/<detector>/<model>/
            model_metadata.json  validation_metrics.json  test_metrics.json
            predictions_validation.csv  predictions_test.csv  errors_test.csv  [coefficients.csv]
        comparisons/  comparison_table.csv/.md, paired_differences.json, *.png
        reports/detection_report.md
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.detection import plots
from src.detection.dataset import (
    CATEGORY_ORDER,
    OPERATIONAL_TYPES,
    REGIMES,
    SEMANTIC_TYPES,
    SPLITS,
    TASKS,
    DetectionInputError,
    build_dataset,
    eligible,
    sample_counts,
    task_frame,
)
from src.detection.features import (
    DETECTOR_FEATURES,
    REGISTRY,
    audit_allowlists,
    audit_features,
    feature_manifest,
    forbidden_reason,
)
from src.detection.logreg import InsufficientDataError, LogRegDetector
from src.detection.metrics import (
    average_precision,
    binary_metrics,
    grouped_bootstrap,
    paired_difference,
    per_category,
    pr_curve,
)
from src.detection.rules import RuleDetector
from src.experiment_tracker import generate_experiment_id, get_git_commit, save_json
from src.experiments.run_qa import experiments_root
from src.observability import setup_logging

logger = logging.getLogger("src.detection.run_detection")

DETECTION_VERSION = "qasper-detect-v1"
DETECTORS = ("quality_only", "operational_only", "hybrid")
MODELS = ("rules", "logreg")
TASK_CATEGORIES = {"binary": list(CATEGORY_ORDER), "semantic_vs_normal": list(SEMANTIC_TYPES),
                   "operational_vs_normal": list(OPERATIONAL_TYPES)}
META_COLS = ["experiment_case_id", "original_case_id", "original_question_id", "paper_id", "split",
             "failure_type", "failure_category"]


# ---------------------------------------------------------------------------
# Settings and inputs
# ---------------------------------------------------------------------------
def detection_settings(config: dict[str, Any]) -> dict[str, Any]:
    d = config.get("detection") or {}
    return {
        "version": DETECTION_VERSION,
        "seed": int(d.get("seed") if d.get("seed") is not None else config["random_seed"]),
        "min_train_per_class": int(d.get("min_train_per_class", 5)),
        "min_eval_per_class": int(d.get("min_eval_per_class", 10)),
        "n_boot": int((d.get("bootstrap") or {}).get("n_boot", 1000)),
        "fence_k": float((d.get("rules") or {}).get("fence_k", 3.0)),
        "C_grid": tuple(float(c) for c in (d.get("logistic_regression") or {}).get("C_grid", [0.01, 0.1, 1.0, 10.0])),
        **threshold_settings(d),
    }


def threshold_settings(d: dict[str, Any]) -> dict[str, Any]:
    """``detection.threshold_selection``; defaults: precision_target, 0.90, max_precision fallback."""
    t = d.get("threshold_selection") or {}
    out = {
        "threshold_method": str(t.get("method", "precision_target")),
        "target_precision": float(t.get("target_precision", 0.90)),
        "threshold_fallback": str(t.get("fallback", "max_precision")),
        "rules_min_count_method": str(t.get("rules_method") or t.get("method", "precision_target")),
    }
    from src.detection.metrics import THRESHOLD_FALLBACKS, THRESHOLD_METHODS
    if out["threshold_method"] not in THRESHOLD_METHODS or out["rules_min_count_method"] not in THRESHOLD_METHODS:
        raise ValueError(f"threshold_selection.method must be one of {THRESHOLD_METHODS}")
    if out["threshold_fallback"] not in THRESHOLD_FALLBACKS:
        raise ValueError(f"threshold_selection.fallback must be one of {THRESHOLD_FALLBACKS}")
    if not 0 < out["target_precision"] <= 1:
        raise ValueError("threshold_selection.target_precision must be in (0, 1]")
    return out


def detection_root(config: dict[str, Any]) -> Path:
    return resolve_path((config.get("outputs") or {}).get("detection_results_dir", "results/detection")) / "qasper"


def find_fault_runs(config: dict[str, Any], kind: str, explicit: dict[str, str | None]) -> dict[str, Path]:
    """Explicit run IDs, else the latest run of each split under fault_injection/<kind>/."""
    base = experiments_root(config) / "fault_injection" / kind
    runs: dict[str, Path] = {}
    for split in SPLITS:
        rid = explicit.get(split)
        if rid:
            path = base / rid
            if not path.is_dir():
                raise DetectionInputError(f"Fault run {rid} not found in {base}")
            runs[split] = path
            continue
        candidates = []
        for p in sorted(base.glob("*")) if base.exists() else []:
            meta = p / "run_metadata.json"
            if meta.exists() and json.loads(meta.read_text())["split"] == split:
                candidates.append(p)
        if not candidates:
            raise DetectionInputError(f"No {kind} fault run for split '{split}' in {base}. Run first: "
                                      f"python -m src.faults.run_faults --split {split} --provider mock")
        runs[split] = candidates[-1]  # IDs are timestamp-sortable
    return runs


# ---------------------------------------------------------------------------
# One model on one (task, regime, detector)
# ---------------------------------------------------------------------------
def _split(frame: pd.DataFrame, split: str) -> pd.DataFrame:
    return frame[frame["split"] == split]


def _counts(frame: pd.DataFrame) -> dict[str, dict[str, int]]:
    return {s: {"n": int(len(_split(frame, s))), "positive": int(_split(frame, s)["y"].sum()),
                "negative": int((1 - _split(frame, s)["y"]).sum())} for s in SPLITS}


def fit_and_evaluate(
    frame: pd.DataFrame, task: str, detector: str, model: str, s: dict[str, Any], out_dir: Path | None = None,
) -> dict[str, Any]:
    """Train on train, tune on validation, score test. Returns a result dict (also saved)."""
    tr, va, te = (_split(frame, x) for x in SPLITS)
    counts = _counts(frame)
    result: dict[str, Any] = {"task": task, "detector": detector, "model": model, "counts": counts}
    problems = []
    for name, part in (("train", tr), ("test", te)):
        if part.empty:
            problems.append(f"{name} split has no cases")
    if not problems and min(counts["train"]["positive"], counts["train"]["negative"]) < s["min_train_per_class"]:
        problems.append(f"train has fewer than {s['min_train_per_class']} cases of a class")
    if not problems and (counts["test"]["positive"] == 0 or counts["test"]["negative"] == 0):
        problems.append("test split lacks a class (metrics for an absent class are not reported)")
    if problems:
        result.update(status="insufficient_data", reasons=problems)
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)
            save_json(result, out_dir / "model_metadata.json")
        return result

    y_tr, y_va, y_te = (p["y"].to_numpy() for p in (tr, va, te))
    try:
        if model == "rules":
            det = RuleDetector(detector, fence_k=s["fence_k"], selection_method=s["rules_min_count_method"],
                               target_precision=s["target_precision"], selection_fallback=s["threshold_fallback"])
            audit_features(det.input_features, detector)
            det.fit(tr)
            det.select_min_rules(va, y_va) if len(va) else None
            score = det.score
            predict = det.predict
            used = det.input_features
        else:
            det = LogRegDetector(detector, DETECTOR_FEATURES[detector], seed=s["seed"], C_grid=s["C_grid"],
                                 threshold_method=s["threshold_method"], target_precision=s["target_precision"],
                                 threshold_fallback=s["threshold_fallback"])
            det.fit(tr, y_tr, va, y_va)
            score = det.predict_proba
            predict = det.predict
            used = det.used_features
    except InsufficientDataError as exc:
        result.update(status="insufficient_data", reasons=[str(exc)])
        return result

    result["status"] = "evaluated"
    result["model_metadata"] = det.describe()
    result["features_used"] = used
    for name, part, y in (("validation", va, y_va), ("test", te, y_te)):
        if part.empty:
            result[name] = None
            continue
        sc, pr = score(part), predict(part)
        m = binary_metrics(y, pr, sc, s["min_eval_per_class"])
        if name == "test":
            m["bootstrap"] = (grouped_bootstrap(y, pr, sc, part["original_question_id"].to_numpy(),
                                                s["n_boot"], s["seed"]) if m["adequate"] else
                              {"skipped": "fewer than min_eval_per_class cases in a class"})
            m["per_category"] = per_category(part, pr, TASK_CATEGORIES[task], s["min_eval_per_class"])
            m["pr_curve"] = pr_curve(y, sc)
        result[name] = m
        result[f"_{name}_pred"] = (part, sc, pr)
    if out_dir:
        _save_model_outputs(result, det, out_dir)
    return result


def _save_model_outputs(result: dict[str, Any], det, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json({k: result[k] for k in ("task", "detector", "model", "counts", "status", "model_metadata",
                                       "features_used")}, out_dir / "model_metadata.json")
    for name in ("validation", "test"):
        if result.get(name) is None:
            continue
        save_json(result[name], out_dir / f"{name}_metrics.json")
        part, sc, pr = result[f"_{name}_pred"]
        preds = part[META_COLS].copy()
        preds["y_true"], preds["score"], preds["y_pred"] = part["y"].to_numpy(), sc, pr
        preds.to_csv(out_dir / f"predictions_{name}.csv", index=False)
        if name == "test":
            err = preds[preds["y_true"] != preds["y_pred"]].copy()
            err["error"] = np.where(err["y_true"] == 1, "false_negative", "false_positive")
            feats = part.loc[err.index, result["features_used"]]
            pd.concat([err, feats], axis=1).to_csv(out_dir / "errors_test.csv", index=False)
    if isinstance(det, LogRegDetector):
        det.coefficients().to_csv(out_dir / "coefficients.csv", index=False)


# ---------------------------------------------------------------------------
# Leakage audit report
# ---------------------------------------------------------------------------
def leakage_report(df: pd.DataFrame, results: list[dict[str, Any]], s: dict[str, Any]) -> dict[str, Any]:
    static = audit_allowlists()
    rejected = {}
    for col in df.columns:
        if col in ("y",):
            continue
        for det in DETECTORS:
            try:
                audit_features([col], det)
            except ValueError:
                rejected.setdefault(col, []).append(det)
    non_feature_cols = [c for c in df.columns if REGISTRY.get(c) is None or REGISTRY[c].availability != "runtime"
                        or forbidden_reason(c)]
    leaked = sorted({c for r in results if r.get("status") == "evaluated" for c in r["features_used"]
                     if c in non_feature_cols})
    # Diagnostic: single features that alone separate the training labels almost perfectly.
    diag = []
    tf = task_frame(df, "binary")
    train = tf[tf["split"] == "train"]
    for c in DETECTOR_FEATURES["hybrid"]:
        v = train[c]
        if v.notna().sum() == 0 or v.dropna().nunique() <= 1 or train["y"].nunique() < 2:
            continue
        mask = v.notna()
        ap_pos = average_precision(train.loc[mask, "y"].to_numpy(), v[mask].to_numpy())
        ap_neg = average_precision(train.loc[mask, "y"].to_numpy(), -v[mask].to_numpy())
        best = max(a for a in (ap_pos, ap_neg) if a is not None)
        diag.append({"feature": c, "train_rows_observed": int(mask.sum()), "single_feature_ap_binary": round(best, 4)})
    diag.sort(key=lambda d: -d["single_feature_ap_binary"])
    return {
        "passed": not leaked and all(v["passed"] for v in static.values()),
        "static_allowlist_audit": static,
        "features_used_by_evaluated_models_that_are_not_runtime_features": leaked,
        "dataset_columns_rejected_for_every_detector": sorted(c for c, d in rejected.items() if len(d) == len(DETECTORS)),
        "label_and_injection_columns_present_but_never_inputs": [c for c in df.columns if REGISTRY.get(c)
                                                                  and REGISTRY[c].availability in ("injection", "offline_evaluation")],
        "single_feature_separability_train_binary": diag,
        "notes": [
            "The audit runs inside every model fit (LogRegDetector) and before every rule detector; "
            "a forbidden or unregistered column raises LeakageError.",
            "Single-feature separability is a DIAGNOSTIC, not leakage: e.g. an error status legitimately "
            "identifies execution errors. With the mock provider several features are trivially separable "
            "(fixed placeholder answers, near-zero mock latency), which is an artefact of the mock.",
        ],
    }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def run_detection(
    config: dict[str, Any], run_dirs: dict[str, Path], compare_with: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """``compare_with``: an earlier detection run directory (read only) to compare against."""
    s = detection_settings(config)
    df, infos = build_dataset(run_dirs)
    audit_allowlists()
    kind = "mock" if next(iter(infos.values()))["is_mock"] else "real"
    run_id = generate_experiment_id(f"qasper_detect_{kind}")
    out = detection_root(config) / kind / run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "comparisons").mkdir()
    (out / "reports").mkdir()
    logger.info("Detection run %s -> %s (%d cases)", run_id, out, len(df))

    save_json(feature_manifest(), out / "feature_manifest.json")
    summary_counts = sample_counts(df)
    eligibility = {}
    for task in TASKS:
        tf = task_frame(df, task)
        eligibility[task] = {regime: {det: _counts(tf[eligible(tf, det, regime)]) for det in DETECTORS}
                             for regime in REGIMES}
    save_json({"by_split": summary_counts, "eligibility": eligibility, "tasks": {k: v[2] for k, v in TASKS.items()},
               "regimes": REGIMES}, out / "dataset_summary.json")

    results: list[dict[str, Any]] = []
    for task in TASKS:
        tf = task_frame(df, task)
        task_dir = out / ("binary" if task == "binary" else f"failure_family/{task}")
        for regime in REGIMES:
            for det in DETECTORS:
                sub = tf[eligible(tf, det, regime)]
                for model in MODELS:
                    r = fit_and_evaluate(sub, task, det, model, s, task_dir / regime / det / model)
                    r["regime"] = regime
                    results.append(r)
                    logger.info("%s/%s/%s/%s: %s%s", task, regime, det, model, r["status"],
                                "" if r["status"] != "evaluated" else
                                f" test F1={_fmt(r['test']['f1'])} AP={_fmt(r['test']['average_precision'])}")

    audit = leakage_report(df, results, s)
    save_json(audit, out / "leakage_audit.json")
    table = comparison_table(results)
    table.to_csv(out / "comparisons" / "comparison_table.csv", index=False)
    (out / "comparisons" / "comparison_table.md").write_text(_md_table(table))
    paired = paired_differences(results, s)
    if kind == "mock":
        for p_ in paired:
            if p_["interpretation"].startswith("difference favours"):
                p_["interpretation"] += " [MOCK DATA: pipeline verification only, not evidence for RQ3/RQ4]"
    save_json(paired, out / "comparisons" / "paired_differences.json")
    charts = make_charts(results, out / "comparisons", kind)
    previous = None
    if compare_with is not None:
        previous = compare_with_previous(compare_with, table)
        previous.to_csv(out / "comparisons" / "previous_run_comparison.csv", index=False)

    meta = {
        "detection_run_id": run_id, "created_at": datetime.now(timezone.utc).isoformat(),
        "detection_version": DETECTION_VERSION, "settings": {**s, "C_grid": list(s["C_grid"])},
        "input_fault_runs": infos, "is_mock": kind == "mock", "git_commit": get_git_commit(),
        "compared_with_previous_run": None if compare_with is None else compare_with.name,
        "strategy": {
            "train": "fit preprocessing, models and label-free rule fences",
            "validation": (f"choose C by average precision (PR-AUC); choose the LR threshold and the minimum "
                           f"number of fired rules by '{s['threshold_method']}'"
                           + (f" (precision >= {s['target_precision']}, then highest recall; fallback "
                              f"'{s['threshold_fallback']}')" if s["threshold_method"] == "precision_target" else "")),
            "test": "scored once after all choices are fixed",
        },
    }
    save_json(meta, out / "run_metadata.json")
    report = render_report(meta, summary_counts, eligibility, audit, results, table, paired, charts, previous)
    (out / "reports" / "detection_report.md").write_text(report)
    summary = {"detection_run_id": run_id, "output_dir": str(out), "leakage_audit_passed": audit["passed"],
               "models_evaluated": sum(r["status"] == "evaluated" for r in results),
               "models_insufficient": sum(r["status"] != "evaluated" for r in results)}
    logger.info("Detection run %s done: %s", run_id, summary)
    return out, summary


def _fmt(v: Any, nd: int = 3) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def comparison_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in results:
        base = {"task": r["task"], "regime": r["regime"], "detector": r["detector"], "model": r["model"],
                "status": r["status"], "train_n": r["counts"]["train"]["n"],
                "test_n": r["counts"]["test"]["n"], "test_positive": r["counts"]["test"]["positive"],
                "test_negative": r["counts"]["test"]["negative"]}
        if r["status"] == "evaluated":
            t = r["test"]
            ci = (t.get("bootstrap") or {}).get("ci95") or {}
            cm = t["confusion_matrix"]
            md = r["model_metadata"]
            sel = md.get("threshold_selection") or {}
            ap, rand = t["average_precision"], t["positive_rate_baseline"]
            base.update(
                # ranking (threshold-independent, primary)
                average_precision=ap, ap_ci95=ci.get("average_precision"), random_ap=rand,
                ap_minus_random=None if ap is None or rand is None else ap - rand,
                # classification (at the validation-selected threshold, secondary)
                decision_rule=("min_fired_rules" if r["model"] == "rules" else "probability_threshold"),
                threshold=md.get("min_rules") if r["model"] == "rules" else md.get("threshold"),
                threshold_method=sel.get("method"), target_precision=sel.get("target_precision"),
                val_precision=sel.get("validation_precision"), val_recall=sel.get("validation_recall"),
                target_achieved_on_validation=sel.get("target_achieved"),
                fallback_reason=sel.get("fallback_reason"),
                precision=t["precision"], recall=t["recall"], f1=t["f1"], f1_ci95=ci.get("f1"),
                all_positive_f1=t["all_positive_f1_baseline"],
                tn=cm["tn"], fp=cm["fp"], fn=cm["fn"], tp=cm["tp"], adequate=t["adequate"])
        else:
            base.update(reason="; ".join(r.get("reasons", [])))
        rows.append(base)
    return pd.DataFrame(rows)


def _md_table(df: pd.DataFrame) -> str:
    def cell(v):
        if isinstance(v, float):
            return "" if np.isnan(v) else f"{v:.3f}"
        if isinstance(v, list):
            return "[" + ", ".join(f"{x:.2f}" for x in v) + "]"
        return "" if v is None else str(v)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def interpret_difference(entry: dict[str, Any]) -> str:
    """Conservative reading of one hybrid-vs-single comparison (never a bare 'superior')."""
    if entry.get("status") != "evaluated":
        return f"not interpretable: {entry.get('status')}"
    a, b, base, ci = entry.get("value_a"), entry.get("value_b"), entry.get("baseline"), entry.get("ci95")
    if a is None or b is None or ci is None:
        return "not interpretable: undefined metric or no interval"
    if ci[0] <= 0 <= ci[1]:
        return "no difference shown: interval includes zero"
    if ci[1] < 0:
        winner, score = entry["b"], b
    else:
        winner, score = entry["a"], a
    if base is not None and score <= base + 1e-9:
        return f"not interpretable: {winner} does not beat the {entry['baseline_name']} baseline"
    return f"difference favours {winner} (interval excludes zero, adequate sample, above baseline)"


def paired_differences(results: list[dict[str, Any]], s: dict[str, Any]) -> list[dict[str, Any]]:
    """Hybrid vs each single family on IDENTICAL test cases, for both regimes.

    Primary metric: average precision (threshold-independent, compared with the
    random-ranking baseline = prevalence). Secondary: F1 at the validation-selected
    threshold (compared with the flag-everything F1). In the ``full`` regime the
    quality-only detector sees a SUBSET of the hybrid's cases by design (no
    response -> no quality features); that pair is compared on the shared cases
    only (``restricted_to_shared_cases``), with adequacy recomputed on them. Any
    other mismatch of test cases is reported as not comparable.
    """
    out = []
    by = {(r["task"], r["regime"], r["detector"], r["model"]): r for r in results}
    min_eval = int(s.get("min_eval_per_class", 10))
    for task in TASKS:
        for regime in ("full", "common"):
            for model in MODELS:
                hyb = by.get((task, regime, "hybrid", model))
                for other in ("quality_only", "operational_only"):
                    o = by.get((task, regime, other, model))
                    for metric in ("average_precision", "f1"):
                        entry = {"task": task, "regime": regime, "model": model, "a": "hybrid", "b": other,
                                 "metric": metric, "primary": metric == "average_precision"}
                        if not hyb or not o or hyb["status"] != "evaluated" or o["status"] != "evaluated":
                            entry["status"] = "not_available"
                            entry["interpretation"] = interpret_difference(entry)
                            out.append(entry)
                            continue
                        pa, sa, pred_a = hyb["_test_pred"]
                        pb, sb, pred_b = o["_test_pred"]
                        is_ap = metric == "average_precision"
                        entry.update(baseline_name="random-ranking" if is_ap else "flag-everything",
                                     baseline=hyb["test"].get("positive_rate_baseline" if is_ap
                                                              else "all_positive_f1_baseline"))
                        ids_a, ids_b = list(pa["experiment_case_id"]), list(pb["experiment_case_id"])
                        adequate = hyb["test"].get("adequate")
                        if ids_a != ids_b and regime == "full" and other == "quality_only" and set(ids_b) <= set(ids_a):
                            keep = pa["experiment_case_id"].isin(set(ids_b)).to_numpy()
                            order = {cid: i for i, cid in enumerate(ids_b)}
                            idx_b = np.array([order[c] for c in pa.loc[keep, "experiment_case_id"]])
                            pa, sa, pred_a = pa[keep], (None if sa is None else np.asarray(sa)[keep]), np.asarray(pred_a)[keep]
                            pb, sb, pred_b = pb.iloc[idx_b], (None if sb is None else np.asarray(sb)[idx_b]), np.asarray(pred_b)[idx_b]
                            ids_a, ids_b = list(pa["experiment_case_id"]), list(pb["experiment_case_id"])
                            y_shared = pa["y"].to_numpy()
                            adequate = y_shared.sum() >= min_eval and (len(y_shared) - y_shared.sum()) >= min_eval
                            entry["restricted_to_shared_cases"] = True
                            base_y = y_shared
                            entry["baseline"] = (base_y.mean() if is_ap else 2 * base_y.sum() / (base_y.sum() + len(base_y)))
                        if ids_a != ids_b:
                            entry["status"] = "test cases differ (not comparable)"
                        elif is_ap and (sa is None or sb is None):
                            entry["status"] = "not_available"
                        elif not adequate:
                            if entry.get("restricted_to_shared_cases"):
                                yy = pa["y"].to_numpy()
                                fn = (lambda v: average_precision(yy, v)) if is_ap else (
                                    lambda v: binary_metrics(yy, v, v)["f1"])
                                va_val, vb_val = (fn(sa), fn(sb)) if is_ap else (fn(pred_a), fn(pred_b))
                            else:
                                va_val, vb_val = hyb["test"].get(metric), o["test"].get(metric)
                            entry.update(status="insufficient test cases for an interval",
                                         value_a=va_val, value_b=vb_val)
                        else:
                            va_, vb_ = (sa, sb) if is_ap else (pred_a, pred_b)
                            diff = paired_difference(
                                pa["y"].to_numpy(), va_, vb_, pa["original_question_id"].to_numpy(),
                                metric=average_precision if is_ap else None,
                                n_boot=s["n_boot"], seed=s["seed"], metric_name=metric)
                            entry.update(status="evaluated", n_test=int(len(pa)), **diff)
                        entry["interpretation"] = interpret_difference(entry)
                        out.append(entry)
    return out


def make_charts(results: list[dict[str, Any]], out: Path, kind: str) -> list[str]:
    made = []
    sub = "MOCK PROVIDER - pipeline verification, not LLM performance" if kind == "mock" else "test split"
    by = {(r["task"], r["regime"], r["detector"], r["model"]): r for r in results}
    for task in TASKS:
        for regime in REGIMES:
            for model in MODELS:
                ev = {d: by[(task, regime, d, model)] for d in DETECTORS
                      if by[(task, regime, d, model)]["status"] == "evaluated"}
                if not ev:
                    continue
                stem = f"{task}__{regime}__{model}"
                rows = [{"detector": d, **{m: r["test"][m] for m in ("precision", "recall", "f1")}} for d, r in ev.items()]
                ap_rows = [{"detector": d, "average_precision": r["test"]["average_precision"],
                            "random_ap": r["test"]["positive_rate_baseline"]} for d, r in ev.items()]
                for p in (
                    plots.ap_bars(ap_rows, f"{task} | {regime} | {model}: average precision (test, primary)",
                                  out / f"{stem}__ap.png", sub),
                    plots.metric_bars(rows, f"{task} | {regime} | {model}: precision, recall, F1 at the selected threshold (test)",
                                      out / f"{stem}__metrics.png", sub),
                    plots.pr_curves({d: r["test"]["pr_curve"] for d, r in ev.items()},
                                    next(iter(ev.values()))["test"]["positive_rate_baseline"] if regime == "common" else None,
                                    f"{task} | {regime} | {model}: precision-recall (test)", out / f"{stem}__pr.png", sub),
                    plots.confusion_matrices({d: r["test"]["confusion_matrix"] for d, r in ev.items()},
                                             f"{task} | {regime} | {model}: confusion matrices (test)",
                                             out / f"{stem}__confusion.png"),
                    plots.category_recall({d: r["test"]["per_category"] for d, r in ev.items()},
                                          TASK_CATEGORIES[task], f"{task} | {regime} | {model}: recall by category (test)",
                                          out / f"{stem}__categories.png"),
                ):
                    if p:
                        made.append(p.name)
                if model == "logreg":
                    for d in ev:
                        coef_path = out.parent / ("binary" if task == "binary" else f"failure_family/{task}") / regime / d / model / "coefficients.csv"
                        if coef_path.exists():
                            p = plots.coefficient_chart(pd.read_csv(coef_path), d,
                                                        f"{task} | {regime} | {d}: LR coefficients",
                                                        out / f"{stem}__{d}__coefficients.png")
                            if p:
                                made.append(p.name)
    return made


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def compare_with_previous(prev_dir: Path, table: pd.DataFrame) -> pd.DataFrame:
    """Join this run's comparison table with an earlier run's (same task/regime/detector/model)."""
    prev = pd.read_csv(prev_dir / "comparisons" / "comparison_table.csv")
    keys = ["task", "regime", "detector", "model"]
    cols = ["average_precision", "precision", "recall", "f1", "tn", "fp", "fn", "tp"]
    left = prev[keys + [c for c in cols if c in prev.columns]].rename(columns={c: f"prev_{c}" for c in cols})
    right = table[keys + [c for c in cols + ["threshold", "threshold_method", "target_achieved_on_validation"]
                          if c in table.columns]].rename(columns={c: f"new_{c}" for c in cols})
    merged = left.merge(right, on=keys, how="outer")
    for c in ("precision", "recall", "f1"):
        merged[f"delta_{c}"] = merged[f"new_{c}"] - merged[f"prev_{c}"]
    merged.insert(0, "previous_run", prev_dir.name)
    return merged


def render_report(meta, counts, eligibility, audit, results, table, paired, charts, previous=None) -> str:
    mock = meta["is_mock"]
    L = [f"# Failure detection report: {meta['detection_run_id']}", ""]
    if mock:
        L += ["> **MOCK PROVIDER: pipeline verification only.** Answers are fixed placeholders chosen by a hash "
              "of the prompt, latency is near zero except where a delay was injected, and no tokens are reported. "
              "Every number below describes the mock, NOT the behaviour of a language model or the value of any "
              "signal family. Do not cite these results as evidence for RQ3/RQ4.", ""]
    L += ["## Inputs", "", "| split | fault run | questions |", "|---|---|---|"]
    L += [f"| {s} | {i['fault_run_id']} | {i['questions']} |" for s, i in meta["input_fault_runs"].items()]
    L += ["", "## Sample counts (cases by split and failure type)", "",
          "| split | cases | questions | " + " | ".join(["none", *CATEGORY_ORDER]) + " | no response |",
          "|" + "---|" * (5 + len(CATEGORY_ORDER))]
    for s, c in counts.items():
        L.append(f"| {s} | {c['cases']} | {c['questions']} | " +
                 " | ".join(str(c["by_failure_type"].get(t, 0)) for t in ["none", *CATEGORY_ORDER]) +
                 f" | {c['no_response']} |")
    L += ["", f"Adequacy threshold: at least {meta['settings']['min_eval_per_class']} test cases per class for "
          "confidence intervals; training needs at least "
          f"{meta['settings']['min_train_per_class']} per class.", "",
          "## Leakage audit", "",
          f"- Passed: **{audit['passed']}** (static allowlist audit + per-model audit inside every fit).",
          f"- Columns rejected for every detector: {len(audit['dataset_columns_rejected_for_every_detector'])} "
          "(labels, injection metadata, offline evaluation scores, identifiers, context signals).",
          "- Single-feature separability on train (diagnostic, not leakage), top 5:"]
    L += [f"  - `{d['feature']}`: AP {d['single_feature_ap_binary']:.3f} (n={d['train_rows_observed']})"
          for d in audit["single_feature_separability_train_binary"][:5]]
    st = meta["settings"]
    L += ["", "## Strategy", "", *[f"- **{k}**: {v}" for k, v in meta["strategy"].items()], "",
          "### Metrics and threshold selection", "",
          "- **Primary: average precision (PR-AUC)**, threshold-independent ranking quality, read against the "
          "random-ranking baseline (= prevalence of failures). It is used to select C and to compare detectors.",
          f"- **Decision threshold: `{st['threshold_method']}`**"
          + (f" with target precision **{st['target_precision']}** (a configurable design choice, not a scientific "
             "standard): among thresholds whose VALIDATION precision reaches the target, the one with the highest "
             "validation recall (ties: higher precision, then higher threshold). If no threshold reaches the target, "
             f"fallback `{st['threshold_fallback']}`: the threshold with the highest validation precision "
             "(ties: higher recall)." if st["threshold_method"] == "precision_target" else ".")
          + " Rule detectors keep their rules; the same criterion only chooses the minimum number of fired rules "
            "(candidates 1..number of rules). Test labels are never used.",
          "- **Secondary: precision, recall, F1** at that threshold, read against the flag-everything F1. "
          "F1 is not used for selection: with most cases injected, flagging everything already scores high F1.", "",
          "## Ranking performance (threshold-independent, primary; test split)", "",
          "`adequate=False`: descriptive only (no interval). `insufficient_data`: not evaluated.", ""]
    rank_cols = ["task", "regime", "detector", "model", "status", "test_n", "test_positive", "test_negative",
                 "average_precision", "ap_ci95", "random_ap", "ap_minus_random", "adequate"]
    L.append(_md_table(table[[c for c in rank_cols if c in table.columns]]))
    L += ["## Classification performance (at the validation-selected threshold, secondary; test split)", "",
          "`threshold` = probability threshold (logreg) or minimum number of fired rules (rules). "
          "`target_achieved_on_validation` says whether the precision target was reached on VALIDATION; "
          "test precision can still differ.", ""]
    cls_cols = ["task", "regime", "detector", "model", "decision_rule", "threshold", "target_precision",
                "target_achieved_on_validation", "val_precision", "val_recall", "precision", "recall", "f1",
                "f1_ci95", "all_positive_f1", "tn", "fp", "fn", "tp"]
    L.append(_md_table(table[[c for c in cls_cols if c in table.columns]]))
    fallbacks = table.dropna(subset=["fallback_reason"]) if "fallback_reason" in table.columns else table.iloc[0:0]
    if len(fallbacks):
        L += ["Fallbacks used (precision target not reachable on validation):", ""]
        L += [f"- {r.task}/{r.regime}/{r.detector}/{r.model}: {r.fallback_reason}" for r in fallbacks.itertuples()]
        L.append("")
    L += ["## Hybrid vs single families (grouped paired bootstrap on identical test cases)", "",
          "Primary rows compare average precision (baseline: random ranking); secondary rows compare F1 "
          "(baseline: flag everything). `full` + quality_only uses the cases both detectors can score.", "",
          "| task | regime | model | metric | comparison | hybrid | other | baseline | difference | 95% CI | interpretation |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    order = {"common": 0, "full": 1}
    for p in sorted(paired, key=lambda p: (list(TASKS).index(p["task"]), order[p["regime"]], p["model"],
                                           not p["primary"], p["b"])):
        ci = p.get("ci95")
        L.append(f"| {p['task']} | {p['regime']} | {p['model']} | {'AP (primary)' if p['primary'] else 'F1'} "
                 f"| hybrid - {p['b']} | {_fmt(p.get('value_a'))} | {_fmt(p.get('value_b'))} | {_fmt(p.get('baseline'))} "
                 f"| {_fmt(p.get('difference_a_minus_b'))} | {'n/a' if not ci else f'[{ci[0]:.3f}, {ci[1]:.3f}]'} "
                 f"| {p['interpretation']} |")
    L += ["", "A difference is only read as favouring a detector when the interval excludes zero, the sample is "
          "adequate AND that detector beats the relevant baseline. This report never declares a detector superior "
          "on F1 alone.", "",
          "## Per-category recall (binary task, full regime, test)", ""]
    by = {(r["task"], r["regime"], r["detector"], r["model"]): r for r in results}
    L += ["| model | detector | " + " | ".join(CATEGORY_ORDER) + " | normal flagged |",
          "|" + "---|" * (3 + len(CATEGORY_ORDER))]
    for model in MODELS:
        for d in DETECTORS:
            r = by.get(("binary", "full", d, model))
            if not r or r["status"] != "evaluated":
                continue
            cats = {c["failure_type"]: c for c in r["test"]["per_category"]}
            normal = next((c for c in r["test"]["per_category"] if c.get("normal_cases") is not None), {})
            L.append(f"| {model} | {d} | " + " | ".join(
                "absent" if not cats[c]["n"] else f"{cats[c]['detected']}/{cats[c]['n']}" for c in CATEGORY_ORDER) +
                f" | {normal.get('normal_flagged', 'n/a')}/{normal.get('normal_cases', 'n/a')} |")
    L += ["", "## Logistic regression coefficients (binary, full regime; standardised, top 6)", ""]
    for d in DETECTORS:
        r = by.get(("binary", "full", d, "logreg"))
        if r and r["status"] == "evaluated":
            md = r["model_metadata"]
            L.append(f"- **{d}** (C={md['C']}, threshold={md['threshold']:.3f}; dropped: "
                     f"{', '.join(md['dropped_features']) or 'none'})")
    L += ["", "See `coefficients.csv` per model and `comparisons/*coefficients.png`.", "",
          "## Error analysis", "", "False negatives by category and false positives (binary, full regime, test):", ""]
    for model in MODELS:
        for d in DETECTORS:
            r = by.get(("binary", "full", d, model))
            if r and r["status"] == "evaluated":
                part, _, pred = r["_test_pred"]
                fn = part[(part["y"] == 1) & (pred == 0)]["failure_type"].value_counts().to_dict()
                fp = int(((part["y"] == 0) & (pred == 1)).sum())
                L.append(f"- {model}/{d}: FN {fn or '{}'}; FP {fp} of {int((part['y'] == 0).sum())} normal cases")
    L += ["", "Case-level errors with feature values: `errors_test.csv` in each model folder.", "",
          *(_previous_section(previous) if previous is not None else []),
          "## Charts", "", *[f"- `comparisons/{c}`" for c in charts], "",
          "## Limitations", "",
          "- Labels describe the injected condition, not whether the answer was wrong.",
          "- generation_failure cases reuse the operational measurements of the original call, so operational "
          "signals cannot detect them by construction.",
          "- execution_error cases have no response, so they are absent from the common regime.",
          "- Token counts and cost are null with the mock and are dropped, never imputed from nothing.",
          "- Context signals are runtime-available but not part of either signal family; no detector uses them.",
          "- Pilot splits are small (20 papers each); operational categories have very few cases.",
          ]
    return "\n".join(L) + "\n"


def _previous_section(prev: pd.DataFrame) -> list[str]:
    L = ["## Comparison with the previous detection run", "",
         f"Previous run: `{prev['previous_run'].iloc[0]}` (thresholds were selected by validation F1 there). "
         "AP is threshold-independent and should be unchanged for logistic regression (same data, seed and C "
         "criterion); classification metrics change because the threshold criterion changed.", "",
         "| task | regime | detector | model | AP prev | AP new | P prev | P new | R prev | R new | F1 prev | F1 new | FP prev | FP new |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in prev.itertuples():
        if r.task != "binary":
            continue
        L.append(f"| {r.task} | {r.regime} | {r.detector} | {r.model} | {_fmt(_nan(r.prev_average_precision))} | "
                 f"{_fmt(_nan(r.new_average_precision))} | {_fmt(_nan(r.prev_precision))} | {_fmt(_nan(r.new_precision))} | "
                 f"{_fmt(_nan(r.prev_recall))} | {_fmt(_nan(r.new_recall))} | {_fmt(_nan(r.prev_f1))} | {_fmt(_nan(r.new_f1))} | "
                 f"{_fmt(_nan(r.prev_fp), 0)} | {_fmt(_nan(r.new_fp), 0)} |")
    return L + ["", "All tasks: `comparisons/previous_run_comparison.csv`.", ""]


def _nan(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else v


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.detection.run_detection", description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default=None)
    p.add_argument("--dataset", choices=["qasper"], default="qasper")
    p.add_argument("--kind", choices=["mock", "real"], default="mock",
                   help="Which fault runs to use (never mixed)")
    p.add_argument("--train-run", default=None)
    p.add_argument("--validation-run", default=None)
    p.add_argument("--test-run", default=None)
    p.add_argument("--compare-with", default=None, metavar="DETECTION_RUN_ID",
                   help="Earlier detection run (same kind) to compare against; read only")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    setup_logging(config)
    try:
        runs = find_fault_runs(config, args.kind, {"train": args.train_run, "validation": args.validation_run,
                                                   "test": args.test_run})
        prev = None
        if args.compare_with:
            prev = detection_root(config) / args.kind / args.compare_with
            if not (prev / "comparisons" / "comparison_table.csv").exists():
                raise DetectionInputError(f"Detection run {args.compare_with} not found in {prev.parent}")
        out, summary = run_detection(config, runs, compare_with=prev)
    except (DetectionInputError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
