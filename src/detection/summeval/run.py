"""SummEval comparative failure detection (Milestone 6E): quality-only detection of
INJECTED degradations from runtime-quality signals.

Usage::

    python -m src.detection.summeval.run                 # settings from config (summeval_detection)
    python -m src.detection.summeval.run --n-boot 200    # faster CIs

Inputs (read-only, verified): the Milestone 6D run (and, through its manifest,
the 6C run). Outputs: ``results/detection/summeval/<run_id>/`` (new folder per
run, never overwritten).

What this measures: whether runtime-quality signals separate summaries that
received a controlled transformation from unmodified originals. It does NOT
measure detection of real quality failures or of factual errors/hallucinations.
No operational-only or hybrid detector is built: SummEval has no generation
telemetry, and none is invented. No LLM, network or paid API is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import get_dataset_config, load_config, resolve_path
from src.data.summeval_loader import summeval_settings
from src.detection.metrics import pr_curve
from src.experiment_tracker import generate_experiment_id, get_git_commit
from src.observability import setup_logging
from src.observability.summeval.run import dir_hashes, raw_check

from . import audit as AU
from . import data as D
from . import experiment as E
from . import plots as P
from .models import LogReg, ThresholdCfg

logger = logging.getLogger("src.detection.summeval.run")
VERSION = "summeval-detect-v1"


def det_settings(config: dict[str, Any]) -> dict[str, Any]:
    d = dict(config.get("summeval_detection") or {})
    q = dict(config.get("detection") or {})
    ts = dict(d.get("threshold_selection") or q.get("threshold_selection") or {})
    seed = d.get("seed")
    obs = d.get("observability_run_dir")
    st = E.Settings(
        seed=int(config["random_seed"] if seed is None else seed),
        C_grid=tuple(float(c) for c in (d.get("C_grid") or [0.01, 0.1, 1.0, 10.0])),
        class_weights=tuple(None if c in (None, "none") else c for c in (d.get("class_weights") or [None, "balanced"])),
        fence_k=float(d.get("fence_k", 3.0)),
        threshold=ThresholdCfg(ts.get("method", "precision_target"), float(ts.get("target_precision", 0.90)),
                               ts.get("fallback", "max_precision")),
        conservative_low=float((d.get("conservative") or {}).get("auc_low", 0.10)),
        conservative_high=float((d.get("conservative") or {}).get("auc_high", 0.90)),
        n_boot=int(d.get("n_boot", 1000)),
        min_eval_per_class=int(d.get("min_eval_per_class", 10)),
    )
    return {"settings": st, "observability_run_dir": resolve_path(obs) if obs else None,
            "results_dir": resolve_path(d.get("results_dir", "results/detection/summeval")),
            "one_vs_rest": bool(d.get("one_vs_rest", True)),
            "redundancy_threshold": float(d.get("redundancy_threshold", 0.9)),
            "require_raw_check": bool(d.get("require_raw_check", True))}


def _snapshot(config, obs_dir: Path, fault_dir: Path | None) -> dict[str, Any]:
    ds = get_dataset_config(config, "summeval")
    snap = {"processed": dir_hashes(Path(ds["processed_dir"])), "observability_run": dir_hashes(obs_dir),
            "raw": raw_check(Path(ds["raw_dir"]), summeval_settings(config))}
    if fault_dir is not None and Path(fault_dir).exists():
        snap["fault_run"] = dir_hashes(fault_dir)
    return snap


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def run(config: dict[str, Any], observability_run_dir: Path | None = None, n_boot: int | None = None,
        require_raw_check: bool | None = None) -> dict[str, Any]:
    cfg = det_settings(config)
    st: E.Settings = cfg["settings"]
    if n_boot is not None:
        st.n_boot = int(n_boot)
    if observability_run_dir is not None:
        cfg["observability_run_dir"] = Path(observability_run_dir)
    if require_raw_check is not None:
        cfg["require_raw_check"] = require_raw_check
    if cfg["observability_run_dir"] is None:
        raise D.DetectionInputError("No 6D run configured (summeval_detection.observability_run_dir)")
    obs_dir = cfg["observability_run_dir"]
    obs_manifest = json.loads((obs_dir / "manifest.json").read_text()) if (obs_dir / "manifest.json").exists() else {}
    fault_dir = Path(obs_manifest["inputs"]["fault_run_dir"]) if obs_manifest else None

    before = _snapshot(config, obs_dir, fault_dir)
    ds = D.load_dataset(obs_dir)
    tasks = D.all_tasks(one_vs_rest=cfg["one_vs_rest"])
    primary = tasks[0]

    fit = E.fit_all(ds, tasks, st)
    ev = E.evaluate_all(ds, tasks, fit, st)
    paired = E.paired_comparisons(ds, tasks, fit, st)
    by_cat = E.per_category_of_primary(ds, fit, primary)
    sens = E.sensitivity(ds, tasks, fit, st)
    train = (ds.meta["split"] == "train").to_numpy()
    redundant = E.redundancy_groups(ds.X[train], cfg["redundancy_threshold"])
    imp = E.feature_importance(ds, tasks, fit, redundant)
    amb = D.duplicate_ambiguity(ds, tasks)

    obs_summary = json.loads((obs_dir / "summary_statistics.json").read_text())
    expected_mixed = (obs_summary.get("duplicate_texts") or {}).get("identical_text_groups_with_different_labels")
    expected_total = obs_summary.get("rows")
    checks = {
        "inputs_verified": {"ok": True, "detail": "6D and 6C manifests re-hashed, both audits passed, 6D built "
                                                  "from this 6C run, split matches the 6C document split"},
        "feature_matrix_allowlist_only": AU.check_feature_matrix(ds, fit),
        "feature_matrix_equals_verified_6d_table": AU.check_matrix_matches_6d_table(ds),
        "exact_target_reproduction_diagnostic": AU.check_no_feature_equals_target(ds, tasks),
        "test_labels_do_not_influence_decisions": AU.check_test_labels_do_not_influence_decisions(ds, tasks, fit, st),
        "reproducible": AU.check_reproducible(ds, tasks, fit, st),
        "preprocessing_fitted_on_train_only": AU.check_preprocessing_fitted_on_train(ds, tasks, fit),
        "thresholds_selected_on_validation": AU.check_thresholds_from_validation(ds, tasks, fit),
        "document_groups_intact": AU.check_document_groups(ds),
        "all_eligible_cases_accounted": AU.check_accounting(ds, tasks, expected_total),
        "duplicate_ambiguity_identified": AU.check_ambiguity(amb, expected_mixed),
        "no_operational_features": {"ok": not any(c.startswith(("op_", "o_")) for c in ds.X.columns),
                                    "detail": "SummEval has no generation telemetry; no operational or hybrid detector"},
    }
    after = _snapshot(config, obs_dir, fault_dir)
    immut = {k: {"ok": before[k] == after[k], "status": "PASS" if before[k] == after[k] else "FAIL"}
             for k in ("processed", "observability_run", "fault_run") if k in before}
    raw_ok = before["raw"].get("ok") is True and after["raw"].get("ok") is True
    raw_status = "PASS" if raw_ok else ("NOT_AVAILABLE" if before["raw"].get("ok") is None else "FAIL")
    immut["raw"] = {"ok": raw_ok or (raw_status == "NOT_AVAILABLE" and not cfg["require_raw_check"]),
                    "status": raw_status, "required": cfg["require_raw_check"]}
    leakage = {"checks": checks, "source_files_unchanged": immut,
               "passed": all(v["ok"] for v in checks.values()) and all(v["ok"] for v in immut.values())}

    run_id = generate_experiment_id("summeval_detect")
    out = cfg["results_dir"] / run_id
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True)
    write_outputs(out, run_id, ds, tasks, fit, ev, paired, by_cat, sens, imp, amb, redundant, leakage, cfg, config)
    logger.info("SummEval detection run %s -> %s (leakage audit passed=%s)", run_id, out, leakage["passed"])
    return {"run_id": run_id, "output_dir": out, "results": ev["results"], "bootstrap": ev["bootstrap"],
            "paired": paired, "sensitivity": sens, "ambiguity": amb, "leakage": leakage, "fit": fit,
            "dataset": ds, "tasks": tasks}


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
def _fmt(v, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    return f"{v:.{nd}f}" if isinstance(v, (float, np.floating)) else str(v)


def write_outputs(out, run_id, ds, tasks, fit, ev, paired, by_cat, sens, imp, amb, redundant, leakage, cfg, config):
    st: E.Settings = cfg["settings"]
    res = ev["results"]
    comp = D.composition(ds)
    dataset_summary = {
        "run_id": run_id, "inputs": ds.provenance, "composition": comp,
        "tasks": {t.name: {"kind": t.kind, "definition": t.describe(),
                           **AU.check_accounting(ds, [t], None)["per_task"][t.name],
                           "test_prevalence": float(res[(res.task == t.name)].iloc[0]["prevalence"])}
                  for t in tasks},
        "target_semantics": "1 = an injected transformation was applied (intervention present). Not a verified "
                            "quality failure, factual error or hallucination.",
        "split": "Milestone 6C document-level split (custom; SummEval has no official split): 60/20/20 documents.",
        "multiclass": "not built: one-vs-original and one-vs-rest binary tasks answer the per-category questions; "
                      "identical-text groups with different injected types make a multiclass target ambiguous.",
    }
    (out / "dataset_summary.json").write_text(json.dumps(dataset_summary, indent=2, default=_jsonable))
    fsets = {t: {"full": v["full"], "conservative": v["conservative"],
                 "conservative_exclusions": v["excluded"]} for t, v in fit["feature_sets"].items()}
    (out / "feature_sets.json").write_text(json.dumps({
        "source": "Milestone 6D runtime_quality allowlist (feature_allowlist.json)",
        "conservative_rule": f"drop (a) features the 6D registry marks as mirroring the category's transformation "
                             f"(fixed before detection) and (b) features with TRAIN-only univariate AUC (category vs "
                             f"original) >= {st.conservative_high} or <= {st.conservative_low}; the primary task drops "
                             "the union over categories (its positive class contains every mechanism); one-vs-rest uses "
                             "its category's set",
        "never_used": ["injected labels", "transformation metadata", "case/document/system ids", "human ratings",
                       "reference summaries", "ROUGE/BERTScore/offline scores", "operational telemetry (none exists)"],
        "redundancy_groups_train_abs_spearman_ge": {"threshold": cfg["redundancy_threshold"], "groups": redundant},
        "tasks": fsets}, indent=2, default=_jsonable))
    base = res[res.model.isin(E.BASELINES)]
    model = res[~res.model.isin(E.BASELINES)]
    base.to_csv(out / "baseline_results.csv", index=False)
    model.to_csv(out / "model_results.csv", index=False)
    ovo = res[res.task_kind != "primary"].assign(analysis="category_task")
    pd.concat([by_cat, ovo], ignore_index=True, sort=False).to_csv(out / "per_category_results.csv", index=False)
    thr = {}
    for (t, fs, name), mdl in fit["fitted"].items():
        if isinstance(mdl, dict):
            thr[f"{t}|{fs}|{name}"] = mdl
        elif hasattr(mdl, "threshold_selection"):
            d = mdl.describe()
            thr[f"{t}|{fs}|{name}"] = {k: v for k, v in d.items() if k not in ("validation_ap_grid",)}
            if isinstance(mdl, LogReg):
                thr[f"{t}|{fs}|{name}"]["validation_ap_grid"] = mdl.validation_ap_grid
    (out / "threshold_selection.json").write_text(json.dumps({
        "method": asdict(st.threshold), "selected_on": "validation only", "models": thr}, indent=2, default=_jsonable))
    cmd = out / "confusion_matrices"
    cmd.mkdir()
    (cmd / "confusion_matrices.json").write_text(json.dumps({
        "layout": "[[tn, fp], [fn, tp]] on the test split; positive = injected degradation / category",
        "matrices": ev["confusion"]}, indent=2, default=_jsonable))
    cm_plot = {lab: ev["confusion"][f"{tasks[0].name}|{k}"] for k, lab in
               (("full|logistic_regression", "LR, full"), ("conservative|logistic_regression", "LR, conservative"),
                ("full|single_feature_rule", "Single-feature rule, full")) if f"{tasks[0].name}|{k}" in ev["confusion"]}
    P.confusion_matrices(cm_plot, "Primary task (any degradation vs original), test split", cmd / "primary_confusion.png")
    imp.to_csv(out / "feature_importance.csv", index=False)
    boot = ev["bootstrap"].assign(analysis="metric_ci")
    pairs = paired.assign(analysis="paired_difference")
    pd.concat([boot, pairs], ignore_index=True, sort=False).to_csv(out / "bootstrap_intervals.csv", index=False)
    (out / "duplicate_ambiguity_analysis.json").write_text(json.dumps(amb, indent=2, default=_jsonable))
    sens.to_csv(out / "sensitivity_analysis.csv", index=False)
    (out / "leakage_audit.json").write_text(json.dumps(leakage, indent=2, default=_jsonable))

    # plots
    figs = out / "figures"
    figs.mkdir()
    prim = tasks[0]
    m = E._masks(ds, prim)
    y = prim.target(ds.dtype).to_numpy()[m["test"]]
    curves = {}
    for k in P.SERIES:
        fs, name = k.split("|")
        sc = fit["test_scores"].get((prim.name, fs, name))
        if sc is not None:
            c = pr_curve(y, sc["score"])
            if c:
                c["ap"] = float(res[(res.task == prim.name) & (res.feature_set == fs) & (res.model == name)]
                                ["average_precision"].iloc[0])
            curves[k] = c
    P.pr_curves(curves, float(y.mean()), "Primary task: any injected degradation vs original",
                f"Test split, {len(y)} cases from {ds.meta.loc[m['test'], 'document_id'].nunique()} documents",
                figs / "pr_curves_primary.png")
    bars = []
    b = ev["bootstrap"]
    for t in [t for t in tasks if t.kind in ("primary", "one_vs_original")]:
        row = {"label": "any degradation" if t.kind == "primary" else t.category.replace("_", " "),
               "n": int(res[(res.task == t.name)].iloc[0]["n"]),
               "prevalence": float(res[(res.task == t.name)].iloc[0]["prevalence"])}
        for fs in ("full", "conservative"):
            r = res[(res.task == t.name) & (res.feature_set == fs) & (res.model == "logistic_regression")]
            ci = b[(b.task == t.name) & (b.feature_set == fs) & (b.model == "logistic_regression")
                   & (b.metric == "average_precision")]
            row[f"{fs}_ap"] = float(r["average_precision"].iloc[0]) if len(r) else 0.0
            row[f"{fs}_lo"] = None if ci.empty or pd.isna(ci["ci_low"].iloc[0]) else float(ci["ci_low"].iloc[0])
            row[f"{fs}_hi"] = None if ci.empty or pd.isna(ci["ci_high"].iloc[0]) else float(ci["ci_high"].iloc[0])
        bars.append(row)
    P.ap_full_vs_conservative(bars, "Full vs conservative features (logistic regression)",
                              "Test AP by task (one-vs-original for categories); whiskers: 95% document bootstrap",
                              figs / "ap_full_vs_conservative.png")

    report = render_report(run_id, dataset_summary, res, ev["bootstrap"], paired, by_cat, sens, imp, amb, fsets,
                           redundant, leakage, fit, tasks, st)
    (out / "report.md").write_text(report, encoding="utf-8")
    manifest = {
        "run_id": run_id, "version": VERSION, "created_at": datetime.now(timezone.utc).isoformat(),
        "task": "quality-only detection of injected SummEval degradations",
        "llm_or_api_calls": 0, "network_calls": 0,
        "operational_or_hybrid_detectors": "none (SummEval has no generation telemetry; nothing fabricated)",
        "inputs": ds.provenance, "settings": {**asdict(st), "threshold": asdict(st.threshold)},
        "config_section": config.get("summeval_detection"), "leakage_audit_passed": leakage["passed"],
        "git_commit": get_git_commit(),
        "versions": {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
                     "pandas": pd.__version__, "sklearn": __import__("sklearn").__version__},
        "output_files_sha256": {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted(out.rglob("*")) if p.is_file()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=_jsonable))


def render_report(run_id, dsum, res, boot, paired, by_cat, sens, imp, amb, fsets, redundant, leakage, fit, tasks, st):
    def ci(task, fs, model, metric="average_precision"):
        r = boot[(boot.task == task) & (boot.feature_set == fs) & (boot.model == model) & (boot.metric == metric)]
        if r.empty or pd.isna(r["ci_low"].iloc[0]):
            return "n/a"
        return f"[{r['ci_low'].iloc[0]:.2f}, {r['ci_high'].iloc[0]:.2f}]"

    L = [f"# SummEval comparative failure detection: `{run_id}`", "",
         "> **What this measures.** Whether runtime-quality signals separate summaries that received a "
         "controlled, injected transformation (Milestone 6C) from unmodified originals. This is (1) detection of "
         "injected transformations. It is **not** (2) detection of actual quality failures, and **not** (3) "
         "detection of factual errors or hallucinations; these are not interchangeable.", "",
         "> **Quality-only.** SummEval has no generation telemetry, so no operational-only or hybrid detector is "
         "possible on these records, and no telemetry was invented. RQ2/RQ3 hybrid comparisons need real, measured "
         "inference runs.", "",
         "No LLM, network or paid API was used. Inputs: 6D run "
         f"`{dsum['inputs']['observability_run_id']}`, 6C run `{dsum['inputs']['fault_run_id']}`.", "",
         "## Data, targets, split", ""]
    c = dsum["composition"]
    L += [f"- {c['total']} cases: {c['by_type'].get('none', 0)} originals, "
          f"{c['total'] - c['by_type'].get('none', 0)} degraded copies. "
          + ", ".join(f"{k}: {v}" for k, v in c["by_type"].items() if k != "none") + ".",
          "- Split: Milestone 6C document-level split (custom), " + ", ".join(
              f"{s}: {v['documents']} documents / {v['cases']} cases" for s, v in c["by_split"].items()) + ".",
          "- Model choice and thresholds: validation only. Test: evaluated once, after all decisions were fixed.", "",
          "| task | definition | test n | test prevalence |", "|---|---|---:|---:|"]
    for t in tasks:
        d = dsum["tasks"][t.name]
        L.append(f"| {t.name} | {d['definition']} | {d['test']} | {d['test_prevalence']:.3f} |")
    L += ["", "## Primary task: any degradation vs original (test)", "",
          "| feature set | model | AP [95% CI] | ROC-AUC | precision | recall | F1 | specificity | FPR | prevalence |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    pr = res[res.task == tasks[0].name]
    for r in pr.itertuples():
        cis = ci(r.task, r.feature_set, r.model) if r.model in E.FEATURE_MODELS else "(baseline)"
        L.append(f"| {r.feature_set} | {r.model} | {_fmt(r.average_precision)} {cis} | {_fmt(r.roc_auc)} | "
                 f"{_fmt(r.precision)} | {_fmt(r.recall)} | {_fmt(r.f1)} | {_fmt(r.specificity)} | "
                 f"{_fmt(r.false_positive_rate)} | {_fmt(r.prevalence)} |")
    L += ["", f"Always-positive F1 on this split is {_fmt(pr.iloc[0]['all_positive_f1_baseline'])}: with "
          f"{_fmt(pr.iloc[0]['prevalence'])} prevalence, F1 alone is not evidence of detection. AP must be read "
          "against the prevalence, and specificity shows how many originals are wrongly flagged.", "",
          "## Per category: one-vs-original (test; positives = category, negatives = originals)", "",
          "| category | prevalence | LR full AP [CI] | LR conservative AP [CI] | single-feature rule (full) | "
          "rule AP | LR full recall / specificity |", "|---|---:|---|---|---|---:|---|"]
    for t in [t for t in tasks if t.kind == "one_vs_original"]:
        g = res[res.task == t.name]
        lf = g[(g.feature_set == "full") & (g.model == "logistic_regression")].iloc[0]
        lc = g[(g.feature_set == "conservative") & (g.model == "logistic_regression")].iloc[0]
        rf = g[(g.feature_set == "full") & (g.model == "single_feature_rule")].iloc[0]
        L.append(f"| {t.category} | {_fmt(lf.prevalence)} | {_fmt(lf.average_precision)} {ci(t.name, 'full', 'logistic_regression')} | "
                 f"{_fmt(lc.average_precision)} {ci(t.name, 'conservative', 'logistic_regression')} | "
                 f"{rf.model_detail} | {_fmt(rf.average_precision)} | {_fmt(lf.recall)} / {_fmt(lf.specificity)} |")
    L += ["", "One-vs-rest (secondary; negatives include the other degradations):", "",
          "| task | prevalence | LR full AP | LR conservative AP | single-feature rule (full) AP |", "|---|---:|---:|---:|---:|"]
    for t in [t for t in tasks if t.kind == "one_vs_rest"]:
        g = res[res.task == t.name]
        get = lambda fs, mdl: g[(g.feature_set == fs) & (g.model == mdl)]["average_precision"].iloc[0]  # noqa: E731
        L.append(f"| {t.name} | {_fmt(g.iloc[0].prevalence)} | {_fmt(get('full', 'logistic_regression'))} | "
                 f"{_fmt(get('conservative', 'logistic_regression'))} | {_fmt(get('full', 'single_feature_rule'))} |")
    L += ["", "How the primary LR detectors flag each category (test recall; originals flagged = false positives):", "",
          "| feature set | " + " | ".join(D.CATEGORIES) + " | originals flagged |", "|---|" + "---:|" * (len(D.CATEGORIES) + 1)]
    for fs in ("full", "conservative"):
        g = by_cat[(by_cat.feature_set == fs) & (by_cat.model == "logistic_regression")]
        if not g.empty:
            L.append(f"| {fs} | " + " | ".join(_fmt(g[g.category == cc]["recall"].iloc[0]) for cc in D.CATEGORIES)
                     + f" | {int(g.iloc[0].originals_flagged)}/{int(g.iloc[0].originals)} |")
    L += ["", "## Paired comparisons (test AP difference, 95% document-bootstrap CI)", "",
          "| task | comparison | A | B | A - B [CI] | excludes 0 |", "|---|---|---:|---:|---|---|"]
    for r in paired.dropna(subset=["difference"]).itertuples():
        if r.task.endswith("_vs_rest"):
            continue
        L.append(f"| {r.task} | {r.comparison} | {_fmt(r.a_value)} | {_fmt(r.b_value)} | {_fmt(r.difference)} "
                 f"[{_fmt(r.ci_low, 2)}, {_fmt(r.ci_high, 2)}] | {r.ci_excludes_zero} |")
    L += ["", "## Feature sets", ""]
    for t in [tasks[0]] + [t for t in tasks if t.kind == "one_vs_original"]:
        ex = fsets[t.name]["conservative_exclusions"]
        L.append(f"- **{t.name}**: conservative keeps {len(fsets[t.name]['conservative'])}/30; excludes "
                 + (", ".join(f"`{f}`" for f in sorted(ex)) or "nothing") + ".")
    L += ["", "Exclusion reasons per feature are in `feature_sets.json`.", "",
          "## Feature effects (LR, primary task, full features)", "",
          "| feature | std. coefficient | train AUC | direction | redundancy group |", "|---|---:|---:|---|---|"]
    fi = imp[(imp.task == tasks[0].name) & (imp.feature_set == "full")].copy()
    fi["abs"] = fi["lr_coefficient_standardised"].abs()
    for r in fi.sort_values("abs", ascending=False).head(12).itertuples():
        L.append(f"| `{r.feature}` | {_fmt(r.lr_coefficient_standardised)} | {_fmt(r.train_auc)} | "
                 f"{r.train_direction} | {'' if pd.isna(r.redundancy_group_train) else int(r.redundancy_group_train)} |")
    below = imp[(imp.feature_set == "full") & imp.auc_below_0_5_inverse_relationship & (imp.task == tasks[0].name)]
    disagree = imp[(imp.task == tasks[0].name) & (imp.feature_set == "full")
                   & (imp.coefficient_sign_agrees_with_univariate == False)]  # noqa: E712
    L += ["", f"- Train AUC below 0.5 means the feature is LOWER for degraded cases (inverse relationship), not "
          f"uninformative: {', '.join(f'`{f}`' for f in below.feature) or 'none'} (primary task).",
          f"- Coefficient sign opposite to the univariate direction (typical for correlated features, "
          f"|Spearman| >= 0.9 groups: {redundant}): {', '.join(f'`{f}`' for f in disagree.feature) or 'none'}. "
          "Individual coefficients of correlated features are not interpretable in isolation.", "",
          "## What still drives the conservative detectors (largest |LR coefficient|, one-vs-original)", ""]
    for t in [t for t in tasks if t.kind in ("primary", "one_vs_original")]:
        g = imp[(imp.task == t.name) & (imp.feature_set == "conservative")].copy()
        g["abs"] = g["lr_coefficient_standardised"].abs()
        top = g.sort_values("abs", ascending=False).head(3)
        L.append(f"- {t.name}: " + ", ".join(f"`{r.feature}` ({_fmt(r.lr_coefficient_standardised, 2)}; train AUC "
                                               f"{_fmt(r.train_auc, 2)})" for r in top.itertuples()))
    L += ["", "Conservative is not mechanism-free: features inside the (0.10, 0.90) AUC band can still carry part of "
          "a transformation's footprint (e.g. sentence counts after truncation), and combinations of individually "
          "weak features can recover it. The full-vs-conservative gap is therefore a lower bound on circularity.", "",
          "## Duplicate and ambiguous cases", "",
          f"- {amb['identical_groups']} groups ({amb['rows_in_identical_groups']} rows) have identical summary text "
          f"and article; {amb['groups_with_mixed_injected_types']} groups mix injected types; "
          f"{amb['groups_original_and_degraded']} mix an original with a degraded copy.",
          f"- Identical content across splits: text {amb['text_identical_across_splits']}, "
          f"article {amb['source_article_across_splits']}.", "",
          "| task | conflicting groups | rows | test rows | unavoidable errors (any threshold) |", "|---|---:|---:|---:|---:|"]
    for k, v in amb["per_task"].items():
        L.append(f"| {k} | {v['conflicting_groups']} | {v['rows_in_conflicting_groups']} | {v['rows_by_split']['test']} | "
                 f"{v['unavoidable_errors_at_any_threshold']} |")
    L += ["", amb["note"] + " In this run the conflicting groups are information-omission and truncation copies "
          "that ended up with identical text (removing the final sentence = keeping the leading half), so they only "
          "affect tasks where both types appear with different targets.", "", "Sensitivity (LR, full features, test AP):", "",
          "| task | all eligible | without conflicting groups | deduplicated |", "|---|---:|---:|---:|"]
    s = sens[(sens.model == "logistic_regression") & (sens.feature_set == "full")]
    for t in [tasks[0]] + [t for t in tasks if t.kind == "one_vs_original"] + [t for t in tasks if t.kind == "one_vs_rest"]:
        g = s[s.task == t.name].set_index("variant")
        L.append(f"| {t.name} | {_fmt(g.loc['all_eligible', 'average_precision'])} | "
                 f"{_fmt(g.loc['exclude_conflicting_groups', 'average_precision'])} (-{int(g.loc['exclude_conflicting_groups', 'removed'])}) | "
                 f"{_fmt(g.loc['deduplicated_text_article_target', 'average_precision'])} (-{int(g.loc['deduplicated_text_article_target', 'removed'])}) |")
    L += ["", "## Threshold selection", "",
          f"Method `{st.threshold.method}` with target precision {st.threshold.target_precision} on VALIDATION; "
          f"fallback `{st.threshold.fallback}` if no threshold reaches it. Per model: `threshold_selection.json` "
          "(threshold, validation precision/recall/F1, target achieved, fallback reason).", "",
          "| task | model (full) | target achieved | threshold / rule |", "|---|---|---|---|"]
    for t in [tasks[0]] + [t for t in tasks if t.kind == "one_vs_original"]:
        for name in ("logistic_regression", "single_feature_rule"):
            r = res[(res.task == t.name) & (res.feature_set == "full") & (res.model == name)].iloc[0]
            L.append(f"| {t.name} | {name} | {r.threshold_target_achieved} | {r.model_detail} |")
    L += ["", "## Leakage and integrity audit", "", "| check | result |", "|---|---|"]
    for k, v in leakage["checks"].items():
        if v.get("diagnostic_only"):
            found = v.get("exact_target_reproductions") or []
            L.append(f"| {k} | diagnostic: {len(found)} feature(s) reproduce a target exactly"
                     + (f" ({', '.join(found[:4])})" if found else "") + " |")
        else:
            L.append(f"| {k} | {'PASS' if v['ok'] else 'FAIL'} |")
    for k, v in leakage["source_files_unchanged"].items():
        L.append(f"| {k} unchanged | {v['status']} |")
    L += ["", f"**Leakage audit passed: {leakage['passed']}**", "",
          "## Interpretation and limitations", "",
          "- Detection on the full feature set is driven by features that mirror the injection mechanisms "
          "(repetition counters, source overlap, length, terminal punctuation). The conservative comparison shows "
          "how much is left once those are removed; the difference is a measure of circularity, not of "
          "real-world detection ability.",
          f"- Uncertainty: the test split has only {dsum['composition']['by_split']['test']['documents']} documents; "
          "CIs resample documents and are wide. With 100 documents in total and a custom split, results should not "
          "be generalised beyond this setting.",
          "- The originals are 2017-era system summaries with their own errors; label 0 means 'not modified', "
          "not 'correct'. Label 1 means 'modified', not 'unreliable' (6C labels are not quality judgements).",
          "- The 0.90 precision target is barely above the primary-task prevalence (0.83); a threshold that meets it "
          "can still flag many originals (see specificity). Category tasks (prevalence ~0.5) make the target meaningful.",
          "- Bootstrap CIs resample documents only. Every document has the same design (16 systems x up to 5 "
          "transformations), so between-document variation is small for mechanical transformations and the CIs are "
          "narrow; they do not cover other sources of variation (other systems, other transformation rules, other "
          "corpora).",
          "- Identical inputs with different targets cannot be separated by any detector; they are kept in the "
          "primary evaluation and their effect is quantified above.",
          "- No operational or hybrid detection is possible on SummEval records.", ""]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="SummEval quality-only detection of injected degradations (no LLM calls)")
    p.add_argument("--config", default=None)
    p.add_argument("--observability-run", default=None)
    p.add_argument("--n-boot", type=int, default=None)
    args = p.parse_args(argv)
    config = load_config(args.config)
    setup_logging(config)
    res = run(config, resolve_path(args.observability_run) if args.observability_run else None, args.n_boot)
    r = res["results"]
    print(f"run: {res['run_id']}\noutput: {res['output_dir']}\nleakage audit passed: {res['leakage']['passed']}")
    print(r[r.task == res["tasks"][0].name][["feature_set", "model", "prevalence", "average_precision", "roc_auc",
                                              "precision", "recall", "specificity"]].round(3).to_string(index=False))
    return 0 if res["leakage"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
