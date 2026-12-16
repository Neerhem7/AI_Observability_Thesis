"""RAGTruth comparative hallucination detection (Milestone 7C).

Usage::

    python -m src.detection.ragtruth.run                # settings from config (ragtruth_detection)
    python -m src.detection.ragtruth.run --n-boot 200   # faster CIs

Inputs (read-only, verified): the Milestone 7B run named in the config, and the
Milestone 7A processed files it was built from. Outputs:
``results/detection/ragtruth/<run_id>/`` (a new folder per run, never overwritten).

What this measures: how well runtime-observable QUALITY signals rank and flag
responses that RAGTruth annotators marked as containing hallucinated spans,
separately for QA, Summary and Data2txt. It is not an operational or hybrid
observability experiment: RAGTruth has no generation telemetry and none is
invented. No LLM, network or paid API call is made.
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

from src.config import load_config, resolve_path
from src.data.ragtruth.download import ragtruth_settings, verify_raw_integrity
from src.detection.summeval.experiment import redundancy_groups
from src.experiment_tracker import generate_experiment_id, get_git_commit
from src.observability import setup_logging
from src.observability.ragtruth.features import ALL_TASKS, allowlists_doc
from src.observability.ragtruth.run import dir_hashes

from . import audit as AU
from . import data as D
from . import experiment as E
from . import featuresets as F
from . import plots as P
from .models import HALLUCINATION_RULES, LogReg, ThresholdCfg

logger = logging.getLogger("src.detection.ragtruth.run")
VERSION = "ragtruth-detect-v1"


def det_settings(config: dict[str, Any]) -> dict[str, Any]:
    d = dict(config.get("ragtruth_detection") or {})
    ts = dict(d.get("threshold_selection") or {})
    seed = d.get("seed")
    st = E.Settings(
        seed=int(config["random_seed"] if seed is None else seed),
        validation_fraction=float(d.get("validation_fraction", 0.2)),
        C_grid=tuple(float(c) for c in (d.get("C_grid") or [0.01, 0.1, 1.0, 10.0])),
        class_weights=tuple(None if c in (None, "none") else c for c in (d.get("class_weights") or [None, "balanced"])),
        rule_quantile=float(d.get("rule_quantile", 0.90)),
        threshold=ThresholdCfg(ts.get("method", "precision_target"), float(ts.get("target_precision", 0.90)),
                               ts.get("fallback", "max_precision")),
        secondary_method=str(ts.get("secondary_method", "f1")),
        top_k_single_features=int(d.get("top_k_single_features", 5)),
        n_boot=int(d.get("n_boot", 1000)),
        min_eval_per_class=int(d.get("min_eval_per_class", 10)),
        lomo=bool(d.get("leave_one_model_out", True)),
    )
    obs = d.get("observability_run_dir")
    return {"settings": st, "observability_run_dir": resolve_path(obs) if obs else None,
            "results_dir": resolve_path(d.get("results_dir", "results/detection/ragtruth")),
            "redundancy_threshold": float(d.get("redundancy_threshold", 0.9)),
            "require_raw_check": bool(d.get("require_raw_check", True)),
            "expected_total": d.get("expected_total", 17790)}


def _snapshot(config, obs_dir: Path) -> dict[str, Any]:
    rs = ragtruth_settings(config)
    raw = verify_raw_integrity(rs["raw_dir"], rs) if Path(rs["raw_dir"]).exists() else {"ok": None}
    return {"processed": dir_hashes(Path(rs["processed_dir"])), "observability_run": dir_hashes(obs_dir),
            "raw": {"ok": raw.get("ok"), "hashes": dir_hashes(Path(rs["raw_dir"])) if Path(rs["raw_dir"]).exists() else {}}}


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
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
        raise D.DetectionInputError("No 7B run configured (ragtruth_detection.observability_run_dir)")
    obs_dir = cfg["observability_run_dir"]
    processed_dir = Path(ragtruth_settings(config)["processed_dir"])

    before = _snapshot(config, obs_dir)
    if cfg["require_raw_check"] and before["raw"]["ok"] is not True:
        raise D.DetectionInputError("Raw RAGTruth files fail their pinned hashes (require_raw_check is on)")
    ds = D.load_dataset(obs_dir, processed_dir, st.seed, st.validation_fraction)
    ident = F.load_identification(obs_dir)
    fam = {}
    for t in ALL_TASKS:
        tr = ((ds.meta["split7c"] == "train") & (ds.meta["task_type"] == t)).to_numpy()
        fam[t] = F.build_families(t, ident, ds.X[tr])

    fit = E.fit_all(ds, fam, st)
    ev = E.evaluate_all(ds, fit, st)
    prior = E.generator_prior(ds, st)
    per_model = E.per_model(ds, fit, st)
    lomo = E.leave_one_model_out(ds, fit, st) if st.lomo else pd.DataFrame()
    paired = E.paired_comparisons(ds, fit, st)
    qsub = E.primary_on_quality_subsets(ds, fit, st)
    redundancy = {}
    for t in ALL_TASKS:
        tr = ((ds.meta["split7c"] == "train") & (ds.meta["task_type"] == t)).to_numpy()
        redundancy[t] = redundancy_groups(ds.X.loc[tr, fam[t]["families"]["full"]], cfg["redundancy_threshold"])
    feats = E.feature_analysis(ds, fit, ident, redundancy)
    labels = E.label_statistics(ds)
    excluded = E.excluded_records(ds)

    checks = AU.run_audit(ds, fit, st, processed_dir, cfg["expected_total"])
    after = _snapshot(config, obs_dir)
    immut = {k: {"ok": before[k] == after[k], "status": "PASS" if before[k] == after[k] else "FAIL"}
             for k in ("processed", "observability_run")}
    raw_ok = before["raw"] == after["raw"] and (before["raw"]["ok"] is True or not cfg["require_raw_check"])
    immut["raw"] = {"ok": raw_ok, "status": "PASS" if raw_ok else "FAIL", "pinned_hashes_ok": before["raw"]["ok"],
                    "required": cfg["require_raw_check"]}
    audit = {"checks": checks, "source_files_unchanged": immut,
             "passed": all(v["ok"] for v in checks.values()) and all(v["ok"] for v in immut.values())}

    run_id = generate_experiment_id("ragtruth_detect")
    out = cfg["results_dir"] / run_id
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True)
    write_outputs(out, run_id, ds, fit, ev, prior, per_model, lomo, paired, qsub, feats, labels, excluded,
                  redundancy, ident, audit, cfg, config)
    logger.info("RAGTruth detection run %s -> %s (audit passed=%s)", run_id, out, audit["passed"])
    return {"run_id": run_id, "output_dir": out, "results": ev["results"], "bootstrap": ev["bootstrap"],
            "per_model": per_model, "lomo": lomo, "paired": paired, "audit": audit, "fit": fit, "dataset": ds}


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
def _ci(boot: pd.DataFrame, exp, task, fs, model, metric="average_precision"):
    b = boot[(boot.experiment == exp) & (boot.task == task) & (boot.feature_family == fs) & (boot.model == model)
             & (boot.metric == metric)]
    if b.empty or pd.isna(b["ci_low"].iloc[0]):
        return None, None
    return float(b["ci_low"].iloc[0]), float(b["ci_high"].iloc[0])


def write_outputs(out, run_id, ds, fit, ev, prior, per_model, lomo, paired, qsub, feats, labels, excluded,
                  redundancy, ident, audit, cfg, config):
    st: E.Settings = cfg["settings"]
    res = ev["results"]
    (out / "experiment_config.json").write_text(json.dumps({
        "run_id": run_id, "version": VERSION,
        "question": "How effectively can runtime-observable quality signals identify hallucinated responses "
                    "across QA, summarisation and Data2txt?",
        "scope": "quality-only detection; no operational-only or hybrid detector (RAGTruth has no telemetry)",
        "experiments": E.EXPERIMENTS, "models": {
            "majority": "constant train-majority prediction; constant score (AP = prevalence)",
            "random": "seeded uniform scores; predicts positive with the train prevalence",
            "single_feature_rule": "one feature, direction and choice by train univariate AUC; cut-off on validation",
            "single_feature_topK": "primary only: the K features with the largest train |AUC-0.5| in the full allowlist, each as its own rule",
            "hallucination_rules": {"description": "count of fired a-priori rules; quantile cut-offs from unlabelled "
                                                   "train values; minimum count on validation",
                                    "rules": {k: {"input": v[0], "kind": v[1], "rationale": v[2]}
                                              for k, v in HALLUCINATION_RULES.items()}},
            "logistic_regression": "median imputation + missing indicators + scaling (train) -> L2 LR; C x class_weight "
                                   "by validation AP; thresholds on validation"},
        "operating_points": {
            "precision_target": f"configured: highest validation recall with validation precision >= "
                                f"{st.threshold.target_precision}; fallback {st.threshold.fallback}",
            "validation_f1": "secondary: validation-F1-maximising threshold (reported because the precision target is "
                             "reachable only at very low recall for low-prevalence tasks)"},
        "primary_metric": "average precision (PR-AUC), always read against the test prevalence",
        "settings": {**asdict(st), "threshold": asdict(st.threshold)},
        "config_section": config.get("ragtruth_detection"),
        "inputs": ds.provenance}, indent=2, default=_jsonable))
    (out / "split_manifest.json").write_text(json.dumps(ds.split_manifest, indent=2, default=_jsonable))
    (out / "feature_allowlists.json").write_text(json.dumps({
        "source": "Milestone 7B allowlists (common + task-specific)", "7b": allowlists_doc(),
        "families_per_task": {t: v["families"] for t, v in fit["families"].items()},
        "family_exclusions": {t: v["excluded"] for t, v in fit["families"].items()},
        "unusable_in_train_reported": {t: v["unusable_in_train"] for t, v in fit["families"].items()},
        "identification_flags_from_7b": {k: v for k, v in ident.items() if k != "eta2"},
        "redundancy_groups_train_abs_spearman_ge_0_9": redundancy,
        "never_features": ["labels / spans / span text / offsets / implicit_true / due_to_null / meta",
                           "quality", "derived_* labels and derived_official_baseline_eligible",
                           "response_id / source_id / model / task_type / temperature / split / hashes",
                           "any evaluation result", "operational telemetry (none exists)"]},
        indent=2, default=_jsonable))
    labels.to_csv(out / "label_statistics.csv", index=False)
    excluded.to_csv(out / "excluded_records.csv", index=False)
    res.to_csv(out / "model_results.csv", index=False)
    pd.concat([per_model.assign(analysis="per_generator_primary"),
               prior.assign(analysis="diagnostic_generator_identity_prior"),
               lomo.assign(analysis="exploratory_leave_one_model_out"),
               qsub.assign(analysis="primary_models_on_test_quality_subsets")],
              ignore_index=True, sort=False).to_csv(out / "per_model_results.csv", index=False)
    feats.to_csv(out / "feature_analysis.csv", index=False)
    thr = {}
    for key, mdl in fit["fitted"].items():
        k = "|".join(key)
        if isinstance(mdl, dict):
            thr[k] = mdl
        elif hasattr(mdl, "threshold_selection"):
            d = {kk: vv for kk, vv in mdl.describe().items() if kk != "validation_ap_grid"}
            if isinstance(mdl, LogReg):
                d["validation_ap_grid"] = mdl.validation_ap_grid
            d["secondary_validation_f1_selection"] = fit["scores"][key]["secondary"]
            thr[k] = d
    (out / "threshold_metadata.json").write_text(json.dumps({
        "primary_method": asdict(st.threshold), "secondary_method": st.secondary_method,
        "selected_on": "validation only (custom source-grouped validation split)", "models": thr}, indent=2,
        default=_jsonable))
    ev["bootstrap"].to_csv(out / "bootstrap_intervals.csv", index=False)
    paired.to_csv(out / "paired_comparisons.csv", index=False)
    (out / "integrity_audit.json").write_text(json.dumps(audit, indent=2, default=_jsonable))

    figs = out / "figures"
    figs.mkdir()
    prev = {t: float(res[(res.experiment == E.PRIMARY) & (res.task == t)].iloc[0]["prevalence"]) for t in ALL_TASKS}
    P.pr_curves(ev["curves"], prev, figs / "pr_curves_primary.png",
                "Primary (strict label), official test split: precision-recall by task")
    cm = {}
    for t in ALL_TASKS:
        for op in ("precision_target", "validation_f1"):
            k = f"{E.PRIMARY}|{t}|full|logistic_regression|{op}"
            if k in ev["confusion"]:
                cm[f"{t}|{op}"] = ev["confusion"][k]
    P.confusion_matrices(cm, figs / "confusion_matrices_primary_lr_full.png",
                         "Logistic regression (full allowlist), strict label, test split")
    (figs / "confusion_matrices.json").write_text(json.dumps({
        "layout": "[[tn, fp], [fn, tp]] on the official test split; positive = annotated hallucination",
        "matrices": ev["confusion"]}, indent=2, default=_jsonable))
    bars = []
    for t in ALL_TASKS:
        for fs in F.PRIMARY_FAMILIES:
            r = res[(res.experiment == E.PRIMARY) & (res.task == t) & (res.feature_family == fs)
                    & (res.model == "logistic_regression") & (res.operating_point == "precision_target")]
            if r.empty:
                continue
            lo, hi = _ci(ev["bootstrap"], E.PRIMARY, t, fs, "logistic_regression")
            bars.append({"task": t, "family": fs, "ap": float(r["average_precision"].iloc[0]), "lo": lo, "hi": hi,
                         "prevalence": prev[t]})
    P.ap_by_family(bars, figs / "ap_by_feature_family_primary_lr.png",
                   "Logistic regression AP by feature family (strict label, test split)")
    gens = []
    pm = per_model[(per_model.operating_point == "precision_target") & (per_model.model == "logistic_regression")]
    for t in ALL_TASKS:
        for g in sorted(pm.loc[pm.task == t, "generator_model"].unique()):
            a = pm[(pm.task == t) & (pm.generator_model == g) & (pm.feature_family == "full")]
            b = pm[(pm.task == t) & (pm.generator_model == g) & (pm.feature_family == "full_minus_model_identifying")]
            gens.append({"task": t, "generator": g, "ap_full": float(a["average_precision"].iloc[0]),
                         "ap_reduced": float(b["average_precision"].iloc[0]), "prevalence": float(a["prevalence"].iloc[0])})
    P.ap_by_generator(gens, figs / "ap_by_generator_primary_lr.png",
                      "Logistic regression AP per generator model (strict label, test split)")

    report = render_report(run_id, ds, fit, res, ev["bootstrap"], prior, per_model, lomo, paired, qsub, feats,
                           labels, excluded, audit, st)
    (out / "evaluation_report.md").write_text(report, encoding="utf-8")
    manifest = {
        "run_id": run_id, "version": VERSION, "created_at": datetime.now(timezone.utc).isoformat(),
        "task": "quality-only detection of annotated RAGTruth hallucinations, per task",
        "llm_or_api_calls": 0, "network_calls": 0,
        "operational_or_hybrid_detectors": "none (RAGTruth has no generation telemetry; nothing fabricated)",
        "inputs": {**ds.provenance, "7b_run_id": ds.provenance.get("observability_run_id")},
        "settings": {**asdict(st), "threshold": asdict(st.threshold)},
        "config_section": config.get("ragtruth_detection"), "audit_passed": audit["passed"],
        "git_commit": get_git_commit(),
        "versions": {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
                     "pandas": pd.__version__, "sklearn": __import__("sklearn").__version__},
        "output_files_sha256": {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted(out.rglob("*")) if p.is_file()},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=_jsonable))


def _f(v, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{float(v):.{nd}f}"


INT_COLUMNS = {"sources", "eligible", "excluded", "positive", "negative", "n", "n_sources", "responses",
               "strict_positive", "strict_negative", "excluding_implicit_true_positive", "positives_of_source",
               "n_train", "n_validation", "n_positive", "n_negative"}


def _cell(c, v) -> str:
    if isinstance(v, str):
        return v
    if c in INT_COLUMNS and v is not None and not (isinstance(v, float) and np.isnan(v)):
        return str(int(v))
    return _f(v)


def _table(df: pd.DataFrame, cols: list[str]) -> str:
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_cell(c, r[c]) for c in cols) + " |")
    return "\n".join(lines)


def render_report(run_id, ds, fit, res, boot, prior, per_model, lomo, paired, qsub, feats, labels, excluded, audit, st):
    L: list[str] = []
    a = L.append
    a(f"# RAGTruth hallucination detection: `{run_id}`\n")
    a("**Question.** How well do runtime-observable *quality* signals identify responses that RAGTruth annotators "
      "marked as containing hallucinated spans, separately for QA, Summary and Data2txt?\n")
    a("**Scope.** Quality-only detection from the Milestone 7B signals. RAGTruth has no latency, token, retry or cost "
      "data, so no operational-only or hybrid detector exists here, and none is claimed. No LLM or API call was made.\n")
    a(f"**Inputs.** 7B run `{ds.provenance.get('observability_run_id')}` (manifest SHA-256 "
      f"`{ds.provenance.get('observability_manifest_sha256', '')[:16]}…`); 7A processed files verified against it "
      f"(responses `{ds.provenance['processed_files_sha256']['ragtruth_responses.jsonl'][:16]}…`); RAGTruth commit "
      f"`{str(ds.provenance.get('source_commit'))[:8]}`.\n")
    a(f"**Leakage and integrity audit: {'PASSED' if audit['passed'] else 'FAILED'}** "
      f"({sum(v['ok'] for v in audit['checks'].values())}/{len(audit['checks'])} checks; source files unchanged: "
      f"{all(v['ok'] for v in audit['source_files_unchanged'].values())}).\n")

    a("## 1. Data, labels and split\n")
    sm = ds.split_manifest
    a(f"Validation split: {sm['method']}. Seed {sm['seed']}, fraction {sm['validation_fraction']}.\n")
    cc = labels[(labels.analysis == "class_counts")]
    for exp in E.EXPERIMENTS:
        sub = cc[(cc.experiment == exp) & (cc.split != "all")]
        a(f"**{exp}** ({E.EXPERIMENTS[exp]['description']})\n")
        a(_table(sub, ["task", "split", "sources", "eligible", "excluded", "positive", "negative", "prevalence"]) + "\n")
    a("Test prevalence is lower than train prevalence for QA and Summary in the official split; average precision must "
      "be read against the *test* prevalence, which is what the prevalence baseline shows.\n")
    d = sm["duplicates"]
    a(f"Duplicates: {d['identical_response_and_context']['groups']} groups of identical response+context "
      f"({d['identical_response_and_context']['groups_crossing_splits']} cross a split); "
      f"{d['identical_response_text_different_sources']['groups']} response texts repeated across different sources "
      f"({d['identical_response_text_different_sources']['groups_crossing_splits']} crossing splits: "
      f"{d['identical_response_text_different_sources']['crossing_split_sets']}); "
      f"{d['identical_context_different_sources']['groups']} contexts shared by different sources "
      f"({d['identical_context_different_sources']['groups_crossing_splits']} crossing splits).\n")
    for g in d["identical_response_text_different_sources"].get("examples", []):
        a(f"- repeated text ({g['rows']} responses, {g['sources']} sources, splits {g['split_set']}, "
          f"generators {g['generators']}): \"{g['text_preview']}\"")
    a("")
    ex = excluded.groupby(["experiment", "reason"]).size().reset_index(name="responses")
    a("Excluded records:\n")
    a(_table(ex, ["experiment", "reason", "responses"]) + "\n" if len(ex) else "none.\n")
    qg = excluded[excluded.experiment == "sensitivity_quality_good"]
    if len(qg):
        t = qg.groupby(["task", "quality"])["strict_label"].agg(["size", "sum"]).reset_index()
        t.columns = ["task", "quality", "responses", "strict_positive"]
        a("Records outside the `quality == good` subset and their strict labels:\n")
        a(_table(t, ["task", "quality", "responses", "strict_positive"]) + "\n")

    def block(exp, families, title):
        a(f"## {title}\n")
        for t in ALL_TASKS:
            sub = res[(res.experiment == exp) & (res.task == t)
                      & (res.feature_family.isin(("none",) + tuple(families)))]
            if sub.empty:
                continue
            r0 = sub.iloc[0]
            a(f"### {t} (test n={int(r0['n'])} responses from {int(r0['n_sources'])} sources, prevalence {_f(r0['prevalence'])})\n")
            rows = []
            for _, r in sub[sub.operating_point.isin(["constant", "precision_target"])].iterrows():
                lo, hi = _ci(boot, exp, t, r.feature_family, r.model)
                f1r = sub[(sub.feature_family == r.feature_family) & (sub.model == r.model)
                          & (sub.operating_point == "validation_f1")]
                rows.append({"family": r.feature_family, "model": r.model, "AP": r.average_precision,
                             "AP 95% CI": "–" if lo is None else f"[{lo:.3f}, {hi:.3f}]",
                             "AP − prev.": r.ap_minus_prevalence, "ROC-AUC": r.roc_auc,
                             "P@target": r.precision, "R@target": r.recall,
                             "P@valF1": f1r.precision.iloc[0] if len(f1r) else None,
                             "R@valF1": f1r.recall.iloc[0] if len(f1r) else None,
                             "F1@valF1": f1r.f1.iloc[0] if len(f1r) else None,
                             "target met on val": r.threshold_target_achieved})
            a(_table(pd.DataFrame(rows), ["family", "model", "AP", "AP 95% CI", "AP − prev.", "ROC-AUC", "P@target",
                                         "R@target", "P@valF1", "R@valF1", "F1@valF1", "target met on val"]) + "\n")

    block(E.PRIMARY, F.PRIMARY_FAMILIES, "2. Primary results: strict label (implicit_true included)")
    a("Operating points: *target* = configured validation precision ≥ "
      f"{st.threshold.target_precision} (fallback {st.threshold.fallback}); *valF1* = validation-F1 threshold. "
      "Both thresholds come from the validation split only. The precision target is met on validation only at very "
      "low recall where prevalence is low, so P/R at that point rest on few flagged responses.\n")
    tops = {t: [x["feature"] for x in fit["top_features"].get(t, [])] for t in ALL_TASKS}
    a(f"Top single features chosen on train (|AUC−0.5|): {tops}.\n")

    a("### Paired comparisons (test, source-grouped bootstrap, AP unless stated)\n")
    pp = paired[(paired.experiment == E.PRIMARY) & paired.metric.notna()].copy()
    pp["CI"] = [("–" if pd.isna(lo) else f"[{lo:.3f}, {hi:.3f}]") for lo, hi in zip(pp.ci_low, pp.ci_high)]
    a(_table(pp, ["task", "comparison", "metric", "a_value", "b_value", "difference_a_minus_b", "CI", "ci_excludes_zero",
                  "n_sources"]) + "\n")

    block("sensitivity_excluding_implicit_true", F.SENSITIVITY_FAMILIES,
          "3. Sensitivity: label excluding implicit_true spans")
    block("sensitivity_quality_good", F.SENSITIVITY_FAMILIES,
          "4. Sensitivity: quality == good subset (refitted)")
    a("Primary (unchanged) models on test responses split by the `quality` annotation (descriptive):\n")
    q = qsub[(qsub.model == "logistic_regression") & (qsub.operating_point == "precision_target")]
    a(_table(q, ["task", "quality_subset", "n", "prevalence", "average_precision", "roc_auc"]) + "\n")
    qv = labels[labels.analysis == "quality_vs_labels"]
    a("`quality` vs labels (all splits; descriptive, never a feature):\n")
    a(_table(qv.groupby(["task", "quality"])[["responses", "strict_positive", "strict_negative",
                                              "excluding_implicit_true_positive"]].sum().reset_index(),
             ["task", "quality", "responses", "strict_positive", "strict_negative",
              "excluding_implicit_true_positive"]) + "\n")

    a("## 5. Model and task confounding\n")
    a("Primary detectors never see `model`, `task_type`, ids, hashes or split. The analyses below check whether "
      "performance nevertheless rests on generator identity.\n")
    a("**Generator-identity prior (diagnostic, not a detector):** scoring each test response by its generator's train "
      "hallucination rate.\n")
    a(_table(prior, ["task", "n", "prevalence", "average_precision", "ap_ci_low", "ap_ci_high", "roc_auc"]) + "\n")
    a("Train prevalence by generator: " + "; ".join(f"{r.task}: {r.train_prevalence_by_generator}" for r in prior.itertuples()) + "\n")
    pm = per_model[(per_model.model == "logistic_regression") & (per_model.operating_point == "precision_target")
                   & (per_model.feature_family.isin(["full", "full_minus_model_identifying"]))]
    a("**Per generator (LR, test):**\n")
    a(_table(pm, ["task", "feature_family", "generator_model", "n", "prevalence", "average_precision", "ap_ci_low",
                  "ap_ci_high", "roc_auc"]) + "\n")
    pf = per_model[(per_model.model == "logistic_regression") & (per_model.operating_point == "validation_f1")
                   & (per_model.feature_family == "full")]
    a("Share of true and false positives by generator (LR full, validation-F1 threshold):\n")
    a(_table(pf, ["task", "generator_model", "prevalence", "precision", "recall", "share_of_all_true_positives",
                  "share_of_all_false_positives"]) + "\n")
    for t in ALL_TASKS:
        s = pm[(pm.task == t) & (pm.feature_family == "full")]
        pooled = res[(res.experiment == E.PRIMARY) & (res.task == t) & (res.feature_family == "full")
                     & (res.model == "logistic_regression") & (res.operating_point == "precision_target")]
        pr = prior[prior.task == t]
        a(f"- {t}: pooled AP {_f(pooled.average_precision.iloc[0])} (ROC-AUC {_f(pooled.roc_auc.iloc[0])}) vs "
          f"generator-identity prior AP {_f(pr.average_precision.iloc[0])} (ROC-AUC {_f(pr.roc_auc.iloc[0])}); "
          f"within generators: mean AP {_f(s.average_precision.mean())} (range {_f(s.average_precision.min())}–"
          f"{_f(s.average_precision.max())}) against mean prevalence {_f(s.prevalence.mean())}, mean AP lift "
          f"{_f((s.average_precision - s.prevalence).mean())}, mean ROC-AUC {_f(s.roc_auc.mean())}.")
    a("")
    if len(lomo):
        a("**Exploratory leave-one-model-out** (train/validate on five generators' responses to train/validation "
          "sources; test on the held-out generator's responses to the official test sources). This is the only "
          "evidence here about unseen generators, and it covers six generators from two model families.\n")
        lo = lomo[lomo.model == "logistic_regression"]
        a(_table(lo, ["task", "feature_family", "held_out_model", "n", "prevalence", "average_precision", "ap_ci_low",
                      "ap_ci_high", "in_distribution_average_precision_same_rows"]) + "\n")
    a("**Source-level dependence.** Positives among the six responses of each source (train+validation):\n")
    ps = labels[labels.analysis == "positives_per_source_train_validation"]
    a(_table(ps, ["task", "positives_of_source", "sources", "share_of_label_variance_between_sources"]) + "\n")
    a("Input-only features (identical for the six responses of a source) can only describe the source; the "
      "`full_minus_input_only` family removes them (see paired comparison above).\n")

    a("## 6. Features\n")
    a("Standardised LR coefficients (primary, full allowlist) with train univariate AUC. Features are strongly "
      "correlated (redundancy groups in `feature_analysis.csv`); coefficients of correlated features are not "
      "individually interpretable, and a sign opposite to the univariate direction usually reflects that.\n")
    for t in ALL_TASKS:
        f = feats[feats.task == t].copy()
        f["abs"] = f[f"lr_coef_{E.PRIMARY}_full"].abs()
        f = f.sort_values("abs", ascending=False).head(8)
        a(f"**{t}**\n")
        a(_table(f, ["feature", f"lr_coef_{E.PRIMARY}_full", "train_auc", "validation_auc", "model_identifying_7b",
                     "input_only_source_level", "redundancy_group_train"]) + "\n")
    un = {t: v["unusable_in_train"] for t, v in fit["families"].items()}
    a(f"Constant or unusable in training data (dropped by LR, never imputed as zero): {un}\n")

    a("## 7. Audit\n")
    for k, v in audit["checks"].items():
        a(f"- {'✅' if v['ok'] else '❌'} `{k}`" + (f": {v.get('examples')}" if not v["ok"] else ""))
    for k, v in audit["source_files_unchanged"].items():
        a(f"- {'✅' if v['ok'] else '❌'} unchanged: `{k}`")
    a("")
    a("## 8. Limitations\n")
    for s in (
        "Lexical overlap is a proxy: it does not establish that a statement is supported, and novelty does not "
        "establish a hallucination.",
        "RAGTruth labels mark content unsupported by or conflicting with the supplied context; they are not judgements "
        "of objective truth, and they do not cover every kind of real-world hallucination.",
        "Six generators from two families (GPT-3.5/4, Llama-2, Mistral). Results do not show generalisation to unseen "
        "LLMs; the exploratory leave-one-model-out analysis is limited to these six.",
        "Length and formatting features partly identify the generator; generator hallucination rates differ widely, so "
        "part of any pooled AP can come from recognising the generator. See section 5.",
        "Responses of one source are dependent; all intervals resample sources. 150 test sources per task make the "
        "intervals wide, and per-generator intervals wider still.",
        "Label ambiguity: implicit_true spans, annotator disagreement and span boundaries are inherited from RAGTruth; "
        "the implicit_true sensitivity shows how much one choice matters.",
        "Historical responses only: no operational telemetry, so nothing here evaluates operational or hybrid "
        "observability.",
        "A high F1 or AP does not by itself make a detector reliable in deployment; thresholds were set on a validation "
        "split whose prevalence differs from the test split.",
    ):
        a(f"- {s}")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="RAGTruth hallucination detection from runtime-quality signals (no LLM calls)")
    p.add_argument("--config", default=None)
    p.add_argument("--n-boot", type=int, default=None)
    args = p.parse_args(argv)
    config = load_config(args.config)
    setup_logging(config)
    res = run(config, n_boot=args.n_boot)
    print(f"run: {res['run_id']}\noutput: {res['output_dir']}\naudit passed: {res['audit']['passed']}")
    return 0 if res["audit"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
