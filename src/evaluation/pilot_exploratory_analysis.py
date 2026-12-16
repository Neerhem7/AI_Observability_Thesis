"""Exploratory analysis of the real hybrid pilot and the QASPER baseline (read-only; no API calls).

Purpose: give RQ2/RQ3 *exploratory* empirical evidence from data already collected. It does NOT replace
the powered comparison the protocol requires; every result is labelled exploratory.

Pre-specified design (fixed before looking at results):
  A. Pilot, descriptive: for each operational feature, hallucinated vs not-hallucinated medians and
     univariate ROC-AUC (Summary task; pooled task-stratified), bootstrap CI (2,000 reps, seed 42).
  B. Pilot, exploratory detection on the Summary task (60 responses, 14 positives; QA has 2 and Data2txt 0
     positives, so they are not modelled): quality-only, operational-only and hybrid logistic regression,
     fixed hyper-parameters (L2, C=0.1, class_weight='balanced', standardisation fitted in-fold),
     repeated stratified 5-fold cross-validation (20 repeats, seeds 0..19); out-of-fold AP and ROC-AUC
     averaged over repeats; 95% bootstrap CI over responses (2,000 reps, seed 42) and paired differences.
     Each source has one response, so response-level resampling = source-level resampling.
  C. QASPER: Spearman correlation of operational signals with per-question Answer-F1 / Evidence-F1
     (answered n=77), paper-level cluster bootstrap CI (2,000 reps, seed 42).
Labels are read from the locked human records only to evaluate; they never enter a feature matrix
(build_matrix rejects any extra key). AI proposals are not read.
"""
from __future__ import annotations

import csv
import json
import random
import statistics as st
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from src.experiments.hybrid.features import build_matrix
from src.experiments.hybrid.telemetry import OperationalTelemetry

PILOT = "results/experiments/hybrid/real/hybrid_real_pilot_20261215T234144Z_61163c/"
ANN = "results/annotation/hybrid_real_pilot_20261215T234144Z_61163c/"
OP_DESCRIBE = ["op_end_to_end_latency_ms", "op_input_tokens", "op_output_tokens",
               "op_output_input_token_ratio", "op_output_tokens_per_second"]
SEED, BOOT, REPEATS, C = 42, 2000, 20, 0.1


def _jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def load_pilot(root: Path):
    tel = {d["request_id"]: d for d in _jsonl(root / PILOT / "telemetry.jsonl")}
    resp = {d["request_id"]: d for d in _jsonl(root / PILOT / "responses.jsonl")}
    reqs = {d["request_id"]: d for d in _jsonl(root / PILOT / "requests.jsonl")}
    need = {r["source_id"] for r in reqs.values()}
    src = {}
    for d in _jsonl(root / "data/processed/ragtruth/ragtruth_sources.jsonl"):
        if d["source_id"] in need:
            src[d["source_id"]] = d
    amap = {d["annotation_id"]: d["request_id"] for d in _jsonl(root / ANN / "annotation_id_map.jsonl")}
    label = {amap[d["annotation_id"]]: int(d["annotation"]["decision"] == "hallucinated")
             for d in _jsonl(root / ANN / "human/primary.jsonl")}
    rows, y, meta = {}, {}, {}
    for rid, rq in reqs.items():
        task = tel[rid]["task_type"]
        rows.setdefault(task, []).append({
            "source": src[rq["source_id"]], "response_text": resp[rid]["response_text"],
            "telemetry": OperationalTelemetry(**tel[rid]["telemetry"]),
            "max_output_tokens": rq["parameters_sent"]["max_output_tokens"], "partition": rq["pilot_partition"]})
        y.setdefault(task, []).append(label[rid])
        meta.setdefault(task, []).append(rid)
    return rows, y, meta


def boot_auc(x, y, reps=BOOT, seed=SEED):
    x, y = np.asarray(x, float), np.asarray(y)
    rng = np.random.default_rng(seed); n = len(y); vals = []
    for _ in range(reps):
        i = rng.integers(0, n, n)
        if y[i].min() == y[i].max():
            continue
        vals.append(roc_auc_score(y[i], x[i]))
    return roc_auc_score(y, x), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def describe(rows, y):
    out = {}
    for task in sorted(rows):
        X, _ = build_matrix(rows[task], task, "operational_only")
        yy = np.array(y[task])
        out[task] = {"n": len(yy), "positives": int(yy.sum()), "features": {}}
        for f in OP_DESCRIBE:
            v = X[f].astype(float).to_numpy()
            d = {"median_hallucinated": float(np.median(v[yy == 1])) if yy.sum() else None,
                 "median_not": float(np.median(v[yy == 0]))}
            if 0 < yy.sum() < len(yy) and yy.sum() >= 5:
                a, lo, hi = boot_auc(v, yy)
                d.update({"auc": a, "ci": [lo, hi]})
            out[task]["features"][f] = d
    return out


def oof_scores(X, y, seed):
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=5000))
    s = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        pipe.fit(X[tr], y[tr]); s[te] = pipe.predict_proba(X[te])[:, 1]
    return s


def detection(rows, y, task="Summary"):
    yy = np.array(y[task]); fam = {}
    for f in ("quality_only", "operational_only", "hybrid"):
        X, _ = build_matrix(rows[task], task, f)
        X = X.astype(float)
        X = X.loc[:, X.notna().any() & (X.nunique(dropna=True) > 1)]   # drop all-null / constant columns
        fam[f] = (X.to_numpy(), list(X.columns))
    reps = {f: [oof_scores(fam[f][0], yy, s) for s in range(REPEATS)] for f in fam}
    mean_score = {f: np.mean(reps[f], axis=0) for f in fam}
    res = {"task": task, "n": len(yy), "positives": int(yy.sum()), "prevalence": float(yy.mean()),
           "n_features": {f: len(fam[f][1]) for f in fam}, "families": {}, "paired": {}}
    for f in fam:
        aps = [average_precision_score(yy, s) for s in reps[f]]
        aucs = [roc_auc_score(yy, s) for s in reps[f]]
        res["families"][f] = {"ap_mean_over_repeats": float(np.mean(aps)), "ap_sd": float(np.std(aps)),
                              "auc_mean_over_repeats": float(np.mean(aucs)), "auc_sd": float(np.std(aucs))}
    rng = np.random.default_rng(SEED); n = len(yy)
    boots = {f: [] for f in fam}; diffs = {"hybrid_minus_quality": [], "hybrid_minus_operational": [],
                                         "quality_minus_operational": []}
    for _ in range(BOOT):
        i = rng.integers(0, n, n)
        if yy[i].min() == yy[i].max():
            continue
        ap = {f: average_precision_score(yy[i], mean_score[f][i]) for f in fam}
        for f in fam:
            boots[f].append(ap[f])
        diffs["hybrid_minus_quality"].append(ap["hybrid"] - ap["quality_only"])
        diffs["hybrid_minus_operational"].append(ap["hybrid"] - ap["operational_only"])
        diffs["quality_minus_operational"].append(ap["quality_only"] - ap["operational_only"])
    for f in fam:
        res["families"][f]["ap_of_mean_score"] = float(average_precision_score(yy, mean_score[f]))
        res["families"][f]["ap_ci"] = [float(np.percentile(boots[f], 2.5)), float(np.percentile(boots[f], 97.5))]
    for k, v in diffs.items():
        res["paired"][k] = {"mean": float(np.mean(v)), "ci": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
    return res


def qasper_assoc(root: Path, per_question_csv: Path):
    recs = {d["question_id"]: d for d in _jsonl(root / "results/experiments/qasper/baseline/"
                                                  "qasper_baseline_20261216T180345Z_ce3a07/qa_records.jsonl")}
    rows = [r for r in csv.DictReader(open(per_question_csv)) if r["answer_f1_answered"] != ""]
    sig = {"latency_ms": lambda o: o["latency_ms"], "output_tokens": lambda o: o["output_tokens"],
           "input_tokens": lambda o: o["input_tokens"]}
    from scipy.stats import spearmanr
    papers = sorted({r["paper_id"] for r in rows}); byp = {p: [r for r in rows if r["paper_id"] == p] for p in papers}
    out = {}
    for s, g in sig.items():
        for m in ("answer_f1_answered", "evidence_f1_answered"):
            x = [g(recs[r["question_id"]]["operational_signals"]) for r in rows]
            yv = [float(r[m]) for r in rows]
            rho = spearmanr(x, yv).statistic
            rng = random.Random(SEED); bs = []
            for _ in range(BOOT):
                draw = [r for _ in papers for r in byp[papers[rng.randrange(len(papers))]]]
                xs = [g(recs[r["question_id"]]["operational_signals"]) for r in draw]
                ys = [float(r[m]) for r in draw]
                if len(set(xs)) > 1 and len(set(ys)) > 1:
                    bs.append(spearmanr(xs, ys).statistic)
            out[f"{s}~{m}"] = {"rho": float(rho), "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                               "n": len(rows)}
    na = [recs[r["question_id"]]["quality_signals"]["answerability_claim"] == "not_answerable" for r in rows]
    toks = [recs[r["question_id"]]["operational_signals"]["output_tokens"] for r in rows]
    out["output_tokens_median_not_answerable_claim"] = float(st.median([t for t, a in zip(toks, na) if a]))
    out["output_tokens_median_answerable_claim"] = float(st.median([t for t, a in zip(toks, na) if not a]))
    return out


def main():
    root = Path(".")
    rows, y, _ = load_pilot(root)
    res = {"analysis": "pilot-exploratory-v1", "api_calls_made": 0, "design": __doc__.split("Pre-specified")[1].strip(),
           "descriptive": describe(rows, y), "detection_summary_task": detection(rows, y, "Summary")}
    pq = root / "results/experiment_design/qasper/real_baseline_per_question_scores.csv"
    if pq.exists():
        res["qasper_operational_quality"] = qasper_assoc(root, pq)
    out = root / "results/experiment_design/hybrid/pilot_exploratory_analysis.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
