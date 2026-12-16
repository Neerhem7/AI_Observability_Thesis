"""Final statistical analysis of the completed real QASPER baseline run (read-only; no API calls).

* Re-scores every question independently with the vendored official evaluator (``qasper_official``):
  gold references are rebuilt from the processed QASPER questions with the official
  ``get_answers_and_evidence``; predictions come from the evaluation records. The aggregate is computed by the
  official ``evaluate`` (a missing prediction counts 0 for Answer-F1 and Evidence-F1 and stays in the mean).
* Checks the per-question scores stored by the project's evaluator against that re-scoring.
* Paper-level cluster bootstrap (percentile CIs, seed 42) for two populations:
  ``answered_77`` (the HTTP 503 question has no score and is excluded) and ``strict_78`` (it is scored 0,
  the official evaluator's convention for a missing prediction).
* Re-checks operational telemetry, cost, JSON validity and the "quote not found in paper" candidates
  (searched in the title + abstract + full text + captions that the model was given).

Gold answers/evidence are used here only for offline scoring, never as runtime features.

    python -m src.evaluation.qasper_baseline_analysis --run-id qasper_baseline_20261216T180345Z_ce3a07
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import statistics
from pathlib import Path
from typing import Any

from src.config import resolve_path
from src.evaluation import qasper_official as official

ANALYSIS_VERSION = "qasper-baseline-analysis-v1"
SEED = 42
REPLICATES = 10_000
PRICE_IN, PRICE_OUT = 2.00, 10.00          # USD / 1M tokens, as approved for the run (verified 2026-12-16)
TOL = 1e-9


def _jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _search_norm(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-")
    return norm_ws(s).lower()


# ------------------------------------------------------------------------------------------------ re-scoring
def official_gold(questions: list[dict[str, Any]], normalise_whitespace: bool = True) -> dict[str, list[dict]]:
    """Official reference construction (``get_answers_and_evidence``, text_evidence_only=False). The project
    evaluator also whitespace-normalises gold evidence strings (documented adaptation); flag to compare."""
    data = {"_": {"qas": [{"question_id": q["question_id"], "answers": [{"answer": a} for a in q["answers"]]}
                          for q in questions]}}
    gold = official.get_answers_and_evidence(data, text_evidence_only=False)
    if normalise_whitespace:
        for refs in gold.values():
            for r in refs:
                r["evidence"] = [norm_ws(e) for e in r["evidence"]]
    return gold


def predicted_from_records(eval_records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Predictions for the official evaluator. Only questions with a model response are included: a question
    without one is *missing*, exactly as the official evaluator expects."""
    pred = {}
    for r in eval_records:
        if r["prediction_for_scoring"] is None:
            continue
        seen, ev = set(), []
        for it in (r.get("evidence") or {}).get("predicted_items", []):
            s = norm_ws(it["mapped_to"] if it.get("mapped_to") is not None else it["quote"])
            if s and s not in seen:
                seen.add(s)
                ev.append(s)
        pred[r["question_id"]] = {"answer": r["prediction_for_scoring"], "evidence": ev}
    return pred


def per_question_scores(gold: dict, pred: dict) -> dict[str, dict[str, float | None]]:
    out = {}
    for qid, refs in gold.items():
        if qid not in pred:
            out[qid] = {"answer_f1": None, "evidence_f1": None}
            continue
        out[qid] = {"answer_f1": max(float(official.token_f1_score(pred[qid]["answer"], r["answer"])) for r in refs),
                    "evidence_f1": max(float(official.paragraph_f1_score(pred[qid]["evidence"], r["evidence"]))
                                       for r in refs)}
    return out


# ------------------------------------------------------------------------------------------------ bootstrap
def cluster_bootstrap(rows: list[dict[str, Any]], key: str, replicates: int = REPLICATES, seed: int = SEED,
                      alpha: float = 0.05) -> dict[str, Any]:
    """Percentile CI of the question-level mean of ``key``. Unit = paper: papers are drawn with replacement
    (as many as there are papers) and every row of a drawn paper enters the replicate. Rows whose value is None
    are not part of the population (they are not zeros). Statistic = mean over all rows in the replicate."""
    by_paper: dict[str, list[float]] = {}
    for r in rows:
        if r[key] is not None:
            by_paper.setdefault(r["paper_id"], []).append(float(r[key]))
    papers = sorted(by_paper)
    sums = {p: sum(v) for p, v in by_paper.items()}
    counts = {p: len(v) for p, v in by_paper.items()}
    n_q = sum(counts.values())
    point = sum(sums.values()) / n_q
    rng = random.Random(seed)
    stats = []
    for _ in range(replicates):
        draw = [papers[rng.randrange(len(papers))] for _ in papers]
        stats.append(sum(sums[p] for p in draw) / sum(counts[p] for p in draw))
    stats.sort()
    lo_i, hi_i = int((alpha / 2) * replicates), int((1 - alpha / 2) * replicates) - 1
    return {"metric": key, "n_questions": n_q, "n_papers": len(papers), "point_estimate": point,
            "ci_low": stats[lo_i], "ci_high": stats[hi_i], "ci_level": 1 - alpha,
            "bootstrap_se": statistics.pstdev(stats), "bootstrap_mean": statistics.fmean(stats),
            "replicates": replicates, "seed": seed, "unit": "paper", "method": "percentile"}


def question_level_bootstrap(values: list[float], replicates: int = REPLICATES, seed: int = SEED) -> tuple[float, float]:
    """For comparison only (ignores paper clustering)."""
    rng = random.Random(seed)
    n = len(values)
    s = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(replicates))
    return s[int(0.025 * replicates)], s[int(0.975 * replicates) - 1]


# ------------------------------------------------------------------------------------------------ analysis
def _pct(values: list[float], q: float) -> float:
    """The run summary's percentile rule (nearest rank on (n-1)), reused so figures are comparable."""
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def analyse(run_id: str, root: Path | None = None) -> dict[str, Any]:
    root = root or resolve_path(".")
    run_dir = root / "results/experiments/qasper/baseline" / run_id
    eval_dir = root / "results/evaluations/qasper/baseline" / run_id
    qfile = root / "data/processed/qasper/pilot/qasper_validation_questions.jsonl"
    pfile = root / "data/processed/qasper/pilot/qasper_validation_papers.jsonl"
    inputs = {p.relative_to(root).as_posix(): _sha(p) for p in sorted(run_dir.iterdir()) if p.is_file()}
    inputs.update({p.relative_to(root).as_posix(): _sha(p) for p in sorted(eval_dir.iterdir()) if p.is_file()})
    inputs.update({qfile.relative_to(root).as_posix(): _sha(qfile), pfile.relative_to(root).as_posix(): _sha(pfile)})

    qa = _jsonl(run_dir / "qa_records.jsonl")
    ev = _jsonl(eval_dir / "evaluation_records.jsonl")
    ledger = _jsonl(run_dir / "attempt_ledger.jsonl")
    meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    budget = json.loads((run_dir / "budget_summary.json").read_text(encoding="utf-8"))
    ev_summary = json.loads((eval_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
    evid_summary = json.loads((eval_dir / "evidence_evaluation_summary.json").read_text(encoding="utf-8"))
    planned = meta["config_snapshot"]["selected_question_ids"]
    questions = {q["question_id"]: q for q in _jsonl(qfile)}
    papers = {p["paper_id"]: p for p in _jsonl(pfile)}
    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: Any = None) -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail})

    # ---- record integrity
    qa_ids, ev_ids = [r["question_id"] for r in qa], [r["question_id"] for r in ev]
    check("78 planned question ids, unique", len(planned) == 78 == len(set(planned)))
    check("qa_records: one per planned question, no extras", sorted(qa_ids) == sorted(planned), len(qa_ids))
    check("evaluation_records: one per planned question, no extras", sorted(ev_ids) == sorted(planned), len(ev_ids))
    check("all planned questions in the validation split",
          all(questions[q]["split"] == "validation" for q in planned))
    check("no mock records", all(r["is_mock"] is False for r in qa + ev))
    check("20 papers", len({questions[q]["paper_id"] for q in planned}) == 20)
    status = {r["question_id"]: r["execution_status"] for r in qa}
    failed = [q for q, s in status.items() if s != "success"]
    check("77 successful generations, 1 failure", list(status.values()).count("success") == 77 and len(failed) == 1,
          failed)
    f = next(r for r in qa if r["question_id"] in failed)
    fo = f["operational_signals"]
    check("the failure is HTTP 503 server_error, 1 attempt, no response text, no usage",
          fo["extra"]["http_status"] == 503 and fo["error_type"] == "server_error" and fo["attempts"] == 1
          and f["raw_model_response"] in (None, "") and fo["input_tokens"] is None and fo["output_tokens"] is None,
          {"question_id": failed[0], "error": fo["error_message"]})
    fe = next(r for r in ev if r["question_id"] in failed)
    check("the 503 question is not scored by the project evaluator (skipped_no_response, scores null, not "
          "format-invalid)", fe["signals"]["evaluation_status"] == "skipped_no_response"
          and fe["signals"]["answer_f1"] is None and fe["generation_format_valid"] is None)

    # ---- independent re-scoring with the official evaluator
    gold = official_gold([questions[q] for q in planned])
    pred = predicted_from_records(ev)
    pq = per_question_scores(gold, pred)
    mism = []
    for r in ev:
        s = r["signals"]
        for k in ("answer_f1", "evidence_f1"):
            a, b = pq[r["question_id"]][k], s[k]
            if (a is None) != (b is None) or (a is not None and abs(a - b) > TOL):
                mism.append((r["question_id"], k, a, b))
    check("per-question Answer-F1 and Evidence-F1 match an independent official re-scoring", not mism, mism[:5])
    off_strict = official.evaluate(gold, pred)
    off_77 = official.evaluate({q: gold[q] for q in gold if q in pred}, pred)
    check("official evaluate() counts exactly 1 missing prediction", off_strict["Missing predictions"] == 1)
    raw_gold_strict = official.evaluate(official_gold([questions[q] for q in planned], False), pred)

    rows = []
    for q in planned:
        s = pq[q]
        rows.append({"question_id": q, "paper_id": questions[q]["paper_id"], "generation_status": status[q],
                     "answer_f1_answered": s["answer_f1"], "evidence_f1_answered": s["evidence_f1"],
                     "answer_f1_strict": 0.0 if s["answer_f1"] is None else s["answer_f1"],
                     "evidence_f1_strict": 0.0 if s["evidence_f1"] is None else s["evidence_f1"],
                     "strict_score_imputed_zero": s["answer_f1"] is None,
                     "answer_type": next(r for r in ev if r["question_id"] == q)["signals"]["answer_type"]})
    mean = lambda k: statistics.fmean(r[k] for r in rows if r[k] is not None)            # noqa: E731
    pts = {"answer_f1_answered": mean("answer_f1_answered"), "evidence_f1_answered": mean("evidence_f1_answered"),
           "answer_f1_strict": mean("answer_f1_strict"), "evidence_f1_strict": mean("evidence_f1_strict")}
    check("re-scored means equal the official evaluate() aggregates",
          abs(pts["answer_f1_strict"] - off_strict["Answer F1"]) < TOL
          and abs(pts["evidence_f1_strict"] - off_strict["Evidence F1"]) < TOL
          and abs(pts["answer_f1_answered"] - off_77["Answer F1"]) < TOL
          and abs(pts["evidence_f1_answered"] - off_77["Evidence F1"]) < TOL)
    check("77-question means equal evaluation_summary.json",
          abs(pts["answer_f1_answered"] - ev_summary["answer_per_question_best_reference"]["f1_best_reference"]["mean"]) < 5e-5
          and abs(pts["evidence_f1_answered"] - evid_summary["evidence_f1_all_evaluated"]["mean"]) < 5e-5)
    check("strict mean = answered sum / 78 (the 503 contributes exactly 0)",
          abs(pts["answer_f1_strict"] - sum(r["answer_f1_strict"] for r in rows) / 78) < TOL
          and abs(pts["answer_f1_strict"] * 78 - pts["answer_f1_answered"] * 77) < 1e-9)

    boot = {pop: {m: cluster_bootstrap(rows, f"{m}_{pop}") for m in ("answer_f1", "evidence_f1")}
            for pop in ("answered", "strict")}
    qlevel = {m: question_level_bootstrap([r[f"{m}_answered"] for r in rows if r[f"{m}_answered"] is not None])
              for m in ("answer_f1", "evidence_f1")}

    # ---- precision / recall / yes-no from per-question signals (answered only)
    sig = [r["signals"] for r in ev if r["signals"]["evaluation_status"] == "evaluated"]
    m = lambda k, rs=sig: statistics.fmean(s[k] for s in rs if s[k] is not None)          # noqa: E731
    yn = [s for s in sig if s["answer_type"] == "yes_no"]
    yna = [s["yes_no_agreement"] for s in sig if s["yes_no_agreement"] is not None]
    quality = {"answer_precision": m("answer_precision"), "answer_recall": m("answer_recall"),
               "answer_exact_match": statistics.fmean(1.0 if s["answer_exact_match"] else 0.0 for s in sig),
               "yes_no_questions": len(yn), "yes_no_precision": m("answer_precision", yn),
               "yes_no_recall": m("answer_recall", yn), "yes_no_answer_f1": m("answer_f1", yn),
               "yes_no_polarity_agreement": {"n": len(yna), "agreement": statistics.fmean(yna) if yna else None},
               "evidence_precision": m("evidence_precision"), "evidence_recall": m("evidence_recall"),
               "evidence_match_status": {k: sum(1 for s in sig if s["evidence_match_status"] == k)
                                         for k in sorted({s["evidence_match_status"] for s in sig}, key=str)},
               "answer_f1_by_type": {t: {"n": len([s for s in sig if s["answer_type"] == t]),
                                         "answer_f1": m("answer_f1", [s for s in sig if s["answer_type"] == t])}
                                     for t in sorted({s["answer_type"] for s in sig})}}
    check("precision/recall means equal evaluation_summary.json",
          abs(quality["answer_precision"] - ev_summary["answer_per_question_best_reference"]["precision"]["mean"]) < 5e-5
          and abs(quality["answer_recall"] - ev_summary["answer_per_question_best_reference"]["recall"]["mean"]) < 5e-5)

    # ---- "quote not found" candidates: search everything the model was shown
    candidates = []
    for r in ev:
        for it in (r.get("evidence") or {}).get("predicted_items", []):
            if it["location"] != "not_found_in_paper":
                continue
            p = papers[r["paper_id"]]
            q = _search_norm(it["quote"])
            where = {"title": q in _search_norm(p["title"] or ""), "abstract": q in _search_norm(p["abstract"] or ""),
                     "full_text": q in _search_norm(" ".join(pp for s in p["full_text"] or [] for pp in s.get("paragraphs", []))),
                     "captions": q in _search_norm(" ".join(f.get("caption") or "" for f in p["figures_and_tables"] or []))}
            candidates.append({"question_id": r["question_id"], "paper_id": r["paper_id"],
                               "quote_excerpt": " ".join(it["quote"].split()[:8]) + " …",
                               "found_verbatim_in": [k for k, v in where.items() if v],
                               "classification": "verbatim quote from the abstract (not fabricated)" if where["abstract"]
                               else ("verbatim elsewhere in the given context" if any(where.values())
                                     else "not found in the given context")})
    n_quotes = sum(len((r.get("evidence") or {}).get("predicted_items", [])) for r in ev)

    # ---- operational
    ok = [r for r in qa if r["execution_status"] == "success"]
    o = lambda k: [r["operational_signals"][k] for r in ok]                               # noqa: E731
    lat = o("latency_ms")
    outt, inn = o("output_tokens"), o("input_tokens")
    settled = {e["question_id"]: e for e in ledger if e["event"] == "settled"}
    intents = [e for e in ledger if e["event"] == "intent"]
    recomputed_cost = sum((a * PRICE_IN + b * PRICE_OUT) / 1e6 for a, b in zip(inn, outt))
    ledger_cost = sum(e["charge_usd"] or 0.0 for e in settled.values())
    operational = {
        "provider_calls": budget["provider_calls_this_session"], "intents": len(intents), "settlements": len(settled),
        "successful": len(ok), "failed": len(qa) - len(ok), "retries": sum(r["operational_signals"]["attempts"] - 1 for r in qa),
        "latency_ms": {"n": len(lat), "median": statistics.median(lat), "p95": _pct(lat, 0.95), "max": max(lat),
                       "mean": statistics.fmean(lat)},
        "output_tokens": {"n": len(outt), "median": statistics.median(outt), "p95": _pct(outt, 0.95), "max": max(outt),
                          "total": sum(outt)},
        "input_tokens": {"median": statistics.median(inn), "max": max(inn), "total": sum(inn)},
        "finish_reasons": {k: sum(1 for r in ok if r["operational_signals"]["extra"].get("finish_reason") == k)
                           for k in {r["operational_signals"]["extra"].get("finish_reason") for r in ok}},
        "json_valid": sum(1 for r in ok if r["quality_signals"]["response_format_valid"]),
        "not_answerable_claims": sum(1 for r in ok if r["quality_signals"]["answerability_claim"] == "not_answerable"),
        "cost_usd_ledger": ledger_cost, "cost_usd_recomputed_from_usage": recomputed_cost,
        "cost_usd_budget_summary": budget["usage_cost_usd"], "uncertain": budget["uncertain"],
        "stop_reason": budget["stop_reason"]}
    check("1 intent and 1 settlement per question; calls = 78; no retries",
          len(intents) == 78 and len(settled) == 78 and operational["provider_calls"] == 78 and operational["retries"] == 0)
    check("ledger tokens equal qa_records tokens",
          all(settled[r["question_id"]].get("input_tokens") == r["operational_signals"]["input_tokens"]
              and settled[r["question_id"]].get("output_tokens") == r["operational_signals"]["output_tokens"] for r in ok))
    check("cost: ledger = recomputed from usage x price = budget summary",
          abs(ledger_cost - recomputed_cost) < 1e-6 and abs(ledger_cost - budget["usage_cost_usd"]) < 1e-6,
          round(ledger_cost, 6))
    check("503 settled with charge 0.0 and status failed_http_error",
          settled[failed[0]]["status"] == "failed_http_error" and settled[failed[0]]["charge_usd"] == 0.0)

    return {"analysis_version": ANALYSIS_VERSION, "run_id": run_id, "api_calls_made": 0, "inputs_sha256": inputs,
            "dataset": {"name": "QASPER", "revision": meta.get("config_snapshot", {}).get("source_revision")
                        or json.loads((eval_dir / "evaluation_metadata.json").read_text())["papers_input"]["source_revision"],
                        "split": "validation", "questions": 78, "papers": 20},
            "model": {"model": meta["model"].get("model_name") or meta["model"].get("model"),
                      "max_output_tokens": meta["model"]["max_output_tokens"], "temperature": meta["model"]["temperature"]},
            "point_estimates": pts,
            "official_evaluate": {"strict_78": off_strict, "answered_77": off_77,
                                  "strict_78_without_gold_whitespace_normalisation": raw_gold_strict},
            "bootstrap": boot, "question_level_bootstrap_for_comparison_answered_77": qlevel,
            "quality": quality, "operational": operational,
            "quote_not_found_candidates": candidates, "predicted_quotes_total": n_quotes,
            "per_question": rows, "checks": checks, "all_checks_passed": all(c["passed"] for c in checks)}


def write_outputs(res: dict[str, Any], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    j = out_dir / "real_baseline_bootstrap.json"
    j.write_text(json.dumps({k: v for k, v in res.items() if k != "per_question"}, indent=2, default=str) + "\n",
                 encoding="utf-8")
    c = out_dir / "real_baseline_bootstrap_ci.csv"
    with c.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["population", "metric", "n_questions", "n_papers", "point_estimate", "ci95_low", "ci95_high",
                    "bootstrap_se", "replicates", "seed", "unit", "method"])
        for pop, label in (("answered", "answered_77"), ("strict", "strict_78")):
            for m, b in res["bootstrap"][pop].items():
                w.writerow([label, m, b["n_questions"], b["n_papers"], f"{b['point_estimate']:.6f}", f"{b['ci_low']:.6f}",
                            f"{b['ci_high']:.6f}", f"{b['bootstrap_se']:.6f}", b["replicates"], b["seed"], b["unit"], b["method"]])
    q = out_dir / "real_baseline_per_question_scores.csv"
    with q.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res["per_question"][0]))
        w.writeheader()
        for r in res["per_question"]:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})          # missing stays empty, not 0
    return [j, c, q]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-dir", default="results/experiment_design/qasper")
    a = ap.parse_args(argv)
    res = analyse(a.run_id)
    for p in write_outputs(res, resolve_path(a.out_dir)):
        print(p)
    for c in res["checks"]:
        print(("PASS " if c["passed"] else "FAIL ") + c["check"])
    return 0 if res["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
