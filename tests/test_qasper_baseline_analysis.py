"""Final QASPER baseline analysis: cluster bootstrap, strict vs answered populations, official missing-prediction
convention, and (when the completed run is present) verification of the real records. Offline: sockets blocked,
OPENAI_API_KEY unset; nothing is written to the run or evaluation directories."""

from __future__ import annotations

import hashlib
import socket
from pathlib import Path

import pytest

from src.config import resolve_path
from src.evaluation import qasper_baseline_analysis as qa
from src.evaluation import qasper_official as official

RUN_ID = "qasper_baseline_20261216T180345Z_ce3a07"
RUN_DIR = resolve_path(f"results/experiments/qasper/baseline/{RUN_ID}")
EVAL_DIR = resolve_path(f"results/evaluations/qasper/baseline/{RUN_ID}")
needs_run = pytest.mark.skipif(not (RUN_DIR / "qa_records.jsonl").exists() or not (EVAL_DIR / "evaluation_records.jsonl").exists(),
                               reason="completed real run not present")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def refuse(*a, **k):
        raise AssertionError("network access attempted")
    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def _rows():
    # paper A: 3 high scores, paper B: 1 low score + 1 missing, paper C: 2 middling
    return [{"paper_id": "A", "v": 1.0}, {"paper_id": "A", "v": 1.0}, {"paper_id": "A", "v": 1.0},
            {"paper_id": "B", "v": 0.0}, {"paper_id": "B", "v": None},
            {"paper_id": "C", "v": 0.5}, {"paper_id": "C", "v": 0.5}]


def test_bootstrap_is_deterministic_with_seed_42():
    a = qa.cluster_bootstrap(_rows(), "v", replicates=2000)
    b = qa.cluster_bootstrap(_rows(), "v", replicates=2000)
    assert a == b and a["seed"] == 42 and a["unit"] == "paper" and a["replicates"] == 2000
    assert a["ci_low"] <= a["point_estimate"] <= a["ci_high"]


def test_missing_values_are_excluded_not_zero():
    b = qa.cluster_bootstrap(_rows(), "v", replicates=500)
    assert b["n_questions"] == 6 and abs(b["point_estimate"] - 4.0 / 6) < 1e-12
    strict = [{**r, "v": 0.0 if r["v"] is None else r["v"]} for r in _rows()]
    s = qa.cluster_bootstrap(strict, "v", replicates=500)
    assert s["n_questions"] == 7 and abs(s["point_estimate"] - 4.0 / 7) < 1e-12


def test_bootstrap_resamples_whole_papers():
    """With one value per paper but papers of very different size, every replicate mean must be a weighted mean
    of whole papers: the set of attainable replicate means is finite and known."""
    rows = [{"paper_id": "A", "v": 1.0}] * 4 + [{"paper_id": "B", "v": 0.0}]
    attainable = {(4 * k) / (4 * k + (2 - k)) for k in (0, 1, 2)}    # k = times paper A is drawn (of 2 draws)
    b = qa.cluster_bootstrap(rows, "v", replicates=300)
    assert b["ci_low"] in attainable and b["ci_high"] in attainable and b["n_papers"] == 2


def test_cluster_ci_is_wider_than_naive_for_clustered_data():
    rows = [{"paper_id": f"p{i}", "v": float(i % 2)} for i in range(10) for _ in range(8)]
    clus = qa.cluster_bootstrap(rows, "v", replicates=2000)
    lo, hi = qa.question_level_bootstrap([r["v"] for r in rows], replicates=2000)
    assert (clus["ci_high"] - clus["ci_low"]) > (hi - lo)


def test_official_evaluator_scores_a_missing_prediction_as_zero():
    gold = {"q1": [{"answer": "Yes", "evidence": ["e"], "type": "boolean"}],
            "q2": [{"answer": "BERT", "evidence": ["p"], "type": "extractive"}]}
    res = official.evaluate(gold, {"q2": {"answer": "BERT", "evidence": ["p"]}})
    assert res["Missing predictions"] == 1 and res["Answer F1"] == 0.5 and res["Evidence F1"] == 0.5


def test_official_gold_matches_reference_rules():
    q = {"question_id": "x", "answers": [
        {"annotation_id": "1", "unanswerable": True, "extractive_spans": [], "free_form_answer": None, "yes_no": None, "evidence": []},
        {"annotation_id": "2", "unanswerable": False, "extractive_spans": ["a", "b"], "free_form_answer": None, "yes_no": None,
         "evidence": ["  some   text "]},
        {"annotation_id": "3", "unanswerable": False, "extractive_spans": [], "free_form_answer": "", "yes_no": False, "evidence": []}]}
    g = qa.official_gold([q])["x"]
    assert [r["answer"] for r in g] == ["Unanswerable", "a, b", "No"] and g[1]["evidence"] == ["some text"]


@needs_run
def test_real_run_verification_passes_and_is_read_only():
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for d in (RUN_DIR, EVAL_DIR) for p in d.iterdir()}
    res = qa.analyse(RUN_ID)
    after = {p: hashlib.sha256(p.read_bytes()).hexdigest() for d in (RUN_DIR, EVAL_DIR) for p in d.iterdir()}
    assert before == after
    failed = [c for c in res["checks"] if not c["passed"]]
    assert not failed, failed
    pe = res["point_estimates"]
    assert round(pe["answer_f1_answered"], 3) == 0.333 and round(pe["answer_f1_strict"], 3) == 0.329
    assert round(pe["evidence_f1_answered"], 3) == 0.565 and round(pe["evidence_f1_strict"], 3) == 0.557
    rows = res["per_question"]
    assert len(rows) == 78 and sum(r["strict_score_imputed_zero"] for r in rows) == 1
    miss = [r for r in rows if r["answer_f1_answered"] is None]
    assert len(miss) == 1 and miss[0]["generation_status"] == "error" and miss[0]["answer_f1_strict"] == 0.0
    for pop in ("answered", "strict"):
        for m in ("answer_f1", "evidence_f1"):
            b = res["bootstrap"][pop][m]
            assert b["unit"] == "paper" and b["seed"] == 42 and b["replicates"] >= 2000 and b["n_papers"] == 20
            assert b["ci_low"] < b["point_estimate"] < b["ci_high"]
    assert all(c["classification"].startswith("verbatim") for c in res["quote_not_found_candidates"])
    assert res["operational"]["json_valid"] == 77 and res["operational"]["not_answerable_claims"] == 8
    assert abs(res["operational"]["cost_usd_ledger"] - 0.87634) < 1e-6 and res["api_calls_made"] == 0


@needs_run
def test_outputs_keep_missing_values_empty(tmp_path):
    res = qa.analyse(RUN_ID)
    paths = qa.write_outputs(res, tmp_path)
    per_q = Path(paths[2]).read_text().splitlines()
    err = [l for l in per_q if ",error," in l]
    assert len(err) == 1 and ",,,0.0,0.0,True," in err[0]
