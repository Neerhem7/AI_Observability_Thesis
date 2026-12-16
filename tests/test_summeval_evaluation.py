"""Tests for the SummEval evaluation framework (Milestone 6B).

Synthetic processed fixtures (written to a temporary directory only) exercise the code
paths. They are never used as dataset results. Tests marked ``real_data`` use the real
processed SummEval files and are skipped if those are absent. No network access.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import pearsonr, spearmanr

from src.config import get_dataset_config, load_config
from src.evaluation import TASK_METRICS
from src.evaluation.summeval import correlation as C
from src.evaluation.summeval import run as R
from src.evaluation.summeval.data import (
    ProcessedDataError,
    duplicate_groups,
    human_aggregates,
    load_processed,
    summary_table,
    text_format_flags,
)
from src.evaluation.summeval.metrics import (
    compute_scores,
    metric_specs,
    reference_indices,
    rouge_scores,
    source_overlap,
)
from src.evaluation.summeval.splits import assign, document_level_split, write_split
from src.schemas import (
    DatasetName,
    EvaluationResult,
    SummEvalAnnotation,
    SummEvalDocument,
    SummEvalSummaryEvaluation,
    SummEvalSummaryRecord,
)

DIMS = ("coherence", "consistency", "fluency", "relevance")


# ---------------------------------------------------------------------------
# Synthetic processed fixture
# ---------------------------------------------------------------------------
def _ann(group, pos, vals):
    return SummEvalAnnotation(annotator_group=group, annotator_position=pos, ratings=dict(zip(DIMS, vals)))


def make_record(doc, sys, summary, expert, crowd, line=1):
    return SummEvalSummaryRecord(
        record_id=f"{doc}::{sys}", document_id=doc, system_id=sys, summary=summary,
        source_partition="cnn_dailymail_test", raw_line_number=line,
        expert_annotations=[_ann("expert", i, v) for i, v in enumerate(expert)],
        crowd_annotations=[_ann("crowd", i, v) for i, v in enumerate(crowd)],
    )


WORDS = "the police said the man was arrested after a long chase through the city centre on friday night".split()


def build_fixture(n_docs=12, n_sys=4, seed=0):
    rng = np.random.default_rng(seed)
    docs, recs, line = [], [], 1
    for d in range(n_docs):
        did = f"dm-test-{d:03d}"
        text = " ".join(rng.choice(WORDS, 60))
        refs = [" ".join(rng.choice(WORDS, 12)) for _ in range(3)]
        docs.append(SummEvalDocument(document_id=did, source_partition="cnn_dailymail_test",
                                     news_source="dailymail", story_filepath=f"cnndm/dailymail/stories/{d}.story",
                                     text=text, text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                                     references=refs, num_summaries=n_sys))
        for s in range(n_sys):
            k = 4 + s * 3
            summary = " ".join(text.split()[:k]) if s % 2 == 0 else " ".join(rng.choice(WORDS, k))
            if d == 0 and s == 1:
                summary = recs[-1].summary  # duplicate of system 0's output for this document
            base = 1 + (s + d) % 5
            expert = [[int(np.clip(base + rng.integers(-1, 2), 1, 5)) for _ in DIMS] for _ in range(3)]
            crowd = [[int(np.clip(base + rng.integers(-1, 2), 1, 5)) for _ in DIMS] for _ in range(5)]
            recs.append(make_record(did, f"M{s}", summary, expert, crowd, line))
            line += 1
    return docs, recs


def write_processed(processed: Path, docs, recs):
    processed.mkdir(parents=True, exist_ok=True)
    (processed / "summeval_summaries.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in recs))
    (processed / "summeval_documents.jsonl").write_text("".join(d.model_dump_json() + "\n" for d in docs))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    (processed / "preprocessing_manifest.json").write_text(json.dumps({
        "annotations_sha256": "fixture", "created_at": "fixture", "validation_passed": True,
        "output_files_sha256": {f: sha(processed / f) for f in
                                ("summeval_summaries.jsonl", "summeval_documents.jsonl")}}))


@pytest.fixture
def eval_config(tmp_config, tmp_path):
    cfg = copy.deepcopy(tmp_config)
    docs, recs = build_fixture()
    write_processed(get_dataset_config(cfg, "summeval")["processed_dir"], docs, recs)
    cfg["evaluation"]["summeval"]["results_dir"] = str(tmp_path / "results" / "evaluation" / "summeval")
    cfg["evaluation"]["summeval"]["bootstrap"]["n_boot"] = 50
    return cfg


# ---------------------------------------------------------------------------
# Automatic metrics
# ---------------------------------------------------------------------------
def test_rouge_known_values_and_missing():
    same = rouge_scores("the cat sat on the mat", ["the cat sat on the mat"])
    assert all(same[t]["fmeasure"] == pytest.approx(1.0) for t in ("rouge1", "rouge2", "rougeL"))
    none = rouge_scores("alpha beta", ["gamma delta"])
    assert none["rouge1"]["fmeasure"] == 0.0
    assert rouge_scores("text", []) is None and rouge_scores("", ["ref"]) is None
    # tokenisation/case do not matter (rouge_score lower-cases and drops punctuation)
    a = rouge_scores("paul merson 's team .", ["Paul Merson's team."])
    assert a["rouge1"]["fmeasure"] == pytest.approx(1.0)


def test_equal_scores_tie_despite_float_noise():
    # F = 0.4 along two float paths: P=R=0.4 gives 0.4000000000000001 unrounded,
    # P=1/3, R=1/2 gives exactly 0.4. After rounding they must tie.
    a = rouge_scores("a b k l m", ["a b n o p"])["rouge1"]["fmeasure"]
    b = rouge_scores("a b k l m q", ["a b n o"])["rouge1"]["fmeasure"]
    assert a == b == 0.4
    r, _, _ = C.correlation([a, b, 0.1, 0.9], [1.0, 2.0, 0.0, 3.0], "spearman")
    assert r == pytest.approx(spearmanr([0.4, 0.4, 0.1, 0.9], [1, 2, 0, 3]).statistic)


def test_multi_reference_takes_best_reference_per_type():
    multi = rouge_scores("the cat sat", ["dogs bark loudly", "the cat sat"])
    assert multi["rouge1"]["fmeasure"] == pytest.approx(1.0)


def test_reference_selection_is_recorded_and_respected():
    assert reference_indices("orig", 11) == [0] and reference_indices("multi11", 11) == list(range(11))
    specs = metric_specs({"reference_sets": ["orig", "multi11"]})
    items = [{"record_id": "d::M0", "summary": "the cat sat", "references": ["dogs bark", "the cat sat"],
              "source": "the cat sat on a mat"}]
    rows, status = compute_scores(items, specs)
    r = rows[0]
    assert r["rouge1_f_orig"] == 0.0 and r["rouge1_f_multi11"] == pytest.approx(1.0)
    assert r["references_used"]["rouge1_f_orig"] == [0]
    assert r["references_used"]["rouge1_f_multi11"] == [0, 1]
    assert r["references_used"]["src_unigram_precision"] == "source"
    assert all(v == "computed" for v in status.values())


def test_source_overlap_values_and_missing_source():
    full = source_overlap("the cat sat", "yesterday the cat sat down")
    assert full["src_unigram_precision"] == 1.0 and full["src_novel_bigram_rate"] == 0.0
    novel = source_overlap("cat the", "the cat")
    assert novel["src_novel_bigram_rate"] == 1.0
    assert source_overlap("x", None) == {"src_unigram_precision": None, "src_novel_bigram_rate": None}


def test_metric_specs_document_measures_limitations_and_versions():
    for sp in metric_specs({}):
        assert sp.measures and sp.limitations and sp.implementation and sp.reference_set
        if sp.family == "rouge":
            assert "rouge-score 0.1.2" in sp.implementation
            assert "factual" in sp.limitations  # reference overlap is not factual correctness
    assert not any(sp.family == "bertscore" for sp in metric_specs({}))  # optional, off by default


def test_bertscore_optional_missing_dependency_keeps_nulls():
    specs = metric_specs({"reference_sets": ["orig"], "bertscore": {"enabled": True}})
    items = [{"record_id": "a", "summary": "x y", "references": ["x y"], "source": "x y"}]

    def missing(*a, **k):
        raise ImportError("No module named 'bert_score'")
    rows, status = compute_scores(items, specs, {}, missing)
    assert rows[0]["bertscore_f_orig"] is None
    assert status["bertscore_f_orig"].startswith("not computed")
    rows, status = compute_scores(items, specs, {}, lambda c, r, cfg: [0.5] * len(c))
    assert rows[0]["bertscore_f_orig"] == 0.5 and status["bertscore_f_orig"] == "computed"


# ---------------------------------------------------------------------------
# Human ratings: aggregation and expert/crowd separation
# ---------------------------------------------------------------------------
def test_human_aggregation_mean_median_n_and_missing():
    r = make_record("d", "M0", "s", [[1, 5, 5, 2], [2, 5, 4, 2], [4, 5, 5, 3]],
                    [[3, 3, 3, 3]] * 5)
    r.expert_annotations[2].ratings["relevance"] = None
    agg = human_aggregates(r)
    assert agg["expert_coherence_mean"] == pytest.approx(7 / 3) and agg["expert_coherence_median"] == 2
    assert agg["expert_relevance_mean"] == 2.0 and agg["expert_relevance_n"] == 2  # missing excluded
    assert agg["crowd_coherence_mean"] == 3.0 and agg["crowd_coherence_n"] == 5
    for a in r.expert_annotations:
        a.ratings["fluency"] = None
    assert human_aggregates(r)["expert_fluency_mean"] is None  # never imputed


def test_expert_and_crowd_stay_separate_and_individual_ratings_unchanged():
    docs, recs = build_fixture(2, 2)
    before = [r.model_dump_json() for r in recs]
    table = summary_table(recs, {d.document_id: d for d in docs})
    assert not any(k.startswith(("all_", "pooled_")) for k in table[0])
    r = recs[0]
    assert table[0]["expert_coherence_mean"] == pytest.approx(np.mean([a.ratings["coherence"] for a in r.expert_annotations]))
    assert table[0]["crowd_coherence_mean"] == pytest.approx(np.mean([a.ratings["coherence"] for a in r.crowd_annotations]))
    assert [x.model_dump_json() for x in recs] == before


def test_ratings_are_not_binarised(eval_config):
    out = R.run(eval_config, n_boot=0, is_real=False)
    table = pd.read_csv(out / "per_summary_scores.csv")
    vals = set(table["expert_coherence_mean"].round(6))
    assert len(vals) > 2  # continuous aggregate, no 0/1 label column
    assert not any("label" in c or "binary" in c for c in table.columns)


# ---------------------------------------------------------------------------
# Correlations
# ---------------------------------------------------------------------------
def test_correlations_match_scipy():
    rng = np.random.default_rng(3)
    x = rng.normal(size=50); y = x + rng.normal(size=50); y[::7] = np.round(y[::7])
    assert C.correlation(x, y, "pearson")[0] == pytest.approx(pearsonr(x, y).statistic)
    assert C.correlation(x, y, "spearman")[0] == pytest.approx(spearmanr(x, y).statistic)


def test_constant_and_missing_values():
    r, n, reason = C.correlation([1, 1, 1, 1], [1, 2, 3, 4], "pearson")
    assert r is None and reason == "constant input" and n == 4
    r, n, reason = C.correlation([1, None, 3, 4, 5], [2, 3, None, 5, 7], "spearman")
    assert n == 3 and r == pytest.approx(1.0)  # pairwise complete cases only
    res = C.correlate([1.0] * 8, list(range(8)), ["a"] * 4 + ["b"] * 4, ["s"] * 8, "summary", "pearson", 20)
    assert res["r"] is None and res["ci95"] is None and res["undefined_reason"] == "constant input"


def test_bootstrap_resamples_whole_documents():
    """If every summary of a document has the same (x, y), resampling documents must give
    exactly the same CI as bootstrapping one point per document with the same draws."""
    rng = np.random.default_rng(1)
    dx, dy = rng.normal(size=30), rng.normal(size=30)
    dy = dx + rng.normal(size=30)
    docs = [f"d{i:02d}" for i in range(30)]
    k = 5
    x = np.repeat(dx, k); y = np.repeat(dy, k); g = np.repeat(docs, k)
    grouped = C.correlate(list(x), list(y), list(g), ["s"] * len(x), "summary", "pearson", 200, 7)
    single = C.correlate(list(dx), list(dy), docs, ["s"] * 30, "summary", "pearson", 200, 7)
    assert grouped["r"] == pytest.approx(single["r"])
    assert grouped["ci95"] == pytest.approx(single["ci95"])
    assert grouped["n_docs"] == 30 and grouped["n"] == 150


def test_system_and_within_document_levels():
    docs = [f"d{i}" for i in range(6) for _ in range(4)]
    systems = [f"M{j}" for _ in range(6) for j in range(4)]
    x = [float(j + i * 0.1) for i in range(6) for j in range(4)]
    y = [float(j * 2) for _ in range(6) for j in range(4)]
    sysr = C.correlate(x, y, docs, systems, "system", "pearson", 0)
    assert sysr["r"] == pytest.approx(1.0) and sysr["n"] == 4
    wd = C.correlate(x, y, docs, systems, "within_document", "spearman", 50)
    assert wd["r"] == pytest.approx(1.0) and wd["n"] == 6
    y2 = list(y); y2[:4] = [1.0] * 4  # document d0 constant -> excluded, counted
    wd2 = C.correlate(x, y2, docs, systems, "within_document", "spearman", 0)
    assert wd2["n"] == 5 and wd2["n_docs_undefined"] == 1


def test_equal_system_means_tie_at_system_level():
    # Systems A and B have the same mean y (0.1+0.2+0.3)/3 vs 0.2 computed along
    # different float paths; Spearman must treat them as tied, like scipy on exact means.
    docs = ["d0", "d1", "d2"] * 4
    systems = ["A"] * 3 + ["B"] * 3 + ["C"] * 3 + ["D"] * 3
    y = [0.1, 0.2, 0.3, 0.2, 0.2, 0.2, 0.5, 0.5, 0.5, 0.9, 0.9, 0.9]
    x = [1.0] * 3 + [2.0] * 3 + [3.0] * 3 + [4.0] * 3
    r = C.correlate(x, y, docs, systems, "system", "spearman", 0)["r"]
    assert r == pytest.approx(spearmanr([1, 2, 3, 4], [0.2, 0.2, 0.5, 0.9]).statistic)


def test_bootstrap_is_reproducible_with_seed():
    rng = np.random.default_rng(0)
    x = list(rng.normal(size=40)); y = list(rng.normal(size=40)); g = [f"d{i // 4}" for i in range(40)]
    a = C.correlate(x, y, g, ["s"] * 40, "summary", "spearman", 100, 11)
    b = C.correlate(x, y, g, ["s"] * 40, "summary", "spearman", 100, 11)
    c = C.correlate(x, y, g, ["s"] * 40, "summary", "spearman", 100, 12)
    assert a == b and a["ci95"] != c["ci95"]


# ---------------------------------------------------------------------------
# Duplicates, text format
# ---------------------------------------------------------------------------
def test_duplicate_system_summaries_are_kept_and_flagged():
    docs, recs = build_fixture(2, 3)
    table = summary_table(recs, {d.document_id: d for d in docs})
    groups = duplicate_groups(recs)
    assert set(groups) == {"dm-test-000::M0", "dm-test-000::M1"}
    assert len(table) == len(recs)  # nothing deleted
    flags = {r["record_id"]: r["duplicate_first_copy"] for r in table}
    assert flags["dm-test-000::M0"] and not flags["dm-test-000::M1"]
    assert {r["system_id"] for r in table if r["duplicate_group"]} == {"M0", "M1"}  # identity kept


def test_text_format_flags():
    assert text_format_flags("paul merson 's team .") == {"lowercased": True, "tokenised": True}
    assert text_format_flags("He said 'fit' today.") == {"lowercased": False, "tokenised": False}


# ---------------------------------------------------------------------------
# Pipeline: schema compatibility, output integrity, reproducibility
# ---------------------------------------------------------------------------
def test_pipeline_outputs_schemas_and_integrity(eval_config):
    out = R.run(eval_config, is_real=False)
    for f in ("per_summary_scores.csv", "per_summary_evaluations.jsonl", "human_rating_stats.csv",
              "human_rating_aggregate_stats.csv", "human_rating_stats_by_system.csv", "per_system.csv",
              "per_document.csv", "correlations.csv", "correlations_sensitivity.csv",
              "evaluation_results_long.jsonl", "dataset_limitations.json", "evaluation_metadata.json",
              "evaluation_report.md", "output_manifest.json", "figures/human_rating_distributions.png",
              "figures/correlation_heatmap_summary_spearman.png"):
        assert (out / f).exists(), f
    evals = [SummEvalSummaryEvaluation.model_validate_json(l)
             for l in (out / "per_summary_evaluations.jsonl").read_text().splitlines()]
    assert len(evals) == 48 and evals[0].references_used["rouge1_f_orig"] == [0]
    ers = [EvaluationResult.model_validate_json(l) for l in (out / "evaluation_results_long.jsonl").read_text().splitlines()]
    assert ers and all(e.dataset_name == DatasetName.SUMMEVAL and e.metric_name in TASK_METRICS[DatasetName.SUMMEVAL]
                       for e in ers)
    man = json.loads((out / "output_manifest.json").read_text())["files_sha256"]
    for rel, h in man.items():
        assert hashlib.sha256((out / rel).read_bytes()).hexdigest() == h
    meta = json.loads((out / "evaluation_metadata.json").read_text())
    assert meta["data_kind"] == "test_fixture" and meta["versions"]["rouge-score"] == "0.1.2"
    corr = pd.read_csv(out / "correlations.csv")
    assert set(corr["level"]) == {"summary", "system", "within_document"}
    assert set(corr["method"]) == {"pearson", "spearman"} and set(corr["human_group"]) == {"expert", "crowd"}
    assert (corr["n_docs"] <= 12).all() and corr["ci_low"].notna().any()
    report = (out / "evaluation_report.md").read_text()
    assert "not a held-out evaluation" in report and "factual correctness" in report


def test_runs_never_overwrite_and_are_reproducible(eval_config):
    a = R.run(eval_config, is_real=False)
    b = R.run(eval_config, is_real=False)
    assert a != b and a.exists() and b.exists()
    for f in ("correlations.csv", "per_summary_scores.csv", "correlations_sensitivity.csv", "per_system.csv"):
        assert (a / f).read_bytes() == (b / f).read_bytes(), f
    with pytest.raises(FileExistsError):
        R.write_outputs({}, {}, {}, a, "x", eval_config)


def test_altered_processed_input_is_rejected(eval_config):
    p = get_dataset_config(eval_config, "summeval")["processed_dir"] / "summeval_summaries.jsonl"
    p.write_text(p.read_text().replace("M0", "M9", 1))
    with pytest.raises(ProcessedDataError, match="differ"):
        load_processed(p.parent)


def test_processed_records_load_with_6a_schemas(eval_config):
    data = load_processed(get_dataset_config(eval_config, "summeval")["processed_dir"])
    assert isinstance(data["records"][0], SummEvalSummaryRecord) and len(data["documents"]) == 12


# ---------------------------------------------------------------------------
# Document-level split utility
# ---------------------------------------------------------------------------
def test_document_level_split_is_reproducible_and_groups_documents(tmp_path):
    docs = [f"d{i:03d}" for i in range(100)]
    fr = {"train": 0.6, "validation": 0.2, "test": 0.2}
    s1 = document_level_split(docs, fr, 42)
    assert s1 == document_level_split(list(reversed(docs)), fr, 42)
    assert s1 != document_level_split(docs, fr, 43)
    assert {k: len(v) for k, v in s1.items()} == {"train": 60, "validation": 20, "test": 20}
    assert sorted(sum(s1.values(), [])) == docs  # disjoint and complete
    record_docs = [d for d in docs for _ in range(16)]
    parts = assign(record_docs, s1)
    for i in range(0, len(record_docs), 16):
        assert len(set(parts[i:i + 16])) == 1  # all summaries of a document together
    with pytest.raises(ValueError):
        document_level_split(docs, {"a": 0.5, "b": 0.4}, 1)
    write_split(tmp_path / "s.json", s1, 42, fr)
    saved = json.loads((tmp_path / "s.json").read_text())
    assert saved["seed"] == 42 and saved["unit"] == "document" and saved["document_ids"] == s1
    with pytest.raises(FileExistsError):
        write_split(tmp_path / "s.json", s1, 42, fr)


# ---------------------------------------------------------------------------
# Real processed dataset (skipped if not preprocessed)
# ---------------------------------------------------------------------------
REAL_DIR = get_dataset_config(load_config(), "summeval")["processed_dir"]
real_data = pytest.mark.skipif(not (REAL_DIR / "preprocessing_manifest.json").exists(),
                               reason="SummEval not preprocessed")


@real_data
def test_real_data_analysis_sanity():
    data = load_processed(REAL_DIR)
    s = R.eval_settings(load_config())
    s["n_boot"] = 0
    s["levels"] = ("summary",)
    res = R.run_analysis(data, s)
    table = res["table"]
    assert len(table) == 1600 and len({r["document_id"] for r in table}) == 100
    assert all(r["rouge1_f_multi11"] is not None for r in table)
    assert sum(1 for r in table if r["duplicate_group"] and not r["duplicate_first_copy"]) == 52
    assert sum(r["crowd_all_identical"] for r in table) == 807
    row = next(c for c in res["correlations"] if c["metric"] == "rouge1_f_multi11"
               and c["human_aggregate"] == "expert_relevance_mean" and c["method"] == "spearman")
    ref = spearmanr([r["rouge1_f_multi11"] for r in table], [r["expert_relevance_mean"] for r in table]).statistic
    assert row["r"] == pytest.approx(ref) and row["n"] == 1600 and row["n_docs"] == 100
