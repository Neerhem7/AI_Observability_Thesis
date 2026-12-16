"""Tests for QASPER answer and evidence evaluation (no API key, no network)."""

from __future__ import annotations

import json

import pytest

from src.evaluation import evaluate_qasper
from src.evaluation.qasper_answer_eval import (
    best_reference_index,
    build_references,
    reference_agreement,
    score_answer,
    yes_no_polarity,
)
from src.evaluation.qasper_evaluation import (
    NOT_ANSWERABLE_MAPPING,
    breakdown_rows,
    evaluate_record,
    report_markdown,
    summarize,
)
from src.evaluation.qasper_evidence_eval import PaperIndex, classify_gold, evaluate_evidence, locate_quote
from src.evaluation.qasper_official import normalize_answer as official_normalize
from src.evaluation.qasper_official import token_f1_score
from src.preprocessing import normalize_answer as project_normalize
from src.schemas import (
    ObservabilityRecord,
    QAContextSignals,
    QAExperimentRecord,
    QAQualitySignals,
    QasperAnswer,
    QasperFigure,
    QasperPaper,
    QasperSection,
)

P1 = "We use a BiLSTM encoder with 300 hidden units."
P2 = "Results are shown in Table 2 and improve over the baseline by 3 points."
P3 = "Introduction paragraph about the task."


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def paper(full_text=True):
    return QasperPaper(
        paper_id="p1", title="T", abstract="A",
        full_text=[
            QasperSection(section_name="Introduction", paragraphs=[P3]),
            QasperSection(section_name="Method", paragraphs=[P1]),
            QasperSection(section_name="Results", paragraphs=[P2]),
        ] if full_text else None,
        figures_and_tables=[QasperFigure(caption="Table 2: Main results.", file="t2.png")],
    )


def extractive(spans, evidence=(), aid="e"):
    return QasperAnswer(annotation_id=aid, answer_type="extractive", extractive_spans=list(spans),
                        evidence=list(evidence))


def abstractive(text, evidence=(), aid="a"):
    return QasperAnswer(annotation_id=aid, answer_type="abstractive", free_form_answer=text, evidence=list(evidence))


def yes_no(value, evidence=(), aid="y"):
    return QasperAnswer(annotation_id=aid, answer_type="yes_no", yes_no=value, evidence=list(evidence))


def unanswerable(aid="u"):
    return QasperAnswer(annotation_id=aid, answer_type="unanswerable", unanswerable=True)


def qa_record(refs, answer="BiLSTM", evidence=(), claim="answerable", status="success", valid=True, qid="q1"):
    quality = None if status in ("error", "timeout") else QAQualitySignals(
        response_format_valid=valid, answer_present=bool(answer), answer_length=len(answer or ""),
        answer_length_words=len((answer or "").split()), evidence_present=bool(evidence),
        evidence_count=len(evidence), evidence_length=0, answerability_claim=claim)
    return QAExperimentRecord(
        experiment_id="exp", paper_id="p1", question_id=qid, split="validation", question="Q?",
        reference_annotations=refs, generated_answer=answer, supporting_evidence=list(evidence),
        raw_model_response="raw", provider="mock", model_name="mock-qa-v1", is_mock=True, prompt_version="v",
        operational_signals=ObservabilityRecord(
            experiment_id="exp", dataset_name="qasper", sample_id=qid, application_status=status,
            error_type=None if status == "success" else status),
        quality_signals=quality,
        context_signals=QAContextSignals(paper_id="p1", question_id=qid, context_length=1, number_of_sections=1,
                                         total_sections=1, number_of_paragraphs=1, total_paragraphs=1,
                                         context_truncated=False, truncation_strategy="x", full_text_available=True),
        execution_status=status,
    )


def evaluate(record, full_text=True):
    return evaluate_record(record, paper(full_text), "eval")


# ---------------------------------------------------------------------------
# Answer metrics
# ---------------------------------------------------------------------------
def test_project_normalisation_equals_official():
    for s in ["The  Quick, brown fox!", "An apple; a pear.", "  Yes.  ", "BLEU-4 (n=3)"]:
        assert project_normalize(s) == official_normalize(s)


def test_exact_match_uses_official_normalisation():
    assert score_answer("The BiLSTM.", "bilstm").exact_match
    assert not score_answer("a BiLSTM encoder", "BiLSTM").exact_match


def test_token_precision_recall_f1():
    s = score_answer("BiLSTM encoder model", "BiLSTM encoder")
    assert s.precision == pytest.approx(2 / 3) and s.recall == pytest.approx(1.0)
    assert s.f1 == pytest.approx(0.8) == pytest.approx(token_f1_score("BiLSTM encoder model", "BiLSTM encoder"))
    s = score_answer("CNN", "BiLSTM")
    assert (s.precision, s.recall, s.f1, s.exact_match) == (0.0, 0.0, 0.0, False)


def test_empty_prediction_and_empty_reference_score_zero_official():
    assert score_answer("", "BiLSTM").f1 == 0.0
    assert score_answer("BiLSTM", "").f1 == 0.0
    assert score_answer("", "").f1 == 0.0  # official: no overlapping tokens -> 0


def test_references_follow_official_strings_and_types():
    refs, skipped = build_references([
        extractive(["BiLSTM", "300 units"]), abstractive("A recurrent model"), yes_no(True), yes_no(False),
        unanswerable(), QasperAnswer(annotation_id="empty"),  # no answer content at all
    ])
    assert [r.answer for r in refs] == ["BiLSTM, 300 units", "A recurrent model", "Yes", "No", "Unanswerable"]
    assert [r.answer_type for r in refs] == ["extractive", "abstractive", "yes_no", "yes_no", "unanswerable"]
    assert skipped == 1  # skipped and counted, never scored as wrong


def test_best_reference_tie_break_matches_official_stable_sort():
    assert best_reference_index([0.5, 0.9, 0.9, 0.1]) == 1


def test_yes_no_polarity():
    assert yes_no_polarity("Yes, they do.") is True
    assert yes_no_polarity("no") is False
    assert yes_no_polarity("They do not") is None


# ---------------------------------------------------------------------------
# Per-question evaluation by answer type
# ---------------------------------------------------------------------------
def test_extractive_and_multiple_annotations():
    rec = qa_record([extractive(["BiLSTM encoder"], aid="a1"), abstractive("an LSTM network", aid="a2")],
                    answer="BiLSTM encoder")
    e = evaluate(rec)
    s = e.signals
    assert s.evaluation_status == "evaluated" and s.reference_count == 2
    assert s.answer_f1 == 1.0 and s.answer_exact_match and s.best_reference_type == "extractive"
    assert s.answer_f1_mean_over_references < 1.0  # best-reference overestimates vs mean
    assert [r.annotation_id for r in e.reference_scores] == ["a1", "a2"]  # every annotation kept
    assert s.annotator_disagreement is True and s.answer_type == "mixed"


def test_abstractive_partial_overlap():
    e = evaluate(qa_record([abstractive("A bidirectional LSTM encoder")], answer="An LSTM encoder"))
    assert 0 < e.signals.answer_f1 < 1 and not e.signals.answer_exact_match
    assert e.signals.answer_precision == pytest.approx(1.0)  # "lstm encoder" both in reference


def test_yes_no_answer_scored_by_token_f1_and_polarity():
    e = evaluate(qa_record([yes_no(True)], answer="Yes, they compare with BERT."))
    assert e.signals.answer_f1 < 1.0          # official token F1 penalises the explanation
    assert e.signals.yes_no_agreement is True  # but polarity is right
    e = evaluate(qa_record([yes_no(False)], answer="Yes."))
    assert e.signals.yes_no_agreement is False and e.signals.answer_f1 == 0.0


def test_unanswerable_claim_is_mapped_to_official_string():
    rec = qa_record([unanswerable(), unanswerable(aid="u2")],
                    answer="The information is not available in the paper.", claim="not_answerable")
    e = evaluate(rec)
    assert e.prediction_for_scoring == "Unanswerable" and e.prediction_mapping == NOT_ANSWERABLE_MAPPING
    assert e.generated_answer == "The information is not available in the paper."  # original preserved
    assert e.signals.answer_f1 == 1.0 and e.signals.prediction_claims_unanswerable
    assert e.evidence.status == "reference_evidence_unavailable"
    assert e.signals.evidence_f1 == 1.0  # official: empty prediction vs empty gold


def test_answering_an_unanswerable_question_scores_zero():
    e = evaluate(qa_record([unanswerable()], answer="BiLSTM", evidence=[P1]))
    assert e.signals.answer_f1 == 0.0 and e.signals.evidence_f1 == 0.0


def test_unanswerable_disagreement_preserved():
    e = evaluate(qa_record([unanswerable(), extractive(["BiLSTM"])], answer="BiLSTM"))
    assert e.signals.unanswerable_disagreement is True and e.signals.answer_f1 == 1.0
    assert {r.answer_type for r in e.reference_scores} == {"unanswerable", "extractive"}


def test_skips_are_not_scored_as_wrong():
    refs = [extractive(["BiLSTM"])]
    assert evaluate(qa_record(refs, answer=None, status="error")).signals.evaluation_status == "skipped_no_response"
    invalid = qa_record(refs, answer=None, claim="unknown", status="invalid_output", valid=False)
    e = evaluate(invalid)
    assert e.signals.evaluation_status == "skipped_invalid_response" and e.signals.answer_f1 is None
    assert evaluate(qa_record([], answer="x")).signals.evaluation_status == "skipped_no_reference"


def test_valid_response_with_empty_answer_scores_zero():
    e = evaluate(qa_record([extractive(["BiLSTM"])], answer=None, claim="answerable"))
    assert e.signals.evaluation_status == "evaluated" and e.signals.answer_f1 == 0.0
    assert any("empty prediction" in n for n in e.notes)


def test_partially_parsed_invalid_response_is_scored_and_flagged():
    e = evaluate(qa_record([extractive(["BiLSTM"])], answer="BiLSTM", claim="unknown",
                           status="invalid_output", valid=False))
    assert e.signals.evaluation_status == "evaluated" and e.generation_format_valid is False
    assert any("format was invalid" in n for n in e.notes)


def test_reference_agreement_pairwise():
    refs, _ = build_references([extractive(["BiLSTM"]), extractive(["BiLSTM"]), extractive(["CNN"])])
    agr = reference_agreement(refs)
    assert agr["question_answer_type"] == "extractive" and agr["annotator_disagreement"] is False
    assert agr["reference_pairwise_f1_mean"] == pytest.approx(1 / 3)


# ---------------------------------------------------------------------------
# Evidence
# ---------------------------------------------------------------------------
def test_locate_quote_locations():
    idx = PaperIndex.from_paper(paper())
    assert locate_quote(P1, idx).location == "paragraph_exact"
    frag = locate_quote("BiLSTM  encoder with\n300", idx)  # whitespace-normalised
    assert frag.location == "paragraph_fragment" and frag.mapped_to == P1
    fig = locate_quote("Table 2: Main results.", idx)
    assert fig.location == "figure_table" and fig.mapped_to == "FLOAT SELECTED: Table 2: Main results."
    assert locate_quote("Results", idx).location == "section_heading"
    assert locate_quote("An invented sentence.", idx).location == "not_found_in_paper"
    assert locate_quote("   ", idx).location == "empty"


def test_classify_gold():
    idx = PaperIndex.from_paper(paper())
    assert classify_gold(P1, idx) == "paragraph"
    assert classify_gold(" " + P1 + " ", idx) == "paragraph"  # whitespace-only difference
    assert classify_gold("BiLSTM encoder", idx) == "fragment"
    assert classify_gold("Method", idx) == "section_heading"
    assert classify_gold("FLOAT SELECTED: Table 2: Main results.", idx) == "figure_table"
    assert classify_gold("Not in paper.", idx) == "not_found"


def test_evidence_exact_match_from_quote_fragment():
    e = evaluate(qa_record([extractive(["BiLSTM"], evidence=[P1])], evidence=["BiLSTM encoder with 300"]))
    ev = e.evidence
    assert ev.status == "exact_match" and ev.exact_matches == 1
    assert ev.evidence_f1 == 1.0 and ev.evidence_coverage == 1.0 and ev.reliable


def test_evidence_whitespace_variant_of_gold_paragraph_matches():
    e = evaluate(qa_record([extractive(["BiLSTM"], evidence=[" " + P1 + " "])], evidence=[P1]))
    assert e.evidence.evidence_f1 == 1.0 and e.evidence.status == "exact_match"


def test_evidence_partial_match_and_unreliable_fragment_gold():
    # Gold is a fragment of P1; the prediction maps to the full paragraph P1.
    e = evaluate(qa_record([extractive(["BiLSTM"], evidence=["BiLSTM encoder with 300 hidden units"])],
                           evidence=["We use a BiLSTM encoder"]))
    ev = e.evidence
    assert ev.status == "partial_match" and ev.partial_matches == 1 and ev.exact_matches == 0
    assert ev.evidence_f1 == 0.0 and ev.evidence_coverage == 1.0  # exact F1 cannot credit it
    assert not ev.reliable and "gold_contains_paragraph_fragment" in ev.reliability_issues


def test_evidence_no_match_and_not_found_quote():
    e = evaluate(qa_record([extractive(["BiLSTM"], evidence=[P1])], evidence=[P3, "Made-up evidence text here."]))
    ev = e.evidence
    assert ev.status == "no_match" and ev.predicted_not_in_paper_count == 1
    assert ev.evidence_f1 == 0.0 and ev.evidence_coverage == 0.0


def test_missing_predicted_and_reference_evidence():
    e = evaluate(qa_record([extractive(["BiLSTM"], evidence=[P1])], evidence=[]))
    assert e.evidence.status == "no_predicted_evidence" and e.evidence.evidence_f1 == 0.0
    e = evaluate(qa_record([extractive(["BiLSTM"])], evidence=[P1]))  # answerable but no gold evidence
    assert e.evidence.status == "reference_evidence_unavailable" and e.evidence.evidence_coverage is None
    assert "answerable_reference_without_evidence" in e.evidence.reliability_issues


def test_figure_table_evidence():
    gold = "FLOAT SELECTED: Table 2: Main results."
    e = evaluate(qa_record([extractive(["3 points"], evidence=[gold])], answer="3 points",
                           evidence=["Table 2: Main results."]))
    assert e.evidence.status == "exact_match" and e.evidence.predicted_figure_table_count == 1
    assert e.evidence.reference_evidence_types == {"figure_table": 1}


def test_missing_full_text_is_flagged_not_hidden():
    e = evaluate(qa_record([extractive(["BiLSTM"], evidence=[P1])], evidence=[P1]), full_text=False)
    assert e.evidence.status == "paper_text_unavailable" and not e.evidence.reliable
    assert e.signals.answer_f1 == 1.0  # answer scoring does not need the paper


def test_evidence_f1_max_over_references():
    refs = [extractive(["BiLSTM"], evidence=[P2], aid="a1"), extractive(["BiLSTM"], evidence=[P1], aid="a2")]
    ev, per_ref = evaluate_evidence([P1], build_references(refs)[0], paper())
    assert [s.f1 for s in per_ref] == [0.0, 1.0] and ev.evidence_f1 == 1.0


# ---------------------------------------------------------------------------
# Aggregation, official cross-check and outputs
# ---------------------------------------------------------------------------
def _batch():
    return [
        qa_record([extractive(["BiLSTM"], evidence=[P1]), extractive(["BiLSTM"], evidence=[P1])],
                  answer="BiLSTM", evidence=[P1], qid="q1"),
        qa_record([yes_no(True)], answer="Yes", qid="q2"),
        qa_record([unanswerable()], answer="n/a", claim="not_answerable", qid="q3"),
        qa_record([abstractive("A recurrent network")], answer=None, status="timeout", qid="q4"),
        qa_record([extractive(["CNN"])], answer=None, claim="unknown", status="invalid_output", valid=False, qid="q5"),
    ]


def test_summary_counts_types_and_official_consistency():
    qa = _batch()
    evals = [evaluate(r) for r in qa]
    s = summarize(qa, evals, {"experiment_id": "exp"})
    c = s["counts"]
    assert c["questions_in_run"] == 5 and c["questions_evaluated"] == 3 and c["questions_skipped"] == 2
    assert c["evaluation_status"] == {"evaluated": 3, "skipped_invalid_response": 1, "skipped_no_response": 1}
    a = s["answer_per_question_best_reference"]
    assert a["f1_best_reference"] == {"n": 3, "mean": 1.0}  # skipped ones not averaged in
    assert set(s["answer_by_question_answer_type"]) == {"extractive", "yes_no", "unanswerable"}
    assert s["answer_per_annotation"]["all"]["annotations"] == 4
    off = s["official_evaluator"]
    assert off["Missing predictions"] == 2 and off["Answer F1"] == pytest.approx(3 / 5)  # missing = 0
    assert off["consistent_with_per_question_scores"] is True
    assert s["annotations"]["questions_with_multiple_annotations"] == 1
    assert s["unanswerable_per_annotation"]["reference_unanswerable__model_claims_unanswerable"] == 1
    assert s["WARNING"] and "NOT model performance" in s["WARNING"]
    rows = breakdown_rows(s)
    assert {r["view"] for r in rows} == {"question_answer_type", "best_reference_type (official)", "per_annotation"}
    md = report_markdown(s)
    assert "MOCK PROVIDER RUN" in md and "not factual correctness" in md


def test_means_are_none_not_zero_when_nothing_evaluated():
    qa = [qa_record([extractive(["x"])], answer=None, status="error")]
    s = summarize(qa, [evaluate(qa[0])], {})
    assert s["answer_per_question_best_reference"]["f1_best_reference"] == {"n": 0, "mean": None}


def test_evaluate_qasper_long_format_uses_registry():
    rows = evaluate_qasper(_batch(), {"p1": paper()})
    names = {r.metric_name for r in rows}
    assert {"answer_f1", "exact_match", "evidence_f1", "answer_precision", "yes_no_agreement"} <= names
    assert {r.sample_id for r in rows} == {"q1", "q2", "q3"}


def test_cli_evaluates_mock_run_end_to_end(tmp_config):
    """Generate a small mock run with the existing runner, then evaluate it via the CLI function."""
    from src.config import get_dataset_config
    from src.evaluation.run_evaluation import EvaluationInputError, run_evaluation
    from src.experiments.run_qa import RunSettings, run_experiment
    import hashlib

    out = get_dataset_config(tmp_config, "qasper")["processed_dir"] / "pilot"
    out.mkdir(parents=True)
    pp = paper().model_copy(update={"split": "validation"})
    (out / "qasper_validation_papers.jsonl").write_text(json.dumps(pp.model_dump(mode="json")) + "\n")
    from src.schemas import QasperRecord
    qs = [QasperRecord(sample_id=f"q{i}", split="validation", paper_id="p1", question_id=f"q{i}", question="Q?",
                       answers=[extractive(["BiLSTM"], evidence=[P1]), unanswerable()]) for i in range(4)]
    (out / "qasper_validation_questions.jsonl").write_text(
        "".join(json.dumps(q.model_dump(mode="json", exclude={"full_text", "figures_and_tables"})) + "\n" for q in qs))
    (out / "preprocessing_manifest.json").write_text(json.dumps({"output_files_sha256": {
        "qasper_validation_papers.jsonl": hashlib.sha256((out / "qasper_validation_papers.jsonl").read_bytes()).hexdigest()}}))
    run_dir, _ = run_experiment(tmp_config, RunSettings(dataset="qasper", split="validation", pilot=True,
                                                         provider="mock", model="mock-qa-v1", seed=42),
                                sleep=lambda s: None)
    eval_dir, summary = run_evaluation(tmp_config, "mock", split="validation")
    for name in ("evaluation_records.jsonl", "evaluation_summary.json", "evaluation_report.md",
                 "answer_type_breakdown.csv", "evidence_evaluation_summary.json",
                 "evaluation_results_long.jsonl", "evaluation_metadata.json"):
        assert (eval_dir / name).exists(), name
    assert summary["counts"]["questions_in_run"] == 4 and summary["is_mock"]
    assert summary["official_evaluator"]["consistent_with_per_question_scores"]
    with pytest.raises(EvaluationInputError, match="overwrite"):
        run_evaluation(tmp_config, "mock", split="validation")
    with pytest.raises(EvaluationInputError, match="No baseline runs"):
        run_evaluation(tmp_config, "baseline", split="validation")
    # Changed input data is detected rather than silently evaluated.
    (out / "qasper_validation_papers.jsonl").write_text(json.dumps(pp.model_dump(mode="json")) + "\n\n")
    with pytest.raises(EvaluationInputError, match="changed since the run"):
        run_evaluation(tmp_config, "mock", run_id=run_dir.name, overwrite=True)
