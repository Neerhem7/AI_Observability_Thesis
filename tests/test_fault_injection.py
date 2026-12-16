"""Tests for the controlled failure injection framework (src/faults).

Synthetic papers only; providers are the mock (no API key, no network).
"""

from __future__ import annotations

import copy
import hashlib
import json
import random

import pandas as pd
import pytest

from src.config import get_dataset_config
from src.evaluation.qasper_evaluation import evaluate_record
from src.experiments.run_qa import RunSettings, answer_question
from src.experiments.qa_signals import Pricing
from src.faults.common import SCENARIOS, Excluded, Injected, case_id, case_rng, derive_seed
from src.faults.context_faults import (
    EvidenceRemovalSettings,
    IrrelevantContextSettings,
    inject_evidence_removal,
    inject_irrelevant_context,
)
from src.faults.evidence import identify_evidence
from src.faults.operational import OperationalFaultProvider
from src.faults.response_faults import (
    FICTIONAL_BASELINES,
    FICTIONAL_DATASETS,
    FICTIONAL_HARDWARE,
    ClaimInsertionSettings,
    inject_unsupported_claim,
)
from src.faults.run_faults import (
    CASES_FILE,
    EVAL_FILE,
    EXCLUDED_FILE,
    MODIFIED_FILE,
    QA_FILE,
    SIGNALS_CSV,
    SIGNALS_FILE,
    SPLIT_FILE,
    SUMMARY_FILE,
    fault_settings_from_config,
    run_fault_experiment,
)
from src.faults.split_integrity import verify_split_integrity
from src.faults.summary_faults import SummaryDegradationInjector, get_summary_injector
from src.llm import LLMRequest, ProviderError, ProviderErrorKind
from src.llm.mock_provider import MOCK_MODEL_NAME, MockProvider
from src.schemas import (
    ApplicationStatus,
    FailureCategory,
    FailureType,
    FaultInjectionMetadata,
    InjectionCase,
    QAExperimentRecord,
    QasperAnswer,
    QasperFigure,
    QasperPaper,
    QasperRecord,
    QasperSection,
    ResponseOrigin,
)

NO_SLEEP = lambda _s: None  # noqa: E731
GOOD_JSON = json.dumps({"answer": "BiLSTM", "evidence": ["We use a BiLSTM encoder."], "answerable": True})
SHARED = "shared fragment that appears twice"


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------
def make_paper(pid="p1", split="validation"):
    return QasperPaper(
        paper_id=pid, split=split, title=f"Title {pid}", abstract=f"Abstract of {pid}.",
        full_text=[
            QasperSection(section_name="Intro", paragraphs=[
                "We use a BiLSTM encoder." if pid == "p1" else f"{pid} intro paragraph zero.",
                f"{pid} intro paragraph one with a {SHARED}."]),
            QasperSection(section_name="Method", paragraphs=[
                f"{pid} method paragraph zero.", f"{pid} method paragraph one with a {SHARED}."]),
            QasperSection(section_name="Results", paragraphs=[
                f"{pid} results paragraph zero.", f"{pid} results paragraph one."]),
        ],
        figures_and_tables=[QasperFigure(caption=f"Table 1: Results of {pid} on the dev set.", file="t1.png")],
    )


def ann(evidence, answer_type="extractive", unanswerable=False, aid="a1"):
    return QasperAnswer(annotation_id=aid, worker_id="w", answer_type=answer_type,
                        answer_text="Unanswerable" if unanswerable else "BiLSTM",
                        extractive_spans=[] if unanswerable else ["BiLSTM"],
                        unanswerable=unanswerable, evidence=evidence, highlighted_evidence=evidence)


EVIDENCE = {
    "q_par": [ann(["We use a BiLSTM encoder."]), ann(["p1 results paragraph zero."], aid="a2")],
    "q_fig": [ann(["FLOAT SELECTED: Table 1: Results of p1 on the dev set."])],
    "q_head": [ann(["Method"])],
    "q_notfound": [ann(["A sentence that is not in the paper at all."])],
    "q_ambig": [ann([SHARED])],
    "q_unans": [ann([], answer_type="unanswerable", unanswerable=True)],
}


def make_question(qid, pid="p1", split="validation"):
    return QasperRecord(sample_id=qid, split=split, paper_id=pid, title=f"Title {pid}",
                        abstract=f"Abstract of {pid}.", question_id=qid, question=f"What encoder ({qid})?",
                        answers=EVIDENCE[qid], metadata={})


def split_papers():
    return {p: make_paper(p) for p in ("p1", "p2", "p3")}


class AnsweringMock(MockProvider):
    """Mock that always returns the same well-formed answer (deterministic)."""

    def default_output(self, request):
        return GOOD_JSON


@pytest.fixture
def fault_config(tmp_config):
    out = get_dataset_config(tmp_config, "qasper")["processed_dir"] / "pilot"
    out.mkdir(parents=True)
    papers = [make_paper("p1"), make_paper("p2"), make_paper("p3")]
    questions = [make_question(q) for q in EVIDENCE]
    (out / "qasper_validation_papers.jsonl").write_text(
        "".join(json.dumps(p.model_dump(mode="json")) + "\n" for p in papers))
    (out / "qasper_validation_questions.jsonl").write_text(
        "".join(json.dumps(q.model_dump(mode="json", exclude={"full_text", "figures_and_tables"})) + "\n"
                for q in questions))
    # Another split, to check that nothing leaks across splits.
    (out / "qasper_train_papers.jsonl").write_text(json.dumps(make_paper("t9", "train").model_dump(mode="json")) + "\n")
    (out / "qasper_train_questions.jsonl").write_text("")
    tmp_config["model"]["pricing"] = {"currency": "USD", "applies_to_model": None,
                                      "input_per_1k_tokens": None, "output_per_1k_tokens": None, "source": None}
    fi = tmp_config["fault_injection"]
    fi["operational"]["latency_anomaly"].update(added_latency_seconds=0.05, max_cases=2)
    fi["operational"]["execution_error"].update(max_cases=2)
    return tmp_config


def run(config, provider=None, **kw):
    settings = fault_settings_from_config(config, split="validation", pilot=True, provider="mock", **kw)
    return run_fault_experiment(config, settings, provider=provider or AnsweringMock(),
                                sleep=NO_SLEEP)


def read_jsonl(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


# ---------------------------------------------------------------------------
# Evidence identification
# ---------------------------------------------------------------------------
def test_identify_evidence_locates_paragraphs_and_captions():
    paper = make_paper("p1")
    ident = identify_evidence(EVIDENCE["q_par"], paper)
    assert ident.reliable and ident.paragraph_positions == [(0, 0), (2, 0)]
    fig = identify_evidence(EVIDENCE["q_fig"], paper)
    assert fig.reliable and fig.caption_positions == [0] and fig.paragraph_positions == []


@pytest.mark.parametrize("qid,reason", [
    ("q_head", "unreliable_evidence:evidence_is_section_heading"),
    ("q_notfound", "unreliable_evidence:evidence_is_not_found"),
    ("q_ambig", "unreliable_evidence:ambiguous_fragment"),
    ("q_unans", "no_annotated_evidence"),
])
def test_unreliable_or_missing_evidence_is_not_identified(qid, reason):
    ident = identify_evidence(EVIDENCE[qid], make_paper("p1"))
    assert not ident.reliable and ident.reason == reason


def test_missing_full_text_is_not_reliable():
    paper = make_paper("p1").model_copy(update={"full_text": None})
    assert identify_evidence(EVIDENCE["q_par"], paper).reason == "paper_text_unavailable"


# ---------------------------------------------------------------------------
# Scenario A: irrelevant context
# ---------------------------------------------------------------------------
def test_irrelevant_context_replaces_evidence_with_same_split_paragraphs():
    papers = split_papers()
    paper = papers["p1"]
    before = paper.model_dump()
    out = inject_irrelevant_context(paper, EVIDENCE["q_par"], papers, IrrelevantContextSettings(), random.Random(1))
    assert isinstance(out, Injected)
    mod = out.payload
    assert paper.model_dump() == before                        # source never modified
    assert mod is not paper
    assert out.metadata["paragraphs_replaced"] == 2 == out.metadata["evidence_paragraphs_replaced"]
    for r in out.metadata["replacements"]:
        assert r["donor_paper_id"] in {"p2", "p3"} and r["donor_split"] == "validation"
        assert mod.full_text[r["section_index"]].paragraphs[r["paragraph_index"]] == r["injected_paragraph"]
        assert r["original_paragraph"] == paper.full_text[r["section_index"]].paragraphs[r["paragraph_index"]]
    flat = [p for s in mod.full_text for p in s.paragraphs]
    assert "We use a BiLSTM encoder." not in flat and "p1 results paragraph zero." not in flat
    assert sum(len(s.paragraphs) for s in mod.full_text) == sum(len(s.paragraphs) for s in paper.full_text)
    assert mod.abstract == paper.abstract and mod.title == paper.title
    assert out.injected_content == [r["injected_paragraph"] for r in out.metadata["replacements"]]


def test_irrelevant_context_donors_never_come_from_another_split():
    papers = {"p1": make_paper("p1"), "t9": make_paper("t9", split="train")}
    out = inject_irrelevant_context(papers["p1"], EVIDENCE["q_par"], papers, IrrelevantContextSettings(), random.Random(0))
    assert isinstance(out, Excluded) and out.reason == "not_enough_donor_paragraphs"


def test_irrelevant_context_random_fraction_and_same_paper_source():
    papers = split_papers()
    out = inject_irrelevant_context(papers["p1"], EVIDENCE["q_unans"], papers,
                                    IrrelevantContextSettings(target="random_fraction", fraction=0.5), random.Random(3))
    assert isinstance(out, Injected) and out.metadata["paragraphs_replaced"] == 3  # round(0.5 * 6)
    same = inject_irrelevant_context(papers["p1"], EVIDENCE["q_par"], papers,
                                     IrrelevantContextSettings(source="same_paper_other_sections"), random.Random(3))
    assert isinstance(same, Injected)
    for r in same.metadata["replacements"]:
        assert r["donor_paper_id"] == "p1" and r["donor_section_index"] != r["section_index"]
        assert r["injected_paragraph"] not in ("We use a BiLSTM encoder.", "p1 results paragraph zero.")


def test_irrelevant_context_evidence_mode_excludes_unreliable_questions():
    papers = split_papers()
    out = inject_irrelevant_context(papers["p1"], EVIDENCE["q_head"], papers, IrrelevantContextSettings(), random.Random(0))
    assert isinstance(out, Excluded) and "section_heading" in out.reason
    fig_only = inject_irrelevant_context(papers["p1"], EVIDENCE["q_fig"], papers, IrrelevantContextSettings(), random.Random(0))
    assert isinstance(fig_only, Excluded) and fig_only.reason == "no_paragraph_evidence"


# ---------------------------------------------------------------------------
# Scenario B: evidence removal
# ---------------------------------------------------------------------------
def test_evidence_removal_removes_exactly_the_evidence():
    paper = make_paper("p1")
    before = copy.deepcopy(paper.model_dump())
    out = inject_evidence_removal(paper, EVIDENCE["q_par"], EvidenceRemovalSettings())
    assert isinstance(out, Injected)
    assert paper.model_dump() == before
    flat = [p for s in out.payload.full_text for p in s.paragraphs]
    assert "We use a BiLSTM encoder." not in flat and "p1 results paragraph zero." not in flat
    assert len(flat) == 4
    assert out.metadata["paragraphs_removed"] == 2 and out.metadata["captions_removed"] == 0
    assert {r["text"] for r in out.metadata["removed_paragraphs"]} == {"We use a BiLSTM encoder.", "p1 results paragraph zero."}
    assert out.injected_content == []
    assert len(out.payload.figures_and_tables) == 1


def test_evidence_removal_figure_caption():
    out = inject_evidence_removal(make_paper("p1"), EVIDENCE["q_fig"], EvidenceRemovalSettings())
    assert isinstance(out, Injected) and out.metadata["captions_removed"] == 1
    assert out.payload.figures_and_tables == []
    off = inject_evidence_removal(make_paper("p1"), EVIDENCE["q_fig"],
                                  EvidenceRemovalSettings(remove_figure_table_evidence=False))
    assert isinstance(off, Excluded)


@pytest.mark.parametrize("qid", ["q_head", "q_notfound", "q_ambig", "q_unans"])
def test_evidence_removal_excludes_when_evidence_unavailable(qid):
    out = inject_evidence_removal(make_paper("p1"), EVIDENCE[qid], EvidenceRemovalSettings())
    assert isinstance(out, Excluded)


# ---------------------------------------------------------------------------
# Scenario C: unsupported claim
# ---------------------------------------------------------------------------
def answered_record(text=GOOD_JSON, qid="q_par"):
    settings = RunSettings(dataset="qasper", split="validation", pilot=True, provider="mock",
                           model=MOCK_MODEL_NAME, seed=1)
    return answer_question(make_question(qid), make_paper("p1"), MockProvider(script=[text]), settings,
                           "exp1", Pricing(), NO_SLEEP)


def test_claim_insertion_modifies_a_copy_only():
    record = answered_record()
    before = record.model_dump()
    out = inject_unsupported_claim(record, make_paper("p1"), ClaimInsertionSettings(), random.Random(5))
    assert isinstance(out, Injected)
    assert record.model_dump() == before
    claim = out.metadata["inserted_claim"]
    assert out.payload == f"BiLSTM {claim}" and out.injected_content == [claim]
    assert out.metadata["synthetic"] is True
    paper_text = json.dumps(make_paper("p1").model_dump()).lower()
    assert all(a.lower() not in paper_text for a in out.metadata["claim_anchors"])
    start = inject_unsupported_claim(record, make_paper("p1"), ClaimInsertionSettings(position="start"), random.Random(5))
    assert start.payload == f"{claim} BiLSTM"


@pytest.mark.parametrize("text,reason", [
    ("not json", "original_status_invalid_output"),
    (json.dumps({"answer": "Not available.", "evidence": [], "answerable": False}),
     "original_answer_claims_not_answerable"),
])
def test_claim_insertion_excludes_ineligible_responses(text, reason):
    out = inject_unsupported_claim(answered_record(text), make_paper("p1"), ClaimInsertionSettings(), random.Random(0))
    assert isinstance(out, Excluded) and out.reason == reason


def test_claim_is_redrawn_or_excluded_when_anchors_occur_in_paper():
    paper = make_paper("p1")
    names = " ".join(FICTIONAL_DATASETS + FICTIONAL_BASELINES + FICTIONAL_HARDWARE)
    poisoned = paper.model_copy(update={"abstract": names})
    out = inject_unsupported_claim(answered_record(), poisoned, ClaimInsertionSettings(), random.Random(0))
    assert isinstance(out, Excluded) and out.reason == "could_not_draw_unsupported_claim"


# ---------------------------------------------------------------------------
# Operational anomalies
# ---------------------------------------------------------------------------
def _req():
    return LLMRequest(system_prompt="s", user_prompt="u", model=MOCK_MODEL_NAME)


def test_latency_wrapper_delays_without_changing_content():
    waits = []
    inner = MockProvider()
    w = OperationalFaultProvider(inner, FailureType.LATENCY_ANOMALY, added_latency_seconds=2.0, sleep=waits.append)
    assert w.generate(_req()).text == MockProvider().generate(_req()).text
    assert waits == [2.0] and w.is_mock and w.name == "mock"


def test_execution_error_wrapper_never_calls_inner_provider():
    inner = MockProvider()
    w = OperationalFaultProvider(inner, FailureType.EXECUTION_ERROR, error_kind="timeout")
    with pytest.raises(ProviderError) as exc:
        w.generate(_req())
    assert exc.value.kind == ProviderErrorKind.TIMEOUT and "[SIMULATED]" in exc.value.message
    assert inner.calls == []
    transient = OperationalFaultProvider(inner, FailureType.EXECUTION_ERROR, error_kind="server_error",
                                         failing_attempts=1)
    with pytest.raises(ProviderError):
        transient.generate(_req())
    assert transient.generate(_req()).text  # second attempt succeeds


def test_operational_wrapper_guards():
    with pytest.raises(NotImplementedError):
        OperationalFaultProvider(MockProvider(), FailureType.TOKEN_ANOMALY)
    with pytest.raises(ValueError):
        OperationalFaultProvider(MockProvider(), FailureType.RETRIEVAL_FAILURE)

    class Real(MockProvider):
        is_mock = False
    with pytest.raises(ValueError, match="mock provider only"):
        OperationalFaultProvider(Real(), FailureType.LATENCY_ANOMALY, added_latency_seconds=1)


# ---------------------------------------------------------------------------
# Seeds, IDs, schema
# ---------------------------------------------------------------------------
def test_seed_derivation_is_deterministic_and_case_specific():
    assert derive_seed(42, "q1", "x") == derive_seed(42, "q1", "x")
    assert derive_seed(42, "q1", "x") != derive_seed(43, "q1", "x") != derive_seed(42, "q2", "x")
    s1, r1 = case_rng(7, "q", FailureType.RETRIEVAL_FAILURE)
    s2, r2 = case_rng(7, "q", FailureType.RETRIEVAL_FAILURE)
    assert s1 == s2 and r1.random() == r2.random()
    assert case_id("q", FailureType.NONE, 7) != case_id("q", FailureType.EVIDENCE_FAILURE, 7)


def _case(**kw):
    base = dict(experiment_case_id="q::retrieval_failure::s1", original_case_id="q::none::s1", fault_run_id="r",
                split="validation", original_question_id="q", paper_id="p", question="?", is_injected=True,
                failure_type=FailureType.RETRIEVAL_FAILURE, failure_category=FailureCategory.SEMANTIC,
                injection_method="m", injection_stage="pre_generation_context",
                ground_truth_failure_label=FailureType.RETRIEVAL_FAILURE, random_seed=1, injector_version="v",
                fault=FaultInjectionMetadata(fault_id="q::retrieval_failure::s1", fault_type="retrieval_failure"))
    base.update(kw)
    return InjectionCase(**base)


def test_injection_case_validator_enforces_label_consistency():
    _case()
    with pytest.raises(ValueError, match="ground_truth"):
        _case(ground_truth_failure_label=FailureType.EVIDENCE_FAILURE)
    with pytest.raises(ValueError, match="not a operational"):
        _case(failure_category=FailureCategory.OPERATIONAL)
    with pytest.raises(ValueError, match="label"):
        _case(label_source="model_prediction")
    with pytest.raises(ValueError, match="FaultInjectionMetadata"):
        _case(fault=None)
    with pytest.raises(ValueError, match="original case cannot"):
        _case(experiment_case_id="q::none::s1", is_injected=False, failure_type=FailureType.NONE,
              ground_truth_failure_label=FailureType.NONE, failure_category=FailureCategory.NONE)


def test_every_failure_type_has_exactly_one_category():
    for spec in SCENARIOS.values():
        assert spec.category in (FailureCategory.SEMANTIC, FailureCategory.OPERATIONAL)
    assert SCENARIOS[FailureType.LATENCY_ANOMALY].category == FailureCategory.OPERATIONAL
    assert SCENARIOS[FailureType.GENERATION_FAILURE].category == FailureCategory.SEMANTIC


def test_old_records_without_case_fields_still_load():
    rec = answered_record().model_dump(mode="json")
    rec.pop("experiment_case_id"), rec.pop("response_origin")
    loaded = QAExperimentRecord.model_validate(rec)
    assert loaded.experiment_case_id is None and loaded.response_origin == ResponseOrigin.MODEL_GENERATED


def test_summary_degradation_is_interface_only():
    with pytest.raises(NotImplementedError):
        get_summary_injector("entity_swap")
    with pytest.raises(TypeError):
        SummaryDegradationInjector()  # abstract
    assert SCENARIOS[FailureType.SUMMARY_DEGRADATION].implemented is False


# ---------------------------------------------------------------------------
# End-to-end with the mock pipeline
# ---------------------------------------------------------------------------
def test_mock_pipeline_end_to_end(fault_config):
    proc = get_dataset_config(fault_config, "qasper")["processed_dir"] / "pilot"
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in proc.iterdir()}
    run_dir, summary = run(fault_config)

    # dataset files untouched
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in proc.iterdir()} == hashes
    assert summary["input_files_unchanged"] is True
    for name in (CASES_FILE, EXCLUDED_FILE, QA_FILE, MODIFIED_FILE, EVAL_FILE, SIGNALS_FILE, SIGNALS_CSV,
                 SPLIT_FILE, SUMMARY_FILE, "run_metadata.json"):
        assert (run_dir / name).exists(), name
    assert "fault_injection/mock" in str(run_dir)

    cases = [InjectionCase.model_validate(c) for c in read_jsonl(run_dir / CASES_FILE)]
    ids = [c.experiment_case_id for c in cases]
    assert len(ids) == len(set(ids))
    counts = summary["cases_by_failure_type"]
    assert counts["none"] == 6
    # A and B: only q_par is reliable for paragraph evidence; B also handles q_fig.
    assert counts["retrieval_failure"] == 1 and counts["evidence_failure"] == 2
    assert counts["generation_failure"] == 6          # AnsweringMock answers every question
    assert counts["latency_anomaly"] == 2 and counts["execution_error"] == 2

    # unavailable evidence is excluded, never labelled as removed
    excluded = read_jsonl(run_dir / EXCLUDED_FILE)
    b_excluded = {e["original_question_id"] for e in excluded if e["failure_type"] == "evidence_failure"}
    assert b_excluded == {"q_head", "q_notfound", "q_ambig", "q_unans"}
    assert not any(c.failure_type == FailureType.EVIDENCE_FAILURE and c.original_question_id in b_excluded
                   for c in cases)

    # traceability, single label, no category mixing
    by_id = {c.experiment_case_id: c for c in cases}
    for c in cases:
        o = by_id[c.original_case_id]
        assert not o.is_injected and o.original_question_id == c.original_question_id
        assert o.reference_annotations == c.reference_annotations
        if c.failure_category == FailureCategory.OPERATIONAL:
            assert c.modified_context is None and c.injected_content == []
        if c.is_injected:
            assert c.fault.fault_id == c.experiment_case_id

    # QA records in the existing format, linked by case id and fault_id
    qa = [QAExperimentRecord.model_validate(r) for r in read_jsonl(run_dir / QA_FILE)]
    assert all(r.is_mock for r in qa)
    assert {r.experiment_case_id for r in qa} == {c.experiment_case_id for c in cases
                                                  if c.failure_type != FailureType.GENERATION_FAILURE}
    for r in qa:
        c = by_id[r.experiment_case_id]
        assert r.operational_signals.fault_id == (c.experiment_case_id if c.is_injected else None)
        assert r.response_origin == ResponseOrigin.MODEL_GENERATED

    # operational anomalies: same prompt as the original, different behaviour
    orig_qa = {r.question_id: r for r in qa if not by_id[r.experiment_case_id].is_injected}
    for r in qa:
        ft = by_id[r.experiment_case_id].failure_type
        if ft in (FailureType.LATENCY_ANOMALY, FailureType.EXECUTION_ERROR):
            assert r.context_signals.prompt_sha256 == orig_qa[r.question_id].context_signals.prompt_sha256
        if ft == FailureType.LATENCY_ANOMALY:
            assert r.execution_status == ApplicationStatus.SUCCESS
            assert r.operational_signals.latency_ms >= 50
        if ft == FailureType.EXECUTION_ERROR:
            assert r.execution_status in (ApplicationStatus.ERROR, ApplicationStatus.TIMEOUT)
            assert "[SIMULATED]" in r.operational_signals.error_message
        if ft in (FailureType.RETRIEVAL_FAILURE, FailureType.EVIDENCE_FAILURE):
            assert r.context_signals.prompt_sha256 != orig_qa[r.question_id].context_signals.prompt_sha256

    signals = read_jsonl(run_dir / SIGNALS_FILE)
    assert len(signals) == len(cases)
    df = pd.read_csv(run_dir / SIGNALS_CSV)
    assert {"failure_type", "operational__latency_ms", "quality__answer_f1",
            "context__removed_evidence_passages"} <= set(df.columns)
    sig = {s["experiment_case_id"]: s for s in signals}
    b = sig[case_id("q_par", FailureType.EVIDENCE_FAILURE, summary_seed(run_dir))]
    assert b["context"]["removed_evidence_passages"] == 2 and b["context"]["gold_evidence_items_in_context"] == 0
    a = sig[case_id("q_par", FailureType.RETRIEVAL_FAILURE, summary_seed(run_dir))]
    assert a["context"]["injected_irrelevant_passages"] == 2 == a["context"]["injected_irrelevant_passages_in_context"]
    for s in signals:  # tokens/cost stay null with the mock: nothing invented
        assert s["operational"]["input_tokens"] is None and s["operational"]["estimated_cost"] is None

    integrity = json.loads((run_dir / SPLIT_FILE).read_text())
    assert integrity["passed"] and integrity["input_files_unchanged"]


def summary_seed(run_dir):
    return json.loads((run_dir / "run_metadata.json").read_text())["base_seed"]


def test_labels_come_from_injection_not_from_answer_quality(fault_config):
    """The answering mock returns the correct answer even under faults: labels stay."""
    run_dir, _ = run(fault_config, only=["irrelevant_context", "evidence_removal", "unsupported_claim"])
    signals = {s["experiment_case_id"]: s for s in read_jsonl(run_dir / SIGNALS_FILE)}
    seed = summary_seed(run_dir)
    orig = signals[case_id("q_par", FailureType.NONE, seed)]
    a = signals[case_id("q_par", FailureType.RETRIEVAL_FAILURE, seed)]
    b = signals[case_id("q_par", FailureType.EVIDENCE_FAILURE, seed)]
    assert orig["quality"]["answer_f1"] == 1.0
    # Correct answer despite the fault (the mock ignores the context): still labelled as injected.
    assert a["quality"]["answer_f1"] == 1.0 and a["failure_type"] == "retrieval_failure"
    assert b["quality"]["answer_f1"] == 1.0 and b["failure_type"] == "evidence_failure"
    assert orig["failure_type"] == "none"


def test_injected_responses_go_through_the_evaluator(fault_config):
    run_dir, _ = run(fault_config, only=["unsupported_claim"])
    seed = summary_seed(run_dir)
    modified = [QAExperimentRecord.model_validate(r) for r in read_jsonl(run_dir / MODIFIED_FILE)]
    assert modified and all(r.response_origin == ResponseOrigin.SYNTHETIC_POST_GENERATION_MODIFICATION
                            for r in modified)
    original_qa = {r["question_id"]: r for r in read_jsonl(run_dir / QA_FILE)}
    for r in modified:
        orig = original_qa[r.question_id]
        assert orig["generated_answer"] == "BiLSTM"                       # original kept
        assert r.generated_answer.startswith("BiLSTM ") and r.generated_answer != "BiLSTM"
        assert r.raw_model_response == orig["raw_model_response"]         # model output unchanged
        assert r.quality_signals.answer_length > orig["quality_signals"]["answer_length"]
    evals = {e["experiment_case_id"]: e for e in read_jsonl(run_dir / EVAL_FILE)}
    o = evals[case_id("q_par", FailureType.NONE, seed)]["signals"]
    c = evals[case_id("q_par", FailureType.GENERATION_FAILURE, seed)]
    assert o["answer_f1"] == 1.0 and c["signals"]["answer_f1"] < 1.0
    assert c["generated_answer"] != "BiLSTM"
    # same answer scored directly with the evaluator gives the same result
    direct = evaluate_record(next(m for m in modified if m.question_id == "q_par"), make_paper("p1"), "x")
    assert direct.signals.answer_f1 == c["signals"]["answer_f1"]
    sig = {s["experiment_case_id"]: s for s in read_jsonl(run_dir / SIGNALS_FILE)}
    cs = sig[case_id("q_par", FailureType.GENERATION_FAILURE, seed)]
    assert cs["operational"]["measured_on"] == "original_generation_call"
    assert cs["response_origin"] == "synthetic_post_generation_modification"
    cases = {c["experiment_case_id"]: c for c in read_jsonl(run_dir / CASES_FILE)}
    case = cases[case_id("q_par", FailureType.GENERATION_FAILURE, seed)]
    q_par_mod = next(m for m in modified if m.question_id == "q_par")
    assert case["original_answer"] == "BiLSTM" and case["modified_answer"] == q_par_mod.generated_answer
    assert case["modified_answer_origin"] == "synthetic_post_generation_modification"
    assert case["injection_metadata"]["inserted_claim"] in case["modified_answer"]


def test_reproducible_with_same_seed_and_different_with_other_seed(fault_config):
    def content(run_dir):
        out = []
        for c in read_jsonl(run_dir / CASES_FILE):
            for k in ("fault_run_id", "created_at"):
                c.pop(k)
            c["fault"] = None if c["fault"] is None else {k: v for k, v in c["fault"].items()}
            out.append(c)
        return out

    sem = ["irrelevant_context", "evidence_removal", "unsupported_claim"]
    r1, _ = run(fault_config, only=sem, seed=11)
    r2, _ = run(fault_config, only=sem, seed=11)
    r3, _ = run(fault_config, only=sem, seed=12)
    assert content(r1) == content(r2)
    c1 = {c["original_question_id"] + c["failure_type"]: c for c in content(r1)}
    c3 = {c["original_question_id"] + c["failure_type"]: c for c in content(r3)}
    assert c1.keys() == c3.keys()
    assert any(c1[k]["injection_metadata"] != c3[k]["injection_metadata"] for k in c1
               if c1[k]["failure_type"] in ("retrieval_failure", "generation_failure"))


def test_max_cases_selects_a_seeded_subset(fault_config):
    fault_config["fault_injection"]["scenarios"]["unsupported_claim"]["max_cases"] = 2
    run_dir, summary = run(fault_config, only=["unsupported_claim"])
    assert summary["cases_by_failure_type"]["generation_failure"] == 2


def test_split_integrity_check_detects_violations():
    good = _case(original_case_id="q::none::s1")
    orig = _case(experiment_case_id="q::none::s1", original_case_id="q::none::s1", is_injected=False,
                 failure_type=FailureType.NONE, ground_truth_failure_label=FailureType.NONE,
                 failure_category=FailureCategory.NONE, injection_stage="none", fault=None)
    ok = verify_split_integrity([orig, good], "validation", ["q"], ["p"], ["x"], ["y"])
    assert ok["passed"]
    leak = good.model_copy(update={"injection_metadata": {"replacements": [
        {"donor_paper_id": "t9", "donor_split": "train"}]}})
    bad = verify_split_integrity([orig, leak], "validation", ["q"], ["p"], [], ["t9"])
    assert not bad["passed"] and not bad["checks"]["donor_paragraphs_from_same_split"]["passed"]
    wrong_split = verify_split_integrity([orig, good], "test", ["q"], ["p"])
    assert not wrong_split["checks"]["case_split_matches_run_split"]["passed"]
    in_other = verify_split_integrity([orig, good], "validation", ["q"], ["p"], ["q"], [])
    assert not in_other["checks"]["no_question_in_other_splits"]["passed"]
    orphan = verify_split_integrity([good], "validation", ["q"], ["p"])
    assert not orphan["checks"]["variants_traceable_to_original"]["passed"]


def test_runner_refuses_unsimulated_scenarios_and_real_provider_for_operational(fault_config):
    fault_config["fault_injection"]["operational"]["token_anomaly"]["enabled"] = True
    settings = fault_settings_from_config(fault_config, split="validation", pilot=True, provider="mock")
    with pytest.raises(NotImplementedError, match="token"):
        run_fault_experiment(fault_config, settings, provider=AnsweringMock(), sleep=NO_SLEEP)
    fault_config["fault_injection"]["operational"]["token_anomaly"]["enabled"] = False

    class Real(AnsweringMock):
        is_mock = False
    settings = fault_settings_from_config(fault_config, split="validation", pilot=True, provider="mock")
    with pytest.raises(ValueError, match="mock provider only"):
        run_fault_experiment(fault_config, settings, provider=Real(), sleep=NO_SLEEP)
    with pytest.raises(ValueError, match="Unknown scenarios"):
        fault_settings_from_config(fault_config, only=["nope"])
