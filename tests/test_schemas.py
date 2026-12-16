"""Tests for Pydantic schema validation.

Values used here are synthetic test inputs, not dataset records.
"""

import pytest
from pydantic import ValidationError

from src.schemas import (
    ApplicationStatus,
    DatasetName,
    EvaluationResult,
    ExperimentMetadata,
    FaultInjectionMetadata,
    HallucinationSpan,
    ModelConfig,
    ObservabilityRecord,
    QasperRecord,
    RAGTruthRecord,
    RetrievalConfig,
    SummEvalRecord,
)


def _obs(**kwargs) -> ObservabilityRecord:
    base = {"experiment_id": "exp_test", "dataset_name": "qasper", "sample_id": "s1"}
    return ObservabilityRecord(**{**base, **kwargs})


# --- ObservabilityRecord ----------------------------------------------------
def test_observability_minimal_record_has_optional_signals_none():
    r = _obs()
    assert r.dataset_name is DatasetName.QASPER
    assert r.application_status is ApplicationStatus.SUCCESS
    assert r.latency_ms is None and r.estimated_cost is None
    assert r.timestamp.tzinfo is not None


def test_observability_total_tokens_derived():
    assert _obs(input_tokens=7, output_tokens=3).total_tokens == 10


def test_observability_inconsistent_total_tokens_rejected():
    with pytest.raises(ValidationError, match="total_tokens"):
        _obs(input_tokens=7, output_tokens=3, total_tokens=99)


@pytest.mark.parametrize("field", ["latency_ms", "input_tokens", "estimated_cost"])
def test_observability_negative_values_rejected(field):
    with pytest.raises(ValidationError):
        _obs(**{field: -1})


def test_observability_error_type_on_success_rejected():
    with pytest.raises(ValidationError, match="error_type"):
        _obs(error_type="TimeoutError")
    r = _obs(application_status="timeout", error_type="TimeoutError")
    assert r.application_status is ApplicationStatus.TIMEOUT


def test_observability_unknown_field_and_dataset_rejected():
    with pytest.raises(ValidationError):
        _obs(latency=12.0)  # typo of latency_ms
    with pytest.raises(ValidationError):
        _obs(dataset_name="squad")


def test_observability_json_round_trip():
    r = _obs(
        latency_ms=12.5, input_tokens=1, output_tokens=2, fault_id="f1",
        retrieval_configuration=RetrievalConfig(enabled=True, top_k=3),
    )
    assert ObservabilityRecord.model_validate_json(r.model_dump_json()) == r


# --- Configuration schemas --------------------------------------------------
def test_model_config_accepts_placeholders_and_validates_ranges():
    assert ModelConfig().model_name is None
    with pytest.raises(ValidationError):
        ModelConfig(temperature=-0.1)
    with pytest.raises(ValidationError):
        ModelConfig(top_p=1.5)


def test_retrieval_overlap_must_be_smaller_than_chunk():
    with pytest.raises(ValidationError, match="chunk_overlap"):
        RetrievalConfig(chunk_size=100, chunk_overlap=100)


def test_experiment_metadata_and_fault_metadata():
    fault = FaultInjectionMetadata(fault_id="f1", fault_type="test_fault", severity=0.5)
    meta = ExperimentMetadata(
        experiment_id="exp_test", experiment_name="unit", dataset_name="ragtruth",
        random_seed=42, model=ModelConfig(model_name="m"), fault_injection=fault,
    )
    assert meta.dataset_name is DatasetName.RAGTRUTH
    with pytest.raises(ValidationError):
        FaultInjectionMetadata(fault_id="f1", fault_type="x", severity=2.0)
    with pytest.raises(ValidationError):
        ExperimentMetadata(experiment_id="e", experiment_name="n", dataset_name="qasper",
                           random_seed=1, sample_size=0)


# --- Task-specific dataset records -------------------------------------------
def test_task_specific_records_default_dataset_name():
    q = QasperRecord(sample_id="p1_q1", paper_id="p1", question_id="q1", question="Q?")
    s = SummEvalRecord(sample_id="d1_M1", document_id="d1", system_id="M1", summary="S.",
                       human_scores={"coherence": 3.0})
    r = RAGTruthRecord(sample_id="r1", source_id="s1", response="R.")
    assert (q.dataset_name, s.dataset_name, r.dataset_name) == (
        DatasetName.QASPER, DatasetName.SUMMEVAL, DatasetName.RAGTRUTH)
    assert r.has_hallucination is False


def test_ragtruth_spans():
    r = RAGTruthRecord(sample_id="r1", source_id="s1", response="abc",
                       hallucination_spans=[HallucinationSpan(start=0, end=2)])
    assert r.has_hallucination
    with pytest.raises(ValidationError):
        HallucinationSpan(start=5, end=1)


def test_evaluation_result_requires_metric_value():
    with pytest.raises(ValidationError):
        EvaluationResult(experiment_id="e", dataset_name="qasper", metric_name="answer_f1")
