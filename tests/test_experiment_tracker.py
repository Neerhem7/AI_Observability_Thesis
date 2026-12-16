"""Tests for experiment IDs, record persistence, logging and evaluation helpers."""

import logging
import re

import pandas as pd
import pytest

from src.evaluation import make_evaluation_result
from src.experiment_tracker import (
    ExperimentTracker,
    append_jsonl,
    generate_experiment_id,
    read_jsonl,
    save_records_csv,
)
from src.observability import LatencyTimer, estimate_cost, setup_logging
from src.schemas import ExperimentMetadata, ObservabilityRecord


@pytest.fixture
def metadata() -> ExperimentMetadata:
    return ExperimentMetadata(
        experiment_id=generate_experiment_id("test"),
        experiment_name="unit_test",
        dataset_name="qasper",
        random_seed=42,
    )


def _record(exp_id: str, i: int = 0) -> ObservabilityRecord:
    return ObservabilityRecord(
        experiment_id=exp_id, dataset_name="qasper", sample_id=f"s{i}",
        latency_ms=1.0, input_tokens=2, output_tokens=3,
    )


def test_experiment_id_format_and_uniqueness():
    ids = {generate_experiment_id("qasper") for _ in range(50)}
    assert len(ids) == 50
    assert all(re.fullmatch(r"qasper_\d{8}T\d{6}Z_[0-9a-f]{6}", i) for i in ids)


def test_tracker_creates_run_dir_and_saves_metadata(tmp_config, metadata):
    tracker = ExperimentTracker.from_config(metadata, tmp_config)
    assert tracker.run_dir.is_dir()
    path = tracker.save_metadata()
    assert ExperimentMetadata.model_validate_json(path.read_text()) == metadata


def test_tracker_jsonl_round_trip_and_append(tmp_config, metadata):
    tracker = ExperimentTracker.from_config(metadata, tmp_config)
    records = [_record(metadata.experiment_id, i) for i in range(3)]
    assert tracker.log_observations(records[:2]) == 2
    assert tracker.log_observations(records[2:]) == 1  # appends
    assert tracker.load_observations() == records


def test_tracker_rejects_records_from_other_experiment(tmp_config, metadata):
    tracker = ExperimentTracker.from_config(metadata, tmp_config)
    with pytest.raises(ValueError, match="different experiment"):
        tracker.log_observations([_record("someone_else")])


def test_tracker_logs_evaluations(tmp_config, metadata):
    tracker = ExperimentTracker.from_config(metadata, tmp_config)
    res = make_evaluation_result(metadata.experiment_id, "qasper", "answer_f1", 0.5, sample_id="s0")
    tracker.log_evaluations([res])
    assert tracker.load_evaluations() == [res]


def test_evaluation_metrics_are_task_specific():
    with pytest.raises(ValueError, match="not registered"):
        make_evaluation_result("e", "qasper", "span_f1", 0.1)  # RAGTruth metric
    make_evaluation_result("e", "ragtruth", "span_f1", 0.1)


def test_csv_and_generic_jsonl(tmp_path, metadata):
    records = [_record(metadata.experiment_id, i) for i in range(2)]
    csv_path = save_records_csv(records, tmp_path / "nested" / "obs.csv")
    df = pd.read_csv(csv_path)
    assert len(df) == 2 and "latency_ms" in df.columns

    jl = tmp_path / "x.jsonl"
    append_jsonl([{"a": 1}, {"a": 2}], jl)
    assert read_jsonl(jl) == [{"a": 1}, {"a": 2}]


def test_estimate_cost_never_guesses():
    assert estimate_cost(1000, 1000, None, 2.0) is None
    assert estimate_cost(None, 1000, 1.0, 2.0) is None
    assert estimate_cost(1000, 500, 1.0, 2.0) == pytest.approx(2.0)


def test_latency_timer():
    with LatencyTimer() as t:
        sum(range(1000))
    assert t.elapsed_ms is not None and t.elapsed_ms >= 0


def test_setup_logging_is_idempotent_and_writes_file(tmp_config):
    try:
        setup_logging(tmp_config)
        logger = setup_logging(tmp_config)  # second call must not duplicate handlers
        tagged = [h for h in logging.getLogger().handlers if getattr(h, "_thesis_handler", False)]
        assert len(tagged) == 2  # console + file
        logger.info("hello")
        for h in tagged:
            h.flush()
        log_file = tmp_config["observability"]["logging"]["log_file"]
        assert "hello" in open(log_file, encoding="utf-8").read()
    finally:
        for h in [h for h in logging.getLogger().handlers if getattr(h, "_thesis_handler", False)]:
            logging.getLogger().removeHandler(h)
            h.close()
