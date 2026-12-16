"""Task-specific evaluation.

The three datasets are evaluated differently, so metrics are registered per
dataset instead of assuming one shared metric set. All results are stored as
``EvaluationResult`` rows (long format).

STATUS: QASPER evaluation is implemented (``qasper_*`` modules in this package,
CLI ``python -m src.evaluation.run_evaluation``). SummEval metric-vs-human
evaluation is implemented in ``src.evaluation.summeval`` (CLI
``python -m src.evaluation.summeval.run``). RAGTruth is still a placeholder.
"""

from __future__ import annotations

from typing import Any

from src.schemas import DatasetName, EvaluationResult

# Metrics each dataset may report. Extend deliberately when a new metric is
# justified in the thesis methodology.
TASK_METRICS: dict[DatasetName, frozenset[str]] = {
    # QASPER (Dasigi et al., 2021): official Answer-F1 and Evidence-F1.
    # Precision/recall/coverage/yes-no agreement are documented additions
    # (see src/evaluation/qasper_answer_eval.py and qasper_evidence_eval.py).
    DatasetName.QASPER: frozenset({
        "answer_f1", "evidence_f1", "exact_match",
        "answer_precision", "answer_recall",
        "evidence_precision", "evidence_recall", "evidence_coverage",
        "yes_no_agreement",
    }),
    # SummEval: agreement between automatic/LLM scores and human judgements,
    # per dimension (coherence, consistency, fluency, relevance).
    DatasetName.SUMMEVAL: frozenset({
        "spearman", "kendall", "pearson", "llm_judge_score",
    }),
    # RAGTruth: hallucination detection at response and span level.
    DatasetName.RAGTRUTH: frozenset({
        "response_precision", "response_recall", "response_f1",
        "span_precision", "span_recall", "span_f1",
    }),
}


def validate_metric_name(dataset_name: DatasetName | str, metric_name: str) -> None:
    """Raise if ``metric_name`` is not registered for ``dataset_name``."""
    ds = DatasetName(dataset_name)
    if metric_name not in TASK_METRICS[ds]:
        raise ValueError(
            f"Metric '{metric_name}' is not registered for {ds.value}. "
            f"Allowed: {sorted(TASK_METRICS[ds])}"
        )


def make_evaluation_result(
    experiment_id: str,
    dataset_name: DatasetName | str,
    metric_name: str,
    metric_value: float,
    sample_id: str | None = None,
    evaluator: str | None = None,
    details: dict[str, Any] | None = None,
) -> EvaluationResult:
    """Create a validated EvaluationResult using only registered metrics."""
    validate_metric_name(dataset_name, metric_name)
    return EvaluationResult(
        experiment_id=experiment_id,
        dataset_name=DatasetName(dataset_name),
        sample_id=sample_id,
        metric_name=metric_name,
        metric_value=metric_value,
        evaluator=evaluator,
        details=details or {},
    )


# ---------------------------------------------------------------------------
# PLACEHOLDERS: task-specific metric computation
# ---------------------------------------------------------------------------
def evaluate_qasper(qa_records: Any, papers: Any, text_evidence_only: bool = False) -> list[EvaluationResult]:
    """Evaluate QAExperimentRecords against their reference annotations.

    Returns long-format ``EvaluationResult`` rows. The full per-question records and
    summaries are produced by ``src.evaluation.run_evaluation``.
    """
    from src.evaluation.qasper_evaluation import evaluate_record  # lazy: avoids import cycle
    from src.evaluation.run_evaluation import to_evaluation_results
    from src.experiment_tracker import generate_experiment_id

    evaluation_id = generate_experiment_id("qasper_eval")
    evaluations = [
        evaluate_record(r, papers.get(r.paper_id), evaluation_id, text_evidence_only) for r in qa_records
    ]
    return to_evaluation_results(evaluations)


def evaluate_summeval(config: dict[str, Any] | None = None, n_boot: int | None = None) -> list[EvaluationResult]:
    """Correlate automatic summary metrics with SummEval human ratings.

    Runs the full evaluation (``src.evaluation.summeval.run``), writing a new run folder
    under ``results/evaluation/summeval/``, and returns its correlations as long-format
    ``EvaluationResult`` rows (metric_name = pearson | spearman).
    """
    from src.config import load_config
    from src.evaluation.summeval.run import run  # lazy: optional dependencies

    out = run(config or load_config(), n_boot=n_boot)
    lines = (out / "evaluation_results_long.jsonl").read_text(encoding="utf-8").splitlines()
    return [EvaluationResult.model_validate_json(line) for line in lines if line.strip()]


def evaluate_ragtruth(*args: Any, **kwargs: Any) -> list[EvaluationResult]:
    """PLACEHOLDER: response- and span-level hallucination detection P/R/F1."""
    raise NotImplementedError("RAGTruth evaluation is planned for notebook 04.")
