"""Evaluate a QA experiment run against the QASPER reference annotations.

Examples::

    # Latest mock run on the validation split (pipeline test only)
    python -m src.evaluation.run_evaluation --dataset qasper --experiment mock --split validation
    # A specific real-model run
    python -m src.evaluation.run_evaluation --dataset qasper --experiment baseline --run-id <run_id>
    # Only questions whose annotators agree on one answer type
    python -m src.evaluation.run_evaluation --experiment baseline --run-id <run_id> --answer-type yes_no

Inputs are read-only: ``results/experiments/qasper/<experiment>/<run_id>/`` and
the processed papers file recorded in its run metadata (its SHA-256 is checked).

Outputs: ``results/evaluations/qasper/<experiment>/<run_id>/`` (or a
``answer_type_<type>/`` subfolder when filtering)::

    evaluation_records.jsonl          one QAEvaluationRecord per question
    evaluation_summary.json           aggregate + per-type + official cross-check
    evaluation_report.md              human-readable report
    answer_type_breakdown.csv         three labelled per-type views
    evidence_evaluation_summary.json  evidence statistics
    evaluation_results_long.jsonl     EvaluationResult rows (one metric per row)
    evaluation_metadata.json          inputs, hashes, settings, evaluator version
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_config, resolve_path
from src.evaluation import make_evaluation_result
from src.evaluation.qasper_evaluation import (
    ANSWER_TYPES,
    EVALUATOR_VERSION,
    breakdown_rows,
    evaluate_record,
    report_markdown,
    summarize,
)
from src.experiment_tracker import append_jsonl, generate_experiment_id, read_jsonl, save_json
from src.observability import setup_logging
from src.schemas import QAEvaluationRecord, QAExperimentRecord, QasperPaper

logger = logging.getLogger("src.evaluation.run_evaluation")

OFFICIAL_EVALUATOR_SOURCE = {
    "url": "https://github.com/allenai/qasper-led-baseline/blob/main/scripts/evaluator.py",
    "license": "Apache-2.0",
    "sha256_of_source_file": "781aba7cd8e524bef4f0a1b4bf3504e5b02cb1d8d5bf32a8f0a89dfa83e86bfe",
    "retrieved": "2026-12-13",
}


class EvaluationInputError(RuntimeError):
    pass


def experiments_dir(config: dict[str, Any]) -> Path:
    return resolve_path((config.get("outputs") or {}).get("experiment_results_dir", "results/experiments")) / "qasper"


def evaluations_dir(config: dict[str, Any]) -> Path:
    return resolve_path((config.get("outputs") or {}).get("evaluation_results_dir", "results/evaluations")) / "qasper"


def find_run(config: dict[str, Any], experiment: str, run_id: str | None, split: str | None) -> Path:
    base = experiments_dir(config) / experiment
    if run_id:
        run_dir = base / run_id
        if not run_dir.is_dir():
            raise EvaluationInputError(f"Run {run_id} not found in {base}")
        return run_dir
    candidates = []
    for d in sorted(base.glob("*/")) if base.exists() else []:
        meta_path = d / "run_metadata.json"
        if meta_path.exists() and (split is None or json.loads(meta_path.read_text())["split"] == split):
            candidates.append(d)
    if not candidates:
        raise EvaluationInputError(f"No {experiment} runs for split={split} in {base}")
    return candidates[-1]  # run IDs sort chronologically


def read_qa_records(path: Path) -> list[QAExperimentRecord]:
    """Read-only: an incomplete last line (interrupted run) is ignored with a warning."""
    lines = path.read_text(encoding="utf-8").split("\n")
    records = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            records.append(QAExperimentRecord.model_validate_json(line))
        except ValueError:
            if i == len(lines) - 1:
                logger.warning("Ignoring incomplete last line of %s", path)
            else:
                raise
    return records


def load_papers(run_meta: dict[str, Any]) -> dict[str, QasperPaper]:
    inputs = run_meta["config_snapshot"]["inputs"]
    path = resolve_path(inputs["papers_file"])
    if not path.exists():
        raise EvaluationInputError(f"Papers file used by the run is missing: {path}")
    expected = inputs.get("papers_sha256")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if expected and actual != expected:
        raise EvaluationInputError(
            f"{path} changed since the run (sha256 {actual} != {expected}); "
            "re-create the processed data or evaluate with the original files."
        )
    return {p.paper_id: p for p in read_jsonl(path, QasperPaper)}


def run_evaluation(
    config: dict[str, Any],
    experiment: str,
    run_id: str | None = None,
    split: str | None = None,
    answer_type: str | None = None,
    text_evidence_only: bool = False,
    overwrite: bool = False,
) -> tuple[Path, dict[str, Any]]:
    run_dir = find_run(config, experiment, run_id, split)
    run_meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf-8"))
    if split and run_meta["split"] != split:
        raise EvaluationInputError(f"Run {run_dir.name} is on split {run_meta['split']}, not {split}")
    qa_records = read_qa_records(run_dir / "qa_records.jsonl")
    if not qa_records:
        raise EvaluationInputError(f"No QA records in {run_dir}")
    is_mock = run_meta["config_snapshot"].get("is_mock", False)
    if (experiment == "mock") != is_mock:
        raise EvaluationInputError("Run folder and is_mock flag disagree; refusing to mix mock and real results.")
    papers = load_papers(run_meta)

    out_dir = evaluations_dir(config) / experiment / run_dir.name
    if answer_type:
        out_dir = out_dir / f"answer_type_{answer_type}"
    if (out_dir / "evaluation_records.jsonl").exists() and not overwrite:
        raise EvaluationInputError(f"Evaluation already exists in {out_dir}; pass --overwrite to replace it.")
    out_dir.mkdir(parents=True, exist_ok=True)

    evaluation_id = generate_experiment_id("qasper_eval")
    evaluations = [
        evaluate_record(r, papers.get(r.paper_id), evaluation_id, text_evidence_only) for r in qa_records
    ]
    if answer_type:
        keep = {e.question_id for e in evaluations if e.signals.answer_type == answer_type}
        qa_records = [r for r in qa_records if r.question_id in keep]
        evaluations = [e for e in evaluations if e.question_id in keep]
        logger.info("Answer-type filter %s: %d questions", answer_type, len(evaluations))

    planned = run_meta["config_snapshot"].get("selected_question_ids", [])
    evaluated_at = datetime.now(timezone.utc).isoformat()
    context = {
        "evaluation_id": evaluation_id,
        "experiment_id": run_meta["experiment_id"],
        "provider": qa_records[0].provider if qa_records else None,
        "model_name": qa_records[0].model_name if qa_records else None,
        "split": run_meta["split"],
        "evaluated_at": evaluated_at,
        "evaluator_version": EVALUATOR_VERSION,
        "text_evidence_only": text_evidence_only,
        "answer_type_filter": answer_type,
        "run_complete": answer_type is not None or len(qa_records) >= len(planned),
        "run_questions_planned": len(planned),
    }
    summary = summarize(qa_records, evaluations, context, text_evidence_only)

    records_path = out_dir / "evaluation_records.jsonl"
    records_path.unlink(missing_ok=True)
    append_jsonl(evaluations, records_path)
    save_json(summary, out_dir / "evaluation_summary.json")
    save_json({"evaluation_id": evaluation_id, **summary["evidence"]}, out_dir / "evidence_evaluation_summary.json")
    (out_dir / "evaluation_report.md").write_text(report_markdown(summary), encoding="utf-8")
    pd.DataFrame(breakdown_rows(summary)).to_csv(out_dir / "answer_type_breakdown.csv", index=False)
    long_path = out_dir / "evaluation_results_long.jsonl"
    long_path.unlink(missing_ok=True)
    append_jsonl(to_evaluation_results(evaluations), long_path)
    save_json({
        "evaluation_id": evaluation_id,
        "evaluated_at": evaluated_at,
        "evaluator_version": EVALUATOR_VERSION,
        "official_evaluator": OFFICIAL_EVALUATOR_SOURCE,
        "source_run": {"experiment": experiment, "run_dir": str(run_dir.relative_to(resolve_path("."))) if run_dir.is_relative_to(resolve_path(".")) else str(run_dir),
                       "experiment_id": run_meta["experiment_id"], "is_mock": is_mock,
                       "qa_records_sha256": hashlib.sha256((run_dir / "qa_records.jsonl").read_bytes()).hexdigest()},
        "papers_input": run_meta["config_snapshot"]["inputs"],
        "settings": {"text_evidence_only": text_evidence_only, "answer_type_filter": answer_type},
    }, out_dir / "evaluation_metadata.json")
    logger.info(
        "Evaluated %d/%d questions of %s -> %s%s",
        summary["counts"]["questions_evaluated"], summary["counts"]["questions_in_run"],
        run_meta["experiment_id"], out_dir, " (MOCK RUN: not model performance)" if is_mock else "",
    )
    if not summary["official_evaluator"]["consistent_with_per_question_scores"]:
        logger.error("Per-question scores do not reproduce the official evaluator; investigate before use.")
    return out_dir, summary


def to_evaluation_results(evaluations: list[QAEvaluationRecord]) -> list[Any]:
    """Long-format EvaluationResult rows (existing schema and metric registry)."""
    rows = []
    for e in evaluations:
        s = e.signals
        if s.evaluation_status != "evaluated":
            continue
        metrics = {
            "exact_match": s.answer_exact_match, "answer_precision": s.answer_precision,
            "answer_recall": s.answer_recall, "answer_f1": s.answer_f1,
            "evidence_precision": s.evidence_precision, "evidence_recall": s.evidence_recall,
            "evidence_f1": s.evidence_f1, "evidence_coverage": s.evidence_coverage,
            "yes_no_agreement": s.yes_no_agreement,
        }
        for name, value in metrics.items():
            if value is None:
                continue
            rows.append(make_evaluation_result(
                e.experiment_id, "qasper", name, float(value), sample_id=e.question_id,
                evaluator=f"{EVALUATOR_VERSION} (official QASPER evaluator functions)",
                details={"evaluation_id": e.evaluation_id, "answer_type": s.answer_type,
                         "best_reference_type": s.best_reference_type, "is_mock": e.is_mock},
            ))
    return rows


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate a QASPER QA run against reference annotations")
    p.add_argument("--config", default=None)
    p.add_argument("--dataset", choices=["qasper"], default="qasper")
    p.add_argument("--experiment", choices=["baseline", "mock"], required=True,
                   help="baseline = real-provider runs, mock = mock-provider runs (pipeline tests)")
    p.add_argument("--run-id", default=None, help="Default: latest run of this experiment (and split)")
    p.add_argument("--split", choices=["train", "validation", "test"], default=None)
    p.add_argument("--answer-type", choices=[*ANSWER_TYPES, "mixed"], default=None,
                   help="Only questions whose annotators agree on this type (or 'mixed')")
    p.add_argument("--text-evidence-only", action="store_true",
                   help="Ignore figure/table evidence (official evaluator option)")
    p.add_argument("--overwrite", action="store_true", help="Replace an existing evaluation of this run")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    setup_logging(config)
    try:
        run_evaluation(config, args.experiment, args.run_id, args.split, args.answer_type,
                       args.text_evidence_only, args.overwrite)
    except (EvaluationInputError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
