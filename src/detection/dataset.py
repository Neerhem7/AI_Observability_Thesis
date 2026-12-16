"""Build the detection dataset from fault-injection runs (one run per official split).

One row per controlled case. Columns:

* identifiers (``experiment_case_id``, ``original_question_id``, ``paper_id``, ``split``, ...)
* labels from the injection process (``failure_type``, ``failure_category``, ``is_injected``)
* runtime features ``q_*`` (from ``QAQualitySignals`` of the record the case produced)
  and ``o_*`` (from its ``ObservabilityRecord``), see ``features.py``
* offline evaluation columns ``eval_*`` (audit/analysis only)

Inputs are only read. Runs are refused if they mix mock and real providers,
models or splits, if a split appears twice, if their split-integrity check
failed, or if a question/paper appears in more than one split.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.detection.features import CLAIM_VALUES, ERROR_KINDS, STATUS_VALUES
from src.schemas import FaultCaseSignals, QAExperimentRecord

SPLITS = ("train", "validation", "test")
SEMANTIC_TYPES = ("retrieval_failure", "evidence_failure", "generation_failure")
OPERATIONAL_TYPES = ("latency_anomaly", "execution_error")
CATEGORY_ORDER = SEMANTIC_TYPES + OPERATIONAL_TYPES


class DetectionInputError(RuntimeError):
    pass


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _bool(v: Any) -> float:
    return np.nan if v is None else float(bool(v))


def _num(v: Any) -> float:
    return np.nan if v is None else float(v)


def quality_features(record: QAExperimentRecord) -> dict[str, float]:
    """Response-side features. All NaN when no response was received (never filled in)."""
    q = record.quality_signals
    names = ["q_response_format_valid", "q_answer_present", "q_answer_length", "q_answer_length_words",
             "q_evidence_present", "q_evidence_count", "q_evidence_length", "q_evidence_in_context_ratio",
             "q_format_issue_count"] + [f"q_claim_{v}" for v in CLAIM_VALUES]
    if q is None:
        return {n: np.nan for n in names}
    out = {
        "q_response_format_valid": _bool(q.response_format_valid),
        "q_answer_present": _bool(q.answer_present),
        "q_answer_length": _num(q.answer_length),
        "q_answer_length_words": _num(q.answer_length_words),
        "q_evidence_present": _bool(q.evidence_present),
        "q_evidence_count": _num(q.evidence_count),
        "q_evidence_length": _num(q.evidence_length),
        "q_evidence_in_context_ratio": _num(q.evidence_in_context_ratio),  # NaN without quotes
        "q_format_issue_count": float(len(q.format_issues)),
    }
    out.update({f"q_claim_{v}": float(q.answerability_claim == v) for v in CLAIM_VALUES})
    return out


def operational_features(record: QAExperimentRecord) -> dict[str, float]:
    o = record.operational_signals
    status = record.execution_status.value
    err = o.error_type if o.error_type != "invalid_output" else None
    out = {
        "o_latency_ms": _num(o.latency_ms),
        "o_total_latency_ms": _num(o.total_latency_ms),
        "o_attempts": _num(o.attempts),
        "o_failed_attempts": float(len((o.extra or {}).get("failed_attempt_kinds") or [])),
        "o_request_success": _bool(o.request_success),
        "o_input_tokens": _num(o.input_tokens),     # null stays NaN (no invented counts)
        "o_output_tokens": _num(o.output_tokens),
        "o_total_tokens": _num(o.total_tokens),
        "o_estimated_cost": _num(o.estimated_cost),  # only with documented pricing
    }
    out.update({f"o_status_{v}": float(status == v) for v in STATUS_VALUES})
    out.update({f"o_error_{v}": float(err == v) for v in ERROR_KINDS})
    return out


def load_run(run_dir: Path) -> pd.DataFrame:
    meta = json.loads((run_dir / "run_metadata.json").read_text())
    integrity = json.loads((run_dir / "split_integrity.json").read_text())
    if not integrity.get("passed") or not integrity.get("input_files_unchanged"):
        raise DetectionInputError(f"{run_dir.name}: split-integrity check failed or inputs changed")
    records = {}
    for name in ("qa_records.jsonl", "modified_responses.jsonl"):
        for row in _read_jsonl(run_dir / name):
            r = QAExperimentRecord.model_validate(row)
            records[r.experiment_case_id] = r
    rows = []
    for s in _read_jsonl(run_dir / "case_signals.jsonl"):
        sig = FaultCaseSignals.model_validate(s)
        rec = records.get(sig.experiment_case_id)
        if rec is None:
            raise DetectionInputError(f"No QA record for case {sig.experiment_case_id}")
        if sig.split != meta["split"]:
            raise DetectionInputError(f"Case {sig.experiment_case_id} split {sig.split} != run split")
        row = {
            "experiment_case_id": sig.experiment_case_id, "original_case_id": sig.original_case_id,
            "original_question_id": sig.original_question_id, "paper_id": sig.paper_id,
            "split": sig.split, "fault_run_id": sig.fault_run_id, "provider": sig.provider,
            "model_name": sig.model_name, "is_mock": sig.is_mock,
            "failure_type": sig.failure_type.value, "failure_category": sig.failure_category.value,
            "is_injected": sig.is_injected, "response_origin": sig.response_origin.value,
            "measured_on": sig.operational.measured_on,
            "removed_evidence_passages": sig.context.removed_evidence_passages,
            "injected_irrelevant_passages": sig.context.injected_irrelevant_passages,
            "ctx_context_length": float(sig.context.context_length),
            "ctx_number_of_paragraphs": float(sig.context.number_of_paragraphs),
            "ctx_context_truncated": float(sig.context.context_truncated),
            "eval_answer_f1": sig.quality.answer_f1, "eval_answer_precision": sig.quality.answer_precision,
            "eval_answer_recall": sig.quality.answer_recall,
            "eval_answer_exact_match": sig.quality.answer_exact_match,
            "eval_evidence_f1": sig.quality.evidence_f1, "eval_evidence_coverage": sig.quality.evidence_coverage,
            "eval_evaluation_status": sig.quality.evaluation_status,
            "eval_evidence_match_status": sig.quality.evidence_match_status,
            "eval_reference_evidence_available": sig.quality.reference_evidence_available,
            "eval_gold_evidence_items_in_context": sig.context.gold_evidence_items_in_context,
            "response_received": rec.quality_signals is not None,
        }
        row.update(quality_features(rec))
        row.update(operational_features(rec))
        rows.append(row)
    if not rows:
        raise DetectionInputError(f"{run_dir.name}: no cases")
    return pd.DataFrame(rows)


def run_info(run_dir: Path) -> dict[str, Any]:
    meta = json.loads((run_dir / "run_metadata.json").read_text())
    return {"fault_run_id": meta["fault_run_id"], "split": meta["split"],
            "is_mock": meta["provider"]["is_mock"], "provider": meta["provider"]["provider"],
            "model": meta["provider"]["model"], "injector_version": meta["injector_version"],
            "prompt_version": meta["prompt"]["version"], "base_seed": meta["base_seed"],
            "questions": len(meta["selected_question_ids"]), "path": str(run_dir)}


def build_dataset(run_dirs: dict[str, Path]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Concatenate one fault run per split; validate consistency and split disjointness."""
    if set(run_dirs) - set(SPLITS):
        raise DetectionInputError(f"Unknown splits {sorted(set(run_dirs) - set(SPLITS))}")
    infos = {s: run_info(d) for s, d in run_dirs.items()}
    for s, info in infos.items():
        if info["split"] != s:
            raise DetectionInputError(f"Run {info['fault_run_id']} is split {info['split']}, not {s}")
    for key in ("is_mock", "provider", "model", "injector_version", "prompt_version"):
        values = {i[key] for i in infos.values()}
        if len(values) > 1:
            raise DetectionInputError(f"Runs disagree on {key}: {values} (mock/real or models must not be mixed)")
    df = pd.concat([load_run(d) for d in run_dirs.values()], ignore_index=True)
    for col in ("original_question_id", "paper_id"):
        per = df.groupby(col)["split"].nunique()
        if (per > 1).any():
            raise DetectionInputError(f"{col} appears in several splits: {list(per[per > 1].index)[:5]}")
    if df["experiment_case_id"].duplicated().any():
        raise DetectionInputError("Duplicate experiment_case_id")
    df["split"] = pd.Categorical(df["split"], categories=list(SPLITS))
    return df.sort_values(["split", "original_question_id", "experiment_case_id"]).reset_index(drop=True), infos


# ---------------------------------------------------------------------------
# Tasks and eligibility
# ---------------------------------------------------------------------------
TASKS = {
    # name: (positive failure types, negative failure types, description)
    "binary": (CATEGORY_ORDER, ("none",), "Task A: any injected failure (1) vs normal (0)"),
    "semantic_vs_normal": (SEMANTIC_TYPES, ("none",), "Task B: semantic failure family vs normal "
                                                     "(operational cases excluded)"),
    "operational_vs_normal": (OPERATIONAL_TYPES, ("none",), "Task B: operational family vs normal "
                                                           "(semantic cases excluded)"),
}
REGIMES = {
    "common": "cases where every detector has its inputs (a response was received)",
    "full": "each detector's own eligible cases",
}


def task_frame(df: pd.DataFrame, task: str) -> pd.DataFrame:
    """Rows of the task with the binary target ``y`` (from the injection label only)."""
    pos, neg, _ = TASKS[task]
    sub = df[df["failure_type"].isin(pos + neg)].copy()
    sub["y"] = sub["failure_type"].isin(pos).astype(int)
    return sub


def eligible(df: pd.DataFrame, detector: str, regime: str) -> pd.Series:
    """Quality features exist only if a response was received; operational always."""
    has_response = df["response_received"].astype(bool)
    if regime == "common":
        return has_response
    if detector == "quality_only":
        return has_response
    return pd.Series(True, index=df.index)


def sample_counts(df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split in SPLITS:
        part = df[df["split"] == split]
        out[split] = {
            "cases": int(len(part)),
            "questions": int(part["original_question_id"].nunique()),
            "papers": int(part["paper_id"].nunique()),
            "by_failure_type": {k: int(v) for k, v in part["failure_type"].value_counts().items()},
            "response_received": int(part["response_received"].sum()),
            "no_response": int((~part["response_received"].astype(bool)).sum()),
        }
    return out
