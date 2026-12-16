"""Baseline QASPER question answering experiment (CLI + runner).

Examples::

    python -m src.experiments.run_qa --dataset qasper --split validation --pilot --provider mock
    python -m src.experiments.run_qa --dataset qasper --split validation --pilot \\
        --provider openai --model <model-id> --num-questions 5
    python -m src.experiments.run_qa --resume <run_id>            # continue an interrupted run
    python -m src.experiments.run_qa --resume <run_id> --retry-failed

Per question: build the paper context -> prompt -> provider call (with retries)
-> parse -> operational/quality/context signals -> append one record to
``qa_records.jsonl`` (flushed and fsynced) -> next question.

Output (never overwritten; one folder per run)::

    results/experiments/qasper/baseline/<run_id>/   real providers
    results/experiments/qasper/mock/<run_id>/       mock provider (kept apart on purpose)
        run_metadata.json     configuration, model, prompt, inputs, selected questions
        qa_records.jsonl      one QAExperimentRecord per question
        summary.json          descriptive statistics of the recorded signals
        failed_attempts.jsonl earlier failed records replaced by --retry-failed (if any)

Generated answers are NOT evaluated here; nothing is labelled correct or wrong.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import statistics
import sys
import time
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from src.config import get_dataset_config, load_config, load_env_file, resolve_path
from src.experiment_tracker import generate_experiment_id, get_git_commit, read_jsonl, save_json
from src.experiments.qa_signals import (
    Pricing,
    context_signals,
    execution_status,
    operational_signals,
    quality_signals,
)
from src.experiments.qasper_context import (
    TRUNCATION_STRATEGY,
    ContextSettings,
    build_paper_context,
)
from src.experiments.qasper_prompt import (
    PROMPT_VERSION,
    SYSTEM_INSTRUCTION,
    build_user_prompt,
    parse_response,
    prompt_sha256,
    template_fingerprint,
)
from src.llm import LLMProvider, LLMRequest, ProviderError, create_provider
from src.llm.mock_provider import MOCK_MODEL_NAME
from src.llm.retry import RetryPolicy, call_with_retries
from src.observability import setup_logging
from src.preprocessing import deterministic_sample
from src.schemas import (
    ApplicationStatus,
    DatasetName,
    ExperimentMetadata,
    ModelConfig,
    QAExperimentRecord,
    QasperPaper,
    QasperRecord,
    RetrievalConfig,
)

logger = logging.getLogger("src.experiments.run_qa")

METADATA_FILE = "run_metadata.json"
RECORDS_FILE = "qa_records.jsonl"
SUMMARY_FILE = "summary.json"
FAILED_ARCHIVE_FILE = "failed_attempts.jsonl"
PARTIAL_LINE_FILE = "qa_records.partial_line.txt"

# Statuses meaning "the model answered" (done, not repeated on resume).
COMPLETED_STATUSES = {ApplicationStatus.SUCCESS.value, ApplicationStatus.INVALID_OUTPUT.value}
FAILED_STATUSES = {ApplicationStatus.ERROR.value, ApplicationStatus.TIMEOUT.value}


class RunAborted(RuntimeError):
    """The run stopped early (fatal provider error or too many consecutive failures)."""


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RunSettings:
    dataset: str
    split: str
    pilot: bool
    provider: str
    model: str | None
    seed: int
    num_questions: int | None = None
    question_ids: tuple[str, ...] = ()
    temperature: float | None = 0.0
    top_p: float | None = None
    max_output_tokens: int | None = 512
    timeout_seconds: float | None = 60.0
    json_mode: bool = False
    context: ContextSettings = field(default_factory=ContextSettings)
    retry: RetryPolicy = field(default_factory=RetryPolicy)
    abort_after_consecutive_failures: int = 5
    confirm_paid_run_above: int = 25

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["question_ids"] = list(self.question_ids)
        return d


def settings_from_config(config: dict[str, Any], **overrides: Any) -> RunSettings:
    """Build settings from the YAML config; non-None keyword overrides win (CLI)."""
    qa = config.get("qa_experiment") or {}
    ctx = qa.get("context") or {}
    exe = qa.get("execution") or {}
    model = config.get("model") or {}
    qasper = get_dataset_config(config, "qasper")
    base = dict(
        dataset="qasper",
        split=qasper.get("split") or "validation",
        pilot=bool((qasper.get("pilot") or {}).get("enabled", True)),
        provider=model.get("provider") or "mock",
        model=model.get("model_name"),
        seed=int(config["random_seed"]),
        num_questions=qa.get("num_questions"),
        temperature=model.get("temperature"),
        top_p=model.get("top_p"),
        max_output_tokens=model.get("max_output_tokens"),
        timeout_seconds=model.get("timeout_seconds"),
        json_mode=bool(qa.get("json_mode", False)),
        context=ContextSettings(
            max_context_tokens=ctx.get("max_context_tokens", 16000),
            chars_per_token=float(ctx.get("chars_per_token", 4.0)),
            include_figure_captions=bool(ctx.get("include_figure_captions", True)),
        ),
        retry=RetryPolicy(
            max_retries=int(exe.get("max_retries", 3)),
            initial_backoff_seconds=float(exe.get("initial_backoff_seconds", 2.0)),
            max_backoff_seconds=float(exe.get("max_backoff_seconds", 60.0)),
        ),
        abort_after_consecutive_failures=int(exe.get("abort_after_consecutive_failures", 5)),
        confirm_paid_run_above=int(exe.get("confirm_paid_run_above", 25)),
    )
    ctx_overrides = {k: overrides.pop(k) for k in ("max_context_tokens",) if k in overrides}
    base.update({k: v for k, v in overrides.items() if v is not None})
    settings = RunSettings(**base)
    if ctx_overrides.get("max_context_tokens") is not None:
        settings = replace(settings, context=replace(settings.context, **ctx_overrides))
    if settings.provider == "mock" and not (settings.model or "").startswith("mock"):
        # Never label mock output with a real model's name (e.g. from model.model_name).
        settings = replace(settings, model=MOCK_MODEL_NAME)
    if settings.provider != "mock" and (settings.model or "").startswith("mock"):
        raise ValueError("A mock model id cannot be used with a real provider.")
    return settings


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_processed_qasper(
    config: dict[str, Any], split: str, pilot: bool
) -> tuple[list[QasperRecord], dict[str, QasperPaper], dict[str, Any]]:
    """Read processed QASPER questions + papers for one split (from the dataset pipeline)."""
    mode = "pilot" if pilot else "full"
    base = get_dataset_config(config, "qasper")["processed_dir"] / mode
    q_path = base / f"qasper_{split}_questions.jsonl"
    p_path = base / f"qasper_{split}_papers.jsonl"
    if not q_path.exists() or not p_path.exists():
        raise FileNotFoundError(
            f"Processed QASPER files not found in {base}. Run first: "
            f"python -m src.data.qasper_pipeline preprocess --{mode}"
        )
    records = read_jsonl(q_path, QasperRecord)
    papers = {p.paper_id: p for p in read_jsonl(p_path, QasperPaper)}
    manifest_path = base / "preprocessing_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    hashes = manifest.get("output_files_sha256", {})
    root = resolve_path(".")

    def rel(path: Path) -> str:  # store project-relative paths (no machine-specific prefix)
        return str(path.relative_to(root)) if path.is_relative_to(root) else str(path)

    inputs = {
        "questions_file": rel(q_path),
        "papers_file": rel(p_path),
        "questions_sha256": hashes.get(q_path.name),
        "papers_sha256": hashes.get(p_path.name),
        "source_revision": manifest.get("revision"),
        "mode": mode,
    }
    return records, papers, inputs


def select_questions(
    records: list[QasperRecord], num_questions: int | None, question_ids: Iterable[str], seed: int
) -> list[QasperRecord]:
    """Explicit IDs (in the given order) or a seeded sample (original order kept)."""
    ids = list(question_ids)
    if ids:
        by_id = {r.question_id: r for r in records}
        missing = [q for q in ids if q not in by_id]
        if missing:
            raise ValueError(f"Question IDs not in the selected split/mode: {missing}")
        return [by_id[q] for q in ids]
    if num_questions is not None and num_questions <= 0:
        raise ValueError("num_questions must be positive")
    return deterministic_sample(records, num_questions, seed)


# ---------------------------------------------------------------------------
# One question
# ---------------------------------------------------------------------------
def answer_question(
    record: QasperRecord,
    paper: QasperPaper,
    provider: LLMProvider,
    settings: RunSettings,
    experiment_id: str,
    pricing: Pricing,
    sleep: Callable[[float], None] = time.sleep,
) -> QAExperimentRecord:
    """Run the QA application for one question and build its experiment record.

    Raises ``RunAborted`` on fatal provider errors (e.g. authentication), which
    are set-up problems rather than application behaviour, so no record is written.
    """
    context = build_paper_context(
        paper.title, paper.abstract, paper.full_text, paper.figures_and_tables, settings.context
    )
    user_prompt = build_user_prompt(context.text, record.question)
    request = LLMRequest(
        system_prompt=SYSTEM_INSTRUCTION,
        user_prompt=user_prompt,
        model=provider.model,
        temperature=settings.temperature,
        top_p=settings.top_p,
        max_output_tokens=settings.max_output_tokens,
        timeout_seconds=settings.timeout_seconds,
        json_mode=settings.json_mode,
    )
    outcome = call_with_retries(provider, request, settings.retry, sleep=sleep)
    if outcome.error is not None and outcome.error.fatal:
        raise RunAborted(f"Fatal provider error: {outcome.error.kind.value}: {outcome.error.message}")

    response = outcome.response
    parsed = parse_response(response.text) if response is not None else None
    status = execution_status(outcome, parsed)
    return QAExperimentRecord(
        experiment_id=experiment_id,
        paper_id=record.paper_id,
        question_id=record.question_id,
        split=record.split,
        question=record.question,
        reference_annotations=record.answers,  # original annotations, unchanged
        generated_answer=parsed.answer if parsed else None,
        supporting_evidence=parsed.evidence if parsed else [],
        raw_model_response=response.text if response is not None else None,
        provider=provider.name,
        model_name=provider.model,
        is_mock=provider.is_mock,
        prompt_version=PROMPT_VERSION,
        operational_signals=operational_signals(
            experiment_id=experiment_id,
            question_id=record.question_id,
            provider=provider.name,
            model_name=provider.model,
            prompt_version=PROMPT_VERSION,
            outcome=outcome,
            status=status,
            pricing=pricing,
        ),
        quality_signals=quality_signals(parsed, context.text) if parsed else None,
        context_signals=context_signals(
            paper_id=record.paper_id,
            question_id=record.question_id,
            context=context,
            settings=settings.context,
            prompt_hash=prompt_sha256(SYSTEM_INSTRUCTION, user_prompt),
        ),
        execution_status=status,
        provider_metadata={
            "response_id": response.response_id if response else None,
            "resolved_model": response.resolved_model if response else None,
            "finish_reason": response.finish_reason if response else None,
        },
    )


# ---------------------------------------------------------------------------
# Durable JSONL I/O
# ---------------------------------------------------------------------------
def append_record_durable(path: Path, record: QAExperimentRecord) -> None:
    """Append one record and force it to disk, so a crash loses at most this line."""
    line = json.dumps(record.model_dump(mode="json"), ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def load_records_safely(run_dir: Path) -> list[dict[str, Any]]:
    """Read qa_records.jsonl. A partially written *last* line (interrupted write) is
    moved to ``qa_records.partial_line.txt`` and removed; corruption anywhere else raises."""
    path = run_dir / RECORDS_FILE
    if not path.exists():
        return []
    raw = path.read_text(encoding="utf-8")
    lines = raw.split("\n")
    complete, tail = lines[:-1], lines[-1]  # tail is "" when the file ends with "\n"
    rows: list[dict[str, Any]] = []
    for i, line in enumerate(complete, start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Corrupt line {i} in {path}; refusing to continue") from exc
    if tail.strip():
        try:
            rows.append(json.loads(tail))
            with path.open("a", encoding="utf-8") as f:
                f.write("\n")  # complete record that only missed its newline
        except json.JSONDecodeError:
            logger.warning("Removing incomplete last line of %s (saved to %s)", path, PARTIAL_LINE_FILE)
            with (run_dir / PARTIAL_LINE_FILE).open("a", encoding="utf-8") as f:
                f.write(tail + "\n")
            path.write_text("".join(l + "\n" for l in complete), encoding="utf-8")
    return rows


def _rewrite_records(path: Path, rows: list[dict[str, Any]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None, "min": None, "max": None}
    s = sorted(values)
    return {
        "n": len(s),
        "mean": round(statistics.fmean(s), 3),
        "median": round(statistics.median(s), 3),
        "p95": round(s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))], 3),
        "min": round(s[0], 3),
        "max": round(s[-1], 3),
    }


def _counts(values: Iterable[Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        key = "null" if v is None else str(v)
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items()))


def summarize_run(rows: list[dict[str, Any]], metadata: dict[str, Any]) -> dict[str, Any]:
    """Descriptive statistics of the recorded signals (no correctness evaluation)."""
    planned = metadata.get("config_snapshot", {}).get("selected_question_ids", [])
    ops = [r["operational_signals"] for r in rows]
    qual = [r["quality_signals"] for r in rows if r.get("quality_signals")]
    ctx = [r["context_signals"] for r in rows]
    with_usage = [o for o in ops if o.get("input_tokens") is not None]
    with_cost = [o for o in ops if o.get("estimated_cost") is not None]
    done = {r["question_id"] for r in rows if r["execution_status"] in COMPLETED_STATUSES}
    return {
        "experiment_id": metadata.get("experiment_id"),
        "provider": rows[0]["provider"] if rows else None,
        "model_name": rows[0]["model_name"] if rows else None,
        "is_mock": rows[0]["is_mock"] if rows else None,
        "split": metadata.get("split"),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "note": "Descriptive statistics of recorded signals only. Generated answers have "
        "NOT been evaluated for correctness.",
        "questions_planned": len(planned),
        "records_written": len(rows),
        "questions_completed": len(done),
        "questions_remaining": len(set(planned) - {r["question_id"] for r in rows}),
        "execution_status": _counts(r["execution_status"] for r in rows),
        "operational": {
            "request_success": _counts(o.get("request_success") for o in ops),
            "latency_ms_final_attempt": _stats([o["latency_ms"] for o in ops if o.get("latency_ms") is not None and o.get("request_success")]),
            "total_latency_ms_incl_retries": _stats([o["total_latency_ms"] for o in ops if o.get("total_latency_ms") is not None]),
            "records_with_retries": sum(1 for o in ops if (o.get("attempts") or 0) > 1),
            "error_types": _counts(o.get("error_type") for o in ops if o.get("error_type")),
            "token_usage_source": _counts(o.get("token_usage_source") for o in ops),
            "records_with_token_usage": len(with_usage),
            "input_tokens_total_known": sum(o["input_tokens"] for o in with_usage),
            "output_tokens_total_known": sum(o["output_tokens"] or 0 for o in with_usage),
            "input_tokens": _stats([o["input_tokens"] for o in with_usage]),
            "output_tokens": _stats([o["output_tokens"] for o in with_usage if o.get("output_tokens") is not None]),
            "records_with_cost": len(with_cost),
            "records_without_cost": len(ops) - len(with_cost),
            "estimated_cost_total_known": round(sum(o["estimated_cost"] for o in with_cost), 6) if with_cost else None,
            "pricing_source": sorted({o["pricing_source"] for o in with_cost}) or None,
        },
        "quality": {
            "records_with_response": len(qual),
            "response_format_valid": _counts(q["response_format_valid"] for q in qual),
            "answer_present": _counts(q["answer_present"] for q in qual),
            "evidence_present": _counts(q["evidence_present"] for q in qual),
            "answerability_claim": _counts(q["answerability_claim"] for q in qual),
            "answer_length_chars": _stats([q["answer_length"] for q in qual]),
            "evidence_count": _stats([q["evidence_count"] for q in qual]),
            "evidence_in_context_ratio": _stats([q["evidence_in_context_ratio"] for q in qual if q.get("evidence_in_context_ratio") is not None]),
            "format_issues": _counts(i for q in qual for i in q.get("format_issues", [])),
        },
        "context": {
            "context_truncated": _counts(c["context_truncated"] for c in ctx),
            "full_text_available": _counts(c["full_text_available"] for c in ctx),
            "context_estimated_tokens": _stats([c["context_estimated_tokens"] for c in ctx if c.get("context_estimated_tokens") is not None]),
            "token_estimate_method": sorted({c.get("token_estimate_method") for c in ctx if c.get("token_estimate_method")}),
        },
    }


# ---------------------------------------------------------------------------
# Run orchestration
# ---------------------------------------------------------------------------
def experiments_root(config: dict[str, Any]) -> Path:
    base = (config.get("outputs") or {}).get("experiment_results_dir", "results/experiments")
    return resolve_path(base) / "qasper"


def find_run_dir(config: dict[str, Any], run_id: str) -> Path:
    matches = [p for p in experiments_root(config).glob(f"*/{run_id}") if p.is_dir()]
    if len(matches) != 1:
        raise FileNotFoundError(f"Run '{run_id}' not found under {experiments_root(config)}")
    return matches[0]


def _environment() -> dict[str, Any]:
    from importlib import metadata as md

    pkgs = {}
    for name in ("openai", "pydantic", "datasets"):
        try:
            pkgs[name] = md.version(name)
        except md.PackageNotFoundError:
            pkgs[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": pkgs}


def _build_metadata(
    experiment_id: str,
    config: dict[str, Any],
    settings: RunSettings,
    provider: LLMProvider,
    pricing: Pricing,
    selected: list[QasperRecord],
    inputs: dict[str, Any],
) -> ExperimentMetadata:
    cost_applies = pricing.model == provider.model and bool(pricing.source)
    return ExperimentMetadata(
        experiment_id=experiment_id,
        experiment_name=(config.get("qa_experiment") or {}).get("name", "qasper_baseline_full_context"),
        dataset_name=DatasetName.QASPER,
        description="Baseline QASPER QA with full-paper context (no retrieval). "
        + ("MOCK PROVIDER: placeholder outputs, not model answers." if provider.is_mock else ""),
        random_seed=settings.seed,
        sample_size=len(selected),
        split=settings.split,
        model=ModelConfig(
            provider=provider.name,
            model_name=provider.model,
            temperature=settings.temperature,
            top_p=settings.top_p,
            max_output_tokens=settings.max_output_tokens,
            timeout_seconds=settings.timeout_seconds,
            input_price_per_1k_tokens=pricing.input_per_1k_tokens if cost_applies else None,
            output_price_per_1k_tokens=pricing.output_per_1k_tokens if cost_applies else None,
            currency=pricing.currency,
        ),
        prompt_version=PROMPT_VERSION,
        retrieval=RetrievalConfig(enabled=False),
        git_commit=get_git_commit(),
        config_snapshot={
            "run_settings": settings.to_dict(),
            "selected_question_ids": [r.question_id for r in selected],
            "inputs": inputs,
            "provider": provider.describe(),
            "is_mock": provider.is_mock,
            "pricing": {**asdict(pricing), "applied": cost_applies},
            "prompt": {
                "version": PROMPT_VERSION,
                "template_sha256": template_fingerprint(),
                "system_instruction": SYSTEM_INSTRUCTION,
            },
            "context": {"truncation_strategy": TRUNCATION_STRATEGY, **asdict(settings.context)},
            "environment": _environment(),
            "config": config,
        },
        notes="Answers are not evaluated in this run. Quality signals describe response form only.",
    )


def _check_resume_compatible(meta: dict[str, Any], provider: LLMProvider) -> None:
    snap = meta["config_snapshot"]
    problems = []
    if snap["provider"]["provider"] != provider.name or snap["provider"]["model"] != provider.model:
        problems.append(f"provider/model {snap['provider']['provider']}/{snap['provider']['model']} "
                        f"!= {provider.name}/{provider.model}")
    if snap["prompt"]["template_sha256"] != template_fingerprint():
        problems.append("prompt templates changed since the run started")
    if problems:
        raise ValueError("Cannot resume: " + "; ".join(problems))


def _check_paid_run_size(
    provider: LLMProvider, n_requests: int, settings: RunSettings, confirmed: bool
) -> None:
    """Refuse to start many paid requests without explicit confirmation (--yes)."""
    if not provider.is_mock and n_requests > settings.confirm_paid_run_above and not confirmed:
        raise RunAborted(
            f"{n_requests} paid requests would be sent (limit without confirmation: "
            f"{settings.confirm_paid_run_above}). Re-run with --yes to confirm."
        )


def run_experiment(
    config: dict[str, Any],
    settings: RunSettings | None = None,
    *,
    resume_run_id: str | None = None,
    retry_failed: bool = False,
    confirmed: bool = False,
    provider: LLMProvider | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[Path, dict[str, Any]]:
    """Run (or resume) an experiment. Returns (run directory, summary)."""
    pricing = Pricing.from_config(config.get("model") or {})

    if resume_run_id:
        run_dir = find_run_dir(config, resume_run_id)
        meta = json.loads((run_dir / METADATA_FILE).read_text(encoding="utf-8"))
        stored = meta["config_snapshot"]["run_settings"]
        settings = RunSettings(
            **{**stored,
               "question_ids": tuple(stored["question_ids"]),
               "context": ContextSettings(**stored["context"]),
               "retry": RetryPolicy(**stored["retry"])}
        )
        provider = provider or create_provider(settings.provider, settings.model)
        _check_resume_compatible(meta, provider)
        experiment_id = meta["experiment_id"]
        selected_ids = meta["config_snapshot"]["selected_question_ids"]
        records, papers, _ = load_processed_qasper(config, settings.split, settings.pilot)
        by_id = {r.question_id: r for r in records}
        selected = [by_id[q] for q in selected_ids]
        logger.info("Resuming run %s in %s", experiment_id, run_dir)
    else:
        if settings is None:
            raise ValueError("settings are required for a new run")
        provider = provider or create_provider(settings.provider, settings.model)
        records, papers, inputs = load_processed_qasper(config, settings.split, settings.pilot)
        selected = select_questions(records, settings.num_questions, settings.question_ids, settings.seed)
        if not selected:
            raise ValueError("No questions selected")
        _check_paid_run_size(provider, len(selected), settings, confirmed)  # before creating files
        kind = "mock" if provider.is_mock else "baseline"
        experiment_id = generate_experiment_id(f"qasper_{kind}")
        run_dir = experiments_root(config) / kind / experiment_id
        run_dir.mkdir(parents=True, exist_ok=False)  # never reuse/overwrite a run folder
        meta_model = _build_metadata(experiment_id, config, settings, provider, pricing, selected, inputs)
        save_json(meta_model, run_dir / METADATA_FILE)
        meta = meta_model.model_dump(mode="json")
        logger.info("New run %s -> %s", experiment_id, run_dir)

    records_path = run_dir / RECORDS_FILE
    existing = load_records_safely(run_dir)
    failed_rows = [r for r in existing if r["execution_status"] in FAILED_STATUSES]
    if retry_failed and failed_rows:
        with (run_dir / FAILED_ARCHIVE_FILE).open("a", encoding="utf-8") as f:
            for r in failed_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        existing = [r for r in existing if r["execution_status"] not in FAILED_STATUSES]
        _rewrite_records(records_path, existing)
        logger.info("Retrying %d failed questions (old records archived in %s)", len(failed_rows), FAILED_ARCHIVE_FILE)
    elif failed_rows:
        logger.info("%d failed questions are kept as failed (use --retry-failed to retry)", len(failed_rows))

    have = {r["question_id"] for r in existing}
    todo = [r for r in selected if r.question_id not in have]
    logger.info("%d/%d questions already recorded; %d to run", len(have), len(selected), len(todo))

    _check_paid_run_size(provider, len(todo), settings, confirmed)

    full_by_paper: dict[str, QasperPaper] = papers
    consecutive_failures = 0
    try:
        for i, rec in enumerate(todo, start=1):
            paper = full_by_paper.get(rec.paper_id)
            if paper is None:
                raise ValueError(f"Paper {rec.paper_id} missing for question {rec.question_id}")
            result = answer_question(rec, paper, provider, settings, experiment_id, pricing, sleep)
            append_record_durable(records_path, result)
            ops = result.operational_signals
            logger.info(
                "[%d/%d] %s status=%s latency_ms=%s tokens=%s/%s truncated=%s",
                i, len(todo), rec.question_id, result.execution_status.value,
                None if ops.latency_ms is None else round(ops.latency_ms, 1),
                ops.input_tokens, ops.output_tokens, result.context_signals.context_truncated,
            )
            if result.execution_status.value in FAILED_STATUSES:
                consecutive_failures += 1
                if consecutive_failures >= settings.abort_after_consecutive_failures:
                    raise RunAborted(
                        f"{consecutive_failures} consecutive failed requests; stopping. "
                        f"Last error: {ops.error_type}: {ops.error_message}"
                    )
            else:
                consecutive_failures = 0
    finally:
        # Always refresh the summary, also after an interruption or abort.
        rows = load_records_safely(run_dir)
        summary = summarize_run(rows, meta)
        save_json(summary, run_dir / SUMMARY_FILE)
    logger.info(
        "Run %s finished: %d/%d questions recorded -> %s",
        experiment_id, summary["records_written"], summary["questions_planned"], run_dir,
    )
    return run_dir, summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Baseline QASPER QA experiment")
    p.add_argument("--config", default=None)
    p.add_argument("--dataset", choices=["qasper"], default="qasper")
    p.add_argument("--split", choices=["train", "validation", "test"], default=None)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--pilot", dest="pilot", action="store_true", default=None,
                      help="Use the pilot subset (data/processed/qasper/pilot)")
    mode.add_argument("--full", dest="pilot", action="store_false", help="Use the full processed data")
    p.add_argument("--num-questions", type=int, default=None, help="Seeded sample size (default: all)")
    p.add_argument("--question-id", action="append", default=None, dest="question_ids",
                   help="Run specific question(s); repeatable")
    p.add_argument("--provider", default=None, help="mock | openai (default: config model.provider)")
    p.add_argument("--model", default=None, help="Model identifier (default: config model.model_name)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--max-context-tokens", type=int, default=None)
    p.add_argument("--resume", default=None, metavar="RUN_ID", help="Continue an existing run")
    p.add_argument("--retry-failed", action="store_true", help="With --resume: retry failed questions")
    p.add_argument("--yes", action="store_true", help="Confirm a paid run above the configured size")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    setup_logging(config)
    load_env_file()  # API keys from the git-ignored .env, if present
    try:
        if args.resume:
            run_experiment(config, resume_run_id=args.resume, retry_failed=args.retry_failed,
                           confirmed=args.yes)
        else:
            settings = settings_from_config(
                config,
                split=args.split, pilot=args.pilot, provider=args.provider, model=args.model,
                seed=args.seed, num_questions=args.num_questions,
                question_ids=tuple(args.question_ids) if args.question_ids else None,
                max_context_tokens=args.max_context_tokens,
            )
            run_experiment(config, settings, confirmed=args.yes)
    except KeyboardInterrupt:
        logger.warning("Interrupted. Completed records are saved; continue with --resume <run_id>.")
        return 130
    except (RunAborted, ProviderError, ValueError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
