"""Build observability signals for one QA call (operational, quality, context).

Quality-related signals here describe the *response* only. They are not
correctness labels and do not compare against reference annotations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from src.experiments.qasper_context import TRUNCATION_STRATEGY, ContextSettings, PaperContext
from src.experiments.qasper_prompt import ParsedResponse
from src.llm.base import ProviderErrorKind
from src.llm.retry import CallOutcome
from src.observability import estimate_cost
from src.schemas import (
    ApplicationStatus,
    DatasetName,
    ObservabilityRecord,
    QAContextSignals,
    QAQualitySignals,
)

_WS = re.compile(r"\s+")


@dataclass(frozen=True)
class Pricing:
    """Per-1k-token prices for one model, with their source. Applies only to ``model``."""

    model: str | None = None
    input_per_1k_tokens: float | None = None
    output_per_1k_tokens: float | None = None
    currency: str = "USD"
    source: str | None = None

    @classmethod
    def from_config(cls, model_cfg: dict[str, Any]) -> "Pricing":
        p = model_cfg.get("pricing") or {}
        return cls(
            model=p.get("applies_to_model"),
            input_per_1k_tokens=p.get("input_per_1k_tokens"),
            output_per_1k_tokens=p.get("output_per_1k_tokens"),
            currency=p.get("currency", "USD"),
            source=p.get("source"),
        )

    def cost(self, model_name: str, input_tokens: int | None, output_tokens: int | None) -> tuple[float | None, str | None]:
        """Return (cost, pricing_source), or (None, None) when anything is unknown.

        Cost is computed only if prices *and* their source are configured for exactly
        this model, and both token counts are known. Nothing is guessed.
        """
        if self.model != model_name or not self.source:
            return None, None
        cost = estimate_cost(input_tokens, output_tokens, self.input_per_1k_tokens, self.output_per_1k_tokens)
        return (cost, f"{self.source} ({self.currency})") if cost is not None else (None, None)


def _norm(text: str) -> str:
    return _WS.sub(" ", text).strip()


def execution_status(outcome: CallOutcome, parsed: ParsedResponse | None) -> ApplicationStatus:
    if outcome.error is not None:
        return (
            ApplicationStatus.TIMEOUT
            if outcome.error.kind == ProviderErrorKind.TIMEOUT
            else ApplicationStatus.ERROR
        )
    if parsed is None or not parsed.format_valid:
        return ApplicationStatus.INVALID_OUTPUT
    return ApplicationStatus.SUCCESS


def operational_signals(
    *,
    experiment_id: str,
    question_id: str,
    provider: str,
    model_name: str,
    prompt_version: str,
    outcome: CallOutcome,
    status: ApplicationStatus,
    pricing: Pricing,
) -> ObservabilityRecord:
    usage = outcome.response.usage if outcome.response is not None else None
    input_tokens = usage.input_tokens if usage else None
    output_tokens = usage.output_tokens if usage else None
    cost, pricing_source = pricing.cost(model_name, input_tokens, output_tokens)
    error = outcome.error
    return ObservabilityRecord(
        experiment_id=experiment_id,
        dataset_name=DatasetName.QASPER,
        sample_id=question_id,
        provider=provider,
        model_name=model_name,
        prompt_version=prompt_version,
        latency_ms=outcome.latency_ms,
        total_latency_ms=outcome.total_latency_ms,
        attempts=outcome.attempts,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=usage.total_tokens if usage else None,
        token_usage_source=usage.source if usage else None,
        estimated_cost=cost,
        pricing_source=pricing_source,
        application_status=status,
        error_type=error.kind.value if error else (
            "invalid_output" if status == ApplicationStatus.INVALID_OUTPUT else None
        ),
        error_message=error.message if error else None,
        extra={
            "failed_attempt_kinds": outcome.attempt_errors,
            "http_status": error.status_code if error else None,
            "finish_reason": outcome.response.finish_reason if outcome.response else None,
        },
    )


def quality_signals(parsed: ParsedResponse, context_text: str) -> QAQualitySignals:
    answer = parsed.answer or ""
    evidence = parsed.evidence
    norm_context = _norm(context_text)
    ratio = (
        sum(1 for e in evidence if _norm(e) and _norm(e) in norm_context) / len(evidence)
        if evidence else None
    )
    claim = {True: "answerable", False: "not_answerable", None: "unknown"}[parsed.answerable]
    return QAQualitySignals(
        response_format_valid=parsed.format_valid,
        answer_present=bool(answer.strip()),
        answer_length=len(answer),
        answer_length_words=len(answer.split()),
        evidence_present=bool(evidence),
        evidence_count=len(evidence),
        evidence_length=sum(len(e) for e in evidence),
        answerability_claim=claim,
        evidence_in_context_ratio=ratio,
        format_issues=parsed.issues,
    )


def context_signals(
    *,
    paper_id: str,
    question_id: str,
    context: PaperContext,
    settings: ContextSettings,
    prompt_hash: str,
) -> QAContextSignals:
    return QAContextSignals(
        paper_id=paper_id,
        question_id=question_id,
        context_length=len(context.text),
        context_estimated_tokens=context.estimated_tokens,
        token_estimate_method=settings.estimate_method,
        max_context_tokens=settings.max_context_tokens,
        number_of_sections=context.sections_included,
        total_sections=context.total_sections,
        number_of_paragraphs=context.paragraphs_included,
        total_paragraphs=context.total_paragraphs,
        figure_captions_included=context.captions_included,
        total_figure_captions=context.total_captions,
        context_truncated=context.truncated,
        truncation_strategy=TRUNCATION_STRATEGY,
        full_text_available=context.full_text_available,
        prompt_sha256=prompt_hash,
    )
