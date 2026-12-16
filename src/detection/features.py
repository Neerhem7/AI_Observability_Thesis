"""Feature registry, detector allowlists and the leakage audit.

Every column of the detection dataset is registered with a *family* and an
*availability*:

``runtime``            observable while the application runs, from the request,
                       the provider call or the generated response alone
``offline_evaluation`` needs the reference answers / gold evidence
``injection``          produced by (or reveals) the controlled injection process
``identifier``         IDs, split, provider names (never predictive inputs)

Only ``runtime`` features of the right family may enter a detector, and only if
they are on that detector's explicit allowlist. ``audit_features`` enforces this
and is called by the training code itself, so it cannot be skipped.

Context signals (context length, paragraphs, truncation) are runtime-available
but belong to neither the quality-related nor the operational family as defined
for RQ2/RQ3, so no detector uses them (documented, not hidden).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

QUALITY = "quality"
OPERATIONAL = "operational"
CONTEXT = "context"
LABEL = "label"
EVALUATION = "evaluation"
META = "meta"

RUNTIME = "runtime"
OFFLINE = "offline_evaluation"
INJECTION = "injection"
IDENTIFIER = "identifier"


class LeakageError(ValueError):
    """A forbidden or unregistered column was about to be used as a model input."""


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    family: str
    availability: str
    source: str
    description: str


def _q(name, source, desc):
    return FeatureSpec(name, QUALITY, RUNTIME, source, desc)


def _o(name, source, desc):
    return FeatureSpec(name, OPERATIONAL, RUNTIME, source, desc)


# Status / error vocabularies are FIXED (not learned from data) so train and
# test matrices always have the same columns.
STATUS_VALUES = ("success", "error", "timeout", "invalid_output")
ERROR_KINDS = ("timeout", "server_error", "rate_limit", "connection", "bad_request",
               "context_length_exceeded", "empty_response", "unknown")
CLAIM_VALUES = ("answerable", "not_answerable", "unknown")

FEATURES: list[FeatureSpec] = [
    # --- quality-related, from the generated response only (no references) ---
    _q("q_response_format_valid", "QAQualitySignals.response_format_valid", "Response parsed as the required JSON"),
    _q("q_answer_present", "QAQualitySignals.answer_present", "Non-empty answer field"),
    _q("q_answer_length", "QAQualitySignals.answer_length", "Answer length in characters"),
    _q("q_answer_length_words", "QAQualitySignals.answer_length_words", "Answer length in words"),
    _q("q_evidence_present", "QAQualitySignals.evidence_present", "At least one evidence quote"),
    _q("q_evidence_count", "QAQualitySignals.evidence_count", "Number of evidence quotes"),
    _q("q_evidence_length", "QAQualitySignals.evidence_length", "Total characters of evidence quotes"),
    *[_q(f"q_claim_{v}", "QAQualitySignals.answerability_claim", f"Answerability claim == {v} (one-hot)")
      for v in CLAIM_VALUES],
    _q("q_evidence_in_context_ratio", "QAQualitySignals.evidence_in_context_ratio",
       "Share of quotes found in the SUPPLIED context (not gold evidence); null without quotes"),
    _q("q_format_issue_count", "QAQualitySignals.format_issues", "Number of parsing issues"),
    # --- operational, from the provider call ---
    _o("o_latency_ms", "ObservabilityRecord.latency_ms", "Latency of the final attempt"),
    _o("o_total_latency_ms", "ObservabilityRecord.total_latency_ms", "All attempts incl. back-off"),
    _o("o_attempts", "ObservabilityRecord.attempts", "Number of attempts (retry_count = attempts - 1)"),
    _o("o_failed_attempts", "ObservabilityRecord.extra.failed_attempt_kinds", "Number of failed attempts"),
    _o("o_request_success", "ObservabilityRecord.request_success", "A response arrived"),
    *[_o(f"o_status_{v}", "ObservabilityRecord.application_status", f"Execution status == {v} (one-hot)")
      for v in STATUS_VALUES],
    *[_o(f"o_error_{v}", "ObservabilityRecord.error_type", f"Provider error kind == {v} (one-hot)")
      for v in ERROR_KINDS],
    _o("o_input_tokens", "ObservabilityRecord.input_tokens", "Provider-reported; null if not reported"),
    _o("o_output_tokens", "ObservabilityRecord.output_tokens", "Provider-reported; null if not reported"),
    _o("o_total_tokens", "ObservabilityRecord.total_tokens", "Provider-reported; null if not reported"),
    _o("o_estimated_cost", "ObservabilityRecord.estimated_cost", "Only with documented pricing; else null"),
    # --- context (runtime, but outside the quality/operational families; unused) ---
    FeatureSpec("ctx_context_length", CONTEXT, RUNTIME, "QAContextSignals.context_length", "Characters of context"),
    FeatureSpec("ctx_number_of_paragraphs", CONTEXT, RUNTIME, "QAContextSignals.number_of_paragraphs", "Paragraphs included"),
    FeatureSpec("ctx_context_truncated", CONTEXT, RUNTIME, "QAContextSignals.context_truncated", "Context truncated"),
    # --- offline evaluation (need references): audit / analysis only ---
    *[FeatureSpec(f"eval_{n}", EVALUATION, OFFLINE, f"QAEvaluationSignals.{n}", "Compares with references")
      for n in ("answer_f1", "answer_precision", "answer_recall", "answer_exact_match", "evidence_f1",
                "evidence_coverage", "evaluation_status", "evidence_match_status",
                "reference_evidence_available", "gold_evidence_items_in_context")],
    # --- labels / injection: targets, grouping and auditing only ---
    *[FeatureSpec(n, LABEL, INJECTION, "InjectionCase / FaultCaseSignals", "Injection-derived")
      for n in ("failure_type", "failure_category", "is_injected", "response_origin", "measured_on",
                "removed_evidence_passages", "injected_irrelevant_passages")],
    *[FeatureSpec(n, META, IDENTIFIER, "ids", "Identifier / provenance")
      for n in ("experiment_case_id", "original_case_id", "original_question_id", "paper_id", "split",
                "fault_run_id", "provider", "model_name", "is_mock")],
]
REGISTRY: dict[str, FeatureSpec] = {f.name: f for f in FEATURES}

QUALITY_FEATURES = [f.name for f in FEATURES if f.family == QUALITY]
OPERATIONAL_FEATURES = [f.name for f in FEATURES if f.family == OPERATIONAL]

# Explicit allowlists (RQ3: individual signal families vs their combination).
DETECTOR_FEATURES: dict[str, list[str]] = {
    "quality_only": list(QUALITY_FEATURES),
    "operational_only": list(OPERATIONAL_FEATURES),
    "hybrid": list(QUALITY_FEATURES) + list(OPERATIONAL_FEATURES),
}
DETECTOR_FAMILIES = {"quality_only": {QUALITY}, "operational_only": {OPERATIONAL},
                     "hybrid": {QUALITY, OPERATIONAL}}

# Names that must never be inputs, whatever registry entry they might get.
FORBIDDEN_EXACT = {
    "ground_truth_failure_label", "failure_type", "failure_category", "is_injected", "injection_method",
    "injection_stage", "injected_content", "injection_metadata", "answer_f1", "answer_precision",
    "answer_recall", "answer_exact_match", "evidence_f1", "evidence_precision", "evidence_recall",
    "evidence_coverage", "gold_evidence_available", "evidence_removed", "original_answer", "modified_answer",
    "modified_answer_origin", "response_origin", "measured_on", "fault_id", "error_message",
    "experiment_case_id", "original_case_id", "label", "target",
}
FORBIDDEN_PATTERNS = [re.compile(p) for p in (
    r"failure", r"inject", r"label", r"gold", r"reference", r"removed", r"^eval_", r"f1", r"precision",
    r"recall", r"exact_match", r"evaluation_status", r"match_status", r"response_origin", r"measured_on",
    r"fault", r"case_id", r"question_id", r"paper_id", r"error_message", r"simulated", r"target",
)]


def forbidden_reason(column: str) -> str | None:
    if column in FORBIDDEN_EXACT:
        return "forbidden name"
    for p in FORBIDDEN_PATTERNS:
        if p.search(column):
            return f"matches forbidden pattern '{p.pattern}'"
    return None


def audit_features(columns: list[str], detector: str) -> dict:
    """Raise ``LeakageError`` unless every column is a registered runtime feature on the
    detector's allowlist, of the detector's families, and free of forbidden names."""
    if detector not in DETECTOR_FEATURES:
        raise LeakageError(f"Unknown detector '{detector}'")
    allow = set(DETECTOR_FEATURES[detector])
    problems = []
    for c in columns:
        spec = REGISTRY.get(c)
        reason = forbidden_reason(c)
        if reason:
            problems.append(f"{c}: {reason}")
        elif spec is None:
            problems.append(f"{c}: not registered")
        elif spec.availability != RUNTIME:
            problems.append(f"{c}: availability '{spec.availability}' (not runtime)")
        elif spec.family not in DETECTOR_FAMILIES[detector]:
            problems.append(f"{c}: family '{spec.family}' not allowed for {detector}")
        elif c not in allow:
            problems.append(f"{c}: not on the {detector} allowlist")
    if problems:
        raise LeakageError(f"Leakage audit failed for {detector}: " + "; ".join(problems))
    return {"detector": detector, "passed": True, "columns_checked": len(columns)}


def audit_allowlists() -> dict:
    """Static audit of the allowlists themselves (run at start-up and in tests)."""
    return {d: audit_features(cols, d) for d, cols in DETECTOR_FEATURES.items()}


def feature_manifest() -> dict:
    by_av: dict[str, list[str]] = {}
    for f in FEATURES:
        by_av.setdefault(f.availability, []).append(f.name)
    return {
        "detectors": DETECTOR_FEATURES,
        "features": [asdict(f) for f in FEATURES],
        "by_availability": by_av,
        "excluded_runtime_features": [f.name for f in FEATURES if f.availability == RUNTIME
                                      and f.family == CONTEXT],
        "notes": [
            "Only runtime features enter detectors; offline_evaluation and injection columns are "
            "targets, grouping and audit fields only.",
            "retry_count is not a separate feature: it equals attempts - 1 (perfectly collinear).",
            "o_status_invalid_output overlaps with q_response_format_valid (same event seen from "
            "the operational and the response side).",
            "Features with no observed value in the training data (e.g. tokens/cost with the mock) are "
            "dropped per model and reported; they are never filled with invented values.",
            "Context features are runtime-available but are neither quality-related nor operational "
            "signals as defined for RQ2/RQ3; they are not used by any detector.",
        ],
    }
