"""Hybrid feature families for future real inference (Milestone 7D).

Three families, built from the SAME eligible responses:

``quality_only``      the 7B runtime-quality signals (``rq_*``) of the task: COMMON + task allowlist,
                      computed by the unchanged 7B extractor from (source, response text) only.
``operational_only``  ``op_*`` signals computed from one ``OperationalTelemetry`` record; only values
                      whose provenance is measured / provider-reported / derived; unavailable stays null.
``hybrid``            quality_only + operational_only.

The builders receive the source record, the response text and the telemetry.
They have no parameter through which an annotation, a label, a reference or an
evaluation metric could arrive. Identifiers (request id, source id, model, run
id, partition) are returned in a separate metadata frame that never joins X.

Leakage rules: a column is allowed only if it is on its family's allowlist and
``hybrid_forbidden_reason`` returns None. The 7B rule that forbids ``^op_``
(RAGTruth has no telemetry) is replaced, for registered hybrid operational
features only, by a stricter operational exclusion list (cost, timestamps,
provider / model identity, ids, data origin, error / HTTP status, success).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.observability.ragtruth.extract import extract_signals
from src.observability.ragtruth.features import RAGTRUTH_FORBIDDEN, features_for_task
from src.observability.ragtruth.features import forbidden_reason as ragtruth_forbidden_reason
from src.observability.ragtruth.inputs import TASKS, build_runtime_input

from .telemetry import DataOrigin, OperationalTelemetry, Provenance

FAMILIES = ("quality_only", "operational_only", "hybrid")
LENGTH_FINISH_REASONS = {"length", "max_tokens", "max_output_tokens", "incomplete:max_output_tokens"}


@dataclass(frozen=True)
class OpFeature:
    name: str
    definition: str
    provenance: str            # what the value is derived from
    null_when: str
    input_only: bool = False   # depends only on the request, not on the generated response
    default_allowlist: bool = True


OPERATIONAL_FEATURES: list[OpFeature] = [
    OpFeature("op_end_to_end_latency_ms", "first attempt start -> last attempt end incl. back-off (monotonic clock)",
              "measured", "never"),
    OpFeature("op_final_attempt_latency_ms", "duration of the successful attempt (monotonic clock)",
              "measured", "never for a successful request"),
    OpFeature("op_backoff_wait_ms", "client time spent waiting between attempts", "measured", "never"),
    OpFeature("op_attempts", "number of provider attempts (1 + retries)", "measured", "never"),
    OpFeature("op_failed_attempts", "attempts that ended in a provider error", "measured", "never"),
    OpFeature("op_input_tokens", "provider-reported input tokens", "provider_reported",
              "provider reports no usage", input_only=True),
    OpFeature("op_output_tokens", "provider-reported output tokens", "provider_reported", "provider reports no usage"),
    OpFeature("op_output_input_token_ratio", "output_tokens / input_tokens", "derived (provider-reported)",
              "either count missing or input 0"),
    OpFeature("op_output_tokens_to_max_ratio", "output_tokens / configured max_output_tokens",
              "derived (provider-reported + configuration)", "usage missing"),
    OpFeature("op_output_tokens_per_second", "output_tokens / final-attempt latency in s",
              "derived (provider-reported + measured)", "usage missing or latency 0"),
    OpFeature("op_finish_reason_length", "1 if the provider says generation stopped at the token limit",
              "provider_reported", "provider reports no finish reason"),
    OpFeature("op_time_to_first_token_ms", "streaming time to first token", "measured",
              "always with the current non-streaming provider layer", default_allowlist=False),
]
OP_REGISTRY = {f.name: f for f in OPERATIONAL_FEATURES}
OPERATIONAL_ALLOWLIST = [f.name for f in OPERATIONAL_FEATURES if f.default_allowlist]

# Telemetry fields that are recorded but never features (with the reason).
EXCLUDED_TELEMETRY_FIELDS: dict[str, str] = {
    "cost": "a price-list transform of token counts; would encode the model's pricing tier",
    "cost_currency": "configuration", "pricing_source": "configuration",
    "request_start_utc": "wall-clock time: confounded with run order / provider load",
    "request_end_utc": "wall-clock time",
    "provider": "identity; subgroup metadata only", "model": "identity; subgroup metadata only",
    "resolved_model": "identity; subgroup metadata only", "provider_is_mock": "origin marker",
    "data_origin": "origin marker; simulated data never enters a matrix",
    "run_id": "identifier", "request_id": "identifier", "provider_response_id": "identifier",
    "request_success": "constant 1 for annotatable responses (failed requests have no text)",
    "final_error_kind": "null for annotatable responses", "http_status": "null on success",
    "timed_out": "false for annotatable responses",
    "total_tokens": "exactly input + output (collinear)", "retry_count": "exactly attempts - 1 (collinear)",
    "provider_processing_ms": "not exposed by the provider layer (always unavailable)",
    "attempt_log": "per-attempt detail; summarised by op_attempts / op_failed_attempts",
    "provenance": "metadata", "unavailable_reasons": "metadata", "schema_version": "metadata",
}

HYBRID_FORBIDDEN = [re.compile(p) for p in (
    r"cost", r"pric", r"currency", r"utc", r"timestamp", r"provider", r"model", r"origin", r"mock", r"run_",
    r"request_id", r"response_id", r"http", r"status", r"error", r"success", r"timed_out", r"annotator",
    r"adjudicat", r"decision", r"contradict", r"unsupported", r"potentially_true", r"incorrect_refusal",
    r"^truncated$", r"partition", r"source_id", r"context_group", r"slot", r"categor(y|ies)$",
)]
_OP_PATTERN = next(p for p in RAGTRUTH_FORBIDDEN if p.pattern == r"^op_")


def hybrid_forbidden_reason(column: str) -> str | None:
    """7B rules (QASPER + RAGTruth lists), with ``^op_`` waived only for registered operational
    features, plus the hybrid list. Registered ``rq_`` / ``op_`` names never contain these words."""
    r = ragtruth_forbidden_reason(column)
    if r and not (column in OP_REGISTRY and r.endswith(f"'{_OP_PATTERN.pattern}'")):
        return r
    for p in HYBRID_FORBIDDEN:
        if p.search(column):
            return f"matches hybrid forbidden pattern '{p.pattern}'"
    return None


def family_allowlist(family: str, task: str) -> list[str]:
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}")
    if family == "quality_only":
        return features_for_task(task)
    if family == "operational_only":
        return list(OPERATIONAL_ALLOWLIST)
    if family == "hybrid":
        return features_for_task(task) + list(OPERATIONAL_ALLOWLIST)
    raise ValueError(f"unknown family {family!r}")


class HybridLeakageError(ValueError):
    """A column outside its family allowlist, or a forbidden column, reached a feature matrix."""


def audit_family(columns: list[str], family: str, task: str) -> dict[str, Any]:
    allow = family_allowlist(family, task)
    problems = [f"{c}: {r}" for c in columns if (r := hybrid_forbidden_reason(c))]
    problems += [f"{c}: not on the {family} allowlist for {task}" for c in columns if c not in allow]
    if len(set(columns)) != len(columns):
        problems.append("duplicate columns")
    if problems:
        raise HybridLeakageError("; ".join(problems))
    return {"family": family, "task": task, "n_columns": len(columns), "missing_from_allowlist": sorted(set(allow) - set(columns)),
            "passed": True}


def _usable(t: OperationalTelemetry, field: str) -> Any:
    return None if t.provenance[field] == Provenance.UNAVAILABLE else getattr(t, field)


def operational_features(t: OperationalTelemetry, max_output_tokens: int | None) -> dict[str, Any]:
    """op_* values from one telemetry record. Never estimates: a missing input gives null."""
    inp, out = _usable(t, "input_tokens"), _usable(t, "output_tokens")
    lat = _usable(t, "final_attempt_latency_ms")
    fr = _usable(t, "finish_reason")
    return {
        "op_end_to_end_latency_ms": t.end_to_end_latency_ms,
        "op_final_attempt_latency_ms": lat,
        "op_backoff_wait_ms": t.backoff_wait_ms,
        "op_attempts": t.attempts,
        "op_failed_attempts": t.failed_attempts,
        "op_input_tokens": inp,
        "op_output_tokens": out,
        "op_output_input_token_ratio": (out / inp) if inp and out is not None else None,
        "op_output_tokens_to_max_ratio": (out / max_output_tokens) if out is not None and max_output_tokens else None,
        "op_output_tokens_per_second": (out / (lat / 1000.0)) if out is not None and lat else None,
        "op_finish_reason_length": (float(str(fr).lower() in LENGTH_FINISH_REASONS) if fr is not None else None),
        "op_time_to_first_token_ms": _usable(t, "time_to_first_token_ms"),
    }


def quality_features(source: dict[str, Any], response_text: str) -> dict[str, Any]:
    """The 7B extractor, unchanged, restricted to the task's allowlist."""
    sig = extract_signals(build_runtime_input(source, response_text))
    return {k: sig[k] for k in features_for_task(source["task_type"])}


def build_matrix(rows: list[dict[str, Any]], task: str, family: str, *, allow_simulated: bool = False
                 ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``rows``: dicts with exactly source, response_text, telemetry, max_output_tokens, partition.
    Returns (X, meta). Annotation-like keys in a row are an error, not silently ignored."""
    allowed_keys = {"source", "response_text", "telemetry", "max_output_tokens", "partition"}
    X, meta = [], []
    for r in rows:
        extra = set(r) - allowed_keys
        if extra:
            raise HybridLeakageError(f"unexpected row keys {sorted(extra)}: only runtime inputs may be passed")
        t: OperationalTelemetry = r["telemetry"]
        if t.data_origin != DataOrigin.REAL and not allow_simulated:
            raise HybridLeakageError("simulated telemetry cannot enter a feature matrix for evaluation")
        if not t.request_success or r["response_text"] is None:
            raise HybridLeakageError(f"{t.request_id}: failed requests have no response to featurise")
        if r["source"]["task_type"] != task:
            raise ValueError("row of another task")
        feats: dict[str, Any] = {}
        if family in ("quality_only", "hybrid"):
            feats.update(quality_features(r["source"], r["response_text"]))
        if family in ("operational_only", "hybrid"):
            feats.update(operational_features(t, r["max_output_tokens"]))
        X.append({k: feats.get(k) for k in family_allowlist(family, task)})
        meta.append({"request_id": t.request_id, "source_id": r["source"]["source_id"], "task_type": task,
                     "model": t.model, "partition": r.get("partition"), "data_origin": t.data_origin.value})
    cols = family_allowlist(family, task)
    Xdf = pd.DataFrame(X, columns=cols)
    audit_family(list(Xdf.columns), family, task)
    return Xdf, pd.DataFrame(meta)
