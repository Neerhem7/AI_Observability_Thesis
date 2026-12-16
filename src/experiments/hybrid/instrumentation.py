"""Provider instrumentation (Milestone 7D).

``InstrumentedProvider`` wraps any ``LLMProvider`` without changing it: each
``generate`` call (one attempt) is timed with a monotonic clock and logged,
then the provider's response or ``ProviderError`` is passed through untouched.
The retry loop is the project's existing ``call_with_retries``, so retry
semantics are identical to the QASPER runner.

``instrumented_call`` returns the unchanged ``LLMResponse`` (or None) together
with an ``OperationalTelemetry`` record. Nothing in this module reads or logs
credentials; requests are identified by a deterministic hash, and prompts are
referenced by their SHA-256, not stored in the telemetry.
"""

from __future__ import annotations

import hashlib
import random
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

from src.llm.base import LLMProvider, LLMRequest, LLMResponse, ProviderError, ProviderErrorKind
from src.llm.retry import RetryPolicy, call_with_retries
from src.schemas import TokenUsageSource

from .telemetry import DataOrigin, OperationalTelemetry, Provenance, derive_cost

# Why a field is null for the current provider layer (documented, never filled in).
UNAVAILABLE_TTFT = "non-streaming call: the provider interface returns the complete response only"
UNAVAILABLE_PROCESSING = ("provider processing time is a response header (e.g. openai-processing-ms); the "
                          "current provider interface does not expose headers")
UNAVAILABLE_USAGE = "provider returned no usage metadata"
UNAVAILABLE_MOCK_USAGE = "mock provider: no real tokens exist"


class Clock:
    """Monotonic clock (ns) for durations + UTC wall clock for timestamps."""

    def monotonic_ns(self) -> int:
        return time.perf_counter_ns()

    def utc_now(self) -> datetime:
        return datetime.now(timezone.utc)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def request_id(run_id: str, task: str, source_id: str, slot: int, request: LLMRequest) -> str:
    """Deterministic client-side request id: same run, item and prompt -> same id."""
    key = "|".join([run_id, task, source_id, str(slot), request.model,
                    sha256_text(request.system_prompt), sha256_text(request.user_prompt)])
    return "req_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]


@dataclass
class _Attempt:
    start_ns: int
    end_ns: int
    start_utc: datetime
    end_utc: datetime
    response: LLMResponse | None
    error: ProviderError | None


@dataclass
class InstrumentedProvider(LLMProvider):
    """Transparent wrapper: same name, model and mock flag as the wrapped provider."""

    inner: LLMProvider
    clock: Clock = field(default_factory=Clock)
    attempts: list[_Attempt] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.model = self.inner.model
        self.name = self.inner.name
        self.is_mock = self.inner.is_mock

    def generate(self, request: LLMRequest) -> LLMResponse:
        start_utc, start = self.clock.utc_now(), self.clock.monotonic_ns()
        try:
            resp = self.inner.generate(request)
        except ProviderError as exc:
            end, end_utc = self.clock.monotonic_ns(), self.clock.utc_now()
            self.attempts.append(_Attempt(start, end, start_utc, end_utc, None, exc))
            raise
        except Exception as exc:  # recorded as UNKNOWN exactly like call_with_retries does
            end, end_utc = self.clock.monotonic_ns(), self.clock.utc_now()
            self.attempts.append(_Attempt(start, end, start_utc, end_utc, None,
                                          ProviderError(ProviderErrorKind.UNKNOWN, f"{type(exc).__name__}: {exc}")))
            raise
        end, end_utc = self.clock.monotonic_ns(), self.clock.utc_now()
        self.attempts.append(_Attempt(start, end, start_utc, end_utc, resp, None))
        return resp

    def describe(self) -> dict[str, Any]:
        return {**self.inner.describe(), "instrumented": True}


@dataclass
class InstrumentedResult:
    response: LLMResponse | None       # exactly what the provider returned
    telemetry: OperationalTelemetry
    prompt_sha256: str
    retry_after_exceeded_seconds: float | None = None   # 7I: stopped instead of retrying before Retry-After
    retry_after_pending_seconds: float | None = None    # 7I: permitted wait still owed after the final attempt


def _ms(ns: int) -> float:
    return ns / 1e6


def instrumented_call(provider: LLMProvider, request: LLMRequest, policy: RetryPolicy, *, run_id: str,
                      task: str, source_id: str, slot: int = 0, pricing: dict[str, Any] | None = None,
                      clock: Clock | None = None, sleep: Callable[[float], None] = time.sleep,
                      rng: random.Random | None = None) -> InstrumentedResult:
    clock = clock or Clock()
    wrapped = InstrumentedProvider(provider, clock)
    start_utc, t0 = clock.utc_now(), clock.monotonic_ns()
    outcome = call_with_retries(wrapped, request, policy, sleep=sleep, rng=rng or random.Random(0))
    t1, end_utc = clock.monotonic_ns(), clock.utc_now()
    tel = build_telemetry(wrapped.attempts, outcome.response, outcome.error, provider, request, run_id=run_id,
                          rid=request_id(run_id, task, source_id, slot, request), start_utc=start_utc,
                          end_utc=end_utc, total_ns=t1 - t0, pricing=pricing)
    return InstrumentedResult(outcome.response, tel, sha256_text(request.system_prompt + "\n" + request.user_prompt),
                              outcome.retry_after_exceeded_seconds, outcome.retry_after_pending_seconds)


def build_telemetry(attempts: list[_Attempt], response: LLMResponse | None, error: ProviderError | None,
                    provider: LLMProvider, request: LLMRequest, *, run_id: str, rid: str, start_utc: datetime,
                    end_utc: datetime, total_ns: int, pricing: dict[str, Any] | None) -> OperationalTelemetry:
    origin = DataOrigin.SIMULATED if provider.is_mock else DataOrigin.REAL
    prov: dict[str, Provenance] = {}
    why: dict[str, str] = {}

    def put(name: str, value: Any, kind: Provenance, reason: str | None = None) -> Any:
        if value is None:
            prov[name] = Provenance.UNAVAILABLE
            why[name] = reason or "not available"
        else:
            prov[name] = kind
        return value

    log = [{"attempt": i + 1, "start_utc": a.start_utc, "end_utc": a.end_utc,
            "latency_ms": _ms(a.end_ns - a.start_ns), "success": a.error is None,
            "error_kind": None if a.error is None else a.error.kind.value,
            "http_status": None if a.error is None else a.error.status_code,
            "retryable": None if a.error is None else a.error.retryable,
            "provider_response_id": None if a.response is None else a.response.response_id,
            "error_diagnostics": None if a.error is None else getattr(a.error, "diagnostics", None)}
           for i, a in enumerate(attempts)]
    attempt_ms = sum(x["latency_ms"] for x in log)
    last = attempts[-1] if attempts else None
    success = response is not None and error is None

    usage = response.usage if response is not None else None
    reported = usage is not None and usage.source == TokenUsageSource.PROVIDER
    no_usage = UNAVAILABLE_MOCK_USAGE if provider.is_mock and not reported else (
        "request failed: no response" if response is None else UNAVAILABLE_USAGE)
    tin = put("input_tokens", usage.input_tokens if reported else None, Provenance.PROVIDER_REPORTED, no_usage)
    tout = put("output_tokens", usage.output_tokens if reported else None, Provenance.PROVIDER_REPORTED, no_usage)
    if reported and usage.total_tokens is not None:
        ttot = put("total_tokens", usage.total_tokens, Provenance.PROVIDER_REPORTED)
    elif tin is not None and tout is not None:
        ttot = put("total_tokens", tin + tout, Provenance.DERIVED)
    else:
        ttot = put("total_tokens", None, Provenance.UNAVAILABLE, no_usage)

    cost, cur, src, reason = derive_cost(tin, tout, pricing, request.model,
                                         None if response is None else response.resolved_model, reported, origin)
    put("cost", cost, Provenance.DERIVED, reason)

    put("request_start_utc", start_utc, Provenance.MEASURED)
    put("request_end_utc", end_utc, Provenance.MEASURED)
    put("end_to_end_latency_ms", _ms(total_ns), Provenance.MEASURED)
    put("final_attempt_latency_ms", None if last is None else _ms(last.end_ns - last.start_ns), Provenance.MEASURED,
        "no attempt was made")
    prov["backoff_wait_ms"] = Provenance.DERIVED
    put("time_to_first_token_ms", None, Provenance.MEASURED, UNAVAILABLE_TTFT)
    put("provider_processing_ms", None, Provenance.PROVIDER_REPORTED, UNAVAILABLE_PROCESSING)
    for f in ("attempts", "failed_attempts", "request_success", "timed_out"):
        prov[f] = Provenance.MEASURED
    prov["retry_count"] = Provenance.DERIVED
    final_kind = None if success or error is None else error.kind.value
    if success:
        prov["final_error_kind"] = Provenance.MEASURED  # null = no error
    else:
        put("final_error_kind", final_kind, Provenance.MEASURED, "no error kind recorded")
    status = None if success or error is None else error.status_code
    put("http_status", status, Provenance.PROVIDER_REPORTED,
        "request succeeded; the provider interface does not expose the HTTP status of successful calls"
        if success else "the provider error carried no HTTP status (e.g. timeout, connection error)")
    put("provider_response_id", None if response is None else response.response_id, Provenance.PROVIDER_REPORTED,
        "request failed: no response" if response is None else "provider returned no response id")
    put("resolved_model", None if response is None else response.resolved_model, Provenance.PROVIDER_REPORTED,
        "request failed: no response" if response is None else "provider did not report the model used")
    put("finish_reason", None if response is None else response.finish_reason, Provenance.PROVIDER_REPORTED,
        "request failed: no response" if response is None else "provider did not report a finish reason")

    return OperationalTelemetry(
        data_origin=origin, run_id=run_id, request_id=rid, provider=provider.name, model=request.model,
        provider_is_mock=provider.is_mock, request_start_utc=start_utc, request_end_utc=end_utc,
        end_to_end_latency_ms=_ms(total_ns),
        final_attempt_latency_ms=None if last is None else _ms(last.end_ns - last.start_ns),
        backoff_wait_ms=max(0.0, _ms(total_ns) - attempt_ms),
        input_tokens=tin, output_tokens=tout, total_tokens=ttot,
        attempts=len(attempts), retry_count=max(0, len(attempts) - 1),
        failed_attempts=sum(a.error is not None for a in attempts), request_success=success,
        timed_out=bool(error is not None and error.kind == ProviderErrorKind.TIMEOUT),
        final_error_kind=final_kind, http_status=status, attempt_log=log,
        provider_response_id=None if response is None else response.response_id,
        resolved_model=None if response is None else response.resolved_model,
        finish_reason=None if response is None else response.finish_reason,
        cost=cost, cost_currency=cur, pricing_source=src, provenance=prov, unavailable_reasons=why)
