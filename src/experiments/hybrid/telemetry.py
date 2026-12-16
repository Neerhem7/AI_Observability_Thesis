"""Operational telemetry schema (Milestone 7D).

One ``OperationalTelemetry`` record per logical request (all attempts of one
generation). Every value carries its provenance:

* ``measured``          timed or observed by our own code (monotonic clock, attempt counts)
* ``provider_reported`` returned by the provider (token usage, response id, resolved model, finish reason)
* ``derived``           computed from the above by a documented formula (total tokens when only
                        parts are reported, cost from reported usage and a configured price list)
* ``unavailable``       not exposed by the provider / call path; the value is null and
                        ``unavailable_reasons`` says why

Nothing is estimated from characters, and a missing provider value is never
filled in. ``data_origin`` is mandatory: ``simulated`` records (mock provider)
can never be mixed with ``real`` ones (see ``assert_single_origin``).
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import Field, model_validator

from src.schemas import StrictModel

TELEMETRY_SCHEMA_VERSION = "hybrid-telemetry-v1"


class DataOrigin(str, Enum):
    REAL = "real"
    SIMULATED = "simulated"


class Provenance(str, Enum):
    MEASURED = "measured"
    PROVIDER_REPORTED = "provider_reported"
    DERIVED = "derived"
    UNAVAILABLE = "unavailable"


# Fields whose provenance must be declared, with the provenance(s) allowed for them.
FIELD_PROVENANCE: dict[str, tuple[Provenance, ...]] = {
    "request_start_utc": (Provenance.MEASURED,),
    "request_end_utc": (Provenance.MEASURED,),
    "end_to_end_latency_ms": (Provenance.MEASURED,),
    "final_attempt_latency_ms": (Provenance.MEASURED, Provenance.UNAVAILABLE),
    "backoff_wait_ms": (Provenance.DERIVED,),
    "time_to_first_token_ms": (Provenance.MEASURED, Provenance.UNAVAILABLE),
    "provider_processing_ms": (Provenance.PROVIDER_REPORTED, Provenance.UNAVAILABLE),
    "input_tokens": (Provenance.PROVIDER_REPORTED, Provenance.UNAVAILABLE),
    "output_tokens": (Provenance.PROVIDER_REPORTED, Provenance.UNAVAILABLE),
    "total_tokens": (Provenance.PROVIDER_REPORTED, Provenance.DERIVED, Provenance.UNAVAILABLE),
    "attempts": (Provenance.MEASURED,),
    "retry_count": (Provenance.DERIVED,),
    "failed_attempts": (Provenance.MEASURED,),
    "request_success": (Provenance.MEASURED,),
    "timed_out": (Provenance.MEASURED,),
    "final_error_kind": (Provenance.MEASURED, Provenance.UNAVAILABLE),
    "http_status": (Provenance.PROVIDER_REPORTED, Provenance.UNAVAILABLE),
    "provider_response_id": (Provenance.PROVIDER_REPORTED, Provenance.UNAVAILABLE),
    "resolved_model": (Provenance.PROVIDER_REPORTED, Provenance.UNAVAILABLE),
    "finish_reason": (Provenance.PROVIDER_REPORTED, Provenance.UNAVAILABLE),
    "cost": (Provenance.DERIVED, Provenance.UNAVAILABLE),
}


class AttemptTelemetry(StrictModel):
    """One provider attempt (the first call or a retry)."""

    attempt: int = Field(ge=1)
    start_utc: datetime
    end_utc: datetime
    latency_ms: float = Field(ge=0.0)            # monotonic clock
    success: bool
    error_kind: str | None = None                # ProviderErrorKind value, unchanged
    http_status: int | None = None               # from ProviderError.status_code when the SDK gave one
    retryable: bool | None = None
    provider_response_id: str | None = None
    # sanitised provider diagnostics of a failed attempt (allowlisted fields, pattern-validated; never the
    # raw message or unrestricted headers); null on success or when the provider gave none
    error_diagnostics: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _check(self) -> "AttemptTelemetry":
        if self.success and self.error_kind:
            raise ValueError("a successful attempt has no error kind")
        if not self.success and not self.error_kind:
            raise ValueError("a failed attempt needs its provider error kind")
        if self.end_utc < self.start_utc:
            raise ValueError("attempt ends before it starts")
        return self


class OperationalTelemetry(StrictModel):
    schema_version: str = TELEMETRY_SCHEMA_VERSION
    data_origin: DataOrigin
    run_id: str = Field(min_length=1)
    request_id: str = Field(min_length=8)        # deterministic client-side id (see instrumentation.request_id)
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)              # model requested
    provider_is_mock: bool
    # timing
    request_start_utc: datetime
    request_end_utc: datetime
    end_to_end_latency_ms: float = Field(ge=0.0)  # first attempt start -> last attempt end, incl. back-off waits
    final_attempt_latency_ms: float | None = Field(default=None, ge=0.0)
    backoff_wait_ms: float = Field(ge=0.0)
    time_to_first_token_ms: float | None = Field(default=None, ge=0.0)
    provider_processing_ms: float | None = Field(default=None, ge=0.0)
    # usage
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    # reliability
    attempts: int = Field(ge=1)
    retry_count: int = Field(ge=0)
    failed_attempts: int = Field(ge=0)
    request_success: bool
    timed_out: bool
    final_error_kind: str | None = None
    http_status: int | None = None
    attempt_log: list[AttemptTelemetry]
    # traceability
    provider_response_id: str | None = None
    resolved_model: str | None = None
    finish_reason: str | None = None
    # cost (derived only from provider-reported usage x a configured, cited price list)
    cost: float | None = Field(default=None, ge=0.0)
    cost_currency: str | None = None
    pricing_source: str | None = None
    # provenance
    provenance: dict[str, Provenance]
    unavailable_reasons: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> "OperationalTelemetry":
        if (self.data_origin == DataOrigin.SIMULATED) != self.provider_is_mock:
            raise ValueError("data_origin must be 'simulated' exactly when the provider is a mock")
        if set(self.provenance) != set(FIELD_PROVENANCE):
            raise ValueError(f"provenance must cover exactly {sorted(FIELD_PROVENANCE)}")
        for f, p in self.provenance.items():
            if p not in FIELD_PROVENANCE[f]:
                raise ValueError(f"provenance {p.value} not allowed for {f}")
            value = getattr(self, f)
            if p == Provenance.UNAVAILABLE:
                if value is not None:
                    raise ValueError(f"{f} is marked unavailable but has a value")
                if not self.unavailable_reasons.get(f):
                    raise ValueError(f"{f} is unavailable without a documented reason")
            elif value is None and f not in ("final_error_kind",):
                raise ValueError(f"{f} has provenance {p.value} but no value")
        if self.attempts != len(self.attempt_log):
            raise ValueError("attempts must equal the number of logged attempts")
        if self.retry_count != self.attempts - 1:
            raise ValueError("retry_count must be attempts - 1")
        if self.failed_attempts != sum(not a.success for a in self.attempt_log):
            raise ValueError("failed_attempts must count the failed logged attempts")
        if self.request_success != (bool(self.attempt_log) and self.attempt_log[-1].success):
            raise ValueError("request_success must equal the last attempt's success")
        if self.request_success and self.final_error_kind:
            raise ValueError("a successful request has no final error")
        if (None not in (self.input_tokens, self.output_tokens, self.total_tokens)
                and self.total_tokens != self.input_tokens + self.output_tokens):
            raise ValueError("total_tokens must equal input_tokens + output_tokens")
        if self.cost is not None:
            if self.data_origin != DataOrigin.REAL:
                raise ValueError("simulated telemetry never carries a cost")
            if not self.pricing_source or not self.cost_currency:
                raise ValueError("cost requires a pricing source and currency")
            if self.provenance.get("input_tokens") != Provenance.PROVIDER_REPORTED or \
                    self.provenance.get("output_tokens") != Provenance.PROVIDER_REPORTED:
                raise ValueError("cost requires provider-reported input and output tokens")
        if self.request_end_utc < self.request_start_utc:
            raise ValueError("request ends before it starts")
        return self


class MixedOriginError(ValueError):
    """Real and simulated telemetry were about to be combined."""


def assert_single_origin(records: list[OperationalTelemetry | dict[str, Any]]) -> DataOrigin | None:
    """All records must share one data_origin; returns it (None for an empty list)."""
    origins = {(r.data_origin if isinstance(r, OperationalTelemetry) else DataOrigin(r["data_origin"]))
               for r in records}
    if len(origins) > 1:
        raise MixedOriginError("real and simulated telemetry cannot be combined in one dataset")
    return next(iter(origins), None)


def derive_cost(input_tokens: int | None, output_tokens: int | None, pricing: dict[str, Any] | None,
                model: str, resolved_model: str | None, usage_is_provider_reported: bool,
                origin: DataOrigin) -> tuple[float | None, str | None, str | None, str | None]:
    """(cost, currency, pricing_source, reason-if-unavailable). Cost only when the usage is
    provider-reported, the origin is real and a cited price list applies to this model."""
    p = pricing or {}
    if origin != DataOrigin.REAL:
        return None, None, None, "simulated telemetry: no cost"
    if not usage_is_provider_reported or input_tokens is None or output_tokens is None:
        return None, None, None, "provider did not report input and output tokens"
    need = ("input_per_1k_tokens", "output_per_1k_tokens", "source", "currency", "applies_to_model")
    missing = [k for k in need if p.get(k) in (None, "")]
    if missing:
        return None, None, None, f"pricing not configured ({', '.join(missing)})"
    if p["applies_to_model"] not in (model, resolved_model):
        return None, None, None, f"pricing applies to {p['applies_to_model']!r}, not {model!r}"
    cost = input_tokens / 1000.0 * float(p["input_per_1k_tokens"]) + output_tokens / 1000.0 * float(p["output_per_1k_tokens"])
    return cost, str(p["currency"]), str(p["source"]), None
