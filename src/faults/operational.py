"""Operational anomalies, simulated at the provider-call boundary.

``OperationalFaultProvider`` wraps a provider and changes only HOW the call
behaves, never the content: the prompt is passed through unchanged.

* ``latency_anomaly``: sleeps a fixed number of seconds, then calls the inner
  provider. Latency is then *measured* by the unchanged pipeline (it is a real
  wall-clock delay, not an edited number).
* ``execution_error``: raises a simulated ``ProviderError`` (``server_error`` or
  ``timeout``; message prefixed ``[SIMULATED]``) without calling the inner
  provider. ``failing_attempts=None`` fails every attempt (persistent error,
  the pipeline's retries are used up); an integer fails only the first N.
* ``token_anomaly``: NOT simulated. Token counts must come from provider usage
  metadata; the mock reports none and counts are never invented. The label
  exists so the taxonomy is complete; requesting it raises.

Safety: wrapping a real (non-mock) provider requires ``allow_real_provider``;
an execution-error wrapper never contacts the inner provider at all.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from src.llm.base import LLMProvider, LLMRequest, LLMResponse, ProviderError, ProviderErrorKind
from src.schemas import FailureType

SIMULATED_ERROR_KINDS = {"server_error": ProviderErrorKind.SERVER, "timeout": ProviderErrorKind.TIMEOUT}
TOKEN_ANOMALY_NOT_SIMULATED = (
    "token_anomaly is not simulated: token counts must come from provider usage metadata, "
    "the mock provider reports none, and token counts are never invented."
)


class OperationalFaultProvider(LLMProvider):
    def __init__(
        self,
        inner: LLMProvider,
        failure_type: FailureType,
        *,
        added_latency_seconds: float = 0.0,
        error_kind: str | None = None,
        failing_attempts: int | None = None,
        delay_before_error_seconds: float = 0.0,
        allow_real_provider: bool = False,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(inner.model)
        if failure_type == FailureType.TOKEN_ANOMALY:
            raise NotImplementedError(TOKEN_ANOMALY_NOT_SIMULATED)
        if failure_type not in (FailureType.LATENCY_ANOMALY, FailureType.EXECUTION_ERROR):
            raise ValueError(f"{failure_type.value} is not an operational anomaly")
        if not inner.is_mock and not allow_real_provider:
            raise ValueError("Operational fault simulation wraps the mock provider only "
                             "(pass allow_real_provider=True to override deliberately).")
        if failure_type == FailureType.LATENCY_ANOMALY and added_latency_seconds <= 0:
            raise ValueError("added_latency_seconds must be positive for a latency anomaly")
        if failure_type == FailureType.EXECUTION_ERROR and error_kind not in SIMULATED_ERROR_KINDS:
            raise ValueError(f"error_kind must be one of {sorted(SIMULATED_ERROR_KINDS)}")
        self.inner = inner
        self.name = inner.name
        self.is_mock = inner.is_mock
        self.failure_type = failure_type
        self.added_latency_seconds = added_latency_seconds
        self.error_kind = error_kind
        self.failing_attempts = failing_attempts
        self.delay_before_error_seconds = delay_before_error_seconds
        self._sleep = sleep
        self.attempts = 0

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.attempts += 1
        if self.failure_type == FailureType.EXECUTION_ERROR and (
            self.failing_attempts is None or self.attempts <= self.failing_attempts
        ):
            if self.delay_before_error_seconds > 0:
                self._sleep(self.delay_before_error_seconds)
            raise ProviderError(SIMULATED_ERROR_KINDS[self.error_kind],
                                f"[SIMULATED] {self.error_kind} injected by the fault framework "
                                f"(attempt {self.attempts}); no model was contacted.")
        if self.failure_type == FailureType.LATENCY_ANOMALY:
            self._sleep(self.added_latency_seconds)
        return self.inner.generate(request)

    def parameters(self) -> dict[str, Any]:
        return {"failure_type": self.failure_type.value,
                "added_latency_seconds": self.added_latency_seconds or None,
                "error_kind": self.error_kind, "failing_attempts": self.failing_attempts,
                "delay_before_error_seconds": self.delay_before_error_seconds or None}

    def describe(self) -> dict[str, Any]:
        return {**self.inner.describe(), "operational_fault": self.parameters()}
