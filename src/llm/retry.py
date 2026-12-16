"""Retry with exponential back-off, recording every attempt.

Retries only transient errors (rate limits, timeouts, connection and server
errors). Fatal and other non-retryable errors are returned immediately.

Retry-After (Milestone 7I). A valid provider hint is honoured and never
shortened: the wait is at least the requested time (jitter only adds to it).
``max_backoff_seconds`` is the longest wait the loop may spend before one
retry. If the provider asks for longer, the loop does NOT retry early: it
stops, returns the error and reports ``retry_after_exceeded_seconds`` so the
caller can record a resumable failure. An invalid hint (negative, NaN,
infinite or not a number) is ignored, and the bounded exponential back-off is
used instead. The number of attempts never exceeds ``1 + max_retries``, and
every wait is bounded by ``max_backoff_seconds * (1 + jitter_fraction)``.

A hint on the FINAL failed attempt (no retry left) is not dropped either: a
long one is reported as ``retry_after_exceeded_seconds`` (the caller stops),
a permitted one as ``retry_after_pending_seconds`` (the caller waits it before
its next request), so no later request goes out before the provider's time.
"""

from __future__ import annotations

import logging
import math
import random
import time
from dataclasses import dataclass, field
from typing import Callable

from src.llm.base import LLMProvider, LLMRequest, LLMResponse, ProviderError, ProviderErrorKind
from src.observability import LatencyTimer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 3                  # retries after the first attempt
    initial_backoff_seconds: float = 2.0
    max_backoff_seconds: float = 60.0
    jitter_fraction: float = 0.1          # +/- share of the wait, to avoid synchronised retries

    def backoff(self, retry_number: int, retry_after: float | None, rng: random.Random) -> float:
        """Wait before retry ``retry_number``. A valid ``retry_after`` within ``max_backoff_seconds`` is a floor
        (never retried earlier); callers must not ask for one above the maximum (see ``retry_after_exceeds``)."""
        base = min(self.max_backoff_seconds, self.initial_backoff_seconds * (2 ** (retry_number - 1)))
        ra = valid_wait(retry_after)
        if ra is not None:
            base = max(base, ra)
        jitter = base * self.jitter_fraction * (2 * rng.random() - 1)
        wait = max(0.0, base + jitter)
        return wait if ra is None else max(ra, wait)

    def retry_after_exceeds(self, retry_after: float | None) -> bool:
        """True if a valid provider-requested wait is longer than this policy may wait before one retry."""
        ra = valid_wait(retry_after)
        return ra is not None and ra > self.max_backoff_seconds


def valid_wait(value: float | None) -> float | None:
    """A usable wait in seconds, or None for missing / negative / NaN / infinite / non-numeric values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    return v if math.isfinite(v) and v >= 0 else None


@dataclass
class CallOutcome:
    response: LLMResponse | None
    error: ProviderError | None
    attempts: int
    latency_ms: float | None          # final attempt
    total_latency_ms: float           # all attempts + waits
    attempt_errors: list[str] = field(default_factory=list)  # kinds of failed attempts
    # 7I: the provider asked to wait longer than ``max_backoff_seconds``; no early retry was made
    retry_after_exceeded_seconds: float | None = None
    # 7I: a permitted wait the provider asked for after the final failed attempt, not yet waited (no retry was
    # left); the caller must wait it before sending anything else
    retry_after_pending_seconds: float | None = None


def call_with_retries(
    provider: LLMProvider,
    request: LLMRequest,
    policy: RetryPolicy,
    sleep: Callable[[float], None] = time.sleep,
    rng: random.Random | None = None,
) -> CallOutcome:
    """Call the provider, retrying transient errors. Never raises ``ProviderError``."""
    rng = rng or random.Random()  # jitter only; does not affect experiment results
    attempt_errors: list[str] = []
    exceeded: float | None = None
    pending: float | None = None
    with LatencyTimer() as total:
        attempt = 0
        while True:
            attempt += 1
            error: ProviderError | None = None
            with LatencyTimer() as timer:
                try:
                    response = provider.generate(request)
                except ProviderError as exc:
                    error = exc
                except Exception as exc:  # unexpected provider bug: record, don't crash the run
                    error = ProviderError(ProviderErrorKind.UNKNOWN, f"{type(exc).__name__}: {exc}")
            if error is None:
                break
            attempt_errors.append(error.kind.value)
            if not error.retryable:
                break
            if attempt > policy.max_retries:
                # no retry left: report a valid hint instead of dropping it (the caller stops or waits it)
                last = valid_wait(error.retry_after_seconds)
                if last is not None:
                    if policy.retry_after_exceeds(last):
                        exceeded = last
                    elif last > 0:
                        pending = last
                break
            if policy.retry_after_exceeds(error.retry_after_seconds):
                exceeded = valid_wait(error.retry_after_seconds)
                logger.warning("Attempt %d failed (%s); the provider asked to wait %.1fs, longer than the permitted "
                               "%.1fs: not retrying early", attempt, error.kind.value, exceeded,
                               policy.max_backoff_seconds)
                break
            wait = policy.backoff(attempt, error.retry_after_seconds, rng)
            logger.warning(
                "Attempt %d failed (%s); retrying in %.1fs", attempt, error.kind.value, wait
            )
            sleep(wait)
    return CallOutcome(
        response=None if error else response,
        error=error,
        attempts=attempt,
        latency_ms=timer.elapsed_ms,
        total_latency_ms=total.elapsed_ms or 0.0,
        attempt_errors=attempt_errors,
        retry_after_exceeded_seconds=exceeded,
        retry_after_pending_seconds=pending,
    )
