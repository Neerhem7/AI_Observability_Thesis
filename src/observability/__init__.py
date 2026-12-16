"""Observability primitives: logging setup, latency timing and cost estimation.

Deliberately framework-free (standard library only). External platforms such
as MLflow, Langfuse or Phoenix will be evaluated later and can be plugged in
on top of the ``ObservabilityRecord`` schema.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from src.config import resolve_path

_HANDLER_TAG = "_thesis_handler"


def setup_logging(config: dict[str, Any] | None = None, level: str | None = None) -> logging.Logger:
    """Configure the root logger from the ``observability.logging`` config section.

    Idempotent: calling it again (e.g. re-running a notebook cell) replaces the
    handlers it added earlier instead of duplicating log lines.
    """
    log_cfg = ((config or {}).get("observability") or {}).get("logging") or {}
    level_name = (level or log_cfg.get("level") or "INFO").upper()
    fmt = log_cfg.get("format", "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    formatter = logging.Formatter(fmt)

    root = logging.getLogger()
    root.setLevel(level_name)
    for h in [h for h in root.handlers if getattr(h, _HANDLER_TAG, False)]:
        root.removeHandler(h)
        h.close()

    handlers: list[logging.Handler] = []
    if log_cfg.get("log_to_console", True):
        handlers.append(logging.StreamHandler())
    if log_cfg.get("log_to_file", False):
        log_file = resolve_path(log_cfg.get("log_file", "logs/thesis.log"))
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    for h in handlers:
        h.setFormatter(formatter)
        setattr(h, _HANDLER_TAG, True)
        root.addHandler(h)

    return logging.getLogger("thesis")


class LatencyTimer:
    """Context manager measuring wall-clock latency in milliseconds.

    Example::

        with LatencyTimer() as t:
            response = call_model(...)
        record.latency_ms = t.elapsed_ms
    """

    def __init__(self) -> None:
        self._start: float | None = None
        self.elapsed_ms: float | None = None

    def __enter__(self) -> "LatencyTimer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        assert self._start is not None
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000.0


def estimate_cost(
    input_tokens: int | None,
    output_tokens: int | None,
    input_price_per_1k: float | None,
    output_price_per_1k: float | None,
) -> float | None:
    """Estimate call cost from token counts and per-1k-token prices.

    Returns None whenever any input is unknown: a missing cost is recorded as
    missing, never guessed.
    """
    if None in (input_tokens, output_tokens, input_price_per_1k, output_price_per_1k):
        return None
    return (input_tokens / 1000.0) * input_price_per_1k + (
        output_tokens / 1000.0
    ) * output_price_per_1k
