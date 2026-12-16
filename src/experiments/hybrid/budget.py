"""Pricing normalisation, conservative pre-flight cost bounds and the spend ledger (Milestone 7E).

Nothing here estimates *telemetry*. Recorded costs come only from
``telemetry.derive_cost`` (provider-reported usage x cited prices). The bounds
in this module are deliberately pessimistic numbers used only to decide
whether a request may be *started*; they are stored as ``preflight_bound_*``
and never as usage or cost.

Input-token upper bound
    The number of UTF-8 bytes of everything sent as text plus a fixed overhead.
    Byte-level BPE tokenizers (used by OpenAI models) emit at least one byte
    per token, so tokens <= bytes. This is an upper bound, not an estimate.
Output-token upper bound
    ``max_output_tokens``: the provider caps visible + reasoning output there.
Attempt bound
    input bound x input price + max_output_tokens x output price. Every attempt
    that did not return provider-reported usage (failed, timed out, or crashed
    mid-flight) is charged this bound in the ledger, because a failed attempt
    may still have been billed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

PRICING_KEYS_1M = ("input_per_1m_tokens", "output_per_1m_tokens")
PRICING_KEYS_1K = ("input_per_1k_tokens", "output_per_1k_tokens")


class BudgetConfigError(ValueError):
    """Pricing or budget is incomplete for a run that needs it."""


def normalise_pricing(p: dict[str, Any] | None) -> dict[str, Any] | None:
    """Accept per-1M (as provider pages state them) or per-1k prices; return a dict with the
    per-1k keys ``telemetry.derive_cost`` expects, plus every documentation field unchanged."""
    if not p:
        return None
    out = dict(p)
    has_1m = any(out.get(k) is not None for k in PRICING_KEYS_1M)
    has_1k = any(out.get(k) is not None for k in PRICING_KEYS_1K)
    if has_1m and has_1k:
        raise BudgetConfigError("give prices either per 1M or per 1k tokens, not both")
    if has_1m:
        for k1m, k1k in zip(PRICING_KEYS_1M, PRICING_KEYS_1K):
            out[k1k] = None if out.get(k1m) is None else float(out[k1m]) / 1000.0
    return out


def require_complete_pricing(p: dict[str, Any] | None, model: str) -> dict[str, Any]:
    n = normalise_pricing(p)
    need = ("input_per_1k_tokens", "output_per_1k_tokens", "currency", "source", "applies_to_model")
    missing = [k for k in need if not n or n.get(k) in (None, "")]
    if missing:
        raise BudgetConfigError(f"pricing incomplete: {', '.join(missing)}")
    if n["applies_to_model"] != model:
        raise BudgetConfigError(f"pricing applies to {n['applies_to_model']!r}, not {model!r}")
    return n


def input_token_upper_bound(texts: list[str | None], overhead_tokens: int) -> int:
    return sum(len(t.encode("utf-8")) for t in texts if t) + int(overhead_tokens)


def attempt_cost_bound(input_bound: int, max_output_tokens: int, pricing_1k: dict[str, Any]) -> float:
    return (input_bound / 1000.0 * float(pricing_1k["input_per_1k_tokens"])
            + max_output_tokens / 1000.0 * float(pricing_1k["output_per_1k_tokens"]))


@dataclass
class Ledger:
    """Running totals across a run, including resumed sessions.

    ``reconciled_cost``      sum of costs derived from provider-reported usage
    ``unreconciled_bound``   sum of attempt bounds for attempts without reported usage
    ``attempts_used``        API attempts made (or possibly made: in-flight crashes count fully)
    """

    max_cost: float | None
    max_requests: int | None
    reconciled_cost: float = 0.0
    unreconciled_bound: float = 0.0
    attempts_used: int = 0
    entries: list[dict[str, Any]] = field(default_factory=list)

    @property
    def committed(self) -> float:
        return self.reconciled_cost + self.unreconciled_bound

    def remaining_cost(self) -> float:
        return math.inf if self.max_cost is None else self.max_cost - self.committed

    def allowed_attempts(self, wanted: int, bound: float) -> tuple[int, str | None]:
        """How many attempts the next request may use (<= wanted) and, if 0, why."""
        n = wanted
        if self.max_requests is not None:
            n = min(n, self.max_requests - self.attempts_used)
            if n < 1:
                return 0, f"request limit reached ({self.attempts_used}/{self.max_requests} attempts used)"
        if self.max_cost is not None:
            by_budget = int(math.floor(self.remaining_cost() / bound + 1e-12)) if bound > 0 else wanted
            n = min(n, by_budget)
            if n < 1:
                return 0, (f"budget: next attempt could cost up to {bound:.6f}, remaining "
                           f"{self.remaining_cost():.6f} of {self.max_cost}")
        return n, None

    def record(self, request_id: str, attempts: int, failed_attempts: int, reported_cost: float | None,
               bound: float, note: str = "") -> None:
        unrec_attempts = failed_attempts + (0 if reported_cost is not None else attempts - failed_attempts)
        self.reconciled_cost += reported_cost or 0.0
        self.unreconciled_bound += unrec_attempts * bound
        self.attempts_used += attempts
        self.entries.append({"request_id": request_id, "attempts": attempts, "reported_cost": reported_cost,
                             "unreconciled_attempts": unrec_attempts, "attempt_bound": bound, "note": note})

    def summary(self) -> dict[str, Any]:
        return {"max_cost": self.max_cost, "max_requests": self.max_requests,
                "reconciled_cost": round(self.reconciled_cost, 8),
                "unreconciled_bound": round(self.unreconciled_bound, 8),
                "committed_upper_bound": round(self.committed, 8), "attempts_used": self.attempts_used,
                "remaining_budget": None if self.max_cost is None else round(self.remaining_cost(), 8)}
