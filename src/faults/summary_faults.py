"""Scenario D - summary degradation (INTERFACE ONLY).

SummEval is not processed yet. This module fixes the contract so that summary
faults plug into the same case/label machinery later: an injector receives the
source document and a COPY of a summary and returns ``Injected`` (modified
summary + injected content + metadata) or ``Excluded``. Label:
``summary_degradation`` (semantic, post-generation).

Planned (not implemented) methods are listed in ``PLANNED_METHODS``.
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod

from src.faults.common import Excluded, Injected
from src.schemas import FailureType

PLANNED_METHODS = {
    "sentence_deletion": "remove salient summary sentences (coverage/relevance)",
    "unsupported_sentence": "insert a sentence absent from the source (consistency)",
    "entity_swap": "swap entities/numbers with others from the source (consistency)",
    "sentence_shuffle": "reorder sentences (coherence)",
}


class SummaryDegradationInjector(ABC):
    failure_type = FailureType.SUMMARY_DEGRADATION
    method: str = "abstract"

    @abstractmethod
    def inject(self, source_text: str, summary: str, rng: random.Random) -> Injected | Excluded:
        """Return a degraded COPY of ``summary`` (never modify the input)."""


def get_summary_injector(method: str) -> SummaryDegradationInjector:
    if method in PLANNED_METHODS:
        raise NotImplementedError(f"Summary degradation '{method}' is planned but not implemented (SummEval pending).")
    raise ValueError(f"Unknown summary degradation method '{method}'. Planned: {sorted(PLANNED_METHODS)}")
