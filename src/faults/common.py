"""Shared pieces of the controlled failure injection framework.

* Deterministic seeds: every case gets its own seed derived (SHA-256) from the
  run seed, the question ID and the failure type, so a case is reproducible on
  its own and independent of which other questions/scenarios were run.
* Case IDs are deterministic too: ``<question_id>::<failure_type>::s<seed>``.
* Injectors return an ``Injected`` result or an ``Excluded`` result with a
  reason; exclusion is never turned into a label.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import Any

from src.schemas import FAILURE_CATEGORY, FailureType, FaultInjectionMetadata, InjectionStage

INJECTOR_VERSION = "qasper-faults-v1"


def derive_seed(base_seed: int, *parts: str) -> int:
    """Stable 32-bit seed from the run seed and identifying strings."""
    key = "|".join([str(base_seed), *parts]).encode("utf-8")
    return int(hashlib.sha256(key).hexdigest()[:8], 16)


def case_rng(base_seed: int, question_id: str, failure_type: FailureType) -> tuple[int, random.Random]:
    seed = derive_seed(base_seed, question_id, failure_type.value)
    return seed, random.Random(seed)


def case_id(question_id: str, failure_type: FailureType, base_seed: int) -> str:
    return f"{question_id}::{failure_type.value}::s{base_seed}"


@dataclass
class Injected:
    """A successful injection. ``payload`` is the modified object (paper copy or answer)."""

    payload: Any
    injected_content: list[str]
    metadata: dict[str, Any]


@dataclass
class Excluded:
    """The scenario cannot be applied reliably to this question."""

    reason: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ScenarioSpec:
    """Static description of one scenario (used for labels and documentation)."""

    failure_type: FailureType
    injection_method: str
    stage: InjectionStage
    target_component: str
    implemented: bool
    description: str

    @property
    def category(self):
        return FAILURE_CATEGORY[self.failure_type]


SCENARIOS: dict[FailureType, ScenarioSpec] = {
    s.failure_type: s
    for s in [
        ScenarioSpec(FailureType.RETRIEVAL_FAILURE, "irrelevant_context_injection",
                     InjectionStage.PRE_GENERATION_CONTEXT, "context", True,
                     "Relevant paper paragraphs are replaced by paragraphs from another paper "
                     "of the same split (or from unrelated sections of the same paper)."),
        ScenarioSpec(FailureType.EVIDENCE_FAILURE, "evidence_removal",
                     InjectionStage.PRE_GENERATION_CONTEXT, "context", True,
                     "Paragraphs (and captions) holding the annotated evidence are removed "
                     "from a copy of the paper before the context is built."),
        ScenarioSpec(FailureType.GENERATION_FAILURE, "unsupported_claim_insertion",
                     InjectionStage.POST_GENERATION_RESPONSE, "response", True,
                     "A synthetic factual claim absent from the paper is inserted into a COPY "
                     "of the generated answer (post-generation; not produced by the model)."),
        ScenarioSpec(FailureType.SUMMARY_DEGRADATION, "summary_degradation",
                     InjectionStage.POST_GENERATION_RESPONSE, "response", False,
                     "Interface only (SummEval is not processed yet)."),
        ScenarioSpec(FailureType.LATENCY_ANOMALY, "simulated_provider_delay",
                     InjectionStage.PROVIDER_CALL, "infrastructure", True,
                     "A fixed delay is added before the (mock) provider call; content unchanged."),
        ScenarioSpec(FailureType.EXECUTION_ERROR, "simulated_provider_error",
                     InjectionStage.PROVIDER_CALL, "infrastructure", True,
                     "The provider call raises a simulated error (server error or timeout) "
                     "without contacting any model."),
        ScenarioSpec(FailureType.TOKEN_ANOMALY, "not_simulated",
                     InjectionStage.PROVIDER_CALL, "infrastructure", False,
                     "Defined label only: token counts must come from provider usage metadata, "
                     "the mock reports none, and counts are never invented."),
    ]
}


def fault_metadata(
    experiment_case_id: str, spec: ScenarioSpec, parameters: dict[str, Any]
) -> FaultInjectionMetadata:
    """Re-use the project's FaultInjectionMetadata (linked via ObservabilityRecord.fault_id)."""
    return FaultInjectionMetadata(
        fault_id=experiment_case_id,
        fault_type=spec.failure_type.value,
        target_component=spec.target_component,
        severity=None,  # no validated severity scale; not guessed
        parameters=parameters,
        description=spec.description,
    )
