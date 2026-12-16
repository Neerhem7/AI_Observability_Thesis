"""Independent human annotation of NEW inference outputs (Milestone 7D).

Historical RAGTruth labels belong to the historical responses and are never
transferred: every new response is annotated from scratch against the context
it was generated from. Annotations are stored in their own files, keyed by
``request_id``; nothing here is read by feature extraction.

Categories (kept separate, not merged):

* ``unsupported``          claim not supported by the supplied context (baseless information)
* ``contradicts_context``  claim conflicts with the supplied context
* ``potentially_true_unsupported``  plausible / world-true, but not stated in the context
                           (RAGTruth's implicit_true; counted in the strict label, excluded in the sensitivity label)
* response-level flags: ``incorrect_refusal``, ``truncated``

Annotators must be human. Model-generated (self-)evaluations are rejected as
ground truth. Synthetic examples are allowed only for tests and must carry
``is_synthetic = True``; they can never enter an evaluation dataset.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import Field, model_validator

from src.schemas import StrictModel

ANNOTATION_SCHEMA_VERSION = "hybrid-annotation-v1"


class SpanCategory(str, Enum):
    UNSUPPORTED = "unsupported"
    CONTRADICTS_CONTEXT = "contradicts_context"
    POTENTIALLY_TRUE_UNSUPPORTED = "potentially_true_unsupported"


class Decision(str, Enum):
    HALLUCINATED = "hallucinated"            # >= 1 span of any category
    NOT_HALLUCINATED = "not_hallucinated"    # no span
    NOT_ASSESSABLE = "not_assessable"        # e.g. empty / unreadable / context missing -> excluded, never negative


class AnnotatorType(str, Enum):
    HUMAN = "human"


class AdjudicationStatus(str, Enum):
    SINGLE = "single_annotation"           # only one annotator (pilot); reported as such
    AGREED = "agreed"                      # independent annotators agree on the decision and categories
    ADJUDICATED = "adjudicated"            # disagreement resolved by an adjudicator
    UNRESOLVED = "unresolved"              # excluded from evaluation until resolved


class AnnotatedSpan(StrictModel):
    start: int = Field(ge=0)                # zero-based, end-exclusive Unicode code points (RAGTruth convention)
    end: int = Field(ge=1)
    text: str = Field(min_length=1)
    category: SpanCategory
    context_evidence: str | None = None     # supporting / conflicting passage, where identifiable
    context_evidence_location: str | None = None  # e.g. "passage 2" or a field path for Data2txt
    note: str | None = None

    @model_validator(mode="after")
    def _check(self) -> "AnnotatedSpan":
        if self.end <= self.start:
            raise ValueError("span end must be after start")
        if self.category == SpanCategory.CONTRADICTS_CONTEXT and not self.context_evidence:
            raise ValueError("a contradiction must cite the conflicting context")
        return self


class Annotation(StrictModel):
    """One annotator's judgement of one response."""

    schema_version: str = ANNOTATION_SCHEMA_VERSION
    request_id: str = Field(min_length=8)          # links to telemetry/generation; not a feature
    response_sha256: str = Field(min_length=64, max_length=64)
    annotator_id: str = Field(min_length=1)         # pseudonymous; stored only in annotation files
    annotator_type: AnnotatorType
    guidelines_version: str = Field(min_length=1)
    annotated_at: datetime
    decision: Decision
    spans: list[AnnotatedSpan] = Field(default_factory=list)
    incorrect_refusal: bool = False
    truncated: bool = False
    confidence: int | None = Field(default=None, ge=1, le=3)
    notes: str | None = None
    is_synthetic: bool                              # True only for schema tests / examples

    @model_validator(mode="after")
    def _check(self) -> "Annotation":
        if self.decision == Decision.HALLUCINATED and not self.spans:
            raise ValueError("'hallucinated' needs at least one span")
        if self.decision != Decision.HALLUCINATED and self.spans:
            raise ValueError("spans are only allowed with decision 'hallucinated'")
        return self


class AdjudicatedLabel(StrictModel):
    """The final label of one response, derived from >= 1 annotation."""

    request_id: str
    status: AdjudicationStatus
    decision: Decision | None
    categories: list[SpanCategory] = Field(default_factory=list)
    incorrect_refusal: bool | None = None
    truncated: bool | None = None
    n_annotators: int = Field(ge=1)
    adjudicator_id: str | None = None
    disagreement_notes: str | None = None
    is_synthetic: bool

    @model_validator(mode="after")
    def _check(self) -> "AdjudicatedLabel":
        if self.status == AdjudicationStatus.ADJUDICATED and not self.adjudicator_id:
            raise ValueError("an adjudicated label names its adjudicator")
        if self.status == AdjudicationStatus.UNRESOLVED and self.decision is not None:
            raise ValueError("an unresolved label has no decision")
        return self


def check_span_offsets(annotation: Annotation, response_text: str) -> list[str]:
    """Spans must lie inside the response and their text must match the offsets."""
    bad = []
    for s in annotation.spans:
        if s.end > len(response_text):
            bad.append(f"span {s.start}-{s.end} outside response of length {len(response_text)}")
        elif response_text[s.start:s.end] != s.text:
            bad.append(f"span {s.start}-{s.end} text does not match the response")
    return bad


def reject_model_annotations(raw: dict[str, Any]) -> None:
    """Called before parsing: model-generated judgements are not ground truth."""
    t = str(raw.get("annotator_type", "")).lower()
    if t in {"llm", "model", "self_evaluation", "automatic", "gpt", "judge"}:
        raise ValueError("model-generated (self-)evaluations cannot be used as ground truth")


def adjudicate(annotations: list[Annotation], adjudication: Annotation | None = None,
               adjudicator_id: str | None = None) -> AdjudicatedLabel:
    """Resolution rule (documented in the guidelines):
    1. One annotation -> ``single_annotation`` (pilot only; reported separately).
    2. Independent annotators agree on decision, category set and response flags -> ``agreed``.
    3. Otherwise an adjudicator's annotation decides -> ``adjudicated``; without it -> ``unresolved``
       (excluded from evaluation, never counted as negative)."""
    if not annotations:
        raise ValueError("no annotations")
    rid = {a.request_id for a in annotations}
    if len(rid) != 1:
        raise ValueError("annotations of different responses")
    synthetic = any(a.is_synthetic for a in annotations) or bool(adjudication and adjudication.is_synthetic)
    if len({a.annotator_id for a in annotations}) != len(annotations):
        raise ValueError("each annotator may annotate a response once")

    def key(a: Annotation):
        return (a.decision, frozenset(s.category for s in a.spans), a.incorrect_refusal, a.truncated)

    def label(a: Annotation, status, **kw):
        return AdjudicatedLabel(request_id=a.request_id, status=status, decision=a.decision,
                                categories=sorted({s.category for s in a.spans}, key=lambda c: c.value),
                                incorrect_refusal=a.incorrect_refusal, truncated=a.truncated,
                                n_annotators=len(annotations), is_synthetic=synthetic, **kw)

    if len(annotations) == 1:
        return label(annotations[0], AdjudicationStatus.SINGLE)
    keys = {key(a) for a in annotations}
    if len(keys) == 1:
        return label(annotations[0], AdjudicationStatus.AGREED)
    notes = "; ".join(f"{a.annotator_id}: {a.decision.value} {sorted(c.value for c in key(a)[1])} "
                      f"refusal={a.incorrect_refusal} truncated={a.truncated}" for a in annotations)
    if adjudication is None:
        return AdjudicatedLabel(request_id=annotations[0].request_id, status=AdjudicationStatus.UNRESOLVED,
                                decision=None, n_annotators=len(annotations), disagreement_notes=notes,
                                is_synthetic=synthetic)
    return label(adjudication, AdjudicationStatus.ADJUDICATED, adjudicator_id=adjudicator_id or adjudication.annotator_id,
                 disagreement_notes=notes)


def derive_targets(label: AdjudicatedLabel) -> dict[str, Any]:
    """Binary targets for detection. Unresolved / not assessable -> ineligible (never negative)."""
    if label.decision in (None, Decision.NOT_ASSESSABLE):
        return {"eligible": False, "strict": None, "excluding_potentially_true": None,
                "incorrect_refusal": label.incorrect_refusal, "truncated": label.truncated}
    cats = set(label.categories)
    return {"eligible": True, "strict": float(label.decision == Decision.HALLUCINATED),
            "excluding_potentially_true": float(bool(cats - {SpanCategory.POTENTIALLY_TRUE_UNSUPPORTED})),
            "incorrect_refusal": label.incorrect_refusal, "truncated": label.truncated}


def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """Agreement on the overall decision for doubly-annotated responses (reported, not a gate)."""
    if len(a) != len(b) or not a:
        return None
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def assert_no_synthetic(labels: list[AdjudicatedLabel]) -> None:
    if any(lbl.is_synthetic for lbl in labels):
        raise ValueError("synthetic annotations cannot enter an evaluation dataset")
