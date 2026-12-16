"""QASPER answer scoring against every reference annotation.

Official parts (vendored in ``qasper_official``, unmodified)
------------------------------------------------------------
* Reference strings and types: ``get_answers_and_evidence`` (unanswerable ->
  "Unanswerable"; extractive -> spans joined with ", "; abstractive ->
  free-form answer; yes/no -> "Yes"/"No").
* Normalisation: ``normalize_answer`` (SQuAD v1.1: lower-case, strip
  punctuation and articles, collapse whitespace).
* Token F1: ``token_f1_score``; best reference = highest F1, ties broken by
  annotation order (the official evaluator's stable sort).

Additions (documented; not part of the official evaluator)
----------------------------------------------------------
* Exact Match: ``normalize_answer(pred) == normalize_answer(ref)`` (SQuAD
  convention, same normalisation); question-level EM = max over references.
* Token precision / recall: the intermediate values of the official F1
  formula. Question-level precision/recall are those of the *best-F1*
  reference (not independent maxima, which could come from different references).
* Yes/no polarity: first normalised token "yes"/"no" of the prediction,
  compared with yes/no references. Reported in addition to token F1, because
  "Yes, they do because ..." is a correct polarity with a low token F1.
* Per-annotation scores and the mean over references, to show how much
  best-reference scoring (the official convention) flatters a system.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from src.evaluation.qasper_official import (
    get_answers_and_evidence,
    normalize_answer,
    token_f1_score,
)
from src.schemas import QasperAnswer

# Official type labels -> project labels (used in QasperAnswer.answer_type).
OFFICIAL_TO_PROJECT_TYPE: dict[str, str] = {
    "extractive": "extractive",
    "abstractive": "abstractive",
    "boolean": "yes_no",
    "none": "unanswerable",
}
UNANSWERABLE_REFERENCE = "Unanswerable"  # official reference string


@dataclass(frozen=True)
class Reference:
    annotation_id: str | None
    answer: str          # official reference string
    evidence: list[str]  # official gold evidence (empty for unanswerable)
    official_type: str   # extractive | abstractive | boolean | none

    @property
    def answer_type(self) -> str:
        return OFFICIAL_TO_PROJECT_TYPE[self.official_type]


@dataclass(frozen=True)
class AnswerScore:
    exact_match: bool
    precision: float
    recall: float
    f1: float


def build_references(
    annotations: list[QasperAnswer], text_evidence_only: bool = False
) -> tuple[list[Reference], int]:
    """Official references for one question, one per annotation (order preserved).

    Each annotation is passed through the official ``get_answers_and_evidence``.
    Annotations without any answer content (which make the official script raise)
    are skipped and counted, never scored as wrong. Returns (references, n_skipped).
    """
    refs: list[Reference] = []
    skipped = 0
    for a in annotations:
        official_layout = {
            "_": {"qas": [{"question_id": "_", "answers": [{"answer": {
                "unanswerable": a.unanswerable,
                "extractive_spans": a.extractive_spans,
                "free_form_answer": a.free_form_answer or "",
                "yes_no": a.yes_no,
                "evidence": a.evidence,
                "annotation_id": a.annotation_id,
            }}]}]}
        }
        try:
            (ref,) = get_answers_and_evidence(official_layout, text_evidence_only)["_"]
        except RuntimeError:
            skipped += 1
            continue
        refs.append(Reference(a.annotation_id, ref["answer"], list(ref["evidence"]), ref["type"]))
    return refs, skipped


def score_answer(prediction: str, reference: str) -> AnswerScore:
    """EM, token precision, recall and F1 of one prediction against one reference.

    F1 is the official ``token_f1_score``; precision/recall are the same counts
    (0 when no token overlaps, as in the official formula).
    """
    pred_tokens = normalize_answer(prediction).split()
    ref_tokens = normalize_answer(reference).split()
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())
    precision = num_same / len(pred_tokens) if num_same else 0.0
    recall = num_same / len(ref_tokens) if num_same else 0.0
    return AnswerScore(
        exact_match=normalize_answer(prediction) == normalize_answer(reference),
        precision=precision,
        recall=recall,
        f1=float(token_f1_score(prediction, reference)),
    )


def best_reference_index(f1s: list[float]) -> int:
    """Index of the best reference, reproducing the official tie-break (stable sort)."""
    order = sorted(range(len(f1s)), key=lambda i: f1s[i], reverse=True)
    return order[0]


def yes_no_polarity(prediction: str) -> bool | None:
    """True for "yes...", False for "no...", None if the prediction does not start with either."""
    tokens = normalize_answer(prediction).split()
    if not tokens:
        return None
    return {"yes": True, "no": False}.get(tokens[0])


def reference_agreement(refs: list[Reference]) -> dict[str, Any]:
    """Annotator (dis)agreement for one question. Human-human, independent of the model."""
    types = {r.answer_type for r in refs}
    unans = [r.official_type == "none" for r in refs]
    pair_f1s = [float(token_f1_score(a.answer, b.answer)) for a, b in combinations(refs, 2)]
    return {
        "question_answer_type": (next(iter(types)) if len(types) == 1 else "mixed") if refs else None,
        "annotator_disagreement": len(types) > 1 if len(refs) > 1 else None,
        "unanswerable_disagreement": (any(unans) and not all(unans)) if len(refs) > 1 else None,
        "reference_pairwise_f1_mean": sum(pair_f1s) / len(pair_f1s) if pair_f1s else None,
    }
