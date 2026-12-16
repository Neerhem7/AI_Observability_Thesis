"""Locate the annotated evidence of a question inside its paper.

Used by evidence removal (B) and evidence-targeted irrelevant context (A).
Reuses the evaluator's classification (``classify_gold``) so "evidence" means
the same thing in injection and evaluation.

Policy (conservative; a question is *reliable* only if every evidence string
of every answer annotation can be located):

* ``paragraph``     exact paragraph (whitespace-normalised) -> located (all occurrences)
* ``fragment``      part of exactly one paragraph -> that paragraph (if allowed);
                    in several paragraphs -> ambiguous -> unreliable
* ``figure_table``  "FLOAT SELECTED: <caption>" -> the matching caption, if exactly
                    one caption matches; otherwise unreliable
* ``section_heading`` / ``not_found`` -> unreliable (the passage cannot be identified)

Unreliable or evidence-free questions are excluded by the injectors, never
treated as "evidence removed".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.evaluation.qasper_evidence_eval import FLOAT_MARKER, FLOAT_PREFIX, PaperIndex, classify_gold, norm_ws
from src.schemas import QasperAnswer, QasperPaper


@dataclass
class EvidenceLocation:
    evidence: str
    evidence_class: str
    paragraphs: list[tuple[int, int]] = field(default_factory=list)  # (section idx, paragraph idx)
    captions: list[int] = field(default_factory=list)                 # figures_and_tables idx
    problem: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"evidence": self.evidence, "class": self.evidence_class,
                "paragraphs": [list(p) for p in self.paragraphs], "captions": self.captions,
                "problem": self.problem}


@dataclass
class EvidenceIdentification:
    reliable: bool
    reason: str | None
    items: list[EvidenceLocation]
    answerable_annotations: int
    annotations_with_evidence: int

    @property
    def paragraph_positions(self) -> list[tuple[int, int]]:
        return sorted({p for it in self.items for p in it.paragraphs})

    @property
    def caption_positions(self) -> list[int]:
        return sorted({c for it in self.items for c in it.captions})

    def to_dict(self) -> dict[str, Any]:
        return {"reliable": self.reliable, "reason": self.reason,
                "answerable_annotations": self.answerable_annotations,
                "annotations_with_evidence": self.annotations_with_evidence,
                "items": [i.to_dict() for i in self.items]}


def _paragraph_positions(paper: QasperPaper) -> list[tuple[int, int, str]]:
    return [(si, pi, norm_ws(p)) for si, s in enumerate(paper.full_text or [])
            for pi, p in enumerate(s.paragraphs)]


def identify_evidence(
    annotations: list[QasperAnswer], paper: QasperPaper, allow_fragments: bool = True
) -> EvidenceIdentification:
    answerable = [a for a in annotations if not a.unanswerable and a.answer_type is not None]
    with_ev = [a for a in answerable if a.evidence]
    if not paper.full_text:
        return EvidenceIdentification(False, "paper_text_unavailable", [], len(answerable), len(with_ev))
    strings: list[str] = []
    for a in with_ev:
        for e in a.evidence:
            if e not in strings:
                strings.append(e)
    if not strings:
        return EvidenceIdentification(False, "no_annotated_evidence", [], len(answerable), len(with_ev))

    index = PaperIndex.from_paper(paper)
    positions = _paragraph_positions(paper)
    captions = [(i, norm_ws(f.caption)) for i, f in enumerate(paper.figures_and_tables) if f.caption]
    items: list[EvidenceLocation] = []
    for ev in strings:
        cls = classify_gold(ev, index)
        loc = EvidenceLocation(ev, cls)
        n = norm_ws(ev)
        if cls == "paragraph":
            loc.paragraphs = [(si, pi) for si, pi, p in positions if p == n]
        elif cls == "fragment":
            hits = [(si, pi) for si, pi, p in positions if n in p]
            distinct = {p for si, pi, p in positions if n in p}
            if not allow_fragments:
                loc.problem = "fragment_evidence_not_allowed"
            elif len(distinct) != 1:
                loc.problem = "ambiguous_fragment"
            else:
                loc.paragraphs = hits
        elif cls == "figure_table":
            cap = n.split(FLOAT_MARKER, 1)[1].lstrip(":").strip() if FLOAT_MARKER in n else n
            cap = cap[len(FLOAT_PREFIX):] if cap.startswith(FLOAT_PREFIX) else cap
            hits = [i for i, c in captions if cap and (cap == c or cap in c)]
            if len(hits) == 1:
                loc.captions = hits
            else:
                loc.problem = "caption_not_found" if not hits else "ambiguous_caption"
        else:  # section_heading | not_found
            loc.problem = f"evidence_is_{cls}"
        items.append(loc)

    problems = sorted({i.problem for i in items if i.problem})
    reason = "unreliable_evidence:" + ",".join(problems) if problems else None
    return EvidenceIdentification(not problems, reason, items, len(answerable), len(with_ev))


def evidence_in_context(ident: EvidenceIdentification, context_text: str, paper: QasperPaper) -> int:
    """How many located evidence items (from the ORIGINAL paper) occur in a context string."""
    ctx = norm_ws(context_text)
    count = 0
    for it in ident.items:
        if it.problem:
            continue
        texts = [norm_ws(paper.full_text[si].paragraphs[pi]) for si, pi in it.paragraphs]
        texts += [norm_ws(paper.figures_and_tables[c].caption or "") for c in it.captions]
        if any(t and t in ctx for t in texts):
            count += 1
    return count
