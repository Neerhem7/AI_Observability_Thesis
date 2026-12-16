"""Pre-generation context faults (Scenarios A and B).

Both operate on a deep copy of the ``QasperPaper``; the copy is then given to
the unchanged QA application (``answer_question``), so context building,
truncation, prompting and signal collection are identical to the baseline.
The source paper object and the dataset files are never modified.

Scenario A - irrelevant context injection (label ``retrieval_failure``)
    Targets (``target``):
      * ``evidence_paragraphs`` (default): every paragraph holding the question's
        annotated evidence is replaced in place by an unrelated paragraph.
        Needs reliably located paragraph evidence (else excluded).
      * ``random_fraction``: a seeded fraction of all body paragraphs is replaced
        (works without evidence annotations, e.g. unanswerable questions).
    Sources (``source``):
      * ``other_paper`` (default): paragraphs from other papers of the SAME split.
      * ``same_paper_other_sections``: non-evidence paragraphs of the same paper
        from other sections (weaker: they may still be topically related).
    Replaced paragraphs keep their position and section heading. Title and
    abstract are never changed (the context builder always includes them),
    so the abstract can still contain answer-relevant information.

Scenario B - evidence removal (label ``evidence_failure``)
    Every paragraph holding annotated evidence (union over annotators) is
    removed; figure/table evidence removes the matching caption (configurable).
    Removal does not guarantee the question becomes unanswerable: the abstract,
    other paragraphs or general knowledge can still support an answer.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

from src.evaluation.qasper_evidence_eval import norm_ws
from src.faults.common import Excluded, Injected
from src.faults.evidence import identify_evidence
from src.schemas import QasperAnswer, QasperPaper

A_TARGETS = ("evidence_paragraphs", "random_fraction")
A_SOURCES = ("other_paper", "same_paper_other_sections")


@dataclass(frozen=True)
class IrrelevantContextSettings:
    target: str = "evidence_paragraphs"
    fraction: float = 0.5
    source: str = "other_paper"
    allow_fragment_evidence: bool = True

    def __post_init__(self) -> None:
        if self.target not in A_TARGETS:
            raise ValueError(f"target must be one of {A_TARGETS}")
        if self.source not in A_SOURCES:
            raise ValueError(f"source must be one of {A_SOURCES}")
        if not 0 < self.fraction <= 1:
            raise ValueError("fraction must be in (0, 1]")


@dataclass(frozen=True)
class EvidenceRemovalSettings:
    allow_fragment_evidence: bool = True
    remove_figure_table_evidence: bool = True


def _body_positions(paper: QasperPaper) -> list[tuple[int, int]]:
    return [(si, pi) for si, s in enumerate(paper.full_text or [])
            for pi, p in enumerate(s.paragraphs) if p.strip()]


def _donor_pool(
    target: QasperPaper, split_papers: dict[str, QasperPaper], exclude_texts: set[str]
) -> list[tuple[str, int, int]]:
    """(paper_id, section idx, paragraph idx) of candidate paragraphs from OTHER papers of the split."""
    pool = []
    for pid in sorted(split_papers):
        p = split_papers[pid]
        if pid == target.paper_id or p.split != target.split:
            continue
        for si, pi in _body_positions(p):
            if norm_ws(p.full_text[si].paragraphs[pi]) not in exclude_texts:
                pool.append((pid, si, pi))
    return pool


def inject_irrelevant_context(
    paper: QasperPaper,
    annotations: list[QasperAnswer],
    split_papers: dict[str, QasperPaper],
    settings: IrrelevantContextSettings,
    rng: random.Random,
) -> Injected | Excluded:
    """Scenario A. Returns a modified paper COPY (``Injected.payload``) or an exclusion."""
    if not paper.full_text:
        return Excluded("paper_text_unavailable")
    body = _body_positions(paper)
    own_texts = {norm_ws(paper.full_text[si].paragraphs[pi]) for si, pi in body}
    ident = identify_evidence(annotations, paper, settings.allow_fragment_evidence)
    evidence_positions = set(ident.paragraph_positions) if ident.reliable else set()

    if settings.target == "evidence_paragraphs":
        if not ident.reliable:
            return Excluded(ident.reason or "evidence_not_identified", {"evidence": ident.to_dict()})
        targets = sorted(evidence_positions)
        if not targets:
            return Excluded("no_paragraph_evidence", {"evidence": ident.to_dict()})
    else:
        k = max(1, round(settings.fraction * len(body)))
        targets = sorted(rng.sample(body, k))

    if settings.source == "other_paper":
        pool = _donor_pool(paper, split_papers, own_texts)
        if len(pool) < len(targets):
            return Excluded("not_enough_donor_paragraphs", {"needed": len(targets), "available": len(pool)})
        donors = rng.sample(pool, len(targets))
        replacements = [(split_papers[pid].full_text[si].paragraphs[pi],
                         {"source": "other_paper", "donor_paper_id": pid,
                          "donor_split": split_papers[pid].split, "donor_section_index": si,
                          "donor_section_name": split_papers[pid].full_text[si].section_name,
                          "donor_paragraph_index": pi})
                        for pid, si, pi in donors]
    else:
        target_sections = {si for si, _ in targets}
        pool = [(si, pi) for si, pi in body
                if si not in target_sections and (si, pi) not in evidence_positions]
        if len(pool) < len(targets):
            return Excluded("not_enough_unrelated_section_paragraphs",
                            {"needed": len(targets), "available": len(pool)})
        donors = rng.sample(pool, len(targets))
        replacements = [(paper.full_text[si].paragraphs[pi],
                         {"source": "same_paper_other_sections", "donor_paper_id": paper.paper_id,
                          "donor_split": paper.split, "donor_section_index": si,
                          "donor_section_name": paper.full_text[si].section_name,
                          "donor_paragraph_index": pi})
                        for si, pi in donors]

    modified = paper.model_copy(deep=True)
    replaced: list[dict[str, Any]] = []
    for (si, pi), (text, src) in zip(targets, replacements):
        original_text = modified.full_text[si].paragraphs[pi]
        modified.full_text[si].paragraphs[pi] = text
        replaced.append({"section_index": si, "paragraph_index": pi,
                         "section_name": paper.full_text[si].section_name,
                         "original_paragraph": original_text,
                         "was_annotated_evidence": (si, pi) in evidence_positions,
                         "injected_paragraph": text, **src})
    metadata = {
        "settings": {"target": settings.target, "fraction": settings.fraction, "source": settings.source,
                     "allow_fragment_evidence": settings.allow_fragment_evidence},
        "paragraphs_replaced": len(replaced),
        "evidence_paragraphs_replaced": sum(r["was_annotated_evidence"] for r in replaced),
        "replacements": replaced,
        "donor_paper_ids": sorted({r["donor_paper_id"] for r in replaced}),
        "evidence": ident.to_dict(),
        "abstract_and_title_unchanged": True,
    }
    return Injected(modified, [r["injected_paragraph"] for r in replaced], metadata)


def inject_evidence_removal(
    paper: QasperPaper,
    annotations: list[QasperAnswer],
    settings: EvidenceRemovalSettings,
) -> Injected | Excluded:
    """Scenario B. Deterministic (no randomness needed). Returns a modified paper COPY."""
    ident = identify_evidence(annotations, paper, settings.allow_fragment_evidence)
    if not ident.reliable:
        return Excluded(ident.reason or "evidence_not_identified", {"evidence": ident.to_dict()})
    paragraphs = ident.paragraph_positions
    captions = ident.caption_positions
    if captions and not settings.remove_figure_table_evidence:
        return Excluded("figure_table_evidence_removal_disabled", {"evidence": ident.to_dict()})
    if not paragraphs and not captions:
        return Excluded("no_removable_evidence", {"evidence": ident.to_dict()})

    modified = paper.model_copy(deep=True)
    remove = set(paragraphs)
    removed_paragraphs = [{"section_index": si, "paragraph_index": pi,
                           "section_name": paper.full_text[si].section_name,
                           "text": paper.full_text[si].paragraphs[pi]} for si, pi in paragraphs]
    for si, section in enumerate(modified.full_text):
        section.paragraphs = [p for pi, p in enumerate(section.paragraphs) if (si, pi) not in remove]
    removed_captions = [{"figure_index": i, "caption": paper.figures_and_tables[i].caption,
                         "file": paper.figures_and_tables[i].file} for i in captions]
    modified.figures_and_tables = [f for i, f in enumerate(modified.figures_and_tables) if i not in set(captions)]
    metadata = {
        "settings": {"allow_fragment_evidence": settings.allow_fragment_evidence,
                     "remove_figure_table_evidence": settings.remove_figure_table_evidence},
        "evidence": ident.to_dict(),
        "removed_paragraphs": removed_paragraphs,
        "removed_captions": removed_captions,
        "paragraphs_removed": len(removed_paragraphs),
        "captions_removed": len(removed_captions),
        "evidence_items_removed": sum(1 for it in ident.items if not it.problem),
        "abstract_and_title_unchanged": True,
        "note": "Removal does not guarantee unanswerability (abstract/other text may still support an answer).",
    }
    removed_text = [r["text"] for r in removed_paragraphs] + [c["caption"] or "" for c in removed_captions]
    return Injected(modified, [], {**metadata, "removed_content": removed_text})
