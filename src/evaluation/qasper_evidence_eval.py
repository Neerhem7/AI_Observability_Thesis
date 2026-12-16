"""QASPER evidence evaluation.

Problem
-------
The official Evidence-F1 compares *sets of exact strings*: predicted evidence
must be identical to gold evidence strings, which are normally full
paragraphs, or "FLOAT SELECTED: <caption>" for figures/tables. Our model quotes
short passages instead, and some gold evidence strings are section headings,
paragraph fragments or strings not found in the paper (see the dataset report).

Procedure (documented adaptation)
---------------------------------
1. Each model quote is located in the paper (whitespace-normalised,
   case-sensitive substring search). Locations:

   ``paragraph_exact``     quote equals a full paragraph
   ``section_heading``     quote equals a section name
   ``paragraph_fragment``  quote is part of a paragraph -> mapped to that paragraph
   ``figure_table``        quote is (part of) a caption -> "FLOAT SELECTED: <caption>"
   (checked in this order)
   ``not_found_in_paper``  none of the above (kept as the raw quote)
   ``empty``               blank quote (ignored)

   The mapped strings form the prediction scored with the **official**
   ``paragraph_f1_score`` (max over references, as in the official evaluator).
   Adaptation: predicted and gold strings are whitespace-normalised before that
   function is applied. Reason: some gold strings are the same paragraph as in
   the full text but differ in whitespace only (77 in the validation split, e.g.
   a leading/trailing space). With raw strings, even the exact paragraph would score 0.
2. Every gold evidence string is classified the same way (``paragraph``,
   ``fragment``, ``section_heading``, ``figure_table``, ``not_found``).
3. Per gold item, a prediction is an
   * **exact match** if a mapped prediction equals the gold string (after
     whitespace normalisation), or
   * **partial match** otherwise if a prediction lies in the same paragraph as
     the gold item, or the quote (>= 20 characters) is contained in the gold string.
4. Question status (precedence): ``paper_text_unavailable`` >
   ``reference_evidence_unavailable`` > ``no_predicted_evidence`` >
   ``exact_match`` > ``partial_match`` > ``no_match``.
5. ``evidence_coverage`` = share of a reference's gold items matched exactly
   or partially (max over references that have evidence).
6. ``reliable`` is False when any gold item is a heading, a fragment or not in
   the paper, when an answerable reference has no evidence, or when the paper
   text is missing. For these, exact paragraph-level F1 is systematically
   distorted, so summaries report them separately instead of hiding the issue.

A quote "not found in the paper" is a string-level fact only: small edits by
the model (quotes, LaTeX, ellipses) also cause it, so it is not proof of
fabricated evidence.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from src.evaluation.qasper_answer_eval import Reference
from src.evaluation.qasper_official import paragraph_f1_score
from src.schemas import QAEvidenceEvaluation, QAPredictedEvidenceItem, QasperPaper

FLOAT_PREFIX = "FLOAT SELECTED: "
FLOAT_MARKER = "FLOAT SELECTED"
MIN_PARTIAL_QUOTE_CHARS = 20
_WS = re.compile(r"\s+")


def norm_ws(text: str) -> str:
    return _WS.sub(" ", text).strip()


@dataclass
class PaperIndex:
    """Whitespace-normalised lookup structures for one paper."""

    paragraphs: list[str]           # verbatim
    norm_paragraphs: list[str]
    captions: list[str]             # verbatim
    norm_captions: list[str]
    headings: dict[str, str]        # normalised -> verbatim
    has_text: bool

    @classmethod
    def from_paper(cls, paper: QasperPaper | None) -> "PaperIndex":
        if paper is None:
            return cls([], [], [], [], {}, False)
        paras = [p for s in (paper.full_text or []) for p in s.paragraphs if p.strip()]
        caps = [f.caption for f in paper.figures_and_tables if f.caption]
        heads = {norm_ws(s.section_name): s.section_name for s in (paper.full_text or []) if s.section_name}
        return cls(paras, [norm_ws(p) for p in paras], caps, [norm_ws(c) for c in caps], heads,
                   bool(paper.full_text))

    def containing_paragraph(self, normalized: str) -> str | None:
        for raw, n in zip(self.paragraphs, self.norm_paragraphs):
            if normalized and normalized in n:
                return raw
        return None


def locate_quote(quote: str, index: PaperIndex) -> QAPredictedEvidenceItem:
    """Find where a model quote comes from (see module docstring)."""
    q = norm_ws(quote)
    if not q:
        return QAPredictedEvidenceItem(quote=quote, location="empty")
    for raw, n in zip(index.paragraphs, index.norm_paragraphs):
        if q == n:
            return QAPredictedEvidenceItem(quote=quote, location="paragraph_exact", mapped_to=raw)
    if q in index.headings:  # an exact heading wins over a substring hit in some paragraph
        return QAPredictedEvidenceItem(quote=quote, location="section_heading", mapped_to=index.headings[q])
    para = index.containing_paragraph(q)
    if para is not None:
        return QAPredictedEvidenceItem(quote=quote, location="paragraph_fragment", mapped_to=para)
    q_cap = q[len(FLOAT_PREFIX):].strip() if q.startswith(FLOAT_PREFIX) else q
    for raw, n in zip(index.captions, index.norm_captions):
        if q_cap and q_cap in n:
            return QAPredictedEvidenceItem(quote=quote, location="figure_table", mapped_to=FLOAT_PREFIX + raw)
    return QAPredictedEvidenceItem(quote=quote, location="not_found_in_paper")


def classify_gold(evidence: str, index: PaperIndex) -> str:
    """Class of a gold evidence string: paragraph | fragment | section_heading | figure_table | not_found."""
    if FLOAT_MARKER in evidence:
        return "figure_table"
    n = norm_ws(evidence)
    if n in index.norm_paragraphs:
        return "paragraph"
    if n in index.headings:
        return "section_heading"
    if index.containing_paragraph(n) is not None:
        return "fragment"
    return "not_found"


def scoring_prediction(items: list[QAPredictedEvidenceItem]) -> list[str]:
    """Strings passed to the official paragraph F1: mapped string, else the raw quote;
    whitespace-normalised and deduplicated."""
    out: list[str] = []
    for it in items:
        if it.location == "empty":
            continue
        s = norm_ws(it.mapped_to if it.mapped_to is not None else it.quote)
        if s not in out:
            out.append(s)
    return out


def scoring_gold(evidence: list[str]) -> list[str]:
    """Gold evidence for the official paragraph F1, whitespace-normalised (order/duplicates kept)."""
    return [norm_ws(e) for e in evidence]


def _f1_parts(pred: list[str], gold: list[str]) -> tuple[float, float, float]:
    """(precision, recall, f1) with the official formula; F1 itself from the official function."""
    f1 = float(paragraph_f1_score(pred, gold))
    if not gold and not pred:
        return 1.0, 1.0, f1  # official convention: both empty = perfect
    same = len(set(gold) & set(pred))
    if same == 0:
        return 0.0, 0.0, f1
    return same / len(pred), same / len(gold), f1


def _match_kind(gold: str, items: list[QAPredictedEvidenceItem], pred_strings: list[str], index: PaperIndex) -> str | None:
    """'exact', 'partial' or None for one gold item."""
    g = norm_ws(gold)
    if g in {norm_ws(p) for p in pred_strings}:
        return "exact"
    gold_para = None if FLOAT_MARKER in gold else (
        gold if g in index.norm_paragraphs else index.containing_paragraph(g))
    for it in items:
        if it.location == "empty":
            continue
        if gold_para is not None and it.mapped_to is not None and norm_ws(it.mapped_to) == norm_ws(gold_para):
            return "partial"
        q = norm_ws(it.quote)
        if len(q) >= MIN_PARTIAL_QUOTE_CHARS and q in g:
            return "partial"
    return None


@dataclass
class ReferenceEvidenceScore:
    precision: float
    recall: float
    f1: float
    coverage: float | None
    exact: int
    partial: int


def evaluate_evidence(
    predicted_quotes: list[str],
    references: list[Reference],
    paper: QasperPaper | None,
) -> tuple[QAEvidenceEvaluation, list[ReferenceEvidenceScore]]:
    """Evidence evaluation for one question; also returns per-reference scores."""
    index = PaperIndex.from_paper(paper)
    items = [locate_quote(q, index) for q in predicted_quotes]
    pred = scoring_prediction(items)

    per_ref: list[ReferenceEvidenceScore] = []
    gold_classes: Counter = Counter()
    any_exact = any_partial = False
    for ref in references:
        p, r, f1 = _f1_parts(pred, scoring_gold(ref.evidence))
        kinds = [_match_kind(g, items, pred, index) for g in ref.evidence]
        exact, partial = kinds.count("exact"), kinds.count("partial")
        any_exact |= exact > 0
        any_partial |= partial > 0
        gold_classes.update(classify_gold(g, index) for g in ref.evidence)
        coverage = (exact + partial) / len(ref.evidence) if ref.evidence else None
        per_ref.append(ReferenceEvidenceScore(p, r, f1, coverage, exact, partial))

    issues: list[str] = []
    if not index.has_text:
        issues.append("paper_text_unavailable")
    for cls, issue in (("section_heading", "gold_contains_section_heading"),
                       ("fragment", "gold_contains_paragraph_fragment"),
                       ("not_found", "gold_string_not_found_in_paper")):
        if gold_classes.get(cls):
            issues.append(issue)
    if any(r.official_type != "none" and not r.evidence for r in references):
        issues.append("answerable_reference_without_evidence")

    ref_has_evidence = any(r.evidence for r in references)
    n_pred = sum(1 for it in items if it.location != "empty")
    if not index.has_text:
        status = "paper_text_unavailable"
    elif not ref_has_evidence:
        status = "reference_evidence_unavailable"
    elif n_pred == 0:
        status = "no_predicted_evidence"
    elif any_exact:
        status = "exact_match"
    elif any_partial:
        status = "partial_match"
    else:
        status = "no_match"

    # Best reference = highest evidence F1, first on ties (official: max over references).
    best = max(range(len(per_ref)), key=lambda i: (per_ref[i].f1, -i)) if per_ref else None
    coverages = [s.coverage for s in per_ref if s.coverage is not None]
    evaluation = QAEvidenceEvaluation(
        status=status,
        predicted_items=items,
        predicted_evidence_count=n_pred,
        predicted_not_in_paper_count=sum(1 for it in items if it.location == "not_found_in_paper"),
        predicted_figure_table_count=sum(1 for it in items if it.location == "figure_table"),
        reference_evidence_available=ref_has_evidence,
        reference_evidence_types=dict(sorted(gold_classes.items())),
        exact_matches=per_ref[best].exact if best is not None else 0,
        partial_matches=per_ref[best].partial if best is not None else 0,
        evidence_precision=per_ref[best].precision if best is not None else None,
        evidence_recall=per_ref[best].recall if best is not None else None,
        evidence_f1=per_ref[best].f1 if best is not None else None,
        evidence_coverage=max(coverages) if coverages else None,
        reliable=not issues,
        reliability_issues=issues,
    )
    return evaluation, per_ref
