"""QASPER preprocessing: raw papers -> validated ``QasperPaper`` / ``QasperRecord``.

Pure functions only (no I/O), so they can be unit-tested on synthetic data.

Input format
------------
One raw QASPER example is one *paper*. Nested lists of objects can come in
either of two equivalent layouts, and both are accepted:

* Hugging Face ``datasets`` layout: a ``Sequence`` of dicts is stored as a dict
  of parallel lists, e.g. ``{"question": [q1, q2], "question_id": [id1, id2]}``.
* Official JSON layout (``qasper-*-v0.3.json``): a plain list of dicts.

Transformations (all documented in the README)
----------------------------------------------
* **Text is kept verbatim.** Questions, answers, evidence and paragraphs are
  *not* rewritten, lower-cased or whitespace-normalised: the official
  evaluator matches evidence strings exactly, so changing text would change
  Evidence-F1. Answer-text normalisation belongs to the evaluation step.
* **Missing values become ``None``.** ``None``, empty and whitespace-only
  strings in scalar fields (title, abstract, free_form_answer, ...) are stored
  as ``None``. A missing answer is never turned into a wrong/negative answer.
* **Every annotator's answer is kept**, with its evidence and highlighted
  evidence, as one ``QasperAnswer`` per annotation.
* **Derived fields** ``answer_type`` / ``answer_text`` follow the official
  evaluator's precedence (see ``derive_answer_type``).
* **Nothing is dropped silently.** Malformed papers/questions are skipped
  *and* listed in a ``ConversionReport``; smaller anomalies are counted as
  data-quality issues and stored on the affected record.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Iterable

from src.schemas import QasperAnswer, QasperFigure, QasperPaper, QasperRecord, QasperSection

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Field names consumed by this module. They were checked against the actual
# loaded dataset (see the `inspect` report); `find_unmapped_fields` reports any
# field in the data that is NOT in these sets, so schema drift is never silent.
# ---------------------------------------------------------------------------
PAPER_FIELDS: frozenset[str] = frozenset(
    {"id", "title", "abstract", "full_text", "qas", "figures_and_tables"}
)
SECTION_FIELDS: frozenset[str] = frozenset({"section_name", "paragraphs"})
FIGURE_FIELDS: frozenset[str] = frozenset({"caption", "file"})
QUESTION_METADATA_FIELDS: tuple[str, ...] = (
    "nlp_background",
    "topic_background",
    "paper_read",
    "search_query",
    "question_writer",
)
QUESTION_FIELDS: frozenset[str] = frozenset(
    {"question", "question_id", "answers", *QUESTION_METADATA_FIELDS}
)
ANNOTATION_FIELDS: frozenset[str] = frozenset({"answer", "annotation_id", "worker_id"})
ANSWER_FIELDS: frozenset[str] = frozenset(
    {
        "unanswerable",
        "extractive_spans",
        "yes_no",
        "free_form_answer",
        "evidence",
        "highlighted_evidence",
    }
)

# Derived answer types, and the labels the official evaluator uses for them.
ANSWER_TYPES: tuple[str, ...] = ("extractive", "abstractive", "yes_no", "unanswerable")
OFFICIAL_EVALUATOR_TYPE_LABELS: dict[str, str] = {
    "extractive": "extractive",
    "abstractive": "abstractive",
    "yes_no": "boolean",
    "unanswerable": "none",
}
# Evidence strings with this marker point at a figure/table caption, not a paragraph.
FLOAT_EVIDENCE_MARKER = "FLOAT SELECTED"


class MalformedRecordError(ValueError):
    """A raw record is structurally invalid and cannot be converted."""


@dataclass
class ConversionReport:
    """What happened during conversion: counts, skips and data-quality issues."""

    split: str | None = None
    papers_seen: int = 0
    papers_converted: int = 0
    questions_seen: int = 0
    questions_converted: int = 0
    answers_converted: int = 0
    skipped_papers: list[dict[str, Any]] = field(default_factory=list)
    skipped_questions: list[dict[str, Any]] = field(default_factory=list)
    issue_counts: Counter = field(default_factory=Counter)
    unmapped_fields: set[str] = field(default_factory=set)

    def add_issues(self, issues: Iterable[str]) -> None:
        self.issue_counts.update(issues)

    def to_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "papers_seen": self.papers_seen,
            "papers_converted": self.papers_converted,
            "papers_skipped": len(self.skipped_papers),
            "questions_seen": self.questions_seen,
            "questions_converted": self.questions_converted,
            "questions_skipped": len(self.skipped_questions),
            "answers_converted": self.answers_converted,
            "skipped_papers": self.skipped_papers,
            "skipped_questions": self.skipped_questions,
            "issue_counts": dict(sorted(self.issue_counts.items())),
            "unmapped_fields": sorted(self.unmapped_fields),
        }


# ---------------------------------------------------------------------------
# Low-level value helpers
# ---------------------------------------------------------------------------
def is_missing(value: Any) -> bool:
    """True for None, NaN, and empty / whitespace-only strings."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return False


def clean_optional_str(value: Any, field_name: str) -> str | None:
    """Return the string unchanged, or None if missing. Non-strings are malformed."""
    if is_missing(value):
        return None
    if not isinstance(value, str):
        raise MalformedRecordError(
            f"field '{field_name}' should be a string, got {type(value).__name__}"
        )
    return value


def clean_str_list(value: Any, field_name: str, issues: list[str]) -> list[str]:
    """Return a list of strings (verbatim). None -> []; None items are dropped and counted.

    Empty-string items are kept: they are part of the original annotation and
    removing them would alter it.
    """
    if value is None:
        return []
    if isinstance(value, str) or not isinstance(value, (list, tuple)):
        raise MalformedRecordError(
            f"field '{field_name}' should be a list of strings, got {type(value).__name__}"
        )
    out: list[str] = []
    for item in value:
        if item is None:
            issues.append(f"{field_name}_none_item_removed")
        elif isinstance(item, str):
            out.append(item)
        else:
            raise MalformedRecordError(
                f"field '{field_name}' contains a non-string item ({type(item).__name__})"
            )
    return out


def clean_optional_bool(value: Any, field_name: str) -> bool | None:
    """Return True/False, or None if missing. Anything else is malformed."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, bool):
        return value
    raise MalformedRecordError(
        f"field '{field_name}' should be a boolean or null, got {value!r}"
    )


def struct_to_rows(value: Any, field_name: str) -> list[dict[str, Any]]:
    """Normalise a nested "list of objects" into a list of dicts.

    Accepts the HF dict-of-parallel-lists layout and the plain list-of-dicts
    layout. Parallel lists of unequal length are malformed (zipping them would
    silently drop or misalign data), so they raise.
    """
    if value is None:
        return []
    if isinstance(value, list):
        if not all(isinstance(v, dict) for v in value):
            raise MalformedRecordError(f"field '{field_name}' should contain objects")
        return list(value)
    if isinstance(value, dict):
        if not value:
            return []
        lengths = {k: (len(v) if isinstance(v, (list, tuple)) else None) for k, v in value.items()}
        if None in lengths.values():
            raise MalformedRecordError(
                f"field '{field_name}' has non-list columns: "
                f"{sorted(k for k, n in lengths.items() if n is None)}"
            )
        if len(set(lengths.values())) > 1:
            raise MalformedRecordError(
                f"field '{field_name}' has columns of unequal length: {lengths}"
            )
        n = next(iter(lengths.values()))
        return [{k: value[k][i] for k in value} for i in range(n)]
    raise MalformedRecordError(
        f"field '{field_name}' should be a list or dict, got {type(value).__name__}"
    )


# ---------------------------------------------------------------------------
# Answer type derivation (mirrors the official evaluator)
# ---------------------------------------------------------------------------
def derive_answer_type(
    unanswerable: bool,
    extractive_spans: list[str],
    free_form_answer: str | None,
    yes_no: bool | None,
) -> tuple[str | None, str | None, list[str]]:
    """Derive (answer_type, answer_text, issues) for one annotation.

    Precedence and reference strings follow ``get_answers_and_evidence`` in the
    official QASPER evaluator (allenai/qasper-led-baseline, scripts/evaluator.py):
    unanswerable -> extractive -> abstractive -> yes/no.

    Differences from the evaluator, on purpose:
    * An annotation with no answer at all makes the evaluator raise; here it
      gets ``answer_type=None`` and the issue ``annotation_without_answer``,
      i.e. it is kept and marked, never converted into a wrong answer.
    * When several answer fields are filled in, the evaluator silently picks
      by precedence; here the same choice is made but an issue is recorded.
    """
    issues: list[str] = []
    populated = [
        name
        for name, filled in (
            ("unanswerable", unanswerable),
            ("extractive", bool(extractive_spans)),
            ("abstractive", free_form_answer is not None),
            ("yes_no", yes_no is not None),
        )
        if filled
    ]
    if len(populated) > 1:
        issues.append("multiple_answer_fields_populated")

    if unanswerable:
        return "unanswerable", "Unanswerable", issues
    if extractive_spans:
        return "extractive", ", ".join(extractive_spans), issues
    if free_form_answer is not None:
        return "abstractive", free_form_answer, issues
    if yes_no is not None:
        return "yes_no", "Yes" if yes_no else "No", issues
    issues.append("annotation_without_answer")
    return None, None, issues


def convert_annotation(raw: dict[str, Any]) -> tuple[QasperAnswer, list[str]]:
    """Convert one raw annotation ``{"answer": {...}, "annotation_id", "worker_id"}``."""
    if not isinstance(raw, dict):
        raise MalformedRecordError("annotation is not an object")
    answer = raw.get("answer")
    if not isinstance(answer, dict):
        raise MalformedRecordError("annotation has no 'answer' object")

    issues: list[str] = []
    unknown = (set(raw) - ANNOTATION_FIELDS) | (set(answer) - ANSWER_FIELDS)
    if unknown:
        issues.append("unmapped_answer_fields")

    unanswerable_raw = clean_optional_bool(answer.get("unanswerable"), "unanswerable")
    if unanswerable_raw is None:
        # The flag itself is missing: treat as "not marked unanswerable", but record it.
        issues.append("unanswerable_flag_missing")
    unanswerable = bool(unanswerable_raw)

    spans = clean_str_list(answer.get("extractive_spans"), "extractive_spans", issues)
    free_form = clean_optional_str(answer.get("free_form_answer"), "free_form_answer")
    yes_no = clean_optional_bool(answer.get("yes_no"), "yes_no")
    evidence = clean_str_list(answer.get("evidence"), "evidence", issues)
    highlighted = clean_str_list(
        answer.get("highlighted_evidence"), "highlighted_evidence", issues
    )

    answer_type, answer_text, type_issues = derive_answer_type(
        unanswerable, spans, free_form, yes_no
    )
    issues.extend(type_issues)
    if answer_type not in (None, "unanswerable") and not evidence:
        issues.append("answerable_without_evidence")

    return (
        QasperAnswer(
            annotation_id=clean_optional_str(raw.get("annotation_id"), "annotation_id"),
            worker_id=clean_optional_str(raw.get("worker_id"), "worker_id"),
            answer_type=answer_type,
            answer_text=answer_text,
            free_form_answer=free_form,
            extractive_spans=spans,
            yes_no=yes_no,
            unanswerable=unanswerable,
            evidence=evidence,
            highlighted_evidence=highlighted,
        ),
        issues,
    )


# ---------------------------------------------------------------------------
# Paper-level conversion
# ---------------------------------------------------------------------------
def convert_sections(raw_full_text: Any, issues: list[str]) -> list[QasperSection] | None:
    """Full text as an ordered list of sections; None if the paper has no full text."""
    rows = struct_to_rows(raw_full_text, "full_text")
    sections: list[QasperSection] = []
    for row in rows:
        sections.append(
            QasperSection(
                section_name=clean_optional_str(row.get("section_name"), "section_name"),
                paragraphs=clean_str_list(row.get("paragraphs"), "paragraphs", issues),
            )
        )
        if is_missing(row.get("section_name")):
            issues.append("section_name_missing")
    return sections or None


def convert_figures(raw_figures: Any) -> list[QasperFigure]:
    return [
        QasperFigure(
            caption=clean_optional_str(row.get("caption"), "caption"),
            file=clean_optional_str(row.get("file"), "file"),
        )
        for row in struct_to_rows(raw_figures, "figures_and_tables")
    ]


def convert_paper(
    raw: dict[str, Any],
    split: str | None,
    report: ConversionReport,
    seen_question_ids: set[str] | None = None,
) -> tuple[QasperPaper | None, list[QasperRecord]]:
    """Convert one raw paper into a ``QasperPaper`` and one ``QasperRecord`` per question.

    Paper-level structural errors skip the whole paper; question-level errors
    skip only that question. Every skip is recorded in ``report``.
    ``seen_question_ids`` (shared across a split) is used to detect duplicates.
    """
    report.papers_seen += 1
    seen_question_ids = seen_question_ids if seen_question_ids is not None else set()
    paper_id_raw = raw.get("id") if isinstance(raw, dict) else None

    try:
        if not isinstance(raw, dict):
            raise MalformedRecordError("paper is not an object")
        paper_id = clean_optional_str(paper_id_raw, "id")
        if paper_id is None:
            raise MalformedRecordError("paper has no 'id'")

        report.unmapped_fields.update(f"paper.{k}" for k in set(raw) - PAPER_FIELDS)

        paper_issues: list[str] = []
        title = clean_optional_str(raw.get("title"), "title")
        abstract = clean_optional_str(raw.get("abstract"), "abstract")
        full_text = convert_sections(raw.get("full_text"), paper_issues)
        figures = convert_figures(raw.get("figures_and_tables"))
        if title is None:
            paper_issues.append("title_missing")
        if abstract is None:
            paper_issues.append("abstract_missing")
        if full_text is None:
            paper_issues.append("full_text_missing")
        qa_rows = struct_to_rows(raw.get("qas"), "qas")
    except MalformedRecordError as exc:
        logger.warning("Skipping malformed paper %r (%s): %s", paper_id_raw, split, exc)
        report.skipped_papers.append({"paper_id": paper_id_raw, "reason": str(exc)})
        return None, []

    report.add_issues(paper_issues)
    if not qa_rows:
        report.add_issues(["paper_without_questions"])

    records: list[QasperRecord] = []
    for qa in qa_rows:
        record = _convert_question(
            qa, paper_id, title, abstract, split, paper_issues, report, seen_question_ids
        )
        if record is not None:
            records.append(record)

    paper = QasperPaper(
        paper_id=paper_id,
        split=split,
        title=title,
        abstract=abstract,
        full_text=full_text,
        figures_and_tables=figures,
        question_ids=[r.question_id for r in records],
    )
    report.papers_converted += 1
    return paper, records


def _convert_question(
    qa: dict[str, Any],
    paper_id: str,
    title: str | None,
    abstract: str | None,
    split: str | None,
    paper_issues: list[str],
    report: ConversionReport,
    seen_question_ids: set[str],
) -> QasperRecord | None:
    """Convert one question of a paper; returns None (and records why) if unusable."""
    report.questions_seen += 1
    qid_raw = qa.get("question_id")
    try:
        question_id = clean_optional_str(qid_raw, "question_id")
        if question_id is None:
            raise MalformedRecordError("question has no 'question_id'")
        if question_id in seen_question_ids:
            raise MalformedRecordError(f"duplicate question_id within split '{split}'")
        question = clean_optional_str(qa.get("question"), "question")
        if question is None:
            raise MalformedRecordError("question text is missing")

        issues: list[str] = []
        answers: list[QasperAnswer] = []
        for annotation in struct_to_rows(qa.get("answers"), "answers"):
            answer, answer_issues = convert_annotation(annotation)
            answers.append(answer)
            issues.extend(answer_issues)
        if not answers:
            issues.append("question_without_answers")

        # Question-writer metadata is kept as-is (strings or None).
        metadata: dict[str, Any] = {
            name: clean_optional_str(qa.get(name), name) for name in QUESTION_METADATA_FIELDS
        }
        extra = {k: qa[k] for k in set(qa) - QUESTION_FIELDS}
        if extra:
            # Unknown question-level fields are preserved rather than dropped.
            metadata["unmapped_raw_fields"] = extra
            report.unmapped_fields.update(f"question.{k}" for k in extra)
    except MalformedRecordError as exc:
        logger.warning(
            "Skipping malformed question %r of paper %s (%s): %s", qid_raw, paper_id, split, exc
        )
        report.skipped_questions.append(
            {"paper_id": paper_id, "question_id": qid_raw, "reason": str(exc)}
        )
        return None

    seen_question_ids.add(question_id)
    # Issues are stored on the record (question + its answers + its paper) and counted.
    metadata["data_quality_issues"] = sorted(set(issues + paper_issues))
    report.add_issues(issues)
    report.questions_converted += 1
    report.answers_converted += len(answers)
    return QasperRecord(
        sample_id=question_id,
        split=split,
        paper_id=paper_id,
        title=title,
        abstract=abstract,
        question_id=question_id,
        question=question,
        answers=answers,
        full_text=None,  # stored once per paper; see QasperPaper / attach_full_text
        metadata=metadata,
    )


def convert_split(
    raw_papers: Iterable[dict[str, Any]], split: str | None
) -> tuple[list[QasperPaper], list[QasperRecord], ConversionReport]:
    """Convert every paper of one split, preserving the original order."""
    report = ConversionReport(split=split)
    papers: list[QasperPaper] = []
    records: list[QasperRecord] = []
    seen_question_ids: set[str] = set()
    for raw in raw_papers:
        paper, paper_records = convert_paper(raw, split, report, seen_question_ids)
        if paper is not None:
            papers.append(paper)
            records.extend(paper_records)
    if report.unmapped_fields:
        logger.warning(
            "Split %s contains fields not mapped by the converter: %s",
            split, sorted(report.unmapped_fields),
        )
    logger.info(
        "Converted split %s: %d/%d papers, %d/%d questions, %d answers",
        split, report.papers_converted, report.papers_seen,
        report.questions_converted, report.questions_seen, report.answers_converted,
    )
    return papers, records, report


def attach_full_text(
    records: list[QasperRecord], papers: Iterable[QasperPaper]
) -> list[QasperRecord]:
    """Return copies of ``records`` with full text and figures filled in from ``papers``."""
    by_id = {p.paper_id: p for p in papers}
    out: list[QasperRecord] = []
    for r in records:
        paper = by_id.get(r.paper_id)
        if paper is None:
            raise KeyError(f"No paper {r.paper_id} for question {r.question_id}")
        out.append(
            r.model_copy(
                update={"full_text": paper.full_text, "figures_and_tables": paper.figures_and_tables}
            )
        )
    return out


def answers_to_rows(records: Iterable[QasperRecord]) -> list[dict[str, Any]]:
    """Flatten records into one row per (question, annotation) for tabular analysis.

    List fields are kept as lists; the CSV writer serialises them as JSON.
    Questions without answers still get one row (with empty answer fields) so
    they are not lost in the table.
    """
    rows: list[dict[str, Any]] = []
    for r in records:
        base = {
            "split": r.split,
            "paper_id": r.paper_id,
            "question_id": r.question_id,
            "question": r.question,
            "num_annotations": len(r.answers),
        }
        if not r.answers:
            rows.append({**base, "annotation_index": None})
            continue
        for i, a in enumerate(r.answers):
            rows.append(
                {
                    **base,
                    "annotation_index": i,
                    "annotation_id": a.annotation_id,
                    "worker_id": a.worker_id,
                    "answer_type": a.answer_type,
                    "answer_text": a.answer_text,
                    "unanswerable": a.unanswerable,
                    "yes_no": a.yes_no,
                    "free_form_answer": a.free_form_answer,
                    "extractive_spans": a.extractive_spans,
                    "evidence": a.evidence,
                    "highlighted_evidence": a.highlighted_evidence,
                    "num_evidence": len(a.evidence),
                }
            )
    return rows


def find_unmapped_fields(feature_tree: dict[str, Any]) -> list[str]:
    """Compare a nested field-name tree (from the inspected dataset) with the
    fields this module consumes, and return paths that would not be mapped."""
    expected: dict[str, frozenset[str]] = {
        "": PAPER_FIELDS,
        "full_text": SECTION_FIELDS,
        "figures_and_tables": FIGURE_FIELDS,
        "qas": QUESTION_FIELDS,
        "qas.answers": ANNOTATION_FIELDS,
        "qas.answers.answer": ANSWER_FIELDS,
    }
    unmapped: list[str] = []

    def walk(node: Any, path: str) -> None:
        if not isinstance(node, dict):
            return
        allowed = expected.get(path)
        for key, child in node.items():
            child_path = f"{path}.{key}" if path else key
            if allowed is not None and key not in allowed:
                unmapped.append(child_path)
            walk(child, child_path)

    walk(feature_tree, "")
    return unmapped
