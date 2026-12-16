"""Dataset summary statistics.

Generic helpers (missing values, distributions, Markdown rendering) come first;
dataset-specific summaries follow in their own sections. All numbers are
computed from the processed records passed in. Nothing is estimated.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Iterable, Mapping

from src.data.qasper_preprocessing import ANSWER_TYPES, FLOAT_EVIDENCE_MARKER, is_missing
from src.schemas import QasperPaper, QasperRecord


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def _pct(part: int, whole: int) -> float | None:
    return round(100.0 * part / whole, 2) if whole else None


def is_empty(value: Any) -> bool:
    """Missing scalar (see ``is_missing``) or an empty collection."""
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) == 0
    return is_missing(value)


def missing_value_stats(
    items: Iterable[Any], fields: Mapping[str, Callable[[Any], Any]]
) -> dict[str, dict[str, Any]]:
    """Count missing/empty values per field.

    ``fields`` maps a reported field name to a getter, so nested values can be
    checked without flattening first.
    """
    items = list(items)
    total = len(items)
    out: dict[str, dict[str, Any]] = {}
    for name, getter in fields.items():
        missing = sum(1 for it in items if is_empty(getter(it)))
        out[name] = {"missing": missing, "total": total, "missing_pct": _pct(missing, total)}
    return out


def distribution(values: Iterable[Any], order: Iterable[Any] | None = None) -> dict[str, dict[str, Any]]:
    """Counts and percentages of values. ``None`` is reported as the key "null"."""
    counts = Counter("null" if v is None else v for v in values)
    total = sum(counts.values())
    keys = [k for k in (order or []) if k in counts] + sorted(
        (k for k in counts if k not in set(order or [])), key=str
    )
    return {str(k): {"count": counts[k], "pct": _pct(counts[k], total)} for k in keys}


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    def fmt(v: Any) -> str:
        return "" if v is None else str(v)

    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# QASPER
# ---------------------------------------------------------------------------
_PAPER_MISSING_FIELDS: dict[str, Callable[[QasperPaper], Any]] = {
    "title": lambda p: p.title,
    "abstract": lambda p: p.abstract,
    "full_text": lambda p: p.full_text,
    "figures_and_tables": lambda p: p.figures_and_tables,
    "questions": lambda p: p.question_ids,
}
_QUESTION_MISSING_FIELDS: dict[str, Callable[[QasperRecord], Any]] = {
    "question": lambda r: r.question,
    "answers": lambda r: r.answers,
    **{
        name: (lambda r, n=name: r.metadata.get(n))
        for name in ("nlp_background", "topic_background", "paper_read", "search_query", "question_writer")
    },
}
_ANSWER_MISSING_FIELDS: dict[str, Callable[[Any], Any]] = {
    "annotation_id": lambda a: a.annotation_id,
    "worker_id": lambda a: a.worker_id,
    "answer_type (no answer content)": lambda a: a.answer_type,
    "extractive_spans": lambda a: a.extractive_spans,
    "free_form_answer": lambda a: a.free_form_answer,
    "yes_no": lambda a: a.yes_no,
    "evidence": lambda a: a.evidence,
    "highlighted_evidence": lambda a: a.highlighted_evidence,
}


def _qasper_split_stats(
    papers: list[QasperPaper], records: list[QasperRecord]
) -> dict[str, Any]:
    answers = [a for r in records for a in r.answers]
    answerable = [a for a in answers if a.answer_type not in (None, "unanswerable")]

    # Per-question view of annotator (dis)agreement on the answer type.
    agree = disagree = single = 0
    for r in records:
        types = {a.answer_type for a in r.answers}
        if len(r.answers) <= 1:
            single += 1
        elif len(types) == 1:
            agree += 1
        else:
            disagree += 1

    # Evidence: paragraph evidence found verbatim in the paper vs. figure/table evidence.
    paragraphs_by_paper = {
        p.paper_id: {para for s in (p.full_text or []) for para in s.paragraphs} for p in papers
    }
    n_evidence = n_float = n_found = n_not_found = 0
    for r in records:
        paras = paragraphs_by_paper.get(r.paper_id, set())
        for a in r.answers:
            for ev in a.evidence:
                n_evidence += 1
                if FLOAT_EVIDENCE_MARKER in ev:
                    n_float += 1
                elif ev in paras:
                    n_found += 1
                else:
                    n_not_found += 1

    return {
        "papers": len(papers),
        "questions": len(records),
        "unique_question_ids": len({r.question_id for r in records}),
        "answer_annotations": len(answers),
        "answer_type_distribution": distribution(
            (a.answer_type for a in answers), order=ANSWER_TYPES
        ),
        "annotations_per_question": distribution(
            (len(r.answers) for r in records), order=sorted({len(r.answers) for r in records})
        ),
        "answer_type_agreement": {
            "questions_with_single_annotation": single,
            "questions_all_annotators_same_type": agree,
            "questions_annotators_differ_in_type": disagree,
        },
        "questions_per_paper": _describe([len(p.question_ids) for p in papers]),
        "evidence": {
            "evidence_items": n_evidence,
            "figure_or_table_evidence (FLOAT SELECTED)": n_float,
            "paragraph_evidence_found_verbatim_in_full_text": n_found,
            "paragraph_evidence_not_found_in_full_text": n_not_found,
            "answerable_annotations_without_evidence": sum(1 for a in answerable if not a.evidence),
            "answerable_annotations": len(answerable),
        },
        "missing_values": {
            "paper_level": missing_value_stats(papers, _PAPER_MISSING_FIELDS),
            "question_level": missing_value_stats(records, _QUESTION_MISSING_FIELDS),
            "answer_level": missing_value_stats(answers, _ANSWER_MISSING_FIELDS),
        },
    }


def _describe(values: list[int]) -> dict[str, Any]:
    if not values:
        return {"min": None, "max": None, "mean": None}
    return {"min": min(values), "max": max(values), "mean": round(sum(values) / len(values), 3)}


def summarize_qasper(
    papers_by_split: Mapping[str, list[QasperPaper]],
    records_by_split: Mapping[str, list[QasperRecord]],
    conversion_reports: Mapping[str, dict[str, Any]],
    raw_split_sizes: Mapping[str, int],
    context: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the QASPER dataset summary (per split and overall).

    Definitions
    -----------
    * total_records: processed question records (one per question).
    * questions: same unit; unique_question_ids checks for duplicates.
    * answer_annotations: individual annotator answers (a question can have several).
    * raw_split_sizes: papers per split in the raw snapshot (before any pilot selection).
    """
    splits = list(records_by_split)
    per_split = {s: _qasper_split_stats(papers_by_split[s], records_by_split[s]) for s in splits}
    all_papers = [p for s in splits for p in papers_by_split[s]]
    all_records = [r for s in splits for r in records_by_split[s]]
    overall = _qasper_split_stats(all_papers, all_records)

    issue_totals: Counter = Counter()
    for rep in conversion_reports.values():
        issue_totals.update(rep.get("issue_counts", {}))

    return {
        "dataset": "qasper",
        **dict(context),
        "definitions": {
            "total_records": "processed question records (one per question)",
            "answer_annotations": "individual annotator answers; a question may have several",
            "answer_type": "derived per annotation with the official evaluator precedence "
            "(unanswerable > extractive > abstractive > yes_no); null = annotation without answer",
            "missing": "None, NaN, empty/whitespace-only string, or empty list",
        },
        "split_sizes": {
            s: {
                "raw_papers": raw_split_sizes.get(s),
                "selected_papers": conversion_reports[s]["papers_seen"],
                "processed_papers": per_split[s]["papers"],
                "processed_questions": per_split[s]["questions"],
                "answer_annotations": per_split[s]["answer_annotations"],
            }
            for s in splits
        },
        "total_records": len(all_records),
        "num_papers": len(all_papers),
        "num_unique_paper_ids": len({p.paper_id for p in all_papers}),
        "num_questions": len(all_records),
        "num_answer_annotations": overall["answer_annotations"],
        "overall": overall,
        "per_split": per_split,
        "conversion": {
            "papers_skipped": sum(r["papers_skipped"] for r in conversion_reports.values()),
            "questions_skipped": sum(r["questions_skipped"] for r in conversion_reports.values()),
            "data_quality_issue_counts": dict(sorted(issue_totals.items())),
            "unmapped_fields": sorted(
                {f for r in conversion_reports.values() for f in r.get("unmapped_fields", [])}
            ),
        },
    }


def qasper_summary_markdown(summary: Mapping[str, Any]) -> str:
    """Human-readable version of ``summarize_qasper`` output."""
    out: list[str] = [f"# QASPER dataset summary ({summary.get('mode', '')})", ""]
    for key in ("source", "revision", "mode", "pilot_examples_per_split", "random_seed", "created_at"):
        if key in summary:
            out.append(f"- **{key}**: {summary[key]}")
    out += [
        "",
        "## Totals",
        "",
        markdown_table(
            ["metric", "value"],
            [
                ["total records (questions)", summary["total_records"]],
                ["papers", summary["num_papers"]],
                ["questions", summary["num_questions"]],
                ["answer annotations", summary["num_answer_annotations"]],
                ["papers skipped (malformed)", summary["conversion"]["papers_skipped"]],
                ["questions skipped (malformed)", summary["conversion"]["questions_skipped"]],
            ],
        ),
        "",
        "## Split sizes",
        "",
        markdown_table(
            ["split", "raw papers", "selected papers", "processed papers", "questions", "annotations"],
            [
                [s, v["raw_papers"], v["selected_papers"], v["processed_papers"],
                 v["processed_questions"], v["answer_annotations"]]
                for s, v in summary["split_sizes"].items()
            ],
        ),
        "",
        "## Answer-type distribution (per annotation)",
        "",
    ]
    splits = list(summary["per_split"])
    types = list(summary["overall"]["answer_type_distribution"])
    out.append(
        markdown_table(
            ["answer type", *splits, "overall"],
            [
                [t]
                + [
                    _count_pct(summary["per_split"][s]["answer_type_distribution"].get(t))
                    for s in splits
                ]
                + [_count_pct(summary["overall"]["answer_type_distribution"].get(t))]
                for t in types
            ],
        )
    )
    agr = summary["overall"]["answer_type_agreement"]
    out += [
        "",
        "## Annotations per question / type agreement (overall)",
        "",
        markdown_table(
            ["annotations per question", "questions"],
            [[k, _count_pct(v)] for k, v in summary["overall"]["annotations_per_question"].items()],
        ),
        "",
        markdown_table(["agreement", "questions"], [[k, v] for k, v in agr.items()]),
        "",
        "## Evidence (overall)",
        "",
        markdown_table(["metric", "value"], [[k, v] for k, v in summary["overall"]["evidence"].items()]),
        "",
        "## Missing values (overall)",
        "",
        "Note: several answer fields are empty *by design* for some answer types "
        "(e.g. `free_form_answer` is empty for extractive answers; `yes_no` is null "
        "for non-boolean answers). Missing does not mean erroneous.",
        "",
    ]
    for level, stats in summary["overall"]["missing_values"].items():
        out += [
            f"### {level}",
            "",
            markdown_table(
                ["field", "missing", "total", "missing %"],
                [[f, v["missing"], v["total"], v["missing_pct"]] for f, v in stats.items()],
            ),
            "",
        ]
    issues = summary["conversion"]["data_quality_issue_counts"]
    out += ["## Data-quality issues recorded during conversion", ""]
    out.append(
        markdown_table(["issue", "count"], [[k, v] for k, v in issues.items()])
        if issues else "None."
    )
    unmapped = summary["conversion"]["unmapped_fields"]
    out += ["", f"Unmapped raw fields: {', '.join(unmapped) if unmapped else 'none'}", ""]
    return "\n".join(out)


def _count_pct(entry: Mapping[str, Any] | None) -> str:
    if not entry:
        return "0"
    return f"{entry['count']} ({entry['pct']}%)"
