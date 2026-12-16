"""SummEval preprocessing: raw annotation lines (+ story files) -> processed records.

Decisions (all documented in the README and the preprocessing manifest):

* One ``SummEvalSummaryRecord`` per raw line, i.e. per (document, system). The
  summary text (raw ``decoded``) is kept verbatim, including the lower-casing and
  tokenisation some systems produce.
* Every individual annotation is kept. Expert and crowd annotations stay in
  separate lists, in raw order. Nothing is averaged, nothing is binarised.
* The raw data has no annotator identifiers, so ``annotator_id`` is null and
  ``annotator_position`` gives the list position.
* A missing rating (absent key or JSON null) stays null; it is never imputed.
* A rating that is not an integer in the documented range (1-5), or an
  unexpected rating dimension, excludes the whole line with a recorded reason
  rather than being altered. (None occur in the official file.)
* Lines that are not JSON objects, or that lack a key field (id, model_id,
  decoded, filepath), are excluded with a reason.
* A repeated (id, model_id) key: if every copy is identical, the first is kept
  and the others are excluded as exact duplicates. If the copies differ, all of
  them are excluded (there is no basis for choosing one).
* Identical summary texts from different systems are NOT duplicates: they are
  separate system outputs with separate ratings. They are kept and reported.
* Documents: one ``SummEvalDocument`` per raw ``id``. Its text is built from the
  original story file with the official ``pair_data.py`` logic. A missing story
  file leaves the text null (and is reported). References are kept verbatim.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from src.data.summeval_loader import news_source_of, parse_story_file, read_story
from src.schemas import (
    SummEvalAnnotation,
    SummEvalAnnotatorGroup,
    SummEvalDocument,
    SummEvalExclusion,
    SummEvalSummaryRecord,
)

KEY_FIELDS = ("id", "model_id", "decoded", "filepath")
KNOWN_FIELDS = {"id", "model_id", "decoded", "filepath", "expert_annotations",
                "turker_annotations", "references", "text"}
GROUP_FIELDS = {SummEvalAnnotatorGroup.EXPERT: "expert_annotations",
                SummEvalAnnotatorGroup.CROWD: "turker_annotations"}


class InvalidRatingError(ValueError):
    pass


@dataclass
class ConversionResult:
    records: list[SummEvalSummaryRecord] = field(default_factory=list)
    documents: list[SummEvalDocument] = field(default_factory=list)
    exclusions: list[SummEvalExclusion] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    raw_lines: int = 0

    def exclusion_counts(self) -> dict[str, int]:
        out: dict[str, int] = defaultdict(int)
        for e in self.exclusions:
            out[e.reason.split(":")[0]] += 1
        return dict(sorted(out.items()))


def source_partition_of(document_id: str) -> str:
    """``dm-test-<hash>`` / ``cnn-test-<hash>`` -> ``cnn_dailymail_test``."""
    parts = document_id.split("-")
    if len(parts) >= 3 and parts[0] in {"dm", "cnn"} and parts[1] in {"train", "val", "test"}:
        return f"cnn_dailymail_{parts[1]}"
    return "unknown"


def record_key(row: dict[str, Any]) -> str:
    return f"{row.get('id')}::{row.get('model_id')}"


def convert_rating(value: Any, rating_min: int, rating_max: int) -> int | None:
    """Validate one raw rating. Missing -> None. Never changes a valid value."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise InvalidRatingError(f"boolean rating {value!r}")
    if isinstance(value, float):
        if not value.is_integer():
            raise InvalidRatingError(f"non-integer rating {value!r}")
        value = int(value)
    if not isinstance(value, int):
        raise InvalidRatingError(f"non-numeric rating {value!r}")
    if not rating_min <= value <= rating_max:
        raise InvalidRatingError(f"rating {value} outside [{rating_min}, {rating_max}]")
    return value


def convert_annotations(
    raw: Any, group: SummEvalAnnotatorGroup, dimensions: tuple[str, ...],
    rating_min: int, rating_max: int,
) -> list[SummEvalAnnotation]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise InvalidRatingError(f"{GROUP_FIELDS[group]} is not a list")
    out = []
    for pos, ann in enumerate(raw):
        if not isinstance(ann, dict):
            raise InvalidRatingError(f"{GROUP_FIELDS[group]}[{pos}] is not an object")
        unexpected = sorted(set(ann) - set(dimensions))
        if unexpected:
            raise InvalidRatingError(f"unexpected rating dimension(s) {unexpected}")
        ratings = {d: convert_rating(ann.get(d), rating_min, rating_max) for d in dimensions}
        out.append(SummEvalAnnotation(annotator_group=group, annotator_position=pos, ratings=ratings))
    return out


def _canonical(row: dict[str, Any]) -> str:
    return json.dumps(row, sort_keys=True, ensure_ascii=False)


def convert(
    lines: Iterable[tuple[int, dict[str, Any] | None, str | None]],
    raw_dir: Path | None,
    dimensions: tuple[str, ...],
    rating_min: int = 1,
    rating_max: int = 5,
    story_reader=read_story,
) -> ConversionResult:
    """Convert raw annotation lines. ``raw_dir`` locates story files (None: no text)."""
    res = ConversionResult()
    parsed: list[tuple[int, dict[str, Any]]] = []
    for line_no, row, error in lines:
        res.raw_lines += 1
        if error is not None:
            res.exclusions.append(SummEvalExclusion(raw_line_number=line_no, reason=error))
            continue
        # An empty summary string is kept (and reported); empty ids/paths are not usable.
        missing = [f for f in KEY_FIELDS
                   if not isinstance(row.get(f), str) or (f != "decoded" and not row[f])]
        if missing:
            res.exclusions.append(SummEvalExclusion(
                raw_line_number=line_no, record_key=record_key(row),
                reason=f"missing_required_field: {', '.join(missing)}"))
            continue
        parsed.append((line_no, row))

    # Duplicate keys.
    by_key: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for line_no, row in parsed:
        by_key[record_key(row)].append((line_no, row))
    kept: list[tuple[int, dict[str, Any]]] = []
    for key, copies in by_key.items():
        if len(copies) == 1:
            kept.append(copies[0])
            continue
        if len({_canonical(r) for _, r in copies}) == 1:
            kept.append(copies[0])
            for line_no, _ in copies[1:]:
                res.exclusions.append(SummEvalExclusion(
                    raw_line_number=line_no, record_key=key,
                    reason=f"exact_duplicate: identical to line {copies[0][0]}"))
        else:
            lines_str = ", ".join(str(n) for n, _ in copies)
            for line_no, _ in copies:
                res.exclusions.append(SummEvalExclusion(
                    raw_line_number=line_no, record_key=key,
                    reason=f"conflicting_duplicate_key: lines {lines_str} differ"))
    kept.sort(key=lambda t: t[0])

    # Records.
    rows_by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for line_no, row in kept:
        try:
            groups = {
                g: convert_annotations(row.get(f), g, dimensions, rating_min, rating_max)
                for g, f in GROUP_FIELDS.items()
            }
        except InvalidRatingError as exc:
            res.exclusions.append(SummEvalExclusion(
                raw_line_number=line_no, record_key=record_key(row), reason=f"invalid_rating: {exc}"))
            continue
        metadata: dict[str, Any] = {}
        extra = sorted(set(row) - KNOWN_FIELDS)
        if extra:
            metadata["raw_extra_fields"] = {k: row[k] for k in extra}
            res.issues.append(f"line {line_no}: unexpected raw fields kept in metadata: {extra}")
        for f in GROUP_FIELDS.values():
            if f not in row:
                res.issues.append(f"line {line_no}: field {f} absent (no annotations of this group)")
        res.records.append(SummEvalSummaryRecord(
            record_id=record_key(row), document_id=row["id"], system_id=row["model_id"],
            summary=row["decoded"], source_partition=source_partition_of(row["id"]),
            expert_annotations=groups[SummEvalAnnotatorGroup.EXPERT],
            crowd_annotations=groups[SummEvalAnnotatorGroup.CROWD],
            raw_line_number=line_no, metadata=metadata,
        ))
        rows_by_doc[row["id"]].append(row)

    # Documents (first-appearance order of the raw file).
    for doc_id, rows in rows_by_doc.items():
        first = rows[0]
        if len({r["filepath"] for r in rows}) > 1:
            res.issues.append(f"document {doc_id}: filepath differs between systems; first kept")
        refs_variants = {json.dumps(r.get("references")) for r in rows}
        if len(refs_variants) > 1:
            res.issues.append(f"document {doc_id}: references differ between systems; first kept")
        refs = first.get("references")
        if not isinstance(refs, list):
            res.issues.append(f"document {doc_id}: references missing or not a list")
            refs = []
        text = None
        story = story_reader(raw_dir, first["filepath"]) if raw_dir is not None else None
        if story is not None:
            text = parse_story_file(story)
        elif raw_dir is not None:
            res.issues.append(f"document {doc_id}: story file {first['filepath']} not found; text is null")
        paired_texts = {r["text"] for r in rows if isinstance(r.get("text"), str)}
        metadata: dict[str, Any] = {}
        if paired_texts:
            # A pre-paired file was supplied: keep its text for comparison, never silently replace.
            metadata["raw_paired_text_matches_story"] = (text in paired_texts) if text else None
            if text is None and len(paired_texts) == 1:
                text = next(iter(paired_texts))
                metadata["text_source"] = "raw 'text' field (pre-paired file)"
        if text is not None and "text_source" not in metadata:
            metadata["text_source"] = "story file + official pair_data.py logic"
        res.documents.append(SummEvalDocument(
            document_id=doc_id, source_partition=source_partition_of(doc_id),
            news_source=news_source_of(first["filepath"]), story_filepath=first["filepath"],
            text=text, text_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None,
            references=[r for r in refs if isinstance(r, str)], num_summaries=len(rows),
            metadata=metadata,
        ))
        if any(not isinstance(r, str) for r in refs):
            res.issues.append(f"document {doc_id}: non-string references dropped")
    return res


def ratings_long_rows(records: Iterable[SummEvalSummaryRecord]) -> list[dict[str, Any]]:
    """One row per (summary, annotator, dimension): the flat view of every rating."""
    rows = []
    for r in records:
        for ann in [*r.expert_annotations, *r.crowd_annotations]:
            for dim, val in ann.ratings.items():
                rows.append({
                    "record_id": r.record_id, "document_id": r.document_id, "system_id": r.system_id,
                    "annotator_group": ann.annotator_group.value,
                    "annotator_position": ann.annotator_position,
                    "annotator_id": ann.annotator_id, "dimension": dim, "rating": val,
                })
    return rows
