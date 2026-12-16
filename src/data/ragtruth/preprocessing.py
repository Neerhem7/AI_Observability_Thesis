"""Convert raw RAGTruth lines into validated records, with explicit exclusions.

Decisions (also written to the preprocessing manifest):

* Text is never altered: ``prompt``, ``source_info``, ``response`` and every
  label entry are copied verbatim (JSON strings round-trip exactly; JSON object
  key order is kept). No normalisation is stored in the records.
* A line is excluded (with a reason) only if it cannot be represented: invalid
  JSON, a missing/mistyped required field, an unknown task type, a malformed
  ``source_info`` for its task, a response whose ``source_id`` has no valid
  source, or a conflicting duplicate id. Exact duplicate lines keep the first
  occurrence; the others are excluded as duplicates.
* Spans are never repaired or dropped. Each is checked (zero-based, end-exclusive
  Unicode code-point offsets into ``response``) and problems become flags.
* Unknown ``quality`` / ``split`` values are kept and flagged, not mapped.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from src.data.ragtruth.labels import (
    ANNOTATION_MAPPING,
    KNOWN_QUALITY_VALUES,
    KNOWN_SPLITS,
    derive_response_labels,
    meta_header_disagrees,
)
from src.data.ragtruth.loader import Line
from src.schemas import (
    RAGTruthData2TextSource,
    RAGTruthExclusion,
    RAGTruthQASource,
    RAGTruthResponseRecord,
    RAGTruthSpan,
    RAGTruthSummarySource,
    SpanIntegrity,
)

SOURCE_REQUIRED = {"source_id": str, "task_type": str, "source": str, "prompt": str}
RESPONSE_REQUIRED = {"id": str, "source_id": str, "model": str, "split": str,
                     "quality": str, "response": str, "labels": list}
SOURCE_CLASSES = {"QA": RAGTruthQASource, "Summary": RAGTruthSummarySource, "Data2txt": RAGTruthData2TextSource}


@dataclass
class ConversionResult:
    sources: list[Any] = field(default_factory=list)
    responses: list[RAGTruthResponseRecord] = field(default_factory=list)
    exclusions: list[RAGTruthExclusion] = field(default_factory=list)
    source_lines: int = 0
    response_lines: int = 0

    def exclusion_counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.exclusions:
            key = f"{e.file}:{e.reason}"
            out[key] = out.get(key, 0) + 1
        return dict(sorted(out.items()))


def canonical(obj: Any) -> str:
    """Byte-stable serialisation used for duplicate comparison and output files."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=False, separators=(",", ":"))


def _type_problem(row: dict[str, Any], required: dict[str, type]) -> str | None:
    for name, typ in required.items():
        if name not in row or row[name] is None:
            return f"missing_required_field:{name}"
        if typ is str and not isinstance(row[name], str):
            return f"wrong_type:{name}"
        if typ is list and not isinstance(row[name], list):
            return f"wrong_type:{name}"
    return None


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------
def _build_source(line_no: int, row: dict[str, Any]) -> tuple[Any | None, str | None, str | None]:
    problem = _type_problem(row, SOURCE_REQUIRED)
    if problem:
        return None, problem, None
    if "source_info" not in row or row["source_info"] is None:
        return None, "missing_required_field:source_info", None
    task = row["task_type"]
    cls = SOURCE_CLASSES.get(task)
    if cls is None:
        return None, "unknown_task_type", repr(task)
    info = row["source_info"]
    common = dict(source_id=row["source_id"], task_type=task, source=row["source"],
                  prompt=row["prompt"], source_info=info, raw_line_number=line_no)
    if task == "QA":
        if not (isinstance(info, dict) and isinstance(info.get("question"), str)
                and isinstance(info.get("passages"), str)):
            return None, "malformed_source_info", "QA source_info must be an object with string question and passages"
        return cls(**common, question=info["question"], passages=info["passages"]), None, None
    if task == "Summary":
        if not isinstance(info, str):
            return None, "malformed_source_info", "Summary source_info must be a string"
        return cls(**common, article=info), None, None
    if not isinstance(info, dict):
        return None, "malformed_source_info", "Data2txt source_info must be a JSON object"
    return cls(**common, structured_data=info), None, None


def _dedupe(
    items: list[tuple[int, dict[str, Any], Any]], key: str, file: str, exclusions: list[RAGTruthExclusion]
) -> dict[str, tuple[int, dict[str, Any], Any]]:
    """Keep the first of exact duplicates; drop all copies of conflicting duplicates."""
    groups: dict[str, list[tuple[int, dict[str, Any], Any]]] = {}
    for item in items:
        groups.setdefault(item[1][key], []).append(item)
    kept = {}
    for k, group in groups.items():
        if len(group) == 1:
            kept[k] = group[0]
            continue
        if len({canonical(g[1]) for g in group}) == 1:
            kept[k] = group[0]
            for g in group[1:]:
                exclusions.append(RAGTruthExclusion(file=file, raw_line_number=g[0], record_key=k,
                                                    reason="exact_duplicate_line",
                                                    detail=f"identical to line {group[0][0]}"))
        else:
            for g in group:
                exclusions.append(RAGTruthExclusion(file=file, raw_line_number=g[0], record_key=k,
                                                    reason=f"conflicting_duplicate_{key}",
                                                    detail=f"lines {[x[0] for x in group]}"))
    return kept


# ---------------------------------------------------------------------------
# Spans
# ---------------------------------------------------------------------------
def _is_int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def check_spans(response: str, labels: list[Any]) -> list[RAGTruthSpan]:
    """Parse and check every label entry against ``response`` (no repair)."""
    n = len(response)
    basic = []
    for i, e in enumerate(labels):
        d = e if isinstance(e, dict) else {}
        s, t = d.get("start"), d.get("end")
        ints = _is_int(s) and _is_int(t)
        in_range = ints and 0 <= s <= t <= n
        text = d.get("text")
        basic.append({
            "i": i, "d": d, "is_obj": isinstance(e, dict), "ints": ints, "in_range": in_range,
            "non_empty": bool(in_range and t > s),
            "text_matches": bool(in_range and isinstance(text, str) and response[s:t] == text),
            "occ": (response.count(text) if isinstance(text, str) and text else None),
        })
    spans = []
    for b in basic:
        d = b["d"]
        overlaps = dup = False
        if b["in_range"]:
            for o in basic:
                if o is b or not o["in_range"]:
                    continue
                if o["d"]["start"] < d["end"] and d["start"] < o["d"]["end"]:
                    overlaps = True
                if (o["d"]["start"], o["d"]["end"], o["d"].get("label_type")) == (d["start"], d["end"], d.get("label_type")):
                    dup = True
            # zero-width spans cannot overlap by the rule above; identical empty spans still count as duplicates
        spans.append(RAGTruthSpan(
            span_index=b["i"],
            start=d.get("start"), end=d.get("end"), text=d.get("text"),
            label_type=d.get("label_type"), meta=d.get("meta"),
            due_to_null=d.get("due_to_null"), implicit_true=d.get("implicit_true"),
            integrity=SpanIntegrity(
                offsets_are_int=b["ints"], in_range=b["in_range"], non_empty=b["non_empty"],
                text_matches=b["text_matches"], occurrences_of_text=b["occ"],
                known_label_type=b["is_obj"] and d.get("label_type") in ANNOTATION_MAPPING,
                overlaps_other_span=overlaps, exact_duplicate_of_other_span=dup,
            ),
        ))
    return spans


def _response_flags(row: dict[str, Any], spans: list[RAGTruthSpan]) -> list[str]:
    flags = []
    if not row["response"].strip():
        flags.append("empty_response")
    if row["quality"] not in KNOWN_QUALITY_VALUES:
        flags.append("unknown_quality_value")
    if row["split"] not in KNOWN_SPLITS:
        flags.append("unknown_split_value")
    temp = row.get("temperature")
    if temp is not None and (isinstance(temp, bool) or not isinstance(temp, (int, float))):
        flags.append("non_numeric_temperature")
    if "temperature" not in row or temp is None:
        flags.append("missing_temperature")
    extra = sorted(set(row) - set(RESPONSE_REQUIRED) - {"temperature"})
    if extra:
        flags.append("unexpected_fields:" + ",".join(extra))
    for e in row["labels"]:
        if not isinstance(e, dict):
            flags.append("malformed_label_entry")
            break
    checks = [sp.integrity for sp in spans]
    if any(not c.offsets_are_int or not c.in_range for c in checks):
        flags.append("invalid_span_offsets")
    if any(c.in_range and not c.non_empty for c in checks):
        flags.append("empty_span")
    if any(c.in_range and not c.text_matches for c in checks):
        flags.append("span_text_mismatch")
    if any(not c.known_label_type for c in checks):
        flags.append("unknown_label_type")
    if any(c.overlaps_other_span for c in checks):
        flags.append("overlapping_spans")
    if any(c.exact_duplicate_of_other_span for c in checks):
        flags.append("duplicate_spans")
    if any((c.occurrences_of_text or 0) > 1 for c in checks):
        flags.append("span_text_occurs_multiple_times")
    if any(sp.implicit_true is not None and not isinstance(sp.implicit_true, bool) for sp in spans) or \
            any(sp.due_to_null is not None and not isinstance(sp.due_to_null, bool) for sp in spans):
        flags.append("non_boolean_span_flag")
    if any(meta_header_disagrees(sp.label_type, sp.meta) for sp in spans):
        flags.append("meta_header_disagrees_with_label_type")
    return flags


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------
def convert(source_lines: list[Line], response_lines: list[Line]) -> ConversionResult:
    res = ConversionResult(source_lines=len(source_lines), response_lines=len(response_lines))
    ex = res.exclusions

    parsed_src = []
    for line_no, row, err in source_lines:
        if err:
            ex.append(RAGTruthExclusion(file="source_info.jsonl", raw_line_number=line_no, reason=err))
            continue
        rec, reason, detail = _build_source(line_no, row)
        if rec is None:
            ex.append(RAGTruthExclusion(file="source_info.jsonl", raw_line_number=line_no,
                                        record_key=row.get("source_id") if isinstance(row.get("source_id"), str) else None,
                                        reason=reason, detail=detail))
            continue
        parsed_src.append((line_no, row, rec))
    sources = _dedupe(parsed_src, "source_id", "source_info.jsonl", ex)

    parsed_resp = []
    for line_no, row, err in response_lines:
        if err:
            ex.append(RAGTruthExclusion(file="response.jsonl", raw_line_number=line_no, reason=err))
            continue
        problem = _type_problem(row, RESPONSE_REQUIRED)
        if problem:
            ex.append(RAGTruthExclusion(file="response.jsonl", raw_line_number=line_no,
                                        record_key=row.get("id") if isinstance(row.get("id"), str) else None,
                                        reason=problem))
            continue
        if row["source_id"] not in sources:
            ex.append(RAGTruthExclusion(file="response.jsonl", raw_line_number=line_no, record_key=row["id"],
                                        reason="unknown_source_id", detail=row["source_id"]))
            continue
        parsed_resp.append((line_no, row, None))
    responses = _dedupe(parsed_resp, "id", "response.jsonl", ex)

    for rid, (line_no, row, _) in sorted(responses.items(), key=lambda kv: kv[1][0]):
        src = sources[row["source_id"]][2]
        spans = check_spans(row["response"], row["labels"])
        res.responses.append(RAGTruthResponseRecord(
            response_id=rid, source_id=row["source_id"], task_type=src.task_type, source=src.source,
            model=row["model"], temperature=row.get("temperature"), split=row["split"],
            quality=row["quality"], response=row["response"], original_labels=row["labels"],
            spans=spans, raw_line_number=line_no, **derive_response_labels(row["labels"]),
            derived_official_baseline_eligible=row["quality"] == "good",
            integrity_flags=_response_flags(row, spans),
        ))

    splits: dict[str, set[str]] = {}
    for r in res.responses:
        splits.setdefault(r.source_id, set()).add(r.split)
    for sid, (_, _, rec) in sorted(sources.items(), key=lambda kv: kv[1][0]):
        sp = splits.get(sid, set())
        rec.split = next(iter(sp)) if len(sp) == 1 else None  # None: no responses or mixed splits (reported)
        res.sources.append(rec)
    res.exclusions.sort(key=lambda e: (e.file, e.raw_line_number))
    return res


def record_rows(res: ConversionResult) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """JSON-ready rows for sources, responses and exclusions (deterministic order)."""
    return ([s.model_dump(mode="json") for s in res.sources],
            [r.model_dump(mode="json") for r in res.responses],
            [e.model_dump(mode="json") for e in res.exclusions])


SPAN_COLUMNS = ["response_id", "source_id", "task_type", "model", "split", "quality", "span_index",
                "start", "end", "text", "label_type", "due_to_null", "implicit_true", "meta",
                "offsets_are_int", "in_range", "non_empty", "text_matches", "occurrences_of_text",
                "known_label_type", "overlaps_other_span", "exact_duplicate_of_other_span",
                "meta_header_disagrees_with_label_type"]


def span_rows(res: ConversionResult) -> list[dict[str, Any]]:
    """One row per annotated span (long format; original values + checks)."""
    rows = []
    for r in res.responses:
        for sp in r.spans:
            c = sp.integrity
            rows.append({
                "response_id": r.response_id, "source_id": r.source_id, "task_type": r.task_type,
                "model": r.model, "split": r.split, "quality": r.quality, "span_index": sp.span_index,
                "start": sp.start, "end": sp.end, "text": sp.text, "label_type": sp.label_type,
                "due_to_null": sp.due_to_null, "implicit_true": sp.implicit_true, "meta": sp.meta,
                "offsets_are_int": c.offsets_are_int, "in_range": c.in_range, "non_empty": c.non_empty,
                "text_matches": c.text_matches, "occurrences_of_text": c.occurrences_of_text,
                "known_label_type": c.known_label_type, "overlaps_other_span": c.overlaps_other_span,
                "exact_duplicate_of_other_span": c.exact_duplicate_of_other_span,
                "meta_header_disagrees_with_label_type": meta_header_disagrees(sp.label_type, sp.meta),
            })
    return rows
