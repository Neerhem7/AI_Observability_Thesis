"""Span/offset integrity and split integrity analyses (reports only; nothing is changed)."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from typing import Any, Iterable

from src.data.ragtruth.labels import meta_header_disagrees
from src.data.ragtruth.preprocessing import ConversionResult

EXAMPLES = 15


# ---------------------------------------------------------------------------
# Offset convention evidence
# ---------------------------------------------------------------------------
def offset_convention_evidence(pairs: Iterable[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """For each candidate convention, how many spans it reproduces exactly.

    ``pairs`` = (response text, original label entry). A convention is supported
    when it reproduces ``text`` for every span; ``discriminating`` counts spans
    where an alternative convention would give a different substring.
    """
    conv = Counter()
    disc = Counter()
    total = 0
    for resp, lab in pairs:
        s, e, t = lab.get("start"), lab.get("end"), lab.get("text")
        if not (isinstance(s, int) and isinstance(e, int) and isinstance(t, str)):
            continue
        total += 1
        b = resp.encode("utf-8")
        u16 = resp.encode("utf-16-le")
        checks = {
            "zero_based_end_exclusive_codepoints": resp[s:e] == t,
            "zero_based_end_inclusive_codepoints": resp[s:e + 1] == t,
            "one_based_end_inclusive_codepoints": s >= 1 and resp[s - 1:e] == t,
            "one_based_end_exclusive_codepoints": s >= 1 and resp[s - 1:e - 1] == t,
            "zero_based_end_exclusive_utf8_bytes": b[s:e].decode("utf-8", "replace") == t,
            "zero_based_end_exclusive_utf16_units": u16[2 * s:2 * e].decode("utf-16-le", "replace") == t,
        }
        for k, v in checks.items():
            conv[k] += bool(v)
        pre = resp[:e]
        disc["utf8_byte_offsets_would_differ"] += len(pre.encode("utf-8")) != len(pre)
        disc["utf16_unit_offsets_would_differ"] += len(pre.encode("utf-16-le")) // 2 != len(pre)
    supported = [k for k, v in conv.items() if total and v == total]
    return {"spans_with_int_offsets_and_text": total, "matches_by_convention": dict(conv),
            "conventions_matching_all_spans": supported, "discriminating_spans": dict(disc)}


# ---------------------------------------------------------------------------
# Span integrity report
# ---------------------------------------------------------------------------
def span_integrity_report(res: ConversionResult) -> dict[str, Any]:
    c = Counter()
    by_type = Counter()
    overlap_kinds = Counter()
    dup_flag_diff = Counter()
    examples: dict[str, list[Any]] = defaultdict(list)
    spans_per_response = Counter()
    meta_disagree = Counter()
    pairs = []

    def ex(kind: str, item: Any) -> None:
        if len(examples[kind]) < EXAMPLES:
            examples[kind].append(item)

    for r in res.responses:
        spans_per_response[len(r.spans)] += 1
        for sp, lab in zip(r.spans, r.original_labels):
            if isinstance(lab, dict):
                pairs.append((r.response, lab))
            g = sp.integrity
            c["spans_total"] += 1
            by_type[repr(sp.label_type) if not isinstance(sp.label_type, str) else sp.label_type] += 1
            if not g.offsets_are_int:
                c["non_integer_offsets"] += 1
                ex("non_integer_offsets", [r.response_id, sp.span_index, repr(sp.start), repr(sp.end)])
            elif not g.in_range:
                c["out_of_range"] += 1
                ex("out_of_range", [r.response_id, sp.span_index, sp.start, sp.end, len(r.response)])
            else:
                c["in_range"] += 1
                if not g.non_empty:
                    c["empty_span"] += 1
                    ex("empty_span", [r.response_id, sp.span_index, sp.start, sp.end])
                if g.text_matches:
                    c["text_matches"] += 1
                else:
                    c["text_mismatch"] += 1
                    ex("text_mismatch", [r.response_id, sp.span_index, sp.start, sp.end,
                                         r.response[sp.start:sp.end][:80], str(sp.text)[:80]])
            if not g.known_label_type:
                c["unknown_label_type"] += 1
                ex("unknown_label_type", [r.response_id, sp.span_index, repr(sp.label_type)])
            if (g.occurrences_of_text or 0) > 1:
                c["text_occurs_more_than_once_in_response"] += 1
                ex("ambiguous_text", [r.response_id, sp.span_index, str(sp.text)[:60], g.occurrences_of_text])
            if g.overlaps_other_span:
                c["spans_overlapping_another"] += 1
            if g.exact_duplicate_of_other_span:
                c["spans_exactly_duplicated"] += 1
            if isinstance(sp.text, str) and sp.text != sp.text.strip():
                c["span_text_has_edge_whitespace"] += 1
            if sp.implicit_true is True:
                c["implicit_true_spans"] += 1
            if sp.due_to_null is True:
                c["due_to_null_spans"] += 1
            if sp.meta is None:
                c["meta_missing"] += 1
            d = meta_header_disagrees(sp.label_type, sp.meta)
            meta_disagree["no_readable_header" if d is None else ("disagrees" if d else "agrees")] += 1
            if d:
                ex("meta_header_disagrees", [r.response_id, sp.span_index, sp.label_type,
                                            str(sp.meta).strip().split("\n")[0][:60]])
        # pairwise overlap classification
        valid = [sp for sp in r.spans if sp.integrity.in_range]
        resp_has_overlap = resp_has_dup = False
        for i in range(len(valid)):
            for j in range(i + 1, len(valid)):
                a, b = valid[i], valid[j]
                if not (a.start < b.end and b.start < a.end):
                    continue
                resp_has_overlap = True
                if (a.start, a.end) == (b.start, b.end):
                    if a.label_type == b.label_type:
                        kind = "identical_offsets_same_type"
                        resp_has_dup = True
                        diff = [k for k in ("meta", "implicit_true", "due_to_null", "text")
                                if getattr(a, k) != getattr(b, k)]
                        dup_flag_diff[",".join(diff) or "fully_identical"] += 1
                    else:
                        kind = "identical_offsets_different_type"
                elif (a.start <= b.start and b.end <= a.end) or (b.start <= a.start and a.end <= b.end):
                    kind = "nested"
                else:
                    kind = "partial"
                overlap_kinds[kind] += 1
                ex("overlap_" + kind, [r.response_id, [a.start, a.end, a.label_type], [b.start, b.end, b.label_type]])
        c["responses_with_overlapping_spans"] += resp_has_overlap
        c["responses_with_duplicate_spans"] += resp_has_dup

    ev = offset_convention_evidence(pairs)
    return {
        "offset_convention": {
            "text_field": "response (offsets refer to the generated response, not the prompt or context)",
            "unit": "Unicode code points (Python str indices)",
            "base": "zero-based",
            "end": "exclusive (response[start:end] == text)",
            "tokenisation": "none: offsets are character offsets, not token indices",
            "evidence": ev,
            "interpretation": "Byte offsets are ruled out by the spans counted in discriminating_spans. "
            "UTF-16 code units coincide with code points whenever no character lies outside the Basic "
            "Multilingual Plane, so they cannot be distinguished on this data (utf16_unit_offsets_would_differ "
            "= 0); Python str indices (code points) are the convention used.",
        },
        "counts": dict(c),
        "valid_spans": c["in_range"] - c["empty_span"] - c["text_mismatch"],
        "invalid_spans": c["non_integer_offsets"] + c["out_of_range"] + c["empty_span"] + c["text_mismatch"],
        "spans_by_label_type": dict(by_type.most_common()),
        "overlap_pairs_by_kind": dict(overlap_kinds),
        "duplicate_span_pairs_differ_in": dict(dup_flag_diff),
        "meta_header_vs_label_type": dict(meta_disagree),
        "meta_header_note": "Diagnostic only: keyword reading of the upper-case first line of the annotator "
        "comment (e.g. 'EVIDENT CONFLICT', 'LOW INTRO OF NEW INFO'). label_type is authoritative and is "
        "never changed; disagreements are possible annotation inconsistencies.",
        "spans_per_response": {str(k): v for k, v in sorted(spans_per_response.items())},
        "policy": "Spans are never repaired, merged, deduplicated or dropped. Overlapping and duplicated "
        "spans are kept exactly as annotated. Span-level metrics in later milestones must define how "
        "they treat overlaps (e.g. character-level union, as in the paper's char-level evaluation).",
        "examples": dict(examples),
    }


# ---------------------------------------------------------------------------
# Split integrity / cross-split relatedness
# ---------------------------------------------------------------------------
_WS = re.compile(r"\s+")
_WORD = re.compile(r"\w+", re.UNICODE)


def norm_text(s: str) -> str:
    """Analysis-only normalisation (lower-case, collapsed whitespace). Never stored in records."""
    return _WS.sub(" ", s).strip().lower()


def _h(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _content_keys(src: Any) -> dict[str, str | None]:
    t = src.task_type
    keys = {"prompt": src.prompt, "source_info": json.dumps(src.source_info, ensure_ascii=False, sort_keys=True)}
    if t == "QA":
        keys.update(qa_question=norm_text(src.question), qa_passages=norm_text(src.passages))
    elif t == "Summary":
        keys.update(summary_article=norm_text(src.article))
    elif t == "Data2txt":
        d = src.structured_data
        keys.update(d2t_business=norm_text(" | ".join(str(d.get(k, "")) for k in ("name", "address", "city", "state"))))
    return keys


def _stable_hash(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")


def _primary_text(src: Any) -> str:
    if src.task_type == "QA":
        return src.passages
    if src.task_type == "Summary":
        return src.article
    reviews = src.structured_data.get("review_info") or []
    return " ".join(str(r.get("review_text", "")) for r in reviews if isinstance(r, dict))


def near_duplicate_pairs(sources: list[Any], k: int, threshold: float) -> list[dict[str, Any]]:
    """Source pairs (same task) whose primary text shares >= ``threshold`` of word k-gram shingles.

    Containment = |A ∩ B| / min(|A|, |B|). Primary text: QA passages, Summary
    article, Data2txt review texts. Exact inverted-index computation (no sampling).
    """
    shingles: dict[str, set[int]] = {}
    index: dict[tuple[str, int], list[str]] = defaultdict(list)
    task_of = {}
    for s in sources:
        words = _WORD.findall(_primary_text(s).lower())
        sh = {_stable_hash(" ".join(words[i:i + k])) for i in range(max(0, len(words) - k + 1))}
        shingles[s.source_id] = sh
        task_of[s.source_id] = s.task_type
        for x in sh:
            index[(s.task_type, x)].append(s.source_id)
    shared: Counter = Counter()
    for ids in index.values():
        if len(ids) < 2 or len(ids) > 200:  # very common shingles carry no pair evidence
            continue
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = sorted((ids[i], ids[j]))
                shared[(a, b)] += 1
    out = []
    for (a, b), n in shared.items():
        denom = min(len(shingles[a]), len(shingles[b]))
        if denom and n / denom >= threshold:
            out.append({"source_ids": [a, b], "task_type": task_of[a], "containment": round(n / denom, 4)})
    return sorted(out, key=lambda x: (-x["containment"], x["source_ids"]))


def split_integrity_report(res: ConversionResult, k: int = 8, threshold: float = 0.5) -> dict[str, Any]:
    src_by_id = {s.source_id: s for s in res.sources}
    split_of = {s.source_id: s.split for s in res.sources}
    resp_splits: dict[str, set[str]] = defaultdict(set)
    for r in res.responses:
        resp_splits[r.source_id].add(r.split)

    per_split = defaultdict(lambda: {"sources": 0, "responses": 0, "sources_by_task": Counter(),
                                     "responses_by_task": Counter(), "responses_by_model": Counter()})
    for s in res.sources:
        per_split[str(s.split)]["sources"] += 1
        per_split[str(s.split)]["sources_by_task"][s.task_type] += 1
    for r in res.responses:
        per_split[r.split]["responses"] += 1
        per_split[r.split]["responses_by_task"][r.task_type] += 1
        per_split[r.split]["responses_by_model"][r.model] += 1

    mixed = sorted(sid for sid, sp in resp_splits.items() if len(sp) > 1)
    no_resp = sorted(s.source_id for s in res.sources if s.source_id not in resp_splits)
    resp_per_source = Counter(Counter(r.source_id for r in res.responses).values())
    models_by_source: dict[str, set[str]] = defaultdict(set)
    for r in res.responses:
        models_by_source[r.source_id].add(r.model)
    models_per_source = Counter(len(v) for v in models_by_source.values())

    # exact / normalised content duplicates between sources
    groups: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for s in res.sources:
        for name, val in _content_keys(s).items():
            if val:
                groups[name][_h(val)].append(s.source_id)
    content = {}
    for name, g in groups.items():
        dup = [sorted(v) for v in g.values() if len(v) > 1]
        cross = [v for v in dup if len({split_of[x] for x in v}) > 1]
        content[name] = {"duplicate_groups": len(dup), "sources_in_groups": sum(map(len, dup)),
                         "cross_split_groups": len(cross), "examples": dup[:EXAMPLES],
                         "cross_split_examples": cross[:EXAMPLES]}

    # identical responses
    by_text: dict[str, list[Any]] = defaultdict(list)
    for r in res.responses:
        by_text[r.response].append(r)
    dup_resp = [v for v in by_text.values() if len(v) > 1]
    resp_dups = {
        "duplicate_groups": len(dup_resp),
        "responses_in_groups": sum(map(len, dup_resp)),
        "groups_within_one_source": sum(len({x.source_id for x in v}) == 1 for v in dup_resp),
        "cross_split_groups": sum(len({x.split for x in v}) > 1 for v in dup_resp),
        "groups_with_conflicting_derived_label": sum(len({x.derived_hallucination for x in v}) > 1 for v in dup_resp),
        "groups_with_conflicting_quality": sum(len({x.quality for x in v}) > 1 for v in dup_resp),
        "groups": [{"text_preview": v[0].response[:100], "n": len(v), "sources": len({x.source_id for x in v}),
                    "splits": dict(Counter(x.split for x in v)), "quality": dict(Counter(x.quality for x in v)),
                    "derived_hallucination": dict(Counter(str(x.derived_hallucination) for x in v)),
                    "models": dict(Counter(x.model for x in v))}
                   for v in sorted(dup_resp, key=len, reverse=True)],
    }
    by_norm: dict[str, list[Any]] = defaultdict(list)
    for r in res.responses:
        by_norm[norm_text(r.response)].append(r)
    resp_dups["normalised_duplicate_groups"] = sum(len(v) > 1 for v in by_norm.values())
    resp_dups["normalised_cross_split_groups"] = sum(len(v) > 1 and len({x.split for x in v}) > 1 for v in by_norm.values())

    near = near_duplicate_pairs(res.sources, k, threshold)
    for p in near:
        p["splits"] = [split_of[x] for x in p["source_ids"]]
    near_cross = [p for p in near if len(set(p["splits"])) > 1]

    test_by_task = dict(per_split["test"]["sources_by_task"]) if "test" in per_split else {}
    return {
        "official_splits": sorted(k for k in per_split if k != "None"),
        "split_unit": "source instance: all 6 responses to one source share a split (checked below)",
        "validation_split": "none supplied officially. The official baseline code carves a dev set of 50 "
        "source_ids per task from train (random.seed(2024)); that is code, not a released split, and is "
        "not created here.",
        "per_split": {k: {"sources": v["sources"], "responses": v["responses"],
                          "sources_by_task": dict(v["sources_by_task"]),
                          "responses_by_task": dict(v["responses_by_task"]),
                          "responses_by_model": dict(v["responses_by_model"])} for k, v in sorted(per_split.items())},
        "paper_test_design": {"claim": "450 test instances, 150 per task (paper Sec. 5.2)",
                              "observed_test_sources_by_task": test_by_task,
                              "matches": test_by_task == {"QA": 150, "Summary": 150, "Data2txt": 150}},
        "sources_with_mixed_response_splits": mixed,
        "sources_without_responses": no_resp,
        "responses_per_source": {str(k): v for k, v in sorted(resp_per_source.items())},
        "distinct_models_per_source": {str(k): v for k, v in sorted(models_per_source.items())},
        "responses_whose_split_differs_from_source": sum(
            1 for r in res.responses if split_of.get(r.source_id) not in (None, r.split)),
        "content_duplicates_between_sources": content,
        "identical_responses": resp_dups,
        "near_duplicate_sources": {"method": f"word {k}-gram shingle containment >= {threshold} (same task; "
                                             "QA passages, Summary article, Data2txt review texts)",
                                   "pairs": len(near), "cross_split_pairs": len(near_cross),
                                   "examples": near[:EXAMPLES], "cross_split_examples": near_cross[:EXAMPLES]},
        "near_duplicate_note": "Pairs above the threshold were inspected for the pinned release: the cross-split "
        "ones are different CNN articles about the same news story that reuse background paragraphs (CNN "
        "practice), i.e. topically related records, not duplicates. They are reported, not removed; the official "
        "split is kept.",
        "note": "Generic responses (e.g. the refusal string requested by the QA prompt) are expected to repeat "
        "across sources; they share no source content and are not leakage. Source-level relatedness is what "
        "matters for split integrity.",
    }
