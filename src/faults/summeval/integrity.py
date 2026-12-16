"""Integrity audit for SummEval controlled cases (Milestone 6C).

Every check returns a small dict ``{"ok": bool, ...}`` with counts and up to a
few examples of violations. ``audit_cases`` combines them, and the run only
reports success if every check passes. Nothing here modifies any input.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Iterable, Mapping

from src.faults.summeval import transforms as T
from src.faults.summeval.text import sha256_text, word_count
from src.schemas import (
    SummEvalDegradationCase,
    SummEvalDegradationType as DT,
    SummEvalDocument,
    SummEvalExcludedTransformation,
    SummEvalSummaryRecord,
)

ANNOTATION_KEYS = ("expert_annotations", "crowd_annotations", "ratings", "annotations", "human_scores",
                   "coherence", "consistency", "fluency", "relevance")
MAX_EXAMPLES = 5


def _check(violations: list[Any], **extra: Any) -> dict[str, Any]:
    return {"ok": not violations, "violations": len(violations), "examples": violations[:MAX_EXAMPLES], **extra}


def _walk_keys(obj: Any) -> Iterable[str]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k)
            yield from _walk_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_keys(v)


def check_source_linkage(cases, records: Mapping[str, SummEvalSummaryRecord],
                         documents: Mapping[str, SummEvalDocument]) -> dict[str, Any]:
    bad = []
    for c in cases:
        r = records.get(c.original_record_id)
        if r is None:
            bad.append({"case_id": c.case_id, "problem": "original record missing"})
        elif (r.document_id, r.system_id) != (c.document_id, c.system_id):
            bad.append({"case_id": c.case_id, "problem": "document/system differs from original record"})
        elif r.summary != c.original_summary:
            bad.append({"case_id": c.case_id, "problem": "original_summary differs from processed record"})
        elif c.document_id not in documents:
            bad.append({"case_id": c.case_id, "problem": "source document missing"})
    return _check(bad, cases_checked=len(cases))


def check_hashes(cases) -> dict[str, Any]:
    bad = [c.case_id for c in cases
           if sha256_text(c.original_summary) != c.original_sha256
           or sha256_text(c.modified_summary) != c.modified_sha256]
    return _check(bad, cases_checked=len(cases))


def check_no_annotations(cases) -> dict[str, Any]:
    """No human rating is stored in any case, and only originals may reference ratings."""
    bad = []
    for c in cases:
        d = c.model_dump(mode="json")
        leaked = sorted({k for k in _walk_keys(d) if k in ANNOTATION_KEYS})
        if leaked:
            bad.append({"case_id": c.case_id, "keys": leaked})
        if c.is_degraded and c.human_ratings_apply:
            bad.append({"case_id": c.case_id, "problem": "degraded case marked as human-rated"})
        if c.quality_evaluation is not None:
            bad.append({"case_id": c.case_id, "problem": "quality_evaluation set without an evaluation run"})
    return _check(bad, cases_checked=len(cases))


def check_labels(cases) -> dict[str, Any]:
    bad = []
    for c in cases:
        if c.label_source != "controlled_transformation" or c.injection_label != c.degradation_type:
            bad.append(c.case_id)
        elif c.is_degraded and (c.modified_summary == c.original_summary or not c.modified_summary.strip()):
            bad.append(c.case_id)
    return _check(bad, cases_checked=len(cases))


def check_outputs_meaningful(cases, min_words: int) -> dict[str, Any]:
    bad = [c.case_id for c in cases if c.is_degraded and word_count(c.modified_summary) < min_words]
    return _check(bad, min_words=min_words)


def check_transformation_specific(cases) -> dict[str, Any]:
    """Each edit is exactly what its metadata says."""
    bad = []
    for c in cases:
        if not c.is_degraded:
            continue
        o, m, meta = c.original_summary, c.modified_summary, c.transformation_metadata
        t = c.degradation_type
        if t == DT.INFORMATION_OMISSION:
            a, b = meta["removed_char_span"]
            ok = o[a:b] == meta["removed_text"] and len(m) < len(o) and c.removed_content == [meta["removed_text"]]
        elif t == DT.TRUNCATION:
            p = meta["truncation_char_position"]
            ok = m == o[:p] and o.startswith(m) and meta["modified_chars"] == len(m) < len(o)
        elif t == DT.REPETITION:
            dup = meta["duplicated_text"]
            ok = dup in o and m.count(dup) == o.count(dup) + 1 and m.replace(dup, "", 1).split() != []
        elif t == DT.IRRELEVANT_INSERTION:
            ins = meta["inserted_text"]
            ok = ins in m and ins not in o and m.replace(ins, " ", 1).split() == o.split()
        elif t == DT.CONTRADICTION:
            ok = meta.get("verification", {}).get("verified_inconsistent") is True
        else:
            ok = False
        if not ok:
            bad.append({"case_id": c.case_id, "type": t.value})
    return _check(bad)


def check_contradictions(cases, documents: Mapping[str, SummEvalDocument]) -> dict[str, Any]:
    """Re-verify every contradiction against its article from scratch."""
    bad, n = [], 0
    for c in cases:
        if c.degradation_type != DT.CONTRADICTION:
            continue
        n += 1
        res = T.reverify_contradiction(c.original_summary, c.modified_summary,
                                       documents[c.document_id].text, c.transformation_metadata)
        if not res["ok"]:
            bad.append({"case_id": c.case_id, **res})
    return _check(bad, contradictions_reverified=n)


def check_split_integrity(cases, excluded, split: Mapping[str, list[str]],
                          documents: Mapping[str, SummEvalDocument]) -> dict[str, Any]:
    bad = []
    doc_split: dict[str, str] = {}
    for name, ids in split.items():
        for d in ids:
            if d in doc_split:
                bad.append({"document_id": d, "problem": "document in two partitions"})
            doc_split[d] = name
    seen: dict[str, set[str]] = defaultdict(set)
    for c in list(cases) + list(excluded):
        seen[c.document_id].add(c.split)
        if doc_split.get(c.document_id) != c.split:
            bad.append({"id": getattr(c, "case_id", c.original_record_id), "problem": "split differs from document split"})
    multi = [d for d, s in seen.items() if len(s) > 1]
    bad += [{"document_id": d, "problem": "document's cases in several splits"} for d in multi]
    donor_ok = 0
    for c in cases:
        if c.degradation_type != DT.IRRELEVANT_INSERTION:
            continue
        donor = c.transformation_metadata["donor_document_id"]
        if donor == c.document_id:
            bad.append({"case_id": c.case_id, "problem": "donor is the same document"})
        elif doc_split.get(donor) != c.split:
            bad.append({"case_id": c.case_id, "problem": "donor document from another split"})
        elif c.transformation_metadata["donor_sentence_original"] not in documents[donor].text:
            bad.append({"case_id": c.case_id, "problem": "donor sentence not found in donor article"})
        else:
            donor_ok += 1
    return _check(bad, documents_in_split=len(doc_split), documents_with_cases=len(seen),
                  insertion_donors_verified=donor_ok,
                  partition_sizes={k: len(v) for k, v in split.items()})


def check_coverage(cases, excluded, records: Mapping[str, SummEvalSummaryRecord],
                   types: list[DT], include_originals: bool) -> dict[str, Any]:
    """Each (record, type) is either one case or one exclusion; ids are unique."""
    bad = []
    ids = Counter(c.case_id for c in cases)
    bad += [{"case_id": k, "problem": "duplicate case_id"} for k, n in ids.items() if n > 1]
    done = Counter((c.original_record_id, c.degradation_type) for c in cases)
    skip = Counter((e.original_record_id, e.degradation_type) for e in excluded)
    expected_types = ([DT.NONE] if include_originals else []) + list(types)
    for rid in records:
        for t in expected_types:
            n = done[(rid, t)] + skip[(rid, t)]
            if n != 1:
                bad.append({"record_id": rid, "type": t.value, "problem": f"{n} outcomes (expected 1)"})
    orphans = {c.original_case_id for c in cases if c.is_degraded} - set(ids) if include_originals else set()
    bad += [{"original_case_id": o, "problem": "degraded case without its original case"} for o in sorted(orphans)]
    return _check(bad, records=len(records), types=[t.value for t in expected_types])


def check_reproducible(cases, rebuilt) -> dict[str, Any]:
    """A second, independent build with the same inputs and seed must give identical cases."""
    def key(cs):
        return {c.case_id: (c.modified_sha256, c.random_seed, c.transformation_method,
                            repr(sorted(c.transformation_metadata.items(), key=lambda kv: kv[0])))
                for c in cs}
    a, b = key(cases), key(rebuilt)
    bad = sorted(set(a) ^ set(b)) + [k for k in a if k in b and a[k] != b[k]]
    return _check(bad, cases_compared=len(a))


def duplicate_stats(cases) -> dict[str, Any]:
    groups: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for c in cases:
        if c.is_degraded:
            groups[(c.document_id, c.degradation_type.value, c.modified_sha256)].append(c.case_id)
    dup = {k: v for k, v in groups.items() if len(v) > 1}
    by_type = Counter(k[1] for k in dup)
    documented = {c.case_id for c in cases if "duplicate_modified_text" in c.transformation_metadata}
    undocumented = [cid for v in dup.values() for cid in v if cid not in documented]
    global_hashes = Counter(c.modified_sha256 for c in cases if c.is_degraded)
    orig_hash = {c.case_id: c.original_sha256 for c in cases}
    same_orig = sum(1 for v in dup.values() if len({orig_hash[i] for i in v}) == 1)
    return {
        "ok": not undocumented,
        "identical_degraded_text_groups": len(dup),
        "cases_in_identical_groups": sum(len(v) for v in dup.values()),
        "groups_by_type": dict(sorted(by_type.items())),
        "undocumented_duplicates": undocumented[:MAX_EXAMPLES],
        "distinct_degraded_texts": len(global_hashes),
        "degraded_cases": sum(global_hashes.values()),
        "groups_with_identical_originals": same_orig,
        "groups_with_different_originals": len(dup) - same_orig,
        "note": "groups with identical originals come from duplicate system outputs in SummEval; groups with "
                "different originals arise when a deterministic edit (e.g. truncation, sentence removal) maps "
                "two summaries that share text to the same output. All are kept and flagged in metadata "
                "(duplicate_modified_text); none equals an original summary of the same article",
    }


def audit_cases(cases: list[SummEvalDegradationCase], excluded: list[SummEvalExcludedTransformation],
                records: Mapping[str, SummEvalSummaryRecord], documents: Mapping[str, SummEvalDocument],
                split: Mapping[str, list[str]], types: list[DT], include_originals: bool,
                min_words: int, rebuilt: list[SummEvalDegradationCase] | None = None) -> dict[str, Any]:
    checks = {
        "source_linkage": check_source_linkage(cases, records, documents),
        "hash_integrity": check_hashes(cases),
        "no_human_annotations_in_cases": check_no_annotations(cases),
        "label_semantics": check_labels(cases),
        "non_empty_meaningful_outputs": check_outputs_meaningful(cases, min_words),
        "transformation_matches_metadata": check_transformation_specific(cases),
        "contradiction_reverification": check_contradictions(cases, documents),
        "split_integrity": check_split_integrity(cases, excluded, split, documents),
        "coverage_and_unique_ids": check_coverage(cases, excluded, records, types, include_originals),
        "duplicates_documented": duplicate_stats(cases),
    }
    if rebuilt is not None:
        checks["reproducibility"] = check_reproducible(cases, rebuilt)
    return checks
