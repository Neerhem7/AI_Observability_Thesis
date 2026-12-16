"""Build SummEval controlled cases (pure: no file I/O).

For every original summary the builder emits
* one ``none`` case: the unmodified original (its human ratings stay in the
  processed SummEval file; they are NOT copied into the case), and
* one case per enabled degradation type that could be applied reliably, or an
  exclusion record with a reason.

Inputs are never mutated: transformations work on Python strings (immutable)
and the record objects are only read. Seeds are derived per (record, type), so
each case is reproducible on its own, independent of which other records or
types were run.
"""

from __future__ import annotations

import random
from collections import defaultdict
from datetime import datetime
from typing import Any, Iterable, Mapping

from src.faults.common import Excluded, Injected, derive_seed
from src.faults.summeval import transforms as T
from src.faults.summeval.text import sha256_text, word_count
from src.schemas import (
    SummEvalDegradationCase,
    SummEvalDegradationType as DT,
    SummEvalDocument,
    SummEvalExcludedTransformation,
    SummEvalSummaryRecord,
)

FRAMEWORK_VERSION = "summeval-degradations-v1"
DEGRADATION_TYPES: tuple[DT, ...] = (
    DT.INFORMATION_OMISSION, DT.CONTRADICTION, DT.IRRELEVANT_INSERTION, DT.REPETITION, DT.TRUNCATION,
)
TAXONOMY_LETTER = {DT.INFORMATION_OMISSION: "A", DT.CONTRADICTION: "B", DT.IRRELEVANT_INSERTION: "C",
                   DT.REPETITION: "D", DT.TRUNCATION: "E"}
EQUALS_ORIGINAL = "modified_text_equals_existing_original_summary"
TOO_SHORT = "modified_summary_too_short"


def original_case_id(record_id: str) -> str:
    return f"{record_id}::original"


def degraded_case_id(record_id: str, dtype: DT, base_seed: int) -> str:
    return f"{record_id}::{dtype.value}::s{base_seed}"


def case_seed(base_seed: int, record_id: str, dtype: DT) -> int:
    return derive_seed(base_seed, "summeval", record_id, dtype.value)


def donors_by_split(documents: Mapping[str, SummEvalDocument],
                    split: Mapping[str, list[str]]) -> dict[str, list[tuple[str, str]]]:
    """split name -> [(document_id, article)] in sorted document order."""
    return {name: [(d, documents[d].text) for d in sorted(ids) if documents[d].text]
            for name, ids in split.items()}


def apply(dtype: DT, summary: str, article: str | None, donors: list[tuple[str, str]],
          rng, s: T.DegradationSettings) -> Injected | Excluded:
    if dtype == DT.INFORMATION_OMISSION:
        return T.information_omission(summary, rng, s)
    if dtype == DT.CONTRADICTION:
        return T.contradiction(summary, article, rng, s)
    if dtype == DT.IRRELEVANT_INSERTION:
        return T.irrelevant_insertion(summary, article, donors, rng, s)
    if dtype == DT.REPETITION:
        return T.repetition(summary, rng, s)
    if dtype == DT.TRUNCATION:
        return T.truncation(summary, s)
    raise ValueError(f"Not a degradation type: {dtype!r}")


def _removed(dtype: DT, meta: dict[str, Any]) -> list[str]:
    if dtype == DT.INFORMATION_OMISSION:
        return [meta["removed_text"]]
    return list(meta.get("removed") or [])


def build_cases(
    records: Iterable[SummEvalSummaryRecord],
    documents: Mapping[str, SummEvalDocument],
    split: Mapping[str, list[str]],
    *,
    base_seed: int,
    fault_run_id: str,
    created_at: datetime,
    types: Iterable[DT] = DEGRADATION_TYPES,
    settings: T.DegradationSettings | None = None,
    include_originals: bool = True,
) -> tuple[list[SummEvalDegradationCase], list[SummEvalExcludedTransformation]]:
    s = settings or T.DegradationSettings()
    types = [DT(t) for t in types]
    if DT.NONE in types:
        raise ValueError("'none' is not a degradation type")
    records = list(records)
    doc_split = {d: name for name, ids in split.items() for d in ids}
    missing = sorted({r.document_id for r in records if r.document_id not in doc_split})
    if missing:
        raise KeyError(f"documents not in the split: {missing[:5]}")
    donors = donors_by_split(documents, split)
    originals_by_doc: dict[str, set[str]] = defaultdict(set)
    for r in records:
        originals_by_doc[r.document_id].add(r.summary)

    cases: list[SummEvalDegradationCase] = []
    excluded: list[SummEvalExcludedTransformation] = []
    for r in sorted(records, key=lambda x: x.record_id):
        sp = doc_split[r.document_id]
        doc = documents.get(r.document_id)
        article = doc.text if doc else None
        orig = r.summary
        orig_hash = sha256_text(orig)
        oc = original_case_id(r.record_id)
        common = dict(fault_run_id=fault_run_id, split=sp, document_id=r.document_id, system_id=r.system_id,
                      original_record_id=r.record_id, original_summary=orig, original_sha256=orig_hash,
                      framework_version=FRAMEWORK_VERSION, created_at=created_at)
        if include_originals:
            cases.append(SummEvalDegradationCase(
                case_id=oc, original_case_id=oc, is_degraded=False, degradation_type=DT.NONE,
                injection_label=DT.NONE, human_ratings_apply=True, modified_summary=orig,
                modified_sha256=orig_hash, random_seed=base_seed, **common))
        own_donors = [(d, a) for d, a in donors.get(sp, []) if d != r.document_id]
        for dtype in types:
            seed = case_seed(base_seed, r.record_id, dtype)
            res = apply(dtype, orig, article, own_donors, random.Random(seed), s)

            def exclude(reason: str, details: dict[str, Any]) -> None:
                excluded.append(SummEvalExcludedTransformation(
                    fault_run_id=fault_run_id, split=sp, document_id=r.document_id, system_id=r.system_id,
                    original_record_id=r.record_id, degradation_type=dtype, reason=reason,
                    details={**details, "random_seed": seed}))

            if isinstance(res, Excluded):
                exclude(res.reason, res.details)
                continue
            mod = res.payload
            if not mod.strip() or word_count(mod) < s.min_words_out:
                exclude(TOO_SHORT, {"modified_words": word_count(mod)})
                continue
            if mod in originals_by_doc[r.document_id]:
                # Would be indistinguishable from a real (human-rated) summary of this article.
                exclude(EQUALS_ORIGINAL, {"modified_sha256": sha256_text(mod)})
                continue
            meta = {k: v for k, v in res.metadata.items() if k != "removed"}
            meta.update({"taxonomy_letter": TAXONOMY_LETTER[dtype], "settings_used": _settings_for(dtype, s),
                         "original_words": word_count(orig), "modified_words": word_count(mod),
                         "original_chars": len(orig), "modified_chars": len(mod)})
            cases.append(SummEvalDegradationCase(
                case_id=degraded_case_id(r.record_id, dtype, base_seed), original_case_id=oc,
                is_degraded=True, degradation_type=dtype, injection_label=dtype, human_ratings_apply=False,
                transformation_method=res.metadata["method"], modified_summary=mod,
                modified_sha256=sha256_text(mod), injected_content=list(res.injected_content),
                removed_content=_removed(dtype, res.metadata), transformation_metadata=meta,
                random_seed=seed, **common))
    annotate_duplicates(cases)
    return cases, excluded


def _settings_for(dtype: DT, s: T.DegradationSettings) -> dict[str, Any]:
    base = {"min_words_out": s.min_words_out, "min_sentence_words": s.min_sentence_words}
    if dtype == DT.TRUNCATION:
        base.update(keep_fraction=s.truncation_keep_fraction, min_removed_words=s.truncation_min_removed_words)
    elif dtype == DT.IRRELEVANT_INSERTION:
        base.update(max_overlap=s.irrelevant_max_overlap, min_words=s.irrelevant_min_words,
                    max_words=s.irrelevant_max_words, position=s.irrelevant_position, donor_pool="same_split_other_documents")
    elif dtype == DT.CONTRADICTION:
        base.update(methods=list(s.contradiction_methods), negation_support_window=s.negation_support_window)
    return base


def annotate_duplicates(cases: list[SummEvalDegradationCase]) -> None:
    """Document identical degraded texts (same document and type) in their metadata.

    They are kept, not dropped: in SummEval, some systems produced identical
    summaries of the same article, so the same deterministic edit can give the
    same text. Each such case records the group and whether its originals were
    identical too.
    """
    groups: dict[tuple[str, str, str], list[SummEvalDegradationCase]] = defaultdict(list)
    for c in cases:
        if c.is_degraded:
            groups[(c.document_id, c.degradation_type.value, c.modified_sha256)].append(c)
    for members in groups.values():
        if len(members) < 2:
            continue
        ids = sorted(m.case_id for m in members)
        same_orig = len({m.original_sha256 for m in members}) == 1
        for m in members:
            m.transformation_metadata = {**m.transformation_metadata, "duplicate_modified_text": {
                "group_size": len(ids), "case_ids": ids, "originals_identical": same_orig,
                "note": ("identical original summaries (duplicate system outputs in SummEval)"
                         if same_orig else "different originals that the transformation made identical"),
            }}
