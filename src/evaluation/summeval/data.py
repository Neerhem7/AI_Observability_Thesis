"""Load the processed SummEval files (Milestone 6A) and derive per-summary views.

The processed files are verified against the SHA-256 hashes in their
preprocessing manifest before use. Individual ratings are never changed.
Per-summary aggregates are additional derived columns:

* ``{group}_{dimension}_mean``: arithmetic mean of that group's non-missing
  ratings for the summary (expert: up to 3, crowd: up to 5). This is the
  primary aggregate for correlations. It follows the SummEval paper, which
  averages the expert annotations per summary.
* ``{group}_{dimension}_median`` and ``{group}_{dimension}_n``: the median and
  the number of ratings that went into the aggregate.

If every rating in a group is missing, the aggregate is None. It is never
imputed.
"""

from __future__ import annotations

import hashlib
import json
import re
import statistics
from pathlib import Path
from typing import Any

from src.schemas import SummEvalDocument, SummEvalSummaryRecord

GROUPS = ("expert", "crowd")
DIMENSIONS = ("coherence", "consistency", "fluency", "relevance")
SUMMARIES_FILE = "summeval_summaries.jsonl"
DOCUMENTS_FILE = "summeval_documents.jsonl"
MANIFEST_FILE = "preprocessing_manifest.json"


class ProcessedDataError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_processed(processed_dir: Path, verify: bool = True) -> dict[str, Any]:
    """Records, documents and input provenance. Raises if files are missing or altered."""
    processed_dir = Path(processed_dir)
    paths = {k: processed_dir / f for k, f in
             (("summaries", SUMMARIES_FILE), ("documents", DOCUMENTS_FILE), ("manifest", MANIFEST_FILE))}
    for k, p in paths.items():
        if not p.exists():
            raise ProcessedDataError(
                f"Missing {p}. Run: python -m src.data.summeval_pipeline preprocess")
    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    hashes = {SUMMARIES_FILE: _sha256(paths["summaries"]), DOCUMENTS_FILE: _sha256(paths["documents"])}
    if verify:
        expected = manifest.get("output_files_sha256", {})
        bad = [f for f, h in hashes.items() if expected.get(f) != h]
        if bad:
            raise ProcessedDataError(f"Processed files differ from their preprocessing manifest: {bad}")
    records = [SummEvalSummaryRecord.model_validate_json(line)
               for line in paths["summaries"].read_text(encoding="utf-8").splitlines() if line.strip()]
    documents = [SummEvalDocument.model_validate_json(line)
                 for line in paths["documents"].read_text(encoding="utf-8").splitlines() if line.strip()]
    return {
        "records": records,
        "documents": {d.document_id: d for d in documents},
        "provenance": {
            "processed_dir": str(processed_dir),
            "input_sha256": hashes,
            "annotations_sha256": manifest.get("annotations_sha256"),
            "preprocessing_created_at": manifest.get("created_at"),
            "validation_passed": manifest.get("validation_passed"),
        },
    }


def annotations(record: SummEvalSummaryRecord, group: str):
    return record.expert_annotations if group == "expert" else record.crowd_annotations


def human_aggregates(record: SummEvalSummaryRecord, dimensions=DIMENSIONS) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for g in GROUPS:
        for d in dimensions:
            vals = [a.ratings.get(d) for a in annotations(record, g)]
            vals = [v for v in vals if v is not None]
            # rounded like the metric scores (exact ties, exact CSV round-trip)
            out[f"{g}_{d}_mean"] = round(statistics.fmean(vals), 10) if vals else None
            out[f"{g}_{d}_median"] = statistics.median(vals) if vals else None
            out[f"{g}_{d}_n"] = len(vals)
    return out


# PTB-style tokenisation: space before sentence punctuation or a clitic ("team 's",
# "do n't"), or bracket tokens. An opening quote (" 'fit") does not count.
_TOKENISED = re.compile(r"\s[.,!?;:](?=\s|$)|\s'(?:s|re|ve|ll|d|m)\b|\sn't\b|-lrb-|-rrb-")


def text_format_flags(summary: str) -> dict[str, bool]:
    """Surface form of a system summary (descriptive only; text is never changed)."""
    letters = [c for c in summary if c.isalpha()]
    return {
        "lowercased": bool(letters) and not any(c.isupper() for c in letters),
        "tokenised": bool(_TOKENISED.search(summary.lower())),
    }


def duplicate_groups(records: list[SummEvalSummaryRecord]) -> dict[str, str]:
    """record_id -> group key for summaries whose exact text recurs within a document."""
    by_key: dict[tuple[str, str], list[str]] = {}
    for r in records:
        by_key.setdefault((r.document_id, r.summary), []).append(r.record_id)
    out = {}
    for (doc, _), ids in by_key.items():
        if len(ids) > 1:
            key = f"{doc}::dup{hashlib.sha1('|'.join(sorted(ids)).encode()).hexdigest()[:8]}"
            out.update({rid: key for rid in ids})
    return out


def crowd_identical(record: SummEvalSummaryRecord) -> bool:
    anns = record.crowd_annotations
    return len(anns) > 1 and len({json.dumps(a.ratings, sort_keys=True) for a in anns}) == 1


def summary_table(records: list[SummEvalSummaryRecord], documents: dict[str, SummEvalDocument],
                  dimensions=DIMENSIONS) -> list[dict[str, Any]]:
    """One row per summary: ids, text-format flags, duplicate/crowd flags, human aggregates."""
    dups = duplicate_groups(records)
    rows = []
    seen_dup: set[str] = set()
    for r in records:
        dg = dups.get(r.record_id)
        first_copy = dg is None or dg not in seen_dup
        if dg:
            seen_dup.add(dg)
        doc = documents.get(r.document_id)
        rows.append({
            "record_id": r.record_id, "document_id": r.document_id, "system_id": r.system_id,
            "news_source": doc.news_source if doc else None,
            "summary_words": len(r.summary.split()),
            **text_format_flags(r.summary),
            "duplicate_group": dg, "duplicate_first_copy": first_copy,
            "crowd_all_identical": crowd_identical(r),
            **human_aggregates(r, dimensions),
        })
    return rows
