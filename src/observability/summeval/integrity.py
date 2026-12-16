"""Integrity and leakage audit for the SummEval runtime quality signals (Milestone 6D).

Each check returns ``{"ok": bool, ...}``; nothing here modifies any input.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping

import pandas as pd

from src.observability.summeval import signals as SIG
from src.observability.summeval.features import (
    INJECTION_METADATA,
    OFFLINE_EVALUATION,
    PROVENANCE_COLUMNS,
    REGISTRY,
    RUNTIME_QUALITY_ALLOWLIST,
    LeakageError,
    audit_feature_columns,
)

MAX_EXAMPLES = 5
ALLOWED_SIGNAL_IMPORTS = {"__future__", "math", "re", "typing"}


def _check(violations: list[Any], **extra: Any) -> dict[str, Any]:
    return {"ok": not violations, "violations": len(violations), "examples": violations[:MAX_EXAMPLES], **extra}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _same(a: Any, b: Any) -> bool:
    if a is None or (isinstance(a, float) and math.isnan(a)):
        return b is None or (isinstance(b, float) and math.isnan(b))
    return a == b


def check_feature_columns(columns: list[str]) -> dict[str, Any]:
    """The written table: provenance columns, then exactly the allowlist; no label/eval columns."""
    feats = [c for c in columns if c not in PROVENANCE_COLUMNS]
    bad = []
    try:
        audit_feature_columns(feats)
    except LeakageError as e:
        bad.append(str(e))
    if columns[:len(PROVENANCE_COLUMNS)] != PROVENANCE_COLUMNS:
        bad.append("provenance columns missing or out of order")
    if set(PROVENANCE_COLUMNS) & set(RUNTIME_QUALITY_ALLOWLIST):
        bad.append("a provenance column is on the allowlist")
    forbidden_present = [c for c in columns if REGISTRY.get(c) is not None
                         and REGISTRY[c].category in (INJECTION_METADATA, OFFLINE_EVALUATION)]
    if forbidden_present:
        bad.append(f"label/evaluation columns in the table: {forbidden_present}")
    return _check(bad, feature_columns=len(feats), allowlist_size=len(RUNTIME_QUALITY_ALLOWLIST))


def check_signal_function_inputs() -> dict[str, Any]:
    """Structural guarantee: the feature function only receives (summary, source), and its
    module imports nothing that could provide labels, references or ratings."""
    bad = []
    params = list(inspect.signature(SIG.compute_signals).parameters)
    if params != ["summary", "source"]:
        bad.append(f"compute_signals parameters are {params}")
    tree = ast.parse(Path(SIG.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    extra = sorted(imported - ALLOWED_SIGNAL_IMPORTS)
    if extra:
        bad.append(f"signals.py imports {extra}")
    return _check(bad, parameters=params, imports=sorted(imported))


def check_coverage(table: pd.DataFrame, cases, excluded, expected_total: int | None) -> dict[str, Any]:
    bad = []
    ids = table["case_id"].tolist()
    if len(ids) != len(set(ids)):
        bad.append("duplicate case_id rows")
    case_ids = {c.case_id for c in cases}
    if set(ids) != case_ids:
        bad.append({"missing": sorted(case_ids - set(ids))[:5], "extra": sorted(set(ids) - case_ids)[:5]})
    if expected_total is not None and len(ids) != expected_total:
        bad.append(f"{len(ids)} rows, expected {expected_total}")
    present = {(c.original_record_id, c.degradation_type.value) for c in cases}
    leaked_excl = [(e.original_record_id, e.degradation_type.value) for e in excluded
                   if (e.original_record_id, e.degradation_type.value) in present]
    if leaked_excl:
        bad.append({"excluded_pairs_present": leaked_excl[:5]})
    n_orig = sum(1 for c in cases if not c.is_degraded)
    return _check(bad, rows=len(ids), originals=n_orig, degraded=len(cases) - n_orig,
                  excluded_kept_out=len(excluded), expected_total=expected_total)


def check_split(table: pd.DataFrame, doc_split: Mapping[str, str], cases) -> dict[str, Any]:
    bad = []
    case_split = {c.case_id: c.split for c in cases}
    for r in table[["case_id", "document_id", "split"]].itertuples(index=False):
        if doc_split.get(r.document_id) != r.split or case_split.get(r.case_id) != r.split:
            bad.append(r.case_id)
    per_doc = table.groupby("document_id")["split"].nunique()
    bad += [f"{d}: several splits" for d in per_doc[per_doc > 1].index]
    return _check(bad, documents=int(table["document_id"].nunique()),
                  rows_by_split={k: int(v) for k, v in table["split"].value_counts().sort_index().items()})


def check_linkage(table: pd.DataFrame, cases, records: Mapping[str, Any], documents: Mapping[str, Any]) -> dict[str, Any]:
    bad = []
    by_id = {c.case_id: c for c in cases}
    for r in table.itertuples(index=False):
        c = by_id[r.case_id]
        rec = records.get(c.original_record_id)
        doc = documents.get(r.document_id)
        if rec is None or rec.summary != c.original_summary or (rec.document_id, rec.system_id) != (r.document_id, r.system_id):
            bad.append({"case_id": r.case_id, "problem": "original record mismatch"})
        elif doc is None or doc.text is None:
            bad.append({"case_id": r.case_id, "problem": "source article missing"})
        elif r.source_sha256 != sha256_text(doc.text):
            bad.append({"case_id": r.case_id, "problem": "source hash mismatch"})
        elif not (r.text_sha256 == sha256_text(c.modified_summary) == c.modified_sha256):
            bad.append({"case_id": r.case_id, "problem": "text hash mismatch"})
        elif r.original_case_id != c.original_case_id or r.original_record_id != c.original_record_id:
            bad.append({"case_id": r.case_id, "problem": "id mismatch"})
    return _check(bad, rows_checked=len(table))


def check_recompute(table: pd.DataFrame, texts: Mapping[str, str], sources: Mapping[str, str | None],
                    fn: Callable[[str | None, str | None], dict[str, Any]]) -> dict[str, Any]:
    """Deterministic rerun: recompute every row from the text and the article and compare."""
    bad = []
    for row in table.to_dict("records"):
        again = fn(texts[row["case_id"]], sources[row["document_id"]])
        diff = [f for f in RUNTIME_QUALITY_ALLOWLIST if not _same(_num(row[f]), _num(again[f]))]
        if diff:
            bad.append({"case_id": row["case_id"], "features": diff[:5]})
    return _check(bad, rows_recomputed=len(table))


def _num(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    return float(v)


def check_text_identity(table: pd.DataFrame) -> dict[str, Any]:
    """Rows with the same text and the same article must have identical features, whatever
    their case id or label (e.g. duplicate system outputs; 6C duplicate degraded texts)."""
    bad, multi, groups = [], 0, defaultdict(list)
    for row in table.to_dict("records"):
        groups[(row["text_sha256"], row["source_sha256"])].append(row)
    for rows in groups.values():
        if len(rows) < 2:
            continue
        multi += 1
        first = rows[0]
        for other in rows[1:]:
            if any(not _same(_num(first[f]), _num(other[f])) for f in RUNTIME_QUALITY_ALLOWLIST):
                bad.append([first["case_id"], other["case_id"]])
    return _check(bad, groups_with_identical_text=multi)


def check_finite(table: pd.DataFrame) -> dict[str, Any]:
    num = table[RUNTIME_QUALITY_ALLOWLIST].apply(pd.to_numeric, errors="coerce")
    inf = [c for c in RUNTIME_QUALITY_ALLOWLIST if num[c].isin([float("inf"), float("-inf")]).any()]
    return _check(inf)


def check_label_not_encoded(table: pd.DataFrame, labels: pd.Series) -> dict[str, Any]:
    """Adversarial: no feature column may BE the label (equal to is_degraded or to a
    numeric code of the degradation type) on every row."""
    bad = []
    is_deg = (labels != "none").astype(float).to_numpy()
    codes = {t: i for i, t in enumerate(sorted(labels.unique()))}
    code = labels.map(codes).astype(float).to_numpy()
    for f in RUNTIME_QUALITY_ALLOWLIST:
        v = pd.to_numeric(table[f], errors="coerce").astype(float).to_numpy()
        if (v == is_deg).all() or (v == 1 - is_deg).all() or (v == code).all():
            bad.append(f)
    return _check(bad)


def check_unchanged(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    return {"ok": before == after, "status": "PASS" if before == after else "FAIL"}
