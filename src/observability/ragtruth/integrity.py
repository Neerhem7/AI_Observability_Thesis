"""Integrity and leakage audit for the RAGTruth runtime-quality signals (Milestone 7B).

Each check returns ``{"ok": bool, ...}`` and never modifies an input.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import hashlib
import inspect
import math
import random
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.observability.ragtruth import common, data2txt, extract, inputs, qa, summary
from src.observability.ragtruth.features import (
    ALL_FEATURES,
    ALL_TASKS,
    ANNOTATION_METADATA,
    OFFLINE_EVALUATION,
    PROVENANCE_COLUMNS,
    REGISTRY,
    TASK_ALLOWLISTS,
    LeakageError,
    audit_feature_columns,
)

MAX_EXAMPLES = 5
SIGNAL_MODULES = (common, data2txt, extract, inputs, qa, summary)
ALLOWED_IMPORTS = {"__future__", "copy", "dataclasses", "functools", "json", "math", "re", "typing",
                   "src.observability.summeval.signals", "src.observability.ragtruth.common",
                   "src.observability.ragtruth.inputs", "src.observability.ragtruth.qa",
                   "src.observability.ragtruth.summary", "src.observability.ragtruth.data2txt"}
# Annotation fields that signal code must never access by name (subscript / .get / getattr).
ANNOTATION_NAMES = {"labels", "original_labels", "spans", "quality", "meta", "implicit_true", "due_to_null",
                    "label_type", "derived_hallucination", "derived_hallucination_excluding_implicit_true",
                    "derived_official_baseline_eligible", "derived_label_status", "integrity_flags", "start", "end"}


def _check(violations: list[Any], **extra: Any) -> dict[str, Any]:
    return {"ok": not violations, "violations": len(violations), "examples": violations[:MAX_EXAMPLES], **extra}


def sha256_text(text: str | None) -> str | None:
    return None if text is None else hashlib.sha256(text.encode("utf-8")).hexdigest()


def _norm(v: Any) -> Any:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return float(v)


def same_values(a: dict[str, Any], b: dict[str, Any], cols: list[str]) -> list[str]:
    return [c for c in cols if _norm(a[c]) != _norm(b[c])]


# ---------------------------------------------------------------------------
def check_feature_columns(columns: list[str]) -> dict[str, Any]:
    bad = []
    if columns[:len(PROVENANCE_COLUMNS)] != PROVENANCE_COLUMNS:
        bad.append("provenance columns missing or out of order")
    feats = [c for c in columns if c not in PROVENANCE_COLUMNS]
    try:
        audit_feature_columns(feats)
    except LeakageError as e:
        bad.append(str(e))
    if set(PROVENANCE_COLUMNS) & set(ALL_FEATURES):
        bad.append("a provenance column is on an allowlist")
    leaked = [c for c in columns if REGISTRY.get(c) is not None
              and REGISTRY[c].category in (ANNOTATION_METADATA, OFFLINE_EVALUATION)]
    if leaked:
        bad.append(f"annotation/evaluation columns in the table: {leaked}")
    return _check(bad, feature_columns=len(feats), allowlisted=len(ALL_FEATURES))


def check_extractor_structure() -> dict[str, Any]:
    """The extractor accepts only a RuntimeInput with exactly the allowed fields, signal modules
    import nothing beyond the allowed set, and never access annotation fields by name."""
    bad = []
    params = list(inspect.signature(extract.extract_signals).parameters)
    if params != ["inp"]:
        bad.append(f"extract_signals parameters: {params}")
    fields = tuple(f.name for f in dataclasses.fields(inputs.RuntimeInput))
    if fields != inputs.RUNTIME_INPUT_FIELDS:
        bad.append(f"RuntimeInput fields: {fields}")
    imported, accessed = set(), set()
    for mod in SIGNAL_MODULES:
        tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module or "")
            elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
                accessed.add((mod.__name__, node.slice.value))
            elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
                fn = node.func
                name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
                if name in ("get", "getattr", "pop"):
                    accessed.add((mod.__name__, node.args[0].value))
                if name == "getattr" and len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
                    accessed.add((mod.__name__, node.args[1].value))
            elif isinstance(node, ast.Attribute) and node.attr in ANNOTATION_NAMES:
                accessed.add((mod.__name__, node.attr))
    extra = sorted(imported - ALLOWED_IMPORTS)
    if extra:
        bad.append(f"signal modules import {extra}")
    hits = sorted(f"{m}:{n}" for m, n in accessed if n in ANNOTATION_NAMES)
    if hits:
        bad.append(f"annotation field access: {hits}")
    return _check(bad, extractor_parameters=params, runtime_input_fields=list(fields), imports=sorted(imported))


def check_coverage(table: pd.DataFrame, responses: list[dict], expected_total: int | None,
                   manifest_count: int | None) -> dict[str, Any]:
    bad = []
    ids = table["response_id"].tolist()
    if len(ids) != len(set(ids)):
        bad.append("duplicate response_id rows")
    want = {r["response_id"] for r in responses}
    if set(ids) != want:
        bad.append({"missing": sorted(want - set(ids))[:5], "extra": sorted(set(ids) - want)[:5]})
    for name, n in (("expected_total", expected_total), ("7A manifest", manifest_count)):
        if n is not None and len(ids) != n:
            bad.append(f"{len(ids)} rows, {name} {n}")
    return _check(bad, rows=len(ids), processed_responses=len(responses), expected_total=expected_total)


def check_split(table: pd.DataFrame, responses: list[dict], sources: dict[str, dict]) -> dict[str, Any]:
    bad = []
    split = {r["response_id"]: r["split"] for r in responses}
    for r in table[["response_id", "source_id", "split"]].itertuples(index=False):
        if split[r.response_id] != r.split or sources[r.source_id].get("split") != r.split:
            bad.append(r.response_id)
    per_src = table.groupby("source_id")["split"].nunique()
    bad += [f"{s}: several splits" for s in per_src[per_src > 1].index]
    counts = table.groupby(["split", "task_type"]).size()
    return _check(bad, rows_by_split_task={f"{a}/{b}": int(v) for (a, b), v in counts.items()},
                  sources_by_split={k: int(v) for k, v in table.groupby("split")["source_id"].nunique().items()})


def check_provenance(table: pd.DataFrame, responses: list[dict], sources: dict[str, dict],
                     context_of: Callable[[dict], str | None]) -> dict[str, Any]:
    bad = []
    by_id = {r["response_id"]: r for r in responses}
    for row in table.to_dict("records"):
        r = by_id[row["response_id"]]
        src = sources[r["source_id"]]
        if row["response_sha256"] != sha256_text(r["response"]):
            bad.append({"response_id": row["response_id"], "problem": "response hash"})
        elif (None if pd.isna(row["context_sha256"]) else row["context_sha256"]) != sha256_text(context_of(src)):
            bad.append({"response_id": row["response_id"], "problem": "context hash"})
        elif (row["source_id"], row["task_type"], row["model"]) != (r["source_id"], r["task_type"], r["model"]):
            bad.append({"response_id": row["response_id"], "problem": "provenance mismatch"})
    return _check(bad, rows_checked=len(table))


def check_recompute(table: pd.DataFrame, rebuild: Callable[[], pd.DataFrame]) -> dict[str, Any]:
    again = rebuild()
    bad = []
    a, b = table.set_index("response_id"), again.set_index("response_id")
    for rid in a.index:
        diff = same_values(a.loc[rid], b.loc[rid], ALL_FEATURES)
        if diff:
            bad.append({"response_id": rid, "features": diff[:5]})
    return _check(bad, rows_recomputed=len(again))


def perturb_annotations(responses: list[dict], seed: int = 7) -> list[dict]:
    """Adversarial copy: every annotation-derived field changed, runtime inputs untouched."""
    rng = random.Random(seed)
    out = []
    for r in responses:
        p = copy.deepcopy(r)
        flip = not p.get("derived_hallucination")
        p["original_labels"] = [] if r.get("original_labels") else [
            {"start": 0, "end": 1, "text": r["response"][:1], "label_type": "Evident Conflict", "meta": "ADVERSARIAL",
             "due_to_null": True, "implicit_true": True}]
        p["spans"] = []
        p["quality"] = rng.choice(["good", "incorrect_refusal", "truncated"])
        p["derived_hallucination"] = flip
        p["derived_hallucination_excluding_implicit_true"] = flip
        p["derived_label_status"] = "ADVERSARIAL"
        p["derived_n_spans"] = rng.randint(0, 20)
        p["derived_n_distinct_spans"] = rng.randint(0, 20)
        p["derived_span_counts_by_label_type"] = {"Subtle Conflict": rng.randint(0, 9)}
        p["derived_official_baseline_eligible"] = not r.get("derived_official_baseline_eligible")
        p["integrity_flags"] = ["ADVERSARIAL"]
        out.append(p)
    return out


def check_annotation_invariance(table: pd.DataFrame, build: Callable[[list[dict]], pd.DataFrame],
                                responses: list[dict]) -> dict[str, Any]:
    """Rebuild the table from responses whose annotations were all changed: features must be identical."""
    perturbed = perturb_annotations(responses)
    changed = sum(1 for a, b in zip(responses, perturbed) if a.get("derived_hallucination") != b["derived_hallucination"])
    again = build(perturbed)
    bad = []
    a, b = table.set_index("response_id"), again.set_index("response_id")
    for rid in a.index:
        diff = same_values(a.loc[rid], b.loc[rid], ALL_FEATURES)
        if diff:
            bad.append({"response_id": rid, "features": diff[:5]})
    return _check(bad, rows_rebuilt=len(again), rows_with_flipped_label=changed)


def check_same_input_same_features(table: pd.DataFrame, prompt_sha: dict[str, str]) -> dict[str, Any]:
    key = (table["task_type"] + "|" + table["response_sha256"] + "|" + table["context_sha256"].fillna("")
           + "|" + table["source_id"].map(prompt_sha).fillna(""))
    bad, groups = [], 0
    for _, idx in table.groupby(key).groups.items():
        if len(idx) < 2:
            continue
        groups += 1
        rows = table.loc[idx].to_dict("records")
        for other in rows[1:]:
            if same_values(rows[0], other, ALL_FEATURES):
                bad.append([rows[0]["response_id"], other["response_id"]])
    return _check(bad, groups_with_identical_runtime_inputs=groups)


def check_missing_values(table: pd.DataFrame) -> dict[str, Any]:
    """Non-applicable task columns are null; no NaN/inf hides as a value; empty responses
    have null readability; context columns are null exactly when the context is missing."""
    bad = []
    for t in ALL_TASKS:
        sub = table[table["task_type"] == t]
        for other in ALL_TASKS:
            if other == t:
                continue
            nonnull = [f for f in TASK_ALLOWLISTS[other] if sub[f].notna().any()]
            if nonnull:
                bad.append(f"{t} rows have values in {other} columns {nonnull[:3]}")
    num = table[ALL_FEATURES].apply(pd.to_numeric, errors="coerce")
    inf = [c for c in ALL_FEATURES if num[c].isin([float("inf"), float("-inf")]).any()]
    if inf:
        bad.append(f"infinite values in {inf}")
    no_ctx = table["context_sha256"].isna()
    if (table.loc[no_ctx, "rq_context_word_count"].notna()).any():
        bad.append("context features present without a context")
    empty = table["rq_is_empty"] == 1
    if table.loc[empty, "rq_flesch_reading_ease"].notna().any():
        bad.append("readability computed for empty responses")
    return _check(bad, rows_without_context=int(no_ctx.sum()), empty_responses=int(empty.sum()))


def check_unchanged(before: Any, after: Any) -> dict[str, Any]:
    return {"ok": before == after, "status": "PASS" if before == after else "FAIL"}
