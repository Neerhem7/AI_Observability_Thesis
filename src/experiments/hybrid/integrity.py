"""Integrity checks for hybrid telemetry, features and outputs (Milestone 7D).

Each check returns ``{"check", "ok", "detail"}``; none prints or stores a
credential value (only the NAME of an environment variable whose value was
found is reported).
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Iterable

from .features import hybrid_forbidden_reason
from .telemetry import DataOrigin, MixedOriginError, OperationalTelemetry, Provenance, assert_single_origin

HERE = Path(__file__).resolve().parent
FEATURE_MODULES = ("features.py", "telemetry.py", "instrumentation.py")
ANNOTATION_NAMES = {"annotation_schema", "Annotation", "AnnotatedSpan", "AdjudicatedLabel", "adjudicate",
                    "derive_targets", "Decision", "SpanCategory", "labels", "spans", "annotator_id"}
CREDENTIAL_PATTERNS = [re.compile(p) for p in (
    r"sk-[A-Za-z0-9_\-]{16,}", r"(?i)bearer\s+[A-Za-z0-9_\-\.]{16,}",
    r"(?i)(api[_-]?key|secret|access[_-]?token)\s*[\"']?\s*[:=]\s*[\"']?[A-Za-z0-9_\-]{12,}",
)]
SECRET_ENV_NAME = re.compile(r"(?i)(api_?key|secret|token|password)")


def _r(check: str, ok: bool, detail: Any = "") -> dict[str, Any]:
    return {"check": check, "ok": bool(ok), "detail": detail}


def check_single_origin(records: list[OperationalTelemetry | dict[str, Any]]) -> dict[str, Any]:
    try:
        origin = assert_single_origin(records)
        return _r("single_data_origin", True, None if origin is None else origin.value)
    except MixedOriginError as e:
        return _r("single_data_origin", False, str(e))


def check_simulated_marked(records: list[dict[str, Any]], run_id: str) -> dict[str, Any]:
    """Every mock record says simulated in three independent places."""
    bad = [r.get("request_id") for r in records
           if r.get("data_origin") != DataOrigin.SIMULATED.value or r.get("provider_is_mock") is not True
           or "_mock_" not in str(r.get("run_id"))]
    return _r("mock_records_marked_simulated", not bad and "_mock_" in run_id and bool(records),
              {"records": len(records), "unmarked": bad})


def check_no_invented_usage(records: list[OperationalTelemetry]) -> dict[str, Any]:
    """Token counts exist only when provider-reported (total may be derived from two reported counts);
    cost exists only for real records with provider-reported usage and a pricing source."""
    bad = []
    for t in records:
        for f in ("input_tokens", "output_tokens"):
            if getattr(t, f) is not None and t.provenance[f] != Provenance.PROVIDER_REPORTED:
                bad.append(f"{t.request_id}:{f}")
        if t.total_tokens is not None and t.provenance["total_tokens"] == Provenance.DERIVED and \
                not all(t.provenance[f] == Provenance.PROVIDER_REPORTED for f in ("input_tokens", "output_tokens")):
            bad.append(f"{t.request_id}:total_tokens")
        if t.cost is not None and (t.data_origin != DataOrigin.REAL or not t.pricing_source):
            bad.append(f"{t.request_id}:cost")
        if t.time_to_first_token_ms is not None or t.provider_processing_ms is not None:
            bad.append(f"{t.request_id}:unexposed timing field has a value")
    return _r("no_invented_usage_or_cost", not bad, bad)


def scan_for_credentials(paths: Iterable[Path], env: dict[str, str] | None = None) -> dict[str, Any]:
    env = dict(os.environ) if env is None else env
    secrets = {k: v for k, v in env.items() if SECRET_ENV_NAME.search(k) and v and len(v) >= 8}
    hits = []
    for p in paths:
        p = Path(p)
        files = [p] if p.is_file() else [q for q in sorted(p.rglob("*")) if q.is_file()]
        for f in files:
            try:
                text = f.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for pat in CREDENTIAL_PATTERNS:
                if pat.search(text):
                    hits.append(f"{f.name}: matches credential pattern")
            for name, value in secrets.items():
                if value in text:
                    hits.append(f"{f.name}: contains the value of ${name}")
    return _r("no_credentials_in_outputs", not hits, hits)


def check_feature_code_ignores_annotations(modules: Iterable[str] = FEATURE_MODULES, base: Path = HERE) -> dict[str, Any]:
    """AST scan: feature / telemetry code neither imports nor names annotation objects."""
    hits = []
    for m in modules:
        tree = ast.parse((Path(base) / m).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[-1] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [str(node.module).split(".")[-1]] + [a.name for a in node.names]
            elif isinstance(node, ast.Name):
                names = [node.id]
            elif isinstance(node, ast.Attribute):
                names = [node.attr]
            elif isinstance(node, ast.arg):
                names = [node.arg]
            hits += [f"{m}:{getattr(node, 'lineno', '?')}:{n}" for n in names if n in ANNOTATION_NAMES]
    return _r("feature_code_does_not_reference_annotations", not hits, hits)


def check_matrix_columns(columns: list[str]) -> dict[str, Any]:
    bad = {c: r for c in columns if (r := hybrid_forbidden_reason(c))}
    return _r("no_identifiers_or_annotations_in_matrix", not bad, bad)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_hashes(root: Path, exclude: Iterable[Path] = ()) -> dict[str, str]:
    root, exclude = Path(root), [Path(e).resolve() for e in exclude]
    if not root.exists():
        return {}
    out = {}
    for p in sorted(root.rglob("*")):
        rp = p.resolve()
        if p.is_file() and not any(rp == e or e in rp.parents for e in exclude):
            out[str(p.relative_to(root))] = sha256_file(p)
    return out


def check_unchanged(before: dict[str, str], after: dict[str, str], name: str) -> dict[str, Any]:
    changed = sorted(k for k in before if after.get(k) != before[k])
    added = sorted(set(after) - set(before))
    return _r(f"{name}_unchanged", not changed and not added, {"files": len(before), "changed": changed, "added": added})


def normalised(records: list[dict[str, Any]], volatile: Iterable[str] = ("run_id",)) -> str:
    """Canonical JSON of records without volatile fields, for reproducibility comparisons."""
    vol = set(volatile)
    clean = [{k: v for k, v in r.items() if k not in vol} for r in records]
    return hashlib.sha256(json.dumps(clean, sort_keys=True, default=str).encode("utf-8")).hexdigest()
