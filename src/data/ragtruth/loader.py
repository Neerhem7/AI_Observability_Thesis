"""Read-only, line-by-line access to the raw RAGTruth JSONL files.

Nothing is dropped silently: every line yields either a parsed object or an
error string, with its 1-based line number, so callers can record exclusions.
JSON objects with repeated keys are reported as malformed instead of letting
``json.loads`` silently keep the last value.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from src.data.ragtruth.download import RESPONSE_FILE, SOURCE_FILE, RAGTruthIntegrityError

Line = tuple[int, "dict[str, Any] | None", "str | None"]


class _DuplicateKeyError(ValueError):
    pass


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise _DuplicateKeyError(k)
        out[k] = v
    return out


def parse_line(line: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse one JSONL line -> ``(object, None)`` or ``(None, error)``."""
    if not line.strip():
        return None, "blank_line"
    try:
        row = json.loads(line, object_pairs_hook=_no_duplicate_keys)
    except _DuplicateKeyError as exc:
        return None, f"duplicate_json_key: {exc}"
    except json.JSONDecodeError as exc:
        return None, f"invalid_json: {exc.msg}"
    if not isinstance(row, dict):
        return None, "invalid_json: line is not a JSON object"
    return row, None


def iter_jsonl(path: Path) -> Iterator[Line]:
    """Yield ``(line_number, row, error)`` for every line, except a final trailing newline."""
    path = Path(path)
    if not path.exists():
        raise RAGTruthIntegrityError(f"Missing raw file {path}. Run: python -m src.data.ragtruth.pipeline download")
    with path.open(encoding="utf-8", newline="") as f:
        for i, line in enumerate(f, start=1):
            row, err = parse_line(line.rstrip("\n").rstrip("\r"))
            yield i, row, err


def read_lines(raw_dir: Path) -> tuple[list[Line], list[Line]]:
    """All lines of ``source_info.jsonl`` and ``response.jsonl`` (in that order)."""
    raw_dir = Path(raw_dir)
    return list(iter_jsonl(raw_dir / SOURCE_FILE)), list(iter_jsonl(raw_dir / RESPONSE_FILE))
