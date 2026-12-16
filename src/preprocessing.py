"""Generic, dataset-agnostic preprocessing utilities.

Dataset-specific conversion (raw files -> records) lives in each loader in
``src.data_loader``. This module only holds shared helpers, and enforces the
rule that raw data is never overwritten.
"""

from __future__ import annotations

import random
import re
import string
from pathlib import Path
from typing import Sequence, TypeVar

T = TypeVar("T")

_WHITESPACE_RE = re.compile(r"\s+")
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")


def normalize_whitespace(text: str) -> str:
    """Collapse runs of whitespace into single spaces and strip the ends."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def normalize_answer(text: str) -> str:
    """SQuAD-style normalisation: lowercase, drop punctuation and articles.

    This mirrors the normalisation used by the SQuAD/QASPER evaluation
    scripts. For reported QASPER results, use the official evaluator.
    """
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = _ARTICLES_RE.sub(" ", text)
    return normalize_whitespace(text)


def deterministic_sample(items: Sequence[T], n: int | None, seed: int) -> list[T]:
    """Return a reproducible random sample of ``n`` items (order-stable).

    * ``n is None`` or ``n >= len(items)`` returns all items in original order.
    * A local ``random.Random(seed)`` is used so global random state is untouched.
    * Selected items keep their original relative order, which makes samples
      easier to inspect and compare.
    """
    if n is None or n >= len(items):
        return list(items)
    if n < 0:
        raise ValueError("sample size must be non-negative")
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(items)), n))
    return [items[i] for i in indices]


def assert_not_raw_path(path: str | Path, raw_root: str | Path) -> None:
    """Raise if ``path`` lies inside the raw data directory.

    Call before writing any processed output so raw datasets stay unchanged.
    """
    path = Path(path).resolve()
    raw_root = Path(raw_root).resolve()
    if path == raw_root or raw_root in path.parents:
        raise PermissionError(
            f"Refusing to write inside the raw data directory: {path}. "
            "Save processed data under data/processed/ instead."
        )
