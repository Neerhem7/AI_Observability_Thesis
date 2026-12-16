"""Reproducible document-level splits for SummEval (utility for future work).

SummEval has no official split. A random *summary-level* split would put
summaries of the same article in different partitions, sharing the article and
references, which leaks information. This utility assigns whole documents
instead. The Milestone 6B correlation analysis does not use a split: it is
exploratory and runs over the full dataset.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def document_level_split(
    document_ids: list[str], fractions: Mapping[str, float], seed: int,
) -> dict[str, list[str]]:
    """Shuffle unique document ids with ``seed`` and cut them by ``fractions``.

    Deterministic for the same ids (order-independent) and seed. The last
    partition takes the rounding remainder.
    """
    if not fractions or any(f <= 0 for f in fractions.values()):
        raise ValueError("fractions must be positive")
    if abs(sum(fractions.values()) - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1, got {sum(fractions.values())}")
    ids = sorted(set(document_ids))
    order = np.random.default_rng(seed).permutation(len(ids))
    shuffled = [ids[i] for i in order]
    out: dict[str, list[str]] = {}
    start = 0
    names = list(fractions)
    for i, name in enumerate(names):
        end = len(ids) if i == len(names) - 1 else start + int(round(fractions[name] * len(ids)))
        out[name] = sorted(shuffled[start:end])
        start = end
    return out


def assign(records_doc_ids: list[str], split: Mapping[str, list[str]]) -> list[str]:
    """Partition name for each record, via its document id (all summaries of a document together)."""
    lookup = {d: name for name, docs in split.items() for d in docs}
    missing = sorted({d for d in records_doc_ids if d not in lookup})
    if missing:
        raise KeyError(f"{len(missing)} documents are not in the split, e.g. {missing[:3]}")
    return [lookup[d] for d in records_doc_ids]


def write_split(path: Path, split: Mapping[str, list[str]], seed: int, fractions: Mapping[str, float]) -> None:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing split file {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "unit": "document", "seed": seed, "fractions": dict(fractions),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "counts": {k: len(v) for k, v in split.items()}, "document_ids": dict(split),
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
