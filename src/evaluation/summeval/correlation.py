"""Correlations between automatic metrics and human ratings, with document-grouped CIs.

Levels of analysis
------------------
* **summary**: one point per summary, pooled over all documents (n ≤ 1,600). The
  16 summaries of one article are not independent: they share the source and
  the references. Confidence intervals therefore resample *documents* (all
  summaries of a sampled document come along), not summaries.
* **system**: one point per system (n = 16): the mean metric score vs the mean
  human aggregate over that system's summaries. Within each bootstrap
  replicate, the system means are recomputed on the resampled documents.
* **within_document**: the correlation over the 16 systems *within* each
  article, averaged over articles. This removes between-article variation.
  Articles where either variable is constant are left out (and counted). The
  CI resamples articles.

Missing values: pairwise complete cases. Each result records n (points), n_docs
and n_missing. A correlation with a constant input is undefined: it is
reported as None with a reason, never as 0.

Spearman uses average ranks for ties. Ties are common here: expert consistency
and fluency are mostly 5.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.stats import kendalltau, rankdata

METHODS = ("pearson", "spearman")


def _pearson(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 3:
        return None
    sx, sy = x.std(), y.std()
    if sx == 0 or sy == 0:
        return None
    return float(np.clip(((x - x.mean()) * (y - y.mean())).mean() / (sx * sy), -1.0, 1.0))


def _as_float(v: Any) -> np.ndarray:
    if isinstance(v, np.ndarray) and v.dtype.kind == "f":
        return v
    return np.asarray([np.nan if e is None else e for e in v], dtype=float)


def correlation(x: Sequence[float | None], y: Sequence[float | None], method: str) -> tuple[float | None, int, str | None]:
    """(r, n_used, reason_if_none) on pairwise complete cases."""
    x, y = _as_float(x), _as_float(y)
    m = ~(np.isnan(x) | np.isnan(y))
    x, y = x[m], y[m]
    n = int(m.sum())
    if n < 3:
        return None, n, "fewer than 3 complete pairs"
    if x.std() == 0 or y.std() == 0:
        return None, n, "constant input"
    if method == "pearson":
        return _pearson(x, y), n, None
    if method == "spearman":
        return _pearson(rankdata(x), rankdata(y)), n, None
    if method == "kendall":
        return float(kendalltau(x, y).statistic), n, None  # tau-b
    raise ValueError(f"Unknown correlation method {method!r}")


def _doc_index(groups: np.ndarray) -> list[np.ndarray]:
    _, inv = np.unique(groups, return_inverse=True)
    return [np.flatnonzero(inv == k) for k in range(inv.max() + 1)] if len(groups) else []


def _percentile_ci(vals: list[float], n_boot: int, min_share: float = 0.5) -> list[float] | None:
    if len(vals) < max(1, min_share * n_boot):
        return None
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def _system_means(x: np.ndarray, codes: np.ndarray, k: int, idx: np.ndarray) -> np.ndarray:
    """Mean of ``x`` per system code over rows ``idx`` (NaN for a system with no rows)."""
    cnt = np.bincount(codes[idx], minlength=k).astype(float)
    tot = np.bincount(codes[idx], weights=x[idx], minlength=k)
    with np.errstate(invalid="ignore", divide="ignore"):
        # Rounded so systems with mathematically equal means tie in Spearman ranks
        # (float summation order must not break ties).
        return np.round(np.where(cnt > 0, tot / cnt, np.nan), 10)


def correlate(
    x: Sequence[float | None], y: Sequence[float | None], docs: Sequence[str], systems: Sequence[str],
    level: str, method: str, n_boot: int = 1000, seed: int = 42,
) -> dict[str, Any]:
    """Point estimate + 95% percentile CI from a document-grouped bootstrap."""
    xa = np.asarray([np.nan if v is None else v for v in x], dtype=float)
    ya = np.asarray([np.nan if v is None else v for v in y], dtype=float)
    docs_a, sys_a = np.asarray(docs), np.asarray(systems)
    complete = ~(np.isnan(xa) | np.isnan(ya))
    out: dict[str, Any] = {
        "level": level, "method": method,
        "n_summaries_complete": int(complete.sum()), "n_missing_pairs": int((~complete).sum()),
        "n_docs": int(len(np.unique(docs_a[complete]))) if complete.any() else 0,
    }
    groups = _doc_index(docs_a)
    sys_keys, sys_codes = np.unique(sys_a, return_inverse=True)
    rng = np.random.default_rng(seed)

    per_doc: list[float | None] = []
    if level == "within_document":
        per_doc = [correlation(xa[sel], ya[sel], method)[0] for sel in groups]

    def stat(drawn: np.ndarray) -> tuple[float | None, int, str | None]:
        """Statistic over the drawn document positions (with multiplicity)."""
        if level == "within_document":
            # Per-document correlations do not change between replicates; a
            # replicate is the mean over the drawn documents.
            rs = [per_doc[k] for k in drawn if per_doc[k] is not None]
            if not rs:
                return None, 0, "no document with non-constant values"
            return float(np.mean(rs)), len(rs), None
        idx = np.concatenate([groups[k] for k in drawn]) if len(drawn) else np.arange(0)
        if level == "summary":
            return correlation(xa[idx], ya[idx], method)
        if level == "system":
            keep = idx[complete[idx]]
            mx = _system_means(xa, sys_codes, len(sys_keys), keep)
            my = _system_means(ya, sys_codes, len(sys_keys), keep)
            return correlation(mx, my, method)
        raise ValueError(f"Unknown level {level!r}")

    r, n, reason = stat(np.arange(len(groups)))
    out.update({"r": r, "n": n, "undefined_reason": reason})
    if level == "within_document":
        out["n_docs_undefined"] = sum(v is None for v in per_doc)
    if r is None or n_boot <= 0:
        out.update({"ci95": None, "n_boot": n_boot, "n_boot_valid": 0})
        return out
    vals = []
    for _ in range(n_boot):
        rb, _, _ = stat(rng.integers(0, len(groups), len(groups)))
        if rb is not None:
            vals.append(rb)
    out.update({"ci95": _percentile_ci(vals, n_boot), "n_boot": n_boot, "n_boot_valid": len(vals),
                "ci_method": "percentile bootstrap resampling source documents"})
    return out


def correlation_table(
    rows: list[dict[str, Any]], metrics: list[str], human_cols: list[str], levels: Sequence[str],
    methods: Sequence[str] = METHODS, n_boot: int = 1000, seed: int = 42, analysis: str = "primary",
) -> list[dict[str, Any]]:
    docs = [r["document_id"] for r in rows]
    systems = [r["system_id"] for r in rows]
    out = []
    for m in metrics:
        for h in human_cols:
            group, dim = h.split("_")[0], h.split("_")[1]
            for level in levels:
                for method in methods:
                    res = correlate([r.get(m) for r in rows], [r.get(h) for r in rows], docs, systems,
                                    level, method, n_boot, seed)
                    ci = res.get("ci95")
                    out.append({
                        "analysis": analysis, "metric": m, "human_group": group, "dimension": dim,
                        "human_aggregate": h, **res,
                        "ci_low": ci[0] if ci else None, "ci_high": ci[1] if ci else None,
                        "ci_excludes_zero": (ci[0] > 0 or ci[1] < 0) if ci else None,
                    })
    return out
