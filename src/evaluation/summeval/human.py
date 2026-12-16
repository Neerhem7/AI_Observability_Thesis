"""Human-rating analysis. Expert and crowd ratings are always kept apart.

* Individual level: every rating as given (rating distributions, mean, median,
  SD, IQR).
* Derived views: per-summary aggregates (see ``data.human_aggregates``),
  per-system and per-document summaries of those aggregates.

Agreement: the data has no annotator identities, so annotator-level agreement
(e.g. Krippendorff's alpha with fixed raters, or annotator bias) cannot be
estimated. Only the within-summary dispersion of the ratings is reported, and
it is labelled as descriptive.
"""

from __future__ import annotations

import statistics
from collections import Counter
from typing import Any

import numpy as np

from src.evaluation.summeval.data import DIMENSIONS, GROUPS, annotations
from src.schemas import SummEvalSummaryRecord


def describe_ratings(values: list[int | None], scale=(1, 2, 3, 4, 5)) -> dict[str, Any]:
    present = [v for v in values if v is not None]
    out: dict[str, Any] = {"n": len(values), "n_missing": len(values) - len(present)}
    counts = Counter(present)
    for k in scale:
        out[f"count_{k}"] = counts.get(k, 0)
        out[f"pct_{k}"] = round(100 * counts.get(k, 0) / len(present), 2) if present else None
    if present:
        q1, q3 = np.percentile(present, [25, 75])
        out.update({
            "mean": round(statistics.fmean(present), 4), "median": float(statistics.median(present)),
            "sd": round(statistics.stdev(present), 4) if len(present) > 1 else None,
            "q1": float(q1), "q3": float(q3), "iqr": float(q3 - q1),
        })
    else:
        out.update({"mean": None, "median": None, "sd": None, "q1": None, "q3": None, "iqr": None})
    return out


def individual_rating_stats(records: list[SummEvalSummaryRecord], dimensions=DIMENSIONS,
                            by: str | None = None) -> list[dict[str, Any]]:
    """Stats of individual ratings per group x dimension (optionally per system or document)."""
    keyf = {None: lambda r: "all", "system": lambda r: r.system_id, "document": lambda r: r.document_id}[by]
    keys = sorted({keyf(r) for r in records}, key=lambda k: (len(k), k))
    rows = []
    for k in keys:
        subset = [r for r in records if keyf(r) == k]
        for g in GROUPS:
            for d in dimensions:
                vals = [a.ratings.get(d) for r in subset for a in annotations(r, g)]
                rows.append({(by or "scope"): k, "group": g, "dimension": d, "level": "individual_rating",
                             **describe_ratings(vals)})
    return rows


def aggregate_stats(table: list[dict[str, Any]], dimensions=DIMENSIONS) -> list[dict[str, Any]]:
    """Distribution of the per-summary mean (a derived view), per group x dimension."""
    rows = []
    for g in GROUPS:
        for d in dimensions:
            vals = [r[f"{g}_{d}_mean"] for r in table if r[f"{g}_{d}_mean"] is not None]
            arr = np.asarray(vals, dtype=float)
            rows.append({
                "group": g, "dimension": d, "level": "per_summary_mean", "n": len(vals),
                "mean": round(float(arr.mean()), 4) if len(arr) else None,
                "median": float(np.median(arr)) if len(arr) else None,
                "sd": round(float(arr.std(ddof=1)), 4) if len(arr) > 1 else None,
                "q1": float(np.percentile(arr, 25)) if len(arr) else None,
                "q3": float(np.percentile(arr, 75)) if len(arr) else None,
                "iqr": float(np.percentile(arr, 75) - np.percentile(arr, 25)) if len(arr) else None,
                "share_at_max_5": round(float((arr == 5).mean()), 4) if len(arr) else None,
                "share_at_or_above_4_5": round(float((arr >= 4.5).mean()), 4) if len(arr) else None,
            })
    return rows


def per_unit_table(table: list[dict[str, Any]], unit: str, extra: dict[str, dict[str, Any]] | None = None,
                   dimensions=DIMENSIONS) -> list[dict[str, Any]]:
    """Per-system or per-document means/SDs of the per-summary aggregates."""
    key = "system_id" if unit == "system" else "document_id"
    units = sorted({r[key] for r in table}, key=lambda k: (len(k), k))
    rows = []
    for u in units:
        sub = [r for r in table if r[key] == u]
        row: dict[str, Any] = {key: u, "n_summaries": len(sub)}
        for g in GROUPS:
            for d in dimensions:
                v = np.asarray([r[f"{g}_{d}_mean"] for r in sub if r[f"{g}_{d}_mean"] is not None], float)
                row[f"{g}_{d}_mean"] = round(float(v.mean()), 4) if len(v) else None
                row[f"{g}_{d}_sd"] = round(float(v.std(ddof=1)), 4) if len(v) > 1 else None
        row.update((extra or {}).get(u, {}))
        rows.append(row)
    return rows


def within_summary_dispersion(records: list[SummEvalSummaryRecord], dimensions=DIMENSIONS) -> list[dict[str, Any]]:
    """Descriptive spread of the ratings a summary received (NOT annotator agreement)."""
    rows = []
    for g in GROUPS:
        for d in dimensions:
            sds, ranges, same = [], [], 0
            for r in records:
                v = [a.ratings.get(d) for a in annotations(r, g) if a.ratings.get(d) is not None]
                if len(v) < 2:
                    continue
                sds.append(statistics.pstdev(v))
                ranges.append(max(v) - min(v))
                same += len(set(v)) == 1
            rows.append({
                "group": g, "dimension": d, "n_summaries": len(sds),
                "share_all_ratings_equal": round(same / len(sds), 4) if sds else None,
                "mean_within_summary_sd": round(statistics.fmean(sds), 4) if sds else None,
                "mean_range": round(statistics.fmean(ranges), 4) if ranges else None,
                "note": "descriptive dispersion; annotator identities are unavailable",
            })
    return rows


def expert_crowd_relation(table: list[dict[str, Any]], dimensions=DIMENSIONS) -> list[dict[str, Any]]:
    """Mean difference (crowd minus expert) between the per-summary means. Purely descriptive."""
    rows = []
    for d in dimensions:
        pairs = [(r[f"expert_{d}_mean"], r[f"crowd_{d}_mean"]) for r in table
                 if r[f"expert_{d}_mean"] is not None and r[f"crowd_{d}_mean"] is not None]
        e = np.asarray([p[0] for p in pairs]); c = np.asarray([p[1] for p in pairs])
        rows.append({"dimension": d, "n": len(pairs),
                     "mean_crowd_minus_expert": round(float((c - e).mean()), 4) if pairs else None})
    return rows


def duplicate_rating_consistency(table: list[dict[str, Any]], dimensions=DIMENSIONS) -> dict[str, Any]:
    """How the ratings of identical summaries (same article, different systems) compare."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for r in table:
        if r["duplicate_group"]:
            groups.setdefault(r["duplicate_group"], []).append(r)
    out: dict[str, Any] = {"duplicate_groups": len(groups),
                           "summaries_in_groups": sum(len(v) for v in groups.values())}
    for g in GROUPS:
        for d in dimensions:
            spreads = []
            for rows in groups.values():
                vals = [x[f"{g}_{d}_mean"] for x in rows if x[f"{g}_{d}_mean"] is not None]
                if len(vals) > 1:
                    spreads.append(max(vals) - min(vals))
            out[f"{g}_{d}"] = {
                "groups_with_identical_aggregate": sum(s == 0 for s in spreads),
                "mean_max_minus_min": round(statistics.fmean(spreads), 4) if spreads else None,
                "max_max_minus_min": max(spreads) if spreads else None,
            }
    return out
