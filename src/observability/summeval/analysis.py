"""Descriptive feature analysis for the SummEval runtime quality signals (Milestone 6D).

Offline analysis only. Labels (degradation type) are joined here from the 6C
cases for grouping and diagnostics; they never enter the feature table. The
correlation and label-association diagnostics use the TRAIN split only, and
nothing here selects or drops features.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from src.observability.summeval.features import REGISTRY

STAT_COLS = ["n", "missing", "missing_pct", "mean", "std", "min", "p25", "median", "p75", "max", "n_unique"]


def _stats(s: pd.Series) -> dict[str, Any]:
    n = int(s.size)
    v = pd.to_numeric(s, errors="coerce").dropna().astype(float)
    out: dict[str, Any] = {"n": n, "missing": n - int(v.size),
                           "missing_pct": round(100.0 * (n - v.size) / n, 4) if n else None}
    if v.empty:
        out.update(dict.fromkeys(["mean", "std", "min", "p25", "median", "p75", "max"]), n_unique=0)
        return out
    q = np.percentile(v, [25, 50, 75])
    out.update({"mean": float(v.mean()), "std": float(v.std(ddof=0)), "min": float(v.min()), "p25": float(q[0]),
                "median": float(q[1]), "p75": float(q[2]), "max": float(v.max()), "n_unique": int(v.nunique())})
    return out


def summary_statistics(table: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    per = {f: _stats(table[f]) for f in features}
    constant = [f for f, s in per.items() if s["n_unique"] <= 1]
    return {
        "rows": int(len(table)),
        "features": per,
        "constant_features": constant,
        "features_with_missing_values": {f: s["missing_pct"] for f, s in per.items() if s["missing"]},
        "all_null_features": [f for f, s in per.items() if s["missing"] == s["n"]],
    }


def grouped_distribution(table: pd.DataFrame, features: list[str], by: pd.Series, grouping: str) -> pd.DataFrame:
    rows = []
    for g in sorted(by.dropna().unique()):
        sub = table[by == g]
        for f in features:
            rows.append({"grouping": grouping, "group": g, "feature": f, **_stats(sub[f])})
    return pd.DataFrame(rows, columns=["grouping", "group", "feature", *STAT_COLS])


def feature_correlations(train: pd.DataFrame, features: list[str], threshold: float) -> pd.DataFrame:
    """Pairwise Spearman and Pearson on train rows where both values exist."""
    num = train[features].apply(pd.to_numeric, errors="coerce").astype(float)
    sp = num.corr(method="spearman", min_periods=30)
    pe = num.corr(method="pearson", min_periods=30)
    rows = []
    for i, a in enumerate(features):
        for b in features[i + 1:]:
            n = int((num[a].notna() & num[b].notna()).sum())
            rs, rp = sp.loc[a, b], pe.loc[a, b]
            rs = None if pd.isna(rs) else float(rs)
            rp = None if pd.isna(rp) else float(rp)
            rows.append({"analysis": "feature_pair_correlation_train", "feature_a": a, "feature_b": b, "n": n,
                         "spearman": rs, "pearson": rp,
                         "redundant_flag": bool(rs is not None and abs(rs) >= threshold)})
    return pd.DataFrame(rows)


def _auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    if pos.size == 0 or neg.size == 0:
        return None
    if np.unique(np.concatenate([pos, neg])).size == 1:
        return 0.5
    u = mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (pos.size * neg.size))


def label_association(train: pd.DataFrame, features: list[str], label: pd.Series, margin: float) -> pd.DataFrame:
    """Train-only diagnostic: how strongly each feature separates each degradation type from
    the originals (AUC; 0.5 = none). Also the missing rate per group, because missingness can
    itself reveal a transformation. For leakage/circularity screening, NOT feature selection."""
    rows = []
    orig_mask = label == "none"
    for t in sorted(x for x in label.unique() if x != "none"):
        comps = [(t, label == t)]
        for comp, pos_mask in comps:
            for f in features:
                v = pd.to_numeric(train[f], errors="coerce").astype(float)
                pos, neg = v[pos_mask].dropna().to_numpy(), v[orig_mask].dropna().to_numpy()
                auc = _auc(pos, neg)
                miss_p = float(v[pos_mask].isna().mean()) if pos_mask.any() else None
                miss_n = float(v[orig_mask].isna().mean()) if orig_mask.any() else None
                mirrors = comp in REGISTRY[f].mirrors_transformation
                rows.append({
                    "analysis": "feature_vs_injected_type_auc_train", "feature_a": f, "feature_b": f"{comp}_vs_original",
                    "n": int(pos.size + neg.size), "auc": auc,
                    "missing_rate_degraded": miss_p, "missing_rate_original": miss_n,
                    "mirrors_transformation_a_priori": mirrors,
                    "near_deterministic_flag": bool(auc is not None and abs(auc - 0.5) >= margin),
                    "missingness_gap_flag": bool(miss_p is not None and miss_n is not None
                                                 and abs(miss_p - miss_n) >= 0.2),
                })
    # any degradation vs original
    deg = label != "none"
    for f in features:
        v = pd.to_numeric(train[f], errors="coerce").astype(float)
        auc = _auc(v[deg].dropna().to_numpy(), v[orig_mask].dropna().to_numpy())
        rows.append({"analysis": "feature_vs_injected_type_auc_train", "feature_a": f,
                     "feature_b": "any_degradation_vs_original", "n": int(v.notna().sum()), "auc": auc,
                     "missing_rate_degraded": float(v[deg].isna().mean()),
                     "missing_rate_original": float(v[orig_mask].isna().mean()),
                     "mirrors_transformation_a_priori": bool(REGISTRY[f].mirrors_transformation),
                     "near_deterministic_flag": bool(auc is not None and abs(auc - 0.5) >= margin),
                     "missingness_gap_flag": False})
    return pd.DataFrame(rows)


def redundancy_groups(corr: pd.DataFrame) -> list[list[str]]:
    """Connected components of the |spearman| >= threshold graph (train)."""
    adj: dict[str, set[str]] = {}
    for r in corr[corr["redundant_flag"]].itertuples():
        adj.setdefault(r.feature_a, set()).add(r.feature_b)
        adj.setdefault(r.feature_b, set()).add(r.feature_a)
    seen, groups = set(), []
    for start in sorted(adj):
        if start in seen:
            continue
        stack, comp = [start], []
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            comp.append(x)
            stack.extend(adj[x] - seen)
        groups.append(sorted(comp))
    return groups
