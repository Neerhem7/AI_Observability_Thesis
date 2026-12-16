"""Descriptive analysis of the RAGTruth runtime-quality signals (offline only).

Statistics per task use that task's allowlist (common + task features). Correlations,
task/model identification risk and the label diagnostic use the TRAIN split only;
nothing here selects, drops or transforms features. Annotation labels are passed in
separately for the diagnostic and never enter the feature table.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.observability.ragtruth.features import ALL_TASKS, COMMON_ALLOWLIST, features_for_task
from src.observability.summeval.analysis import _auc, _stats, feature_correlations, grouped_distribution, redundancy_groups

__all__ = ["summary_statistics", "distributions", "correlations", "identification_risk", "label_diagnostics",
           "redundancy_groups"]


def summary_statistics(table: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {"rows": int(len(table)), "rows_by_task": table["task_type"].value_counts().to_dict(),
                           "rows_by_split": table["split"].value_counts().to_dict(), "by_task": {}}
    for t in ALL_TASKS:
        sub = table[table["task_type"] == t]
        feats = features_for_task(t)
        per = {f: _stats(sub[f]) for f in feats}
        out["by_task"][t] = {
            "rows": int(len(sub)),
            "features": per,
            "constant_features": [f for f, s in per.items() if s["n_unique"] <= 1],
            "features_with_missing_values": {f: s["missing_pct"] for f, s in per.items() if s["missing"]},
            "all_null_features": [f for f, s in per.items() if s["missing"] == s["n"]],
        }
    out["common_features_all_tasks"] = {f: _stats(table[f]) for f in COMMON_ALLOWLIST}
    return out


def distributions(table: pd.DataFrame, by: str) -> pd.DataFrame:
    """Per task: stats of that task's features grouped by ``by`` (split or model); plus, for
    ``by='task_type'``, the common features across tasks."""
    if by == "task_type":
        return grouped_distribution(table, COMMON_ALLOWLIST, table["task_type"], "task_type(common features)")
    parts = []
    for t in ALL_TASKS:
        sub = table[table["task_type"] == t]
        d = grouped_distribution(sub, features_for_task(t), sub[by], by)
        d.insert(0, "task_type", t)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def correlations(train: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, dict[str, list[list[str]]]]:
    parts, groups = [], {}
    for t in ALL_TASKS:
        sub = train[train["task_type"] == t]
        c = feature_correlations(sub, features_for_task(t), threshold)
        c.insert(0, "task_type", t)
        parts.append(c)
        groups[t] = redundancy_groups(c)
    return pd.concat(parts, ignore_index=True), groups


def _eta_squared_ranks(values: pd.Series, groups: pd.Series) -> float | None:
    """Share of rank variance explained by group membership (Kruskal-Wallis style effect size)."""
    m = values.notna() & groups.notna()
    v, g = values[m].astype(float), groups[m]
    if v.size < 10 or g.nunique() < 2 or v.nunique() < 2:
        return None
    r = v.rank()
    total = ((r - r.mean()) ** 2).sum()
    between = sum(len(rs) * (rs.mean() - r.mean()) ** 2 for _, rs in r.groupby(g))
    return float(between / total) if total else None


def identification_risk(train: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Train only: how much of each feature's (rank) variance is explained by task (common features)
    or by generator model (within each task). High values mean the feature partly identifies
    the task or the system rather than the reliability of a response."""
    rows = []
    for f in COMMON_ALLOWLIST:
        e = _eta_squared_ranks(pd.to_numeric(train[f], errors="coerce"), train["task_type"])
        rows.append({"analysis": "identifies_task_eta2_ranks_train", "task_type": "all", "feature_a": f,
                     "feature_b": "task_type", "n": int(train[f].notna().sum()), "eta2": e,
                     "identification_flag": bool(e is not None and e >= threshold)})
    for t in ALL_TASKS:
        sub = train[train["task_type"] == t]
        for f in features_for_task(t):
            e = _eta_squared_ranks(pd.to_numeric(sub[f], errors="coerce"), sub["model"])
            rows.append({"analysis": "identifies_model_eta2_ranks_train", "task_type": t, "feature_a": f,
                         "feature_b": "model", "n": int(sub[f].notna().sum()), "eta2": e,
                         "identification_flag": bool(e is not None and e >= threshold)})
    return pd.DataFrame(rows)


def label_diagnostics(train: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """OFFLINE diagnostic on TRAIN rows only: per task, AUC of each feature for the derived
    hallucination label (0.5 = no association), and missingness by label. Also, for QA, the
    refusal heuristics against the annotated quality == 'incorrect_refusal'. Not feature
    selection, not a detector; association is not evidence of hallucination detection."""
    lab = labels.set_index("response_id")
    rows = []
    for t in ALL_TASKS:
        sub = train[train["task_type"] == t]
        y = sub["response_id"].map(lab["derived_hallucination"])
        for f in features_for_task(t):
            v = pd.to_numeric(sub[f], errors="coerce").astype(float)
            pos, neg = v[y == True].dropna().to_numpy(), v[y == False].dropna().to_numpy()  # noqa: E712
            rows.append({"analysis": "offline_auc_vs_derived_hallucination_train", "task_type": t, "feature": f,
                         "n_positive": int(pos.size), "n_negative": int(neg.size), "auc": _auc(pos, neg),
                         "missing_rate_positive": float(v[y == True].isna().mean()) if (y == True).any() else None,  # noqa: E712
                         "missing_rate_negative": float(v[y == False].isna().mean()) if (y == False).any() else None})  # noqa: E712
    qa = train[train["task_type"] == "QA"]
    q = qa["response_id"].map(lab["quality"])
    for f in ("rq_qa_refusal_exact", "rq_qa_refusal_phrase"):
        v = pd.to_numeric(qa[f], errors="coerce")
        tab = pd.crosstab(v, q)
        rows.append({"analysis": "offline_refusal_heuristic_vs_quality_annotation_train", "task_type": "QA",
                     "feature": f, "contingency": {str(k): {str(c): int(n) for c, n in r.items()}
                                                   for k, r in tab.to_dict("index").items()}})
    return pd.DataFrame(rows)


def label_equals_feature(table: pd.DataFrame, labels: pd.DataFrame) -> list[str]:
    """Features whose values equal the derived label (or its complement) on every row of a task."""
    lab = labels.set_index("response_id")["derived_hallucination"]
    hits = []
    for t in ALL_TASKS:
        sub = table[table["task_type"] == t]
        y = sub["response_id"].map(lab).astype(float).to_numpy()
        for f in features_for_task(t):
            v = pd.to_numeric(sub[f], errors="coerce").astype(float).to_numpy()
            if np.array_equal(v, y) or np.array_equal(v, 1 - y):
                hits.append(f"{t}:{f}")
    return hits
