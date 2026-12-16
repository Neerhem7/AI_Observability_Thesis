"""Feature sets for SummEval detection (Milestone 6E).

* ``full``: the complete 6D runtime-quality allowlist.
* ``conservative``: per category, drop
  (a) features registered in 6D as mirroring that category's transformation
      (``FeatureSpec.mirrors_transformation``; fixed before any detection result), and
  (b) features whose TRAIN-only univariate AUC (category vs original, non-missing
      rows) is >= 0.90 or <= 0.10 (near-deterministic separation in either direction).
  The primary task (any degradation) drops the union over all categories,
  because its positive class contains every mechanism. One-vs-rest tasks use
  their category's set.

Only training rows and their injected types are passed to these functions, so
validation/test labels cannot influence the selection (checked by the audit).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from src.observability.summeval.features import REGISTRY, RUNTIME_QUALITY_ALLOWLIST, forbidden_reason

from .data import CATEGORIES, ORIGINAL, Task


class FeatureSetError(ValueError):
    pass


def univariate_auc(x: pd.Series, y: pd.Series) -> dict[str, Any]:
    """AUC of the raw feature value for y (non-missing rows). AUC < 0.5 means the
    feature is LOWER for positives (inverse direction), not uninformative."""
    v = pd.to_numeric(x, errors="coerce").astype(float)
    m = v.notna()
    pos, neg = v[m & (y == 1)].to_numpy(), v[m & (y == 0)].to_numpy()
    if pos.size == 0 or neg.size == 0:
        auc = None
    elif np.unique(np.concatenate([pos, neg])).size == 1:
        auc = 0.5
    else:
        auc = float(mannwhitneyu(pos, neg, alternative="two-sided").statistic / (pos.size * neg.size))
    return {"auc": auc, "oriented_auc": None if auc is None else max(auc, 1 - auc),
            "direction": None if auc is None else ("higher_in_positive" if auc > 0.5 else
                                                   "lower_in_positive" if auc < 0.5 else "none"),
            "n_used": int(m.sum()), "missing_rate": float(1 - m.mean()) if len(v) else None}


def validate_feature_set(features: list[str]) -> None:
    bad = [f for f in features if f not in RUNTIME_QUALITY_ALLOWLIST or forbidden_reason(f)]
    if bad or not features or len(set(features)) != len(features):
        raise FeatureSetError(f"invalid feature set (not allowlisted / forbidden / empty / duplicate): {bad}")


def category_exclusions(X_train: pd.DataFrame, dtype_train: pd.Series, category: str,
                        low: float = 0.10, high: float = 0.90) -> dict[str, list[str]]:
    reasons: dict[str, list[str]] = {}
    for f in RUNTIME_QUALITY_ALLOWLIST:
        if category in REGISTRY[f].mirrors_transformation:
            reasons.setdefault(f, []).append(f"a priori: 6D registry marks it as mirroring {category}")
    m = dtype_train.isin([ORIGINAL, category])
    y = (dtype_train[m] == category).astype(int)
    for f in RUNTIME_QUALITY_ALLOWLIST:
        a = univariate_auc(X_train.loc[m, f], y)["auc"]
        if a is not None and (a >= high or a <= low):
            reasons.setdefault(f, []).append(f"data: train AUC {a:.3f} ({category} vs original) "
                                             f"outside ({low}, {high})")
    return reasons


def build_feature_sets(X_train: pd.DataFrame, dtype_train: pd.Series, tasks: list[Task],
                       low: float = 0.10, high: float = 0.90) -> dict[str, Any]:
    """Returns {task: {"full": [...], "conservative": [...], "excluded": {feature: [reasons]}}}."""
    per_cat = {c: category_exclusions(X_train, dtype_train, c, low, high) for c in CATEGORIES}
    out = {}
    for t in tasks:
        if t.kind == "primary":
            excl: dict[str, list[str]] = {}
            for c, r in per_cat.items():
                for f, rs in r.items():
                    excl.setdefault(f, []).extend(rs)
            excl = {f: sorted(set(rs)) for f, rs in excl.items()}
        else:
            excl = per_cat[t.category]
        cons = [f for f in RUNTIME_QUALITY_ALLOWLIST if f not in excl]
        full = list(RUNTIME_QUALITY_ALLOWLIST)
        validate_feature_set(full)
        validate_feature_set(cons)
        out[t.name] = {"full": full, "conservative": cons, "excluded": excl}
    return out
