"""Baseline 2: interpretable logistic regression.

Pipeline (fitted on TRAINING data only)::

    SimpleImputer(median, add_indicator=True) -> StandardScaler -> LogisticRegression(class_weight="balanced")

* Columns with no observed value in training (e.g. token counts with the mock)
  or a constant value are dropped before fitting and reported (never imputed
  from nothing).
* ``C`` is chosen on VALIDATION by average precision (PR-AUC; ties -> smaller C,
  i.e. stronger regularisation). PR-AUC is threshold-independent and, unlike F1,
  not inflated by flagging everything when failures are the majority class.
* The decision threshold is then chosen on VALIDATION with
  ``metrics.select_threshold``. The pipeline passes the configured method
  (default ``precision_target``: highest recall among thresholds with validation
  precision >= target; documented fallback otherwise). The class default stays
  ``f1`` only for backward compatibility of the API.
* The model is NOT refitted on validation, so the threshold belongs to the model
  that is tested.
* The test split is only scored after all of this is fixed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.detection.features import audit_features
from src.detection.metrics import select_threshold


class InsufficientDataError(ValueError):
    pass


def make_pipeline(C: float, seed: int) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed)),
    ])


@dataclass
class LogRegDetector:
    detector: str
    features: list[str]
    seed: int = 42
    C_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
    used_features: list[str] = field(default_factory=list)
    dropped_features: dict[str, str] = field(default_factory=dict)
    C: float | None = None
    C_source: str = ""
    threshold_method: str = "f1"            # pipeline passes the configured method
    target_precision: float = 0.90
    threshold_fallback: str = "max_precision"
    threshold: float = 0.5
    threshold_source: str = "default"
    threshold_selection: dict[str, Any] = field(default_factory=dict)
    validation_ap_by_C: dict[str, float | None] = field(default_factory=dict)
    pipeline: Pipeline | None = None

    def _select_columns(self, train: pd.DataFrame) -> list[str]:
        audit_features(self.features, self.detector)  # leakage audit (raises)
        used = []
        for c in self.features:
            col = train[c]
            if col.notna().sum() == 0:
                self.dropped_features[c] = "no observed value in training data"
            elif col.dropna().nunique() <= 1 and col.isna().sum() == 0:
                self.dropped_features[c] = "constant in training data"
            else:
                used.append(c)
        if not used:
            raise InsufficientDataError("No usable feature in the training data")
        audit_features(used, self.detector)
        return used

    def fit(self, train: pd.DataFrame, y_train: np.ndarray, val: pd.DataFrame, y_val: np.ndarray) -> "LogRegDetector":
        if len(set(y_train)) < 2:
            raise InsufficientDataError("Training data has only one class")
        self.used_features = self._select_columns(train)
        Xtr, Xva = train[self.used_features], val[self.used_features]
        val_ok = len(set(y_val)) == 2
        best = None
        for C in self.C_grid:
            pipe = make_pipeline(C, self.seed).fit(Xtr, y_train)
            ap = float(average_precision_score(y_val, pipe.predict_proba(Xva)[:, 1])) if val_ok else None
            self.validation_ap_by_C[str(C)] = ap
            if val_ok and (best is None or ap > best[0]):
                best = (ap, C, pipe)
        if best is None:
            self.C, self.C_source = 1.0, "default (validation lacks a class)"
            self.pipeline = make_pipeline(1.0, self.seed).fit(Xtr, y_train)
        else:
            _, self.C, self.pipeline = best
            self.C_source = "validation_average_precision"
        self.threshold_selection = select_threshold(
            y_val, self.predict_proba(val) if len(val) else np.array([]), self.threshold_method,
            self.target_precision, self.threshold_fallback)
        if self.threshold_selection["threshold"] is not None:
            self.threshold = self.threshold_selection["threshold"]
            self.threshold_source = f"validation_{self.threshold_method}"
        else:
            self.threshold = 0.5
            self.threshold_source = f"default 0.5 ({self.threshold_selection.get('fallback_reason')})"
            self.threshold_selection["fallback_reason"] = (
                (self.threshold_selection.get("fallback_reason") or "") + "; default threshold 0.5 used").lstrip("; ")
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(df[self.used_features])[:, 1]

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df) >= self.threshold).astype(int)

    def coefficients(self) -> pd.DataFrame:
        names = self.pipeline.named_steps["impute"].get_feature_names_out(self.used_features)
        coef = self.pipeline.named_steps["clf"].coef_[0]
        df = pd.DataFrame({"feature": names, "coefficient_standardised": coef})
        df["abs"] = df["coefficient_standardised"].abs()
        return df.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)

    def describe(self) -> dict[str, Any]:
        return {"type": "logistic_regression", "detector": self.detector,
                "pipeline": "SimpleImputer(median, add_indicator) -> StandardScaler -> "
                            "LogisticRegression(class_weight='balanced', lbfgs)",
                "seed": self.seed, "C_grid": list(self.C_grid), "C": self.C, "C_source": self.C_source,
                "validation_ap_by_C": self.validation_ap_by_C, "threshold": self.threshold,
                "threshold_source": self.threshold_source, "threshold_selection": self.threshold_selection,
                "allowlist": self.features,
                "used_features": self.used_features, "dropped_features": self.dropped_features}
