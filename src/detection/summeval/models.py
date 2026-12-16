"""Detectors for SummEval (Milestone 6E): baselines, transparent rules, logistic regression.

Fitting protocol (every model):
* ``fit(X_train, y_train, X_val, y_val)``: parameters and model choice from TRAIN,
  hyper-parameters and the decision threshold from VALIDATION
  (``src.detection.metrics.select_threshold``, reused from Milestone 5.1).
* Test data is only ever passed to ``score``/``predict`` after fitting.
* Inputs are restricted to the model's feature list (an allowlisted feature set).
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

from src.detection.metrics import select_threshold

from .featuresets import univariate_auc, validate_feature_set
from .data import CATEGORIES  # noqa: F401  (documentation)


@dataclass
class ThresholdCfg:
    method: str = "precision_target"
    target_precision: float = 0.90
    fallback: str = "max_precision"


def _select(y_val, s_val, cfg: ThresholdCfg, candidates=None) -> dict[str, Any]:
    sel = select_threshold(np.asarray(y_val), np.asarray(s_val, dtype=float), cfg.method, cfg.target_precision,
                           cfg.fallback, candidates=candidates)
    return sel


# ---------------------------------------------------------------------------
# Trivial baselines (no features)
# ---------------------------------------------------------------------------
@dataclass
class ConstantBaseline:
    """majority: predicts the TRAIN majority class; always_positive: predicts 1."""
    kind: str
    predicted_class: int | None = None

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        y = np.asarray(y_train)
        self.predicted_class = 1 if self.kind == "always_positive" else int(y.mean() >= 0.5)
        return self

    def score(self, X):  # constant score: AP = prevalence, ROC-AUC = 0.5
        return np.full(len(X), float(self.predicted_class))

    def predict(self, X):
        return np.full(len(X), self.predicted_class, dtype=int)

    def describe(self):
        return {"type": self.kind, "predicted_class": self.predicted_class, "features": [],
                "note": "constant score: AP equals the positive prevalence; ROC-AUC 0.5"}


@dataclass
class RandomBaseline:
    """Uniform random scores; predicts 1 with probability = TRAIN prevalence (seeded)."""
    seed: int = 42
    rate: float | None = None

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        self.rate = float(np.mean(y_train))
        return self

    def _u(self, X):
        # Deterministic per row content order: seed + number of rows; independent of labels.
        return np.random.default_rng(self.seed + len(X)).random(len(X))

    def score(self, X):
        return self._u(X)

    def predict(self, X):
        return (self._u(X) < self.rate).astype(int)

    def describe(self):
        return {"type": "random", "seed": self.seed, "positive_rate_from_train": self.rate, "features": [],
                "note": "expected AP = prevalence, expected ROC-AUC = 0.5"}


# ---------------------------------------------------------------------------
# R1: single-feature threshold rule
# ---------------------------------------------------------------------------
@dataclass
class SingleFeatureRule:
    """Flag a case if ONE feature is above (or below) a cut-off.

    The feature and its direction are chosen on TRAIN (largest |AUC - 0.5|; ties -> name);
    the cut-off on VALIDATION. Missing values never fire (they get the lowest score)."""
    features: list[str]
    threshold_cfg: ThresholdCfg = field(default_factory=ThresholdCfg)
    feature: str | None = None
    sign: float = 1.0
    train_auc: float | None = None
    fill: float = 0.0
    threshold: float | None = None
    threshold_selection: dict[str, Any] = field(default_factory=dict)

    # Feature-set validator (class attribute, not a dataclass field). Default: the SummEval 6D
    # allowlist. Other datasets (RAGTruth, Milestone 7C) override it in a subclass.
    validate_features = staticmethod(validate_feature_set)

    def fit(self, X_train, y_train, X_val, y_val):
        self.validate_features(self.features)
        y = pd.Series(np.asarray(y_train), index=X_train.index)
        best = None
        for f in sorted(self.features):
            a = univariate_auc(X_train[f], y)["auc"]
            if a is None:
                continue
            key = (abs(a - 0.5), f)
            if best is None or key[0] > best[0][0]:
                best = (key, f, a)
        if best is None:
            raise ValueError("no usable feature for the single-feature rule")
        _, self.feature, self.train_auc = best
        self.sign = 1.0 if self.train_auc >= 0.5 else -1.0
        oriented = self.sign * X_train[self.feature].astype(float)
        self.fill = float(oriented.min() - 1.0) if oriented.notna().any() else -1.0
        self.threshold_selection = _select(y_val, self.score(X_val), self.threshold_cfg)
        self.threshold = self.threshold_selection["threshold"]
        if self.threshold is None:
            self.threshold = float("inf")  # flags nothing; reason recorded in threshold_selection
        return self

    def score(self, X):
        return (self.sign * X[self.feature].astype(float)).fillna(self.fill).to_numpy()

    def predict(self, X):
        return (self.score(X) >= self.threshold).astype(int)

    def describe(self):
        op = ">=" if self.sign > 0 else "<="
        thr = None if self.threshold in (None, float("inf")) else self.sign * self.threshold
        return {"type": "single_feature_rule", "feature": self.feature, "train_auc": self.train_auc,
                "rule": f"flag if {self.feature} {op} {thr}" if thr is not None else "flags nothing",
                "direction": "higher_in_positive" if self.sign > 0 else "lower_in_positive",
                "threshold_selection": self.threshold_selection, "candidate_features": self.features}


# ---------------------------------------------------------------------------
# R2: a-priori rule set (count of fired rules)
# ---------------------------------------------------------------------------
# Each rule is a documented, interpretable anomaly written down BEFORE any detection result.
# Fences: Tukey fences on TRAIN feature values without labels (k fixed in config).
APRIORI_RULES: dict[str, dict[str, Any]] = {
    "repeated_sentence": {"input": "rq_repeated_sentence_count", "rule": ">= 1 repeated sentence"},
    "no_terminal_punctuation": {"input": "rq_ends_with_terminal_punctuation", "rule": "== 0 (output may be cut off)"},
    "novel_numbers": {"input": "rq_novel_number_ratio", "rule": "> 0 (a number absent from the source)"},
    "high_novel_content": {"input": "rq_novel_content_word_ratio", "rule": "> upper Tukey fence (train)"},
    "short_output": {"input": "rq_word_count", "rule": "< lower Tukey fence (train)"},
    "long_output": {"input": "rq_word_count", "rule": "> upper Tukey fence (train)"},
    "malformed_punctuation": {"input": "rq_unusual_punctuation_runs", "rule": ">= 1"},
    "unbalanced_brackets": {"input": "rq_unbalanced_brackets", "rule": ">= 1"},
    "near_empty": {"input": "rq_is_near_empty", "rule": "== 1"},
    "long_sentence": {"input": "rq_max_sentence_words", "rule": "> upper Tukey fence (train)"},
    "hard_to_read": {"input": "rq_flesch_reading_ease", "rule": "< lower Tukey fence (train)"},
}


def _fences(v: pd.Series, k: float) -> tuple[float | None, float | None]:
    v = v.dropna().astype(float)
    if v.empty:
        return None, None
    q1, q3 = np.percentile(v, [25, 75])
    return float(q1 - k * (q3 - q1)), float(q3 + k * (q3 - q1))


@dataclass
class AprioriRules:
    features: list[str]
    fence_k: float = 3.0
    threshold_cfg: ThresholdCfg = field(default_factory=ThresholdCfg)
    rules: list[str] = field(default_factory=list)
    fences: dict[str, list[float | None]] = field(default_factory=dict)
    min_rules: int | None = None
    threshold_selection: dict[str, Any] = field(default_factory=dict)

    # Feature-set validator (class attribute, not a dataclass field). Default: the SummEval 6D
    # allowlist. Other datasets (RAGTruth, Milestone 7C) override it in a subclass.
    validate_features = staticmethod(validate_feature_set)

    def fit(self, X_train, y_train, X_val, y_val):
        self.validate_features(self.features)
        self.rules = [r for r, spec in APRIORI_RULES.items() if spec["input"] in self.features]
        if not self.rules:
            raise ValueError("no a-priori rule has its input in this feature set")
        for r in self.rules:
            col = APRIORI_RULES[r]["input"]
            self.fences[col] = list(_fences(X_train[col], self.fence_k))  # unlabelled training values
        self.threshold_selection = _select(y_val, self.score(X_val), self.threshold_cfg,
                                           candidates=list(range(1, len(self.rules) + 1)))
        t = self.threshold_selection["threshold"]
        self.min_rules = int(t) if t is not None else len(self.rules) + 1
        return self

    def fired(self, X) -> pd.DataFrame:
        out = {}
        for r in self.rules:
            col = APRIORI_RULES[r]["input"]
            v = X[col].astype(float)
            lo, hi = self.fences.get(col, [None, None])
            if r == "repeated_sentence" or r in ("malformed_punctuation", "unbalanced_brackets"):
                f = v.ge(1)
            elif r == "no_terminal_punctuation":
                f = v.eq(0)
            elif r == "novel_numbers":
                f = v.gt(0)
            elif r == "near_empty":
                f = v.eq(1)
            elif r in ("high_novel_content", "long_output", "long_sentence"):
                f = v.gt(hi) if hi is not None else pd.Series(False, index=X.index)
            else:  # short_output, hard_to_read
                f = v.lt(lo) if lo is not None else pd.Series(False, index=X.index)
            out[r] = f.fillna(False)  # a rule never fires on a missing value
        return pd.DataFrame(out, index=X.index).astype(bool)

    def score(self, X):
        return self.fired(X).sum(axis=1).to_numpy(dtype=float)

    def predict(self, X):
        return (self.score(X) >= self.min_rules).astype(int)

    def describe(self):
        return {"type": "apriori_rules", "rules": {r: APRIORI_RULES[r] for r in self.rules},
                "fence_k": self.fence_k, "fences_from_train_unlabelled": self.fences, "min_rules": self.min_rules,
                "threshold_selection": self.threshold_selection}


# ---------------------------------------------------------------------------
# Logistic regression
# ---------------------------------------------------------------------------
def make_pipeline(C: float, class_weight, seed: int) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(C=C, class_weight=class_weight, max_iter=5000, random_state=seed)),
    ])


@dataclass
class LogReg:
    features: list[str]
    seed: int = 42
    C_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
    class_weights: tuple[Any, ...] = (None, "balanced")
    threshold_cfg: ThresholdCfg = field(default_factory=ThresholdCfg)
    used_features: list[str] = field(default_factory=list)
    dropped_features: dict[str, str] = field(default_factory=dict)
    C: float | None = None
    class_weight: Any = None
    validation_ap_grid: list[dict[str, Any]] = field(default_factory=list)
    threshold: float | None = None
    threshold_selection: dict[str, Any] = field(default_factory=dict)
    pipeline: Pipeline | None = None

    # Feature-set validator (class attribute, not a dataclass field). Default: the SummEval 6D
    # allowlist. Other datasets (RAGTruth, Milestone 7C) override it in a subclass.
    validate_features = staticmethod(validate_feature_set)

    def fit(self, X_train, y_train, X_val, y_val):
        self.validate_features(self.features)
        self.used_features = []
        for c in self.features:
            col = X_train[c]
            if col.notna().sum() == 0:
                self.dropped_features[c] = "no observed value in training data"
            elif col.dropna().nunique() <= 1 and col.isna().sum() == 0:
                self.dropped_features[c] = "constant in training data"
            else:
                self.used_features.append(c)
        Xtr, Xva = X_train[self.used_features], X_val[self.used_features]
        if len(set(np.asarray(y_train))) < 2:
            raise ValueError("training data has only one class")
        if len(set(np.asarray(y_val))) < 2:  # no validation-based selection possible: documented default
            self.C, self.class_weight = 1.0, None
            self.pipeline = make_pipeline(1.0, None, self.seed).fit(Xtr, y_train)
            self.validation_ap_grid.append({"note": "validation lacks a class; default C=1.0, unweighted"})
            self.threshold_selection = _select(y_val, self.score(X_val), self.threshold_cfg)
            self.threshold = 0.5
            self.threshold_selection["fallback_reason"] = "validation lacks a class; default threshold 0.5 used"
            return self
        best = None
        # Selection by validation AP; ties -> smaller C (stronger regularisation), then unweighted.
        for cw in self.class_weights:
            for C in self.C_grid:
                pipe = make_pipeline(C, cw, self.seed).fit(Xtr, y_train)
                ap = float(average_precision_score(y_val, pipe.predict_proba(Xva)[:, 1]))
                self.validation_ap_grid.append({"C": C, "class_weight": cw or "none", "validation_ap": ap})
                key = (round(ap, 12), -C, cw is None)
                if best is None or key > best[0]:
                    best = (key, C, cw, pipe)
        _, self.C, self.class_weight, self.pipeline = best
        self.threshold_selection = _select(y_val, self.score(X_val), self.threshold_cfg)
        self.threshold = self.threshold_selection["threshold"]
        if self.threshold is None:
            self.threshold = 0.5
            self.threshold_selection["fallback_reason"] = (
                (self.threshold_selection.get("fallback_reason") or "") + "; default threshold 0.5 used").lstrip("; ")
        return self

    def score(self, X):
        return self.pipeline.predict_proba(X[self.used_features])[:, 1]

    def predict(self, X):
        return (self.score(X) >= self.threshold).astype(int)

    def coefficients(self) -> pd.DataFrame:
        names = self.pipeline.named_steps["impute"].get_feature_names_out(self.used_features)
        coef = self.pipeline.named_steps["clf"].coef_[0]
        return pd.DataFrame({"term": names, "coefficient_standardised": coef})

    def describe(self):
        return {"type": "logistic_regression",
                "pipeline": "SimpleImputer(median, add_indicator) -> StandardScaler -> LogisticRegression(L2, lbfgs)",
                "fitted_on": "train", "C": self.C, "class_weight": self.class_weight or "none",
                "selection": "validation average precision over C x class_weight (ties: smaller C, unweighted)",
                "validation_ap_grid": self.validation_ap_grid, "threshold": self.threshold,
                "threshold_selection": self.threshold_selection, "allowlist": self.features,
                "used_features": self.used_features, "dropped_features": self.dropped_features}
