"""Detectors for RAGTruth (Milestone 7C).

Reused from Milestone 6E (``src.detection.summeval.models``), unchanged except for
the feature-set validator: ``ConstantBaseline``, ``RandomBaseline``,
``SingleFeatureRule`` (feature + direction on TRAIN, cut-off on VALIDATION) and
``LogReg`` (median imputation + missing indicators + scaling fitted on TRAIN;
C x class_weight by VALIDATION average precision; threshold on VALIDATION).

New: ``HallucinationRules``, a transparent count of a-priori rules about
unsupported content. The rules were written down from the RAGTruth taxonomy
(baseless information / conflicts with the context) before any detection result
was computed. NOTE: the train-only 7B label diagnostic had been seen, which
showed novel content words as the strongest single association. Cut-offs are
quantiles of UNLABELLED training values; the minimum number of fired rules is
chosen on VALIDATION.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from src.detection.summeval.models import (  # noqa: F401  (re-exported)
    ConstantBaseline,
    LogReg,
    RandomBaseline,
    SingleFeatureRule,
    ThresholdCfg,
    _select,
)

from .featuresets import validate_ragtruth_features


class RTSingleFeatureRule(SingleFeatureRule):
    validate_features = staticmethod(validate_ragtruth_features)


class RTLogReg(LogReg):
    validate_features = staticmethod(validate_ragtruth_features)


# name: (input feature, kind, rationale). kind: gt0 / ge1 / eq1 fixed; above_q / below_q = train quantile.
HALLUCINATION_RULES: dict[str, tuple[str, str, str]] = {
    "novel_numbers": ("rq_novel_number_ratio", "gt0", "a number in the response is absent from the context"),
    "high_novel_content": ("rq_novel_content_word_ratio", "above_q",
                           "unusually many content words absent from the context (baseless information)"),
    "low_bigram_overlap": ("rq_context_bigram_overlap", "below_q", "unusually little phrasing shared with the context"),
    "long_relative_to_context": ("rq_response_context_length_ratio", "above_q",
                                 "unusually long relative to the context (room for added content)"),
    "qa_low_passage_support": ("rq_qa_best_passage_content_overlap", "below_q",
                               "no single passage covers the answer's content words"),
    "qa_long_answer": ("rq_qa_response_question_length_ratio", "above_q", "unusually long answer for the question"),
    "sum_exceeds_word_limit": ("rq_sum_exceeds_word_limit", "eq1", "summary longer than the requested word limit"),
    "d2t_novel_numbers": ("rq_d2t_novel_number_count", "ge1", "a number absent from the structured data"),
    "d2t_null_attribute_mentioned": ("rq_d2t_null_attribute_mention_count", "ge1",
                                     "mentions an attribute whose source value is null"),
}


@dataclass
class HallucinationRules:
    features: list[str]
    quantile: float = 0.90
    threshold_cfg: ThresholdCfg = field(default_factory=ThresholdCfg)
    rules: list[str] = field(default_factory=list)
    cutoffs: dict[str, float | None] = field(default_factory=dict)
    min_rules: int | None = None
    threshold_selection: dict[str, Any] = field(default_factory=dict)

    def fit(self, X_train, y_train, X_val, y_val):
        validate_ragtruth_features(self.features)
        self.rules = [r for r, (col, _, _) in HALLUCINATION_RULES.items() if col in self.features]
        if not self.rules:
            raise ValueError("no hallucination rule has its input in this feature set")
        for r in self.rules:
            col, kind, _ = HALLUCINATION_RULES[r]
            v = X_train[col].dropna().astype(float)  # unlabelled training values
            if kind == "above_q":
                self.cutoffs[r] = float(np.quantile(v, self.quantile)) if len(v) else None
            elif kind == "below_q":
                self.cutoffs[r] = float(np.quantile(v, 1 - self.quantile)) if len(v) else None
            else:
                self.cutoffs[r] = None
        self.threshold_selection = _select(y_val, self.score(X_val), self.threshold_cfg,
                                           candidates=list(range(1, len(self.rules) + 1)))
        t = self.threshold_selection["threshold"]
        self.min_rules = int(t) if t is not None else len(self.rules) + 1
        return self

    def fired(self, X) -> pd.DataFrame:
        out = {}
        for r in self.rules:
            col, kind, _ = HALLUCINATION_RULES[r]
            v = X[col].astype(float)
            c = self.cutoffs.get(r)
            if kind == "gt0":
                f = v.gt(0)
            elif kind == "ge1":
                f = v.ge(1)
            elif kind == "eq1":
                f = v.eq(1)
            elif c is None:
                f = pd.Series(False, index=X.index)
            elif kind == "above_q":
                f = v.gt(c)
            else:
                f = v.lt(c)
            out[r] = f.fillna(False)  # a rule never fires on a missing value
        return pd.DataFrame(out, index=X.index).astype(bool)

    def score(self, X):
        return self.fired(X).sum(axis=1).to_numpy(dtype=float)

    def predict(self, X):
        return (self.score(X) >= self.min_rules).astype(int)

    def describe(self):
        return {"type": "hallucination_rules",
                "rules": {r: {"input": HALLUCINATION_RULES[r][0], "kind": HALLUCINATION_RULES[r][1],
                              "rationale": HALLUCINATION_RULES[r][2], "cutoff_from_unlabelled_train": self.cutoffs[r]}
                          for r in self.rules},
                "quantile": self.quantile, "min_rules": self.min_rules,
                "threshold_selection": self.threshold_selection}
