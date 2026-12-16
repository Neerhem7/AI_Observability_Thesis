"""Baseline 1: transparent rule-based detectors.

Rules read only runtime features of the detector's family (never labels):

operational
  O1 request_failed     ``o_request_success == 0``           (error / timeout)
  O2 retried            ``o_attempts > 1``
  O3 high_latency       ``o_latency_ms > fence``             fence = Q3 + k*IQR of latency
quality
  Q1 invalid_format     ``q_response_format_valid == 0``
  Q2 missing_answer     claims answerable but no answer
  Q3 unsupported_answer claims answerable but gives no evidence quote
  Q4 quote_not_in_context ``q_evidence_in_context_ratio < 1`` (a quote not found in the
                        supplied context; compares with the context, not gold evidence)
  Q5 long_answer        ``q_answer_length_words > fence``    fence = Q3 + k*IQR

Threshold selection (documented):
* Fences are Tukey upper fences computed on the TRAINING cases of the
  detector's sample WITHOUT labels (unsupervised); ``k`` is fixed in the config
  (default 3.0, the conventional "far out" fence), not tuned.
* The score is the number of fired rules. The only tuned setting is the
  minimum number of fired rules (1, 2, ...), chosen on VALIDATION with the same
  criterion as the LR threshold (``metrics.select_threshold``, restricted to the
  integer candidates 1..number of rules). The pipeline passes the configured
  method (default ``precision_target``); the class default stays ``f1`` (ties ->
  the larger minimum) for backward compatibility. The rules themselves are not
  changed: only the cut-off on the rule count is selected. The test split is not used.
* A rule never fires on a missing value (NaN comparisons are False).
The hybrid detector uses the union of both rule sets.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

OPERATIONAL_RULES = ("O1_request_failed", "O2_retried", "O3_high_latency")
QUALITY_RULES = ("Q1_invalid_format", "Q2_missing_answer", "Q3_unsupported_answer",
                 "Q4_quote_not_in_context", "Q5_long_answer")
RULES_BY_DETECTOR = {
    "quality_only": QUALITY_RULES,
    "operational_only": OPERATIONAL_RULES,
    "hybrid": QUALITY_RULES + OPERATIONAL_RULES,
}
RULE_INPUTS = {
    "O1_request_failed": ["o_request_success"], "O2_retried": ["o_attempts"],
    "O3_high_latency": ["o_latency_ms"], "Q1_invalid_format": ["q_response_format_valid"],
    "Q2_missing_answer": ["q_claim_answerable", "q_answer_present"],
    "Q3_unsupported_answer": ["q_claim_answerable", "q_evidence_present"],
    "Q4_quote_not_in_context": ["q_evidence_in_context_ratio"], "Q5_long_answer": ["q_answer_length_words"],
}


def tukey_upper_fence(values: pd.Series, k: float) -> float | None:
    v = values.dropna().astype(float)
    if v.empty:
        return None
    q1, q3 = np.percentile(v, [25, 75])
    return float(q3 + k * (q3 - q1))


@dataclass
class RuleDetector:
    detector: str
    fence_k: float = 3.0
    fences: dict[str, float | None] = field(default_factory=dict)
    min_rules: int = 1
    min_rules_source: str = "default"
    selection_method: str = "f1"            # pipeline passes the configured method
    target_precision: float = 0.90
    selection_fallback: str = "max_precision"
    threshold_selection: dict = field(default_factory=dict)

    @property
    def rules(self) -> tuple[str, ...]:
        return RULES_BY_DETECTOR[self.detector]

    @property
    def input_features(self) -> list[str]:
        return sorted({f for r in self.rules for f in RULE_INPUTS[r]})

    def fit(self, train: pd.DataFrame) -> "RuleDetector":
        """Label-free: only the fences are estimated, from training feature values."""
        if "O3_high_latency" in self.rules:
            self.fences["o_latency_ms"] = tukey_upper_fence(train["o_latency_ms"], self.fence_k)
        if "Q5_long_answer" in self.rules:
            self.fences["q_answer_length_words"] = tukey_upper_fence(train["q_answer_length_words"], self.fence_k)
        return self

    def fired(self, df: pd.DataFrame) -> pd.DataFrame:
        def gt(col: str, thr: float | None) -> pd.Series:
            return df[col].gt(thr).fillna(False) if thr is not None else pd.Series(False, index=df.index)

        out = {}
        for r in self.rules:
            if r == "O1_request_failed":
                out[r] = df["o_request_success"].eq(0)
            elif r == "O2_retried":
                out[r] = df["o_attempts"].gt(1)
            elif r == "O3_high_latency":
                out[r] = gt("o_latency_ms", self.fences.get("o_latency_ms"))
            elif r == "Q1_invalid_format":
                out[r] = df["q_response_format_valid"].eq(0)
            elif r == "Q2_missing_answer":
                out[r] = df["q_claim_answerable"].eq(1) & df["q_answer_present"].eq(0)
            elif r == "Q3_unsupported_answer":
                out[r] = df["q_claim_answerable"].eq(1) & df["q_evidence_present"].eq(0)
            elif r == "Q4_quote_not_in_context":
                out[r] = df["q_evidence_in_context_ratio"].lt(1.0)
            elif r == "Q5_long_answer":
                out[r] = gt("q_answer_length_words", self.fences.get("q_answer_length_words"))
        return pd.DataFrame(out, index=df.index).fillna(False).astype(bool)

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return self.fired(df).sum(axis=1).to_numpy(dtype=float)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.score(df) >= self.min_rules).astype(int)

    def select_min_rules(self, val: pd.DataFrame, y_val: np.ndarray) -> "RuleDetector":
        """Choose the minimum number of fired rules on VALIDATION only."""
        from src.detection.metrics import select_threshold
        self.threshold_selection = select_threshold(
            y_val, self.score(val) if len(val) else np.array([]), self.selection_method, self.target_precision,
            self.selection_fallback, candidates=list(range(1, len(self.rules) + 1)))
        t = self.threshold_selection["threshold"]
        if t is None:
            self.min_rules = 1
            self.min_rules_source = f"default ({self.threshold_selection.get('fallback_reason')})"
            self.threshold_selection["fallback_reason"] = (
                (self.threshold_selection.get("fallback_reason") or "") + "; default minimum 1 used").lstrip("; ")
        else:
            self.min_rules, self.min_rules_source = int(t), f"validation_{self.selection_method}"
        return self

    def describe(self) -> dict:
        return {"type": "rules", "detector": self.detector, "rules": list(self.rules),
                "rule_inputs": {r: RULE_INPUTS[r] for r in self.rules}, "fence_k": self.fence_k,
                "fences_from_train_unlabelled": self.fences, "min_rules": self.min_rules,
                "min_rules_source": self.min_rules_source, "threshold_selection": self.threshold_selection}
