"""Metrics and document-grouped bootstrap for SummEval detection (Milestone 6E).

Reuses ``src.detection.metrics`` (precision/recall/F1 with undefined -> None,
average precision, PR curves, paired grouped bootstrap). Adds specificity,
false-positive rate and ROC-AUC, and a bootstrap that resamples DOCUMENTS
(all summaries and variants of an article together).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from sklearn.metrics import roc_auc_score

from src.detection.metrics import _group_indices, _prf, average_precision, binary_metrics, paired_difference

METRICS = ("average_precision", "roc_auc", "precision", "recall", "f1", "specificity", "false_positive_rate")


def roc_auc(y, score) -> float | None:
    y = np.asarray(y).astype(int)
    if len(set(y)) < 2:
        return None
    return float(roc_auc_score(y, score))


def evaluate(y, pred, score, min_per_class: int = 10) -> dict[str, Any]:
    y, pred, score = np.asarray(y).astype(int), np.asarray(pred).astype(int), np.asarray(score, dtype=float)
    m = binary_metrics(y, pred, score, min_per_class)
    cm = m["confusion_matrix"]
    neg = cm["tn"] + cm["fp"]
    m["specificity"] = cm["tn"] / neg if neg else None
    m["false_positive_rate"] = cm["fp"] / neg if neg else None
    m["roc_auc"] = roc_auc(y, score)
    m["prevalence"] = m.pop("positive_rate_baseline")
    m["predicted_positive_rate"] = float(pred.mean()) if len(pred) else None
    return m


def _metric_values(y, pred, score) -> dict[str, float | None]:
    p, r, f1, cm = _prf(y, pred)
    neg = cm["tn"] + cm["fp"]
    return {"average_precision": average_precision(y, score), "roc_auc": roc_auc(y, score),
            "precision": p, "recall": r, "f1": f1,
            "specificity": cm["tn"] / neg if neg else None,
            "false_positive_rate": cm["fp"] / neg if neg else None}


def document_bootstrap(y, pred, score, documents, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    """95 % percentile CIs, resampling documents with replacement."""
    y, pred, score = np.asarray(y).astype(int), np.asarray(pred).astype(int), np.asarray(score, dtype=float)
    idx = _group_indices(np.asarray(documents))
    rng = np.random.default_rng(seed)
    vals: dict[str, list[float]] = {k: [] for k in METRICS}
    skipped = 0
    for _ in range(n_boot):
        pick = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        if len(set(y[pick])) < 2:
            skipped += 1
            continue
        for k, v in _metric_values(y[pick], pred[pick], score[pick]).items():
            if v is not None:
                vals[k].append(v)
    ci = {k: ([float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) >= 0.5 * n_boot else None)
          for k, v in vals.items()}
    return {"method": "percentile bootstrap over documents", "n_boot": n_boot, "n_documents": len(idx),
            "skipped_single_class_resamples": skipped, "ci95": ci}


def paired_ap_difference(y, score_a, score_b, documents, n_boot: int = 1000, seed: int = 42) -> dict[str, Any]:
    return paired_difference(y, score_a, score_b, documents, metric=average_precision, n_boot=n_boot, seed=seed,
                             metric_name="average_precision")


def paired_metric_difference(y, a, b, documents, metric: Callable, name: str, n_boot: int = 1000,
                             seed: int = 42) -> dict[str, Any]:
    return paired_difference(y, a, b, documents, metric=metric, n_boot=n_boot, seed=seed, metric_name=name)
