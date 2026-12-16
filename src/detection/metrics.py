"""Detection metrics.

* Precision is undefined (None) when nothing is predicted positive; recall is
  undefined when there are no positives; AP needs both classes. Undefined
  values are reported as None, never as invented numbers.
* ``adequate`` flags whether each class has at least ``min_per_class`` cases;
  below that, results are descriptive only and no confidence interval is given.
* Confidence intervals: bootstrap over ORIGINAL QUESTIONS (all variants of a
  question are resampled together), percentile 95 %.
* Per-category analysis of a binary detector: recall = share of that
  category's cases flagged; precision/F1 are computed on the subset
  {normal cases} U {that category} (category-vs-normal), so the false positives
  are the normal cases flagged.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve


def _prf(y: np.ndarray, pred: np.ndarray) -> tuple[float | None, float | None, float | None, dict[str, int]]:
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    if recall is None:
        f1 = None
    elif tp == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1, {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def f1_at(y: np.ndarray, pred: np.ndarray) -> float:
    f1 = _prf(y, pred)[2]
    return -1.0 if f1 is None else f1


def best_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """Threshold maximising F1 (ties -> the higher threshold)."""
    best = (-1.0, 0.5)
    for t in sorted(set(np.round(score, 12)), reverse=True):
        f1 = f1_at(y, (score >= t).astype(int))
        if f1 > best[0]:
            best = (f1, float(t))
    return best[1]


THRESHOLD_METHODS = ("precision_target", "f1")
THRESHOLD_FALLBACKS = ("max_precision", "f1")


def select_threshold(
    y: np.ndarray,
    score: np.ndarray,
    method: str = "precision_target",
    target_precision: float = 0.90,
    fallback: str = "max_precision",
    candidates: list[float] | None = None,
) -> dict[str, Any]:
    """Choose a decision threshold from VALIDATION labels and scores only.

    ``precision_target``: among candidate thresholds whose validation precision is
    >= ``target_precision``, take the one with the highest recall; ties -> higher
    precision, then the higher threshold. If no candidate reaches the target, the
    documented fallback is used:
      * ``max_precision`` (default): the candidate with the highest precision
        (ties -> higher recall, then higher threshold), i.e. as close to the
        target as the validation data allow;
      * ``f1``: the F1-maximising candidate.
    ``f1``: the F1-maximising candidate (ties -> higher threshold); kept as the
    legacy/secondary method.

    Candidates are the distinct validation scores (or ``candidates``, e.g. rule
    counts). A candidate that flags no validation case has undefined precision
    and is never chosen. Returns the threshold plus its validation precision,
    recall and F1, whether the target was achieved, and any fallback reason.
    """
    if method not in THRESHOLD_METHODS:
        raise ValueError(f"method must be one of {THRESHOLD_METHODS}")
    if fallback not in THRESHOLD_FALLBACKS:
        raise ValueError(f"fallback must be one of {THRESHOLD_FALLBACKS}")
    if not 0 < target_precision <= 1:
        raise ValueError("target_precision must be in (0, 1]")
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    info: dict[str, Any] = {
        "method": method,
        "target_precision": target_precision if method == "precision_target" else None,
        "fallback_method": fallback if method == "precision_target" else None,
        "selected_on": "validation",
        "validation_n": int(len(y)), "validation_positive": int(y.sum()),
        "threshold": None, "validation_precision": None, "validation_recall": None, "validation_f1": None,
        "target_achieved": None, "fallback_reason": None,
    }
    if len(set(y)) < 2:
        info["fallback_reason"] = "validation lacks a class; no threshold can be selected"
        return info
    cands = sorted(set(np.round(score, 12)) if candidates is None else set(candidates), reverse=True)
    all_rows = []
    for t in cands:
        p, r, f1, _ = _prf(y, (score >= t).astype(int))
        all_rows.append((float(t), p, r, f1))
    rows = [x for x in all_rows if x[1] is not None]  # flags at least one case

    def by_f1(rs):
        return max(rs, key=lambda x: (x[3], x[0]))

    if method == "f1":
        # Legacy semantics: every candidate competes (F1 = 0 if it flags nothing).
        info["n_candidates"] = len(all_rows)
        if not all_rows:
            info["fallback_reason"] = "no candidate thresholds"
            return info
        chosen = by_f1(all_rows)
    else:
        info["n_candidates"] = len(rows)
        if not rows:
            info["fallback_reason"] = "no candidate threshold flags any validation case"
            return info
        valid = [x for x in rows if x[1] >= target_precision - 1e-12]
        if valid:
            chosen = max(valid, key=lambda x: (x[2], x[1], x[0]))
            info["target_achieved"] = True
        else:
            info["target_achieved"] = False
            chosen = max(rows, key=lambda x: (x[1], x[2], x[0])) if fallback == "max_precision" else by_f1(rows)
            info["fallback_reason"] = (f"no threshold reaches validation precision >= {target_precision} "
                                       f"(highest achievable {max(x[1] for x in rows):.3f}); fallback: {fallback}")
    t, p, r, f1 = chosen
    info.update(threshold=t, validation_precision=p, validation_recall=r, validation_f1=f1)
    return info


def average_precision(y: np.ndarray, score: np.ndarray) -> float | None:
    y = np.asarray(y).astype(int)
    if len(set(y)) < 2:
        return None
    return float(average_precision_score(y, score))


def binary_metrics(y: np.ndarray, pred: np.ndarray, score: np.ndarray, min_per_class: int = 10) -> dict[str, Any]:
    y = np.asarray(y).astype(int)
    p, r, f1, cm = _prf(y, pred)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    return {
        "n": int(len(y)), "n_positive": n_pos, "n_negative": n_neg,
        "precision": p, "recall": r, "f1": f1, "average_precision": average_precision(y, score),
        "positive_rate_baseline": n_pos / len(y) if len(y) else None,  # AP of a random detector
        # F1 of the trivial detector that flags every case (precision = prevalence, recall = 1):
        # with many injected cases this is high, so F1 must be read against it.
        "all_positive_f1_baseline": (2 * n_pos / (n_pos + len(y))) if n_pos else None,
        "confusion_matrix": {**cm, "layout": "[[tn, fp], [fn, tp]]"},
        "adequate": n_pos >= min_per_class and n_neg >= min_per_class,
    }


def pr_curve(y: np.ndarray, score: np.ndarray) -> dict[str, list[float]] | None:
    if len(set(np.asarray(y).astype(int))) < 2:
        return None
    p, r, t = precision_recall_curve(y, score)
    return {"precision": p.tolist(), "recall": r.tolist(), "thresholds": t.tolist()}


def _group_indices(groups: np.ndarray) -> list[np.ndarray]:
    _, inverse = np.unique(groups, return_inverse=True)
    return [np.flatnonzero(inverse == g) for g in range(inverse.max() + 1)] if len(groups) else []


def grouped_bootstrap(
    y: np.ndarray, pred: np.ndarray, score: np.ndarray, groups: np.ndarray,
    n_boot: int = 1000, seed: int = 42,
) -> dict[str, Any]:
    """95 % percentile CIs for precision/recall/F1/AP, resampling original questions."""
    y, pred, score = map(np.asarray, (y, pred, score))
    idx = _group_indices(np.asarray(groups))
    rng = np.random.default_rng(seed)
    vals: dict[str, list[float]] = {"precision": [], "recall": [], "f1": [], "average_precision": []}
    skipped = 0
    for _ in range(n_boot):
        pick = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        yb = y[pick]
        if len(set(yb)) < 2:
            skipped += 1
            continue
        p, r, f1, _ = _prf(yb, pred[pick])
        for k, v in (("precision", p), ("recall", r), ("f1", f1),
                     ("average_precision", average_precision(yb, score[pick]))):
            if v is not None:
                vals[k].append(v)
    ci = {k: ([float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) >= 0.5 * n_boot else None)
          for k, v in vals.items()}
    return {"method": "percentile bootstrap over original questions", "n_boot": n_boot,
            "n_groups": len(idx), "skipped_single_class_resamples": skipped, "ci95": ci}


def paired_difference(
    y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, groups: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float | None] | None = None,
    n_boot: int = 1000, seed: int = 42, metric_name: str = "f1",
) -> dict[str, Any]:
    """metric(a) - metric(b) on the SAME cases, with a grouped paired bootstrap CI.

    ``pred_a``/``pred_b`` are predictions for F1 (default) or scores for a ranking
    metric such as ``average_precision`` (pass ``metric`` and ``metric_name``)."""
    metric = metric or (lambda yy, pp: _prf(yy, pp)[2])
    y, pred_a, pred_b = map(np.asarray, (y, pred_a, pred_b))
    a, b = metric(y, pred_a), metric(y, pred_b)
    observed = None if a is None or b is None else a - b
    idx = _group_indices(np.asarray(groups))
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        ma, mb = metric(y[pick], pred_a[pick]), metric(y[pick], pred_b[pick])
        if ma is not None and mb is not None:
            diffs.append(ma - mb)
    ci = [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))] if len(diffs) >= 0.5 * n_boot else None
    return {"metric": metric_name, "value_a": a, "value_b": b, "difference_a_minus_b": observed, "ci95": ci,
            "ci_excludes_zero": None if ci is None else bool(ci[0] > 0 or ci[1] < 0),
            "n_boot_used": len(diffs)}


def per_category(frame: pd.DataFrame, pred: np.ndarray, categories: list[str], min_per_class: int = 10) -> list[dict]:
    """Category-level analysis of a binary detector (see module docstring)."""
    frame = frame.assign(_pred=np.asarray(pred).astype(int))
    normal = frame[frame["failure_type"] == "none"]
    fp = int(normal["_pred"].sum())
    rows = []
    for cat in categories:
        part = frame[frame["failure_type"] == cat]
        if part.empty:
            rows.append({"failure_type": cat, "n": 0, "detected": None, "recall": None, "precision_vs_normal": None,
                         "f1_vs_normal": None, "note": "absent from this split"})
            continue
        tp = int(part["_pred"].sum())
        recall = tp / len(part)
        precision = tp / (tp + fp) if tp + fp else None
        f1 = (2 * precision * recall / (precision + recall)) if precision and recall else (0.0 if tp == 0 else None)
        rows.append({"failure_type": cat, "n": int(len(part)), "detected": tp, "recall": recall,
                     "precision_vs_normal": precision if len(normal) else None,
                     "f1_vs_normal": f1 if len(normal) else None,
                     "normal_cases": int(len(normal)), "normal_flagged": fp,
                     "adequate": len(part) >= min_per_class and len(normal) >= min_per_class})
    return rows
