"""Tests for precision-constrained threshold selection (Milestone 5.1).

Reuses the synthetic three-split fault runs from ``test_detection`` (mock provider, no API key).
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest

import src.detection.metrics as metrics_mod
from src.detection.dataset import task_frame
from src.detection.features import DETECTOR_FEATURES, LeakageError
from src.detection.logreg import LogRegDetector
from src.detection.metrics import select_threshold
from src.detection.rules import RuleDetector
from src.detection.run_detection import (
    detection_settings,
    fit_and_evaluate,
    interpret_difference,
    run_detection,
)
from tests.test_detection import dataset, runs  # noqa: F401  (shared module fixtures)

#                 pos  pos  neg  pos  neg  neg
Y = np.array([1, 1, 0, 1, 0, 0])
S = np.array([0.95, 0.90, 0.80, 0.70, 0.40, 0.10])


# ---------------------------------------------------------------------------
# select_threshold
# ---------------------------------------------------------------------------
def test_threshold_meets_precision_target_and_maximises_recall():
    sel = select_threshold(Y, S, "precision_target", target_precision=0.75)
    # t=0.70 flags 4 cases (3 pos, 1 neg): precision 0.75, recall 1.0 -> highest recall meeting the target
    assert sel["threshold"] == 0.70 and sel["target_achieved"] is True
    assert sel["validation_precision"] == 0.75 and sel["validation_recall"] == 1.0
    strict = select_threshold(Y, S, "precision_target", target_precision=1.0)
    # only t=0.95 and t=0.90 reach precision 1.0; 0.90 has the higher recall (2/3)
    assert strict["threshold"] == 0.90 and strict["validation_recall"] == pytest.approx(2 / 3)


def test_equal_recall_is_broken_by_higher_precision():
    y = np.array([1, 1, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.1])
    # t=0.7 -> P 2/3, R 1 ; t=0.6 -> P 2/4, R 1 ; both meet target 0.5 with equal recall
    sel = select_threshold(y, s, "precision_target", target_precision=0.5)
    assert sel["threshold"] == 0.8  # t=0.8 also has R 1 and P 1.0: highest precision among equal recall
    y2 = np.array([1, 0, 1, 0, 0])
    s2 = np.array([0.9, 0.8, 0.7, 0.6, 0.1])
    sel2 = select_threshold(y2, s2, "precision_target", target_precision=0.5)
    # recall 1 at t=0.7 (P 2/3) and t=0.6 (P 2/4): tie on recall -> higher precision -> 0.7
    assert sel2["threshold"] == 0.7 and sel2["validation_precision"] == pytest.approx(2 / 3)


def test_unreachable_target_uses_documented_fallbacks():
    y = np.array([0, 1, 0, 1, 0, 1])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])  # best possible precision 0.5
    mp = select_threshold(y, s, "precision_target", target_precision=0.9, fallback="max_precision")
    assert mp["target_achieved"] is False and "no threshold reaches" in mp["fallback_reason"]
    assert mp["validation_precision"] == 0.5 and mp["validation_recall"] == 1.0  # ties on P -> higher recall
    f1 = select_threshold(y, s, "precision_target", target_precision=0.9, fallback="f1")
    assert f1["target_achieved"] is False and f1["fallback_method"] == "f1"
    single = select_threshold(np.array([1, 1]), np.array([0.2, 0.3]), "precision_target")
    assert single["threshold"] is None and "lacks a class" in single["fallback_reason"]


def test_invalid_selection_settings_are_rejected():
    with pytest.raises(ValueError):
        select_threshold(Y, S, "accuracy")
    with pytest.raises(ValueError):
        select_threshold(Y, S, "precision_target", target_precision=1.5)
    with pytest.raises(ValueError):
        select_threshold(Y, S, "precision_target", fallback="random")


def test_rule_candidates_are_integer_counts():
    sel = select_threshold(np.array([1, 0, 1, 0]), np.array([3.0, 1.0, 2.0, 0.0]), "precision_target",
                           target_precision=0.9, candidates=[1, 2, 3])
    assert sel["threshold"] == 2 and sel["target_achieved"]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def test_pipeline_default_is_precision_target_and_configurable(runs):
    cfg, _ = runs
    s = detection_settings(cfg)
    assert s["threshold_method"] == "precision_target" and s["target_precision"] == 0.90
    assert s["threshold_fallback"] == "max_precision" and s["rules_min_count_method"] == "precision_target"
    c2 = copy.deepcopy(cfg)
    c2["detection"]["threshold_selection"]["target_precision"] = 0.6
    assert detection_settings(c2)["target_precision"] == 0.6
    c2["detection"]["threshold_selection"]["target_precision"] = 0
    with pytest.raises(ValueError):
        detection_settings(c2)
    c3 = copy.deepcopy(cfg)
    c3["detection"]["threshold_selection"]["method"] = "accuracy"
    with pytest.raises(ValueError):
        detection_settings(c3)


def test_configured_target_reaches_the_models(dataset, runs):
    cfg, _ = runs
    c2 = copy.deepcopy(cfg)
    c2["detection"]["threshold_selection"]["target_precision"] = 0.6
    s = detection_settings(c2)
    tf = task_frame(dataset, "binary")
    for model in ("logreg", "rules"):
        r = fit_and_evaluate(tf, "binary", "hybrid", model, s)
        sel = r["model_metadata"]["threshold_selection"]
        assert sel["method"] == "precision_target" and sel["target_precision"] == 0.6


# ---------------------------------------------------------------------------
# Validation-only selection, no test-label access
# ---------------------------------------------------------------------------
def test_selection_only_sees_validation_labels(dataset, runs, monkeypatch):
    cfg, _ = runs
    s = detection_settings(cfg)
    tf = task_frame(dataset, "binary")
    val_y = tf[tf.split == "validation"]["y"].to_numpy()
    seen = []
    real = metrics_mod.select_threshold

    def spy(y, score, *a, **k):
        seen.append(np.asarray(y).copy())
        return real(y, score, *a, **k)

    monkeypatch.setattr(metrics_mod, "select_threshold", spy)
    monkeypatch.setattr("src.detection.logreg.select_threshold", spy)
    for model in ("logreg", "rules"):
        fit_and_evaluate(tf, "binary", "hybrid", model, s)
    assert len(seen) == 2
    for y in seen:
        assert len(y) == len(val_y) and np.array_equal(y, val_y)


@pytest.mark.parametrize("model", ["logreg", "rules"])
def test_test_labels_do_not_change_selected_thresholds(dataset, runs, model):
    cfg, _ = runs
    s = detection_settings(cfg)
    tf = task_frame(dataset, "binary")
    a = fit_and_evaluate(tf, "binary", "hybrid", model, s)
    flipped = tf.copy()
    t = flipped.split == "test"
    flipped.loc[t, "y"] = 1 - flipped.loc[t, "y"]
    flipped.loc[t, "failure_type"] = "none"
    b = fit_and_evaluate(flipped, "binary", "hybrid", model, s)
    key = "threshold" if model == "logreg" else "min_rules"
    assert a["model_metadata"][key] == b["model_metadata"][key]
    assert a["model_metadata"]["threshold_selection"] == b["model_metadata"]["threshold_selection"]


def test_rule_fences_and_min_count_ignore_test_data(dataset):
    tf = task_frame(dataset, "binary")
    tr, va = tf[tf.split == "train"], tf[tf.split == "validation"]
    d1 = RuleDetector("hybrid", selection_method="precision_target").fit(tr).select_min_rules(va, va.y.to_numpy())
    d2 = RuleDetector("hybrid", selection_method="precision_target").fit(tr.drop(columns=["y"]))
    d2.select_min_rules(va, va.y.to_numpy())
    assert d1.fences == d2.fences and d1.min_rules == d2.min_rules
    assert d1.min_rules_source in ("validation_precision_target",) or d1.min_rules_source.startswith("default")


# ---------------------------------------------------------------------------
# Metadata and outputs
# ---------------------------------------------------------------------------
def test_threshold_metadata_is_saved(runs):
    cfg, dirs = runs
    out, summary = run_detection(cfg, dirs)
    assert summary["leakage_audit_passed"]
    for model in ("logreg", "rules"):
        meta = json.loads((out / "binary" / "common" / "hybrid" / model / "model_metadata.json").read_text())
        sel = meta["model_metadata"]["threshold_selection"]
        for k in ("method", "target_precision", "threshold", "validation_precision", "validation_recall",
                  "validation_f1", "target_achieved", "fallback_reason", "selected_on"):
            assert k in sel, k
        assert sel["selected_on"] == "validation" and sel["method"] == "precision_target"
        if model == "logreg":
            assert meta["model_metadata"]["threshold"] == sel["threshold"]
            assert meta["model_metadata"]["C_source"] == "validation_average_precision"
        else:
            assert meta["model_metadata"]["min_rules"] == int(sel["threshold"])
    report = (out / "reports" / "detection_report.md").read_text()
    for section in ("## Ranking performance", "## Classification performance", "precision_target"):
        assert section in report
    paired = json.loads((out / "comparisons" / "paired_differences.json").read_text())
    assert {p["metric"] for p in paired} == {"average_precision", "f1"}
    assert {p["regime"] for p in paired} == {"common", "full"}


def test_compare_with_previous_run(runs):
    cfg, dirs = runs
    first, _ = run_detection(cfg, dirs)
    second, _ = run_detection(cfg, dirs, compare_with=first)
    comp = (second / "comparisons" / "previous_run_comparison.csv")
    assert comp.exists()
    import pandas as pd
    df = pd.read_csv(comp)
    assert {"prev_f1", "new_f1", "delta_f1", "prev_average_precision", "new_average_precision"} <= set(df.columns)
    lr = df[df.model == "logreg"].dropna(subset=["prev_average_precision"])
    assert np.allclose(lr["prev_average_precision"], lr["new_average_precision"])  # same data, same C criterion
    assert (first / "comparisons" / "comparison_table.csv").exists()  # earlier run untouched


# ---------------------------------------------------------------------------
# Interpretation and leakage remain enforced
# ---------------------------------------------------------------------------
def test_interpretation_requires_interval_and_baseline():
    base = {"status": "evaluated", "a": "hybrid", "b": "quality_only", "baseline_name": "random-ranking"}
    assert "includes zero" in interpret_difference({**base, "value_a": 0.9, "value_b": 0.8, "baseline": 0.7,
                                                    "ci95": [-0.01, 0.2]})
    assert "does not beat" in interpret_difference({**base, "value_a": 0.69, "value_b": 0.5, "baseline": 0.7,
                                                    "ci95": [0.1, 0.3]})
    assert "favours hybrid" in interpret_difference({**base, "value_a": 0.9, "value_b": 0.8, "baseline": 0.7,
                                                     "ci95": [0.05, 0.15]})
    assert "favours quality_only" in interpret_difference({**base, "value_a": 0.75, "value_b": 0.9,
                                                           "baseline": 0.7, "ci95": [-0.2, -0.1]})
    assert interpret_difference({"status": "insufficient test cases for an interval"}).startswith("not interpretable")


def test_leakage_audit_still_runs_under_precision_target(dataset):
    tf = task_frame(dataset, "binary")
    tr, va = tf[tf.split == "train"], tf[tf.split == "validation"]
    det = LogRegDetector("hybrid", DETECTOR_FEATURES["hybrid"] + ["failure_type"], threshold_method="precision_target")
    with pytest.raises(LeakageError):
        det.fit(tr, tr.y.to_numpy(), va, va.y.to_numpy())
