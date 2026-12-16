"""Tests for the comparative failure detection framework (src/detection).

Synthetic data only; fault runs are produced with the mock provider (no API key).
"""

from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import pytest

from src.config import get_dataset_config
from src.detection.dataset import (
    DetectionInputError,
    build_dataset,
    eligible,
    operational_features,
    quality_features,
    task_frame,
)
from src.detection.features import (
    DETECTOR_FEATURES,
    OPERATIONAL_FEATURES,
    QUALITY_FEATURES,
    REGISTRY,
    LeakageError,
    audit_allowlists,
    audit_features,
)
from src.detection.logreg import InsufficientDataError, LogRegDetector
from src.detection.metrics import best_threshold, binary_metrics, grouped_bootstrap, per_category
from src.detection.rules import RuleDetector
from src.detection.run_detection import (
    fit_and_evaluate,
    detection_settings,
    find_fault_runs,
    paired_differences,
    run_detection,
)
from src.faults.run_faults import fault_settings_from_config, run_fault_experiment
from src.llm.mock_provider import MockProvider
from src.schemas import QasperAnswer, QasperPaper, QasperRecord, QasperSection

NO_SLEEP = lambda _s: None  # noqa: E731
SPLITS = ("train", "validation", "test")


# ---------------------------------------------------------------------------
# Synthetic fault runs (one per split, disjoint papers/questions)
# ---------------------------------------------------------------------------
def _paper(pid, split):
    return QasperPaper(paper_id=pid, split=split, title=f"T {pid}", abstract=f"A {pid}.", full_text=[
        QasperSection(section_name="Intro", paragraphs=[f"{pid} uses a BiLSTM encoder.", f"{pid} intro two."]),
        QasperSection(section_name="Method", paragraphs=[f"{pid} method one.", f"{pid} method two."]),
    ])


def _question(qid, pid, split):
    ans = QasperAnswer(annotation_id=f"{qid}a", answer_type="extractive", answer_text="BiLSTM",
                       extractive_spans=["BiLSTM"], evidence=[f"{pid} uses a BiLSTM encoder."])
    return QasperRecord(sample_id=qid, split=split, paper_id=pid, question_id=qid,
                        question=f"Which encoder does {pid} use ({qid})?", answers=[ans])


@pytest.fixture(scope="module")
def runs(tmp_path_factory, project_config):
    import copy
    tmp = tmp_path_factory.mktemp("det")
    cfg = copy.deepcopy(project_config)
    for name, ds in cfg["datasets"].items():
        ds["raw_dir"] = str(tmp / "raw" / name)
        ds["processed_dir"] = str(tmp / "processed" / name)
    cfg["outputs"] = {k: str(tmp / v) for k, v in cfg["outputs"].items()}
    cfg["observability"]["logging"]["log_to_file"] = False
    cfg["model"]["pricing"] = {"currency": "USD", "applies_to_model": None, "input_per_1k_tokens": None,
                               "output_per_1k_tokens": None, "source": None}
    cfg["fault_injection"]["operational"]["latency_anomaly"].update(added_latency_seconds=0.02, max_cases=3)
    cfg["fault_injection"]["operational"]["execution_error"].update(max_cases=3)
    cfg["detection"]["bootstrap"]["n_boot"] = 200
    out = get_dataset_config(cfg, "qasper")["processed_dir"] / "pilot"
    out.mkdir(parents=True)
    for split in SPLITS:
        papers = [_paper(f"{split}{i}", split) for i in range(4)]
        qs = [_question(f"{split}q{i}{j}", p.paper_id, split) for i, p in enumerate(papers) for j in range(3)]
        (out / f"qasper_{split}_papers.jsonl").write_text("".join(json.dumps(p.model_dump(mode="json")) + "\n" for p in papers))
        (out / f"qasper_{split}_questions.jsonl").write_text(
            "".join(json.dumps(q.model_dump(mode="json", exclude={"full_text", "figures_and_tables"})) + "\n" for q in qs))
    dirs = {}
    for split in SPLITS:
        s = fault_settings_from_config(cfg, split=split, pilot=True, provider="mock")
        dirs[split], _ = run_fault_experiment(cfg, s, provider=MockProvider(), sleep=NO_SLEEP)
    return cfg, dirs


@pytest.fixture(scope="module")
def dataset(runs):
    _, dirs = runs
    df, _ = build_dataset(dirs)
    return df


# ---------------------------------------------------------------------------
# Allowlists and leakage
# ---------------------------------------------------------------------------
def test_allowlists_are_runtime_and_family_pure():
    audit_allowlists()
    assert set(QUALITY_FEATURES).isdisjoint(OPERATIONAL_FEATURES)
    assert DETECTOR_FEATURES["hybrid"] == QUALITY_FEATURES + OPERATIONAL_FEATURES
    for det, cols in DETECTOR_FEATURES.items():
        for c in cols:
            assert REGISTRY[c].availability == "runtime"
    assert all(REGISTRY[c].family == "quality" for c in DETECTOR_FEATURES["quality_only"])
    assert all(REGISTRY[c].family == "operational" for c in DETECTOR_FEATURES["operational_only"])


@pytest.mark.parametrize("col", [
    "failure_type", "failure_category", "is_injected", "ground_truth_failure_label", "injection_method",
    "injected_content", "injection_metadata", "eval_answer_f1", "eval_evidence_f1", "eval_answer_exact_match",
    "eval_reference_evidence_available", "eval_gold_evidence_items_in_context", "removed_evidence_passages",
    "injected_irrelevant_passages", "response_origin", "measured_on", "experiment_case_id",
    "original_question_id", "error_message", "ctx_context_length", "some_unregistered_column",
])
def test_leakage_audit_rejects_forbidden_columns(col):
    for det in DETECTOR_FEATURES:
        with pytest.raises(LeakageError):
            audit_features([col], det)


def test_family_mixing_is_rejected():
    with pytest.raises(LeakageError, match="family"):
        audit_features(["o_latency_ms"], "quality_only")
    with pytest.raises(LeakageError, match="family"):
        audit_features(["q_answer_length"], "operational_only")


def test_logreg_refuses_a_leaky_allowlist(dataset):
    tf = task_frame(dataset, "binary")
    tr, va = tf[tf.split == "train"], tf[tf.split == "validation"]
    det = LogRegDetector("hybrid", DETECTOR_FEATURES["hybrid"] + ["eval_answer_f1"])
    with pytest.raises(LeakageError):
        det.fit(tr, tr["y"].to_numpy(), va, va["y"].to_numpy())


def test_dataset_label_columns_never_enter_a_trained_model(runs):
    cfg, dirs = runs
    out, summary = run_detection(cfg, dirs)
    assert summary["leakage_audit_passed"]
    audit = json.loads((out / "leakage_audit.json").read_text())
    assert audit["features_used_by_evaluated_models_that_are_not_runtime_features"] == []
    for meta in out.rglob("model_metadata.json"):
        m = json.loads(meta.read_text())
        for f in m.get("features_used") or []:
            assert REGISTRY[f].availability == "runtime"


# ---------------------------------------------------------------------------
# Features and missing values
# ---------------------------------------------------------------------------
def test_features_keep_missing_values_missing(runs):
    from src.schemas import QAExperimentRecord
    _, dirs = runs
    recs = [QAExperimentRecord.model_validate(json.loads(l))
            for l in (dirs["train"] / "qa_records.jsonl").read_text().splitlines()]
    no_resp = next(r for r in recs if r.quality_signals is None)
    assert all(np.isnan(v) for v in quality_features(no_resp).values())
    ops = operational_features(recs[0])
    assert np.isnan(ops["o_input_tokens"]) and np.isnan(ops["o_estimated_cost"])  # mock: never invented
    assert sum(ops[f"o_status_{s}"] for s in ("success", "error", "timeout", "invalid_output")) == 1


def test_logreg_handles_missing_values_and_drops_unobserved(dataset):
    tf = task_frame(dataset, "binary")
    tr, va, te = (tf[tf.split == s] for s in SPLITS)
    det = LogRegDetector("hybrid", DETECTOR_FEATURES["hybrid"], seed=1).fit(tr, tr["y"].to_numpy(), va, va["y"].to_numpy())
    for c in ("o_input_tokens", "o_output_tokens", "o_total_tokens", "o_estimated_cost"):
        assert det.dropped_features[c] == "no observed value in training data"
    assert tr[det.used_features].isna().any().any()  # quality NaN for no-response cases are imputed
    p = det.predict_proba(te)
    assert np.all((p >= 0) & (p <= 1)) and len(p) == len(te)
    names = set(det.coefficients()["feature"])
    assert any(n.startswith("missingindicator_") for n in names)


def test_eligibility_regimes(dataset):
    tf = task_frame(dataset, "binary")
    common = {d: set(tf[eligible(tf, d, "common")].experiment_case_id) for d in DETECTOR_FEATURES}
    assert common["quality_only"] == common["operational_only"] == common["hybrid"]
    assert all(tf.loc[eligible(tf, "hybrid", "common"), "response_received"])
    full_q = tf[eligible(tf, "quality_only", "full")]
    full_o = tf[eligible(tf, "operational_only", "full")]
    assert len(full_o) == len(tf) and len(full_q) < len(full_o)
    assert "execution_error" not in set(full_q.failure_type)


# ---------------------------------------------------------------------------
# Splits, grouping, labels
# ---------------------------------------------------------------------------
def test_dataset_uses_official_splits_and_groups_never_cross(dataset):
    assert set(dataset["split"].astype(str)) == set(SPLITS)
    assert (dataset.groupby("original_question_id")["split"].nunique() == 1).all()
    assert (dataset.groupby("paper_id")["split"].nunique() == 1).all()
    assert dataset["experiment_case_id"].is_unique


def test_build_dataset_refuses_cross_split_and_inconsistent_runs(runs, tmp_path):
    _, dirs = runs
    with pytest.raises(DetectionInputError, match="is split"):
        build_dataset({"train": dirs["validation"], "validation": dirs["validation"], "test": dirs["test"]})
    bad = tmp_path / "bad"
    shutil.copytree(dirs["test"], bad)
    meta = json.loads((bad / "run_metadata.json").read_text())
    meta["provider"]["is_mock"] = False
    (bad / "run_metadata.json").write_text(json.dumps(meta))
    with pytest.raises(DetectionInputError, match="is_mock"):
        build_dataset({"train": dirs["train"], "validation": dirs["validation"], "test": bad})
    integ = json.loads((bad / "split_integrity.json").read_text())
    integ["passed"] = False
    (bad / "split_integrity.json").write_text(json.dumps(integ))
    with pytest.raises(DetectionInputError, match="split-integrity"):
        build_dataset({"test": bad})


def test_build_dataset_refuses_question_in_two_splits(runs, tmp_path):
    _, dirs = runs
    fake = tmp_path / "leak"
    shutil.copytree(dirs["test"], fake)
    for name in ("case_signals.jsonl",):
        rows = [json.loads(l) for l in (fake / name).read_text().splitlines()]
        train_q = json.loads((dirs["train"] / name).read_text().splitlines()[0])["original_question_id"]
        rows[0]["original_question_id"] = train_q
        (fake / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(DetectionInputError, match="several splits"):
        build_dataset({"train": dirs["train"], "test": fake})


def test_binary_and_family_labels(dataset):
    b = task_frame(dataset, "binary")
    assert set(b.loc[b.y == 0, "failure_type"]) == {"none"}
    assert (b.loc[b.y == 1, "failure_type"] != "none").all()
    sem = task_frame(dataset, "semantic_vs_normal")
    assert set(sem.failure_type) <= {"none", "retrieval_failure", "evidence_failure", "generation_failure"}
    op = task_frame(dataset, "operational_vs_normal")
    assert set(op.failure_type) <= {"none", "latency_anomaly", "execution_error"}
    assert (b["y"] == b["is_injected"].astype(int)).all()  # target = injection label only


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def _toy(n=40, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    df = pd.DataFrame({c: np.nan for c in DETECTOR_FEATURES["hybrid"]}, index=range(n))
    df["o_latency_ms"] = rng.normal(10, 1, n) + 20 * y
    df["o_attempts"] = 1.0
    df["o_request_success"] = 1.0
    df["q_answer_length_words"] = rng.normal(10, 2, n)
    df["q_response_format_valid"] = 1.0
    df["y"] = y
    return df


def test_logreg_is_reproducible_and_threshold_from_validation():
    tr, va = _toy(seed=1), _toy(seed=2)
    a = LogRegDetector("hybrid", DETECTOR_FEATURES["hybrid"], seed=7).fit(tr, tr.y.to_numpy(), va, va.y.to_numpy())
    b = LogRegDetector("hybrid", DETECTOR_FEATURES["hybrid"], seed=7).fit(tr, tr.y.to_numpy(), va, va.y.to_numpy())
    assert np.allclose(a.predict_proba(va), b.predict_proba(va))
    assert a.threshold == b.threshold and a.threshold_source == "validation_f1" and a.C_source.startswith("validation")
    with pytest.raises(InsufficientDataError):
        LogRegDetector("hybrid", DETECTOR_FEATURES["hybrid"]).fit(tr[tr.y == 1], tr[tr.y == 1].y.to_numpy(), va, va.y.to_numpy())


def test_best_threshold_maximises_f1_with_conservative_ties():
    y = np.array([0, 0, 1, 1])
    assert best_threshold(y, np.array([0.1, 0.2, 0.8, 0.9])) == 0.8
    assert best_threshold(np.array([1, 1]), np.array([0.3, 0.3])) == 0.3


def test_rule_detector_is_label_free_and_skips_missing():
    tr = _toy(seed=3)
    det = RuleDetector("operational_only", fence_k=3.0).fit(tr.drop(columns="y"))  # no labels needed
    assert det.fences["o_latency_ms"] is not None
    probe = tr.head(4).copy()
    probe.loc[probe.index[0], "o_request_success"] = 0
    probe.loc[probe.index[1], "o_attempts"] = 3
    probe.loc[probe.index[2], "o_latency_ms"] = 1e6
    probe.loc[probe.index[3], "o_latency_ms"] = np.nan
    fired = det.fired(probe)
    assert fired.iloc[0]["O1_request_failed"] and fired.iloc[1]["O2_retried"] and fired.iloc[2]["O3_high_latency"]
    assert not fired.iloc[3].any()  # NaN never fires
    q = RuleDetector("quality_only").fit(tr)
    probe2 = pd.DataFrame({c: [np.nan] for c in DETECTOR_FEATURES["hybrid"]})
    assert q.score(probe2)[0] == 0
    det.select_min_rules(tr, tr.y.to_numpy())
    assert det.min_rules_source == "validation_f1" and det.min_rules >= 1


def test_test_labels_do_not_influence_fitted_models(dataset, runs):
    cfg, _ = runs
    s = detection_settings(cfg)
    tf = task_frame(dataset, "binary")
    a = fit_and_evaluate(tf, "binary", "hybrid", "logreg", s)
    flipped = tf.copy()
    test = flipped.split == "test"
    flipped.loc[test, "y"] = 1 - flipped.loc[test, "y"]
    b = fit_and_evaluate(flipped, "binary", "hybrid", "logreg", s)
    for k in ("C", "threshold", "used_features"):
        assert a["model_metadata"][k] == b["model_metadata"][k]


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def test_binary_metrics_and_undefined_values():
    m = binary_metrics(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]), np.array([0.9, 0.2, 0.6, 0.1]), min_per_class=2)
    assert m["confusion_matrix"]["tp"] == 1 and m["confusion_matrix"]["fp"] == 1
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["adequate"]
    assert m["all_positive_f1_baseline"] == pytest.approx(2 / 3)
    none_pred = binary_metrics(np.array([1, 0]), np.array([0, 0]), np.array([0.1, 0.1]))
    assert none_pred["precision"] is None and none_pred["f1"] == 0.0 and not none_pred["adequate"]
    no_pos = binary_metrics(np.array([0, 0]), np.array([0, 1]), np.array([0.1, 0.9]))
    assert no_pos["recall"] is None and no_pos["f1"] is None and no_pos["average_precision"] is None


def test_grouped_bootstrap_resamples_questions():
    y = np.array([1, 0, 1, 0, 1, 0])
    groups = np.array(["a", "a", "b", "b", "c", "c"])
    r = grouped_bootstrap(y, y.copy(), y.astype(float), groups, n_boot=100, seed=1)
    assert r["n_groups"] == 3 and r["ci95"]["f1"] == [1.0, 1.0]


def test_per_category_reports_absent_classes_as_none():
    frame = pd.DataFrame({"failure_type": ["none", "none", "retrieval_failure"]})
    rows = {r["failure_type"]: r for r in per_category(frame, np.array([1, 0, 1]),
                                                        ["retrieval_failure", "latency_anomaly"])}
    assert rows["retrieval_failure"]["recall"] == 1.0 and rows["retrieval_failure"]["precision_vs_normal"] == 0.5
    assert rows["latency_anomaly"]["n"] == 0 and rows["latency_anomaly"]["recall"] is None


def test_insufficient_classes_are_not_evaluated(dataset, runs):
    cfg, _ = runs
    s = detection_settings(cfg)
    tf = task_frame(dataset, "binary")
    no_test_pos = tf[~((tf.split == "test") & (tf.y == 1))]
    r = fit_and_evaluate(no_test_pos, "binary", "hybrid", "logreg", s)
    assert r["status"] == "insufficient_data" and "test" not in r
    s_strict = {**s, "min_train_per_class": 10_000}
    assert fit_and_evaluate(tf, "binary", "hybrid", "rules", s_strict)["status"] == "insufficient_data"


# ---------------------------------------------------------------------------
# End-to-end outputs and common-subset comparison
# ---------------------------------------------------------------------------
def test_end_to_end_outputs_and_common_comparison(runs):
    cfg, dirs = runs
    found = find_fault_runs(cfg, "mock", {})
    assert {k: v.name for k, v in found.items()} == {k: v.name for k, v in dirs.items()}
    out1, s1 = run_detection(cfg, dirs)
    out2, _ = run_detection(cfg, dirs)
    assert out1 != out2  # never overwritten
    assert "detection/qasper/mock" in str(out1)
    for f in ("run_metadata.json", "feature_manifest.json", "leakage_audit.json", "dataset_summary.json",
              "comparisons/comparison_table.csv", "comparisons/paired_differences.json", "reports/detection_report.md"):
        assert (out1 / f).exists(), f
    model_dir = out1 / "binary" / "common" / "hybrid" / "logreg"
    for f in ("model_metadata.json", "validation_metrics.json", "test_metrics.json", "predictions_validation.csv",
              "predictions_test.csv", "errors_test.csv", "coefficients.csv"):
        assert (model_dir / f).exists(), f
    preds = pd.read_csv(model_dir / "predictions_test.csv")
    assert set(preds["split"]) == {"test"}
    # identical test cases for all detectors in the common regime
    ids = {d: set(pd.read_csv(out1 / "binary" / "common" / d / "logreg" / "predictions_test.csv")["experiment_case_id"])
           for d in DETECTOR_FEATURES}
    assert ids["quality_only"] == ids["operational_only"] == ids["hybrid"]
    paired = json.loads((out1 / "comparisons" / "paired_differences.json").read_text())
    assert {p["status"] for p in paired} <= {"evaluated", "not_available", "insufficient test cases for an interval"}
    report = (out1 / "reports" / "detection_report.md").read_text()
    assert "MOCK PROVIDER" in report and "superior" in report
    # metrics reproducible across runs (same inputs, same seed)
    t1 = pd.read_csv(out1 / "comparisons" / "comparison_table.csv")
    t2 = pd.read_csv(out2 / "comparisons" / "comparison_table.csv")
    pd.testing.assert_frame_equal(t1.drop(columns=[c for c in t1 if "ci95" in c]),
                                  t2.drop(columns=[c for c in t2 if "ci95" in c]))


def test_paired_differences_require_identical_cases():
    def res(det, ids):
        part = pd.DataFrame({"experiment_case_id": ids, "y": [1, 0] * (len(ids) // 2),
                             "original_question_id": ids})
        return {"task": "binary", "regime": "common", "detector": det, "model": "rules", "status": "evaluated",
                "test": {"adequate": True, "f1": 1.0, "all_positive_f1_baseline": 0.67},
                "_test_pred": (part, None, part["y"].to_numpy())}
    s = {"n_boot": 50, "seed": 1}
    ok = paired_differences([res("hybrid", ["a", "b"]), res("quality_only", ["a", "b"]),
                             res("operational_only", ["a", "c"])], s)
    by = {(p["task"], p["model"], p["b"]): p for p in ok}
    assert by[("binary", "rules", "quality_only")]["status"] == "evaluated"
    assert by[("binary", "rules", "operational_only")]["status"].startswith("test cases differ")
