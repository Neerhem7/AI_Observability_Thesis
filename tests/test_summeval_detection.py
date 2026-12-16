"""Tests for SummEval comparative failure detection (Milestone 6E).

Unit tests use toy frames. Pipeline tests build a SYNTHETIC chain in a temp
dir: processed fixture (18 short hand-written articles, test data only) -> 6C
degradations -> 6D signals -> 6E detection. No network or API access.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import get_dataset_config, load_config
from src.detection.summeval import audit as AU
from src.detection.summeval import data as D
from src.detection.summeval import experiment as E
from src.detection.summeval import run as R
from src.detection.summeval.evaluate import document_bootstrap, evaluate
from src.detection.summeval.featuresets import (
    FeatureSetError,
    build_feature_sets,
    category_exclusions,
    univariate_auc,
    validate_feature_set,
)
from src.detection.summeval.models import AprioriRules, ConstantBaseline, LogReg, RandomBaseline, SingleFeatureRule
from src.faults.summeval import run as FR
from src.faults.summeval.text import match_surface, sentences
from src.observability.summeval import run as OR
from src.observability.summeval.features import RUNTIME_QUALITY_ALLOWLIST
from src.schemas import SummEvalDocument, SummEvalSummaryRecord
from tests.test_summeval_faults import ARTICLES, TOK, _ann, _write_processed

NUM_WORDS = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo".split()


# ---------------------------------------------------------------------------
# Synthetic chain fixture
# ---------------------------------------------------------------------------
def make_big_fixture():
    docs, recs, line = [], [], 1
    for d in range(18):
        base = ARTICLES[d % len(ARTICLES)]
        # every sentence carries a document-specific tag, so no sentence (or edited text) repeats across documents
        tag = NUM_WORDS[d]
        text = f"Bulletin {tag} opened with the {NUM_WORDS[(d + 3) % 18]} desk on duty. " + " ".join(
            x[:-1] + f" per {tag} desk" + x[-1] for x in sentences(base))
        did = f"dm-test-{d:03d}"
        docs.append(SummEvalDocument(document_id=did, source_partition="cnn_dailymail_test", news_source="dailymail",
                                     story_filepath=f"cnndm/dailymail/stories/{d}.story", text=text,
                                     text_sha256=hashlib.sha256(text.encode()).hexdigest(), references=["r ."],
                                     num_summaries=4))
        s = sentences(text)
        summ = {"M0": " ".join(match_surface(x, TOK) for x in s[:3]),
                "M1": " ".join(s[0:1] + s[2:]),
                "M2": " ".join(match_surface(x, TOK) for x in (s[0], s[4])),
                "M3": " ".join(match_surface(x, TOK) for x in (s[0], s[1], s[3]))}
        for sid, txt in summ.items():
            recs.append(SummEvalSummaryRecord(
                record_id=f"{did}::{sid}", document_id=did, system_id=sid, summary=txt,
                source_partition="cnn_dailymail_test", raw_line_number=line,
                expert_annotations=[_ann("expert", k, [3, 4, 5, 2]) for k in range(3)],
                crowd_annotations=[_ann("crowd", k, [4, 4, 4, 4]) for k in range(5)]))
            line += 1
    return docs, recs


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("chain")
    cfg = copy.deepcopy(load_config())
    for name, ds in cfg["datasets"].items():
        ds["raw_dir"] = str(tmp / "data" / "raw" / name)
        ds["processed_dir"] = str(tmp / "data" / "processed" / name)
    cfg["outputs"] = {k: str(tmp / v) for k, v in cfg["outputs"].items()}
    cfg["observability"]["logging"]["log_to_file"] = False
    docs, recs = make_big_fixture()
    _write_processed(get_dataset_config(cfg, "summeval")["processed_dir"], docs, recs)
    cfg["summeval_faults"]["results_dir"] = str(tmp / "results" / "faults")
    cfg["summeval_faults"]["split"]["fractions"] = {"train": 0.5, "validation": 0.25, "test": 0.25}
    fr = FR.run(cfg, require_raw_check=False)
    cfg["summeval_observability"].update(fault_run_dir=str(fr["output_dir"]), require_raw_check=False,
                                         results_dir=str(tmp / "results" / "observability"))
    ob = OR.run(cfg)
    assert ob["audit"]["passed"]
    cfg["summeval_detection"].update(observability_run_dir=str(ob["output_dir"]), require_raw_check=False,
                                     results_dir=str(tmp / "results" / "detection"), n_boot=20)
    return {"config": cfg, "fault": fr, "obs": ob, "tmp": tmp}


@pytest.fixture(scope="module")
def det(chain):
    return R.run(chain["config"])


# ---------------------------------------------------------------------------
# Targets, AUC direction, feature sets
# ---------------------------------------------------------------------------
def test_task_targets_and_eligibility():
    dt = pd.Series(["none", "repetition", "truncation", "none", "repetition"])
    p, ovo, ovr = D.Task("p", "primary", None), D.Task("o", "one_vs_original", "repetition"), \
        D.Task("r", "one_vs_rest", "repetition")
    assert p.target(dt).tolist() == [0, 1, 1, 0, 1] and p.eligible(dt).all()
    assert ovo.eligible(dt).tolist() == [True, True, False, True, True]
    assert ovo.target(dt)[ovo.eligible(dt)].tolist() == [0, 1, 0, 1]
    assert ovr.eligible(dt).all() and ovr.target(dt).tolist() == [0, 1, 0, 0, 1]
    assert [t.kind for t in D.all_tasks()].count("one_vs_original") == 5


def test_univariate_auc_inverse_direction_is_reported():
    y = pd.Series([0, 0, 0, 1, 1, 1])
    hi = univariate_auc(pd.Series([1, 2, 3, 4, 5, 6.0]), y)
    lo = univariate_auc(pd.Series([6, 5, 4, 3, 2, 1.0]), y)
    assert hi["auc"] == 1.0 and hi["direction"] == "higher_in_positive"
    assert lo["auc"] == 0.0 and lo["direction"] == "lower_in_positive" and lo["oriented_auc"] == 1.0
    na = univariate_auc(pd.Series([np.nan, 1, 2, 3, np.nan, 4.0]), y)
    assert na["n_used"] == 4 and abs(na["missing_rate"] - 2 / 6) < 1e-12


def _toy_X(n=40, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, len(RUNTIME_QUALITY_ALLOWLIST))), columns=RUNTIME_QUALITY_ALLOWLIST)
    dt = pd.Series(["none"] * (n // 2) + ["repetition"] * (n // 2))
    return X, dt


def test_conservative_exclusions_a_priori_and_data_driven():
    X, dt = _toy_X()
    X.loc[dt == "repetition", "rq_mean_word_chars"] += 100.0  # make a non-mirror feature separate perfectly
    ex = category_exclusions(X, dt, "repetition")
    assert any("a priori" in r for r in ex["rq_repeated_sentence_count"])
    assert any("data: train AUC" in r for r in ex["rq_mean_word_chars"])
    assert "rq_uppercase_ratio" not in ex


def test_feature_sets_primary_union_and_category_specific():
    X, dt = _toy_X()
    tasks = D.all_tasks()
    fs = build_feature_sets(X, dt, tasks)
    prim = set(fs["primary_any_vs_original"]["excluded"])
    for c in D.CATEGORIES:
        assert set(fs[f"{c}_vs_original"]["excluded"]) <= prim
        assert fs[f"{c}_vs_original"]["conservative"] == fs[f"{c}_vs_rest"]["conservative"]
    assert "rq_repeated_sentence_count" in fs["truncation_vs_original"]["conservative"]  # not excluded everywhere
    assert fs["primary_any_vs_original"]["full"] == RUNTIME_QUALITY_ALLOWLIST


@pytest.mark.parametrize("bad", [["degradation_type"], ["is_degraded"], ["case_id"], ["document_id"],
                                 ["expert_coherence"], ["rouge1_f_orig"], ["bertscore_f_orig"],
                                 ["rq_word_count", "rq_word_count"], [], ["rq_word_count", "split"],
                                 ["rq_word_count", "transformation_method"], ["op_latency_ms"]])
def test_feature_set_validation_rejects_leaky_sets(bad):
    with pytest.raises(FeatureSetError):
        validate_feature_set(bad)


def test_models_refuse_forbidden_features():
    X, dt = _toy_X()
    X["is_degraded"] = (dt != "none").astype(float)
    y = (dt != "none").astype(int).to_numpy()
    for mdl in (LogReg(["rq_word_count", "is_degraded"]), SingleFeatureRule(["is_degraded"]),
                AprioriRules(["rq_word_count", "degradation_type"])):
        with pytest.raises(FeatureSetError):
            mdl.fit(X, y, X, y)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def test_baselines():
    X = pd.DataFrame({"a": range(10)})
    y = np.array([1] * 8 + [0] * 2)
    maj = ConstantBaseline("majority").fit(X, y)
    assert maj.predict(X).tolist() == [1] * 10
    ev = evaluate(y, maj.predict(X), maj.score(X))
    assert ev["average_precision"] == pytest.approx(0.8) and ev["roc_auc"] == 0.5 and ev["specificity"] == 0.0
    assert ConstantBaseline("majority").fit(X, 1 - y).predict(X).tolist() == [0] * 10
    r1, r2 = RandomBaseline(seed=1).fit(X, y), RandomBaseline(seed=1).fit(X, y)
    assert np.array_equal(r1.score(X), r2.score(X)) and r1.rate == 0.8


def test_single_feature_rule_direction_and_validation_threshold():
    X, dt = _toy_X(80, seed=3)
    y = (dt != "none").astype(int).to_numpy()
    X.loc[y == 1, "rq_word_count"] -= 3.0  # lower for positives
    tr, va = slice(0, 80, 2), slice(1, 80, 2)
    m = SingleFeatureRule(list(RUNTIME_QUALITY_ALLOWLIST)).fit(X.iloc[tr], y[tr], X.iloc[va], y[va])
    assert m.feature == "rq_word_count" and m.sign == -1.0
    assert m.threshold_selection["selected_on"] == "validation" and m.threshold_selection["validation_n"] == 40
    assert "<=" in m.describe()["rule"]
    Xm = X.iloc[:3].copy()
    Xm["rq_word_count"] = np.nan
    assert m.predict(Xm).tolist() == [0, 0, 0]  # missing never fires


def test_apriori_rules_fences_from_train_and_missing_never_fires():
    X, dt = _toy_X(60, seed=5)
    y = (dt != "none").astype(int).to_numpy()
    X["rq_repeated_sentence_count"] = np.where(y == 1, 1.0, 0.0)
    m = AprioriRules(list(RUNTIME_QUALITY_ALLOWLIST)).fit(X, y, X, y)
    assert "repeated_sentence" in m.rules and m.min_rules >= 1
    Xn = X.iloc[:4].copy()
    Xn[:] = np.nan
    assert m.score(Xn).tolist() == [0.0] * 4
    lo, hi = m.fences["rq_word_count"]
    q1, q3 = np.percentile(X["rq_word_count"], [25, 75])
    assert hi == pytest.approx(q3 + 3 * (q3 - q1)) and lo == pytest.approx(q1 - 3 * (q3 - q1))


def test_logreg_preprocessing_fitted_on_train_only():
    X, dt = _toy_X(80, seed=7)
    y = (dt != "none").astype(int).to_numpy()
    X.loc[y == 1, "rq_word_count"] += 1.5
    X.loc[::7, "rq_novel_number_ratio"] = np.nan
    Xtr, ytr, Xva, yva = X.iloc[::2], y[::2], X.iloc[1::2], y[1::2]  # labels are ordered: interleave
    m = LogReg(list(RUNTIME_QUALITY_ALLOWLIST), C_grid=(1.0,), class_weights=(None,)).fit(Xtr, ytr, Xva, yva)
    imp = m.pipeline.named_steps["impute"]
    assert np.allclose(imp.statistics_, np.nanmedian(Xtr[m.used_features].to_numpy(), axis=0))
    assert np.allclose(m.pipeline.named_steps["scale"].mean_, imp.transform(Xtr[m.used_features]).mean(axis=0))
    # validation values (not labels) do not change the fitted preprocessing
    Xva2 = Xva + 1000.0
    m2 = LogReg(list(RUNTIME_QUALITY_ALLOWLIST), C_grid=(1.0,), class_weights=(None,)).fit(Xtr, ytr, Xva2, yva)
    assert np.allclose(m2.pipeline.named_steps["impute"].statistics_, imp.statistics_)
    assert np.allclose(m2.pipeline.named_steps["clf"].coef_, m.pipeline.named_steps["clf"].coef_)


def test_logreg_drops_constant_and_handles_single_class_validation():
    X, dt = _toy_X(40, seed=8)
    X["rq_is_near_empty"] = 0.0
    y = (dt != "none").astype(int).to_numpy()
    m = LogReg(list(RUNTIME_QUALITY_ALLOWLIST)).fit(X, y, X.iloc[:10], np.zeros(10, dtype=int))
    assert m.dropped_features["rq_is_near_empty"] == "constant in training data"
    assert m.C == 1.0 and "validation lacks a class" in m.threshold_selection["fallback_reason"]


def test_document_bootstrap_resamples_documents():
    rng = np.random.default_rng(0)
    y = np.tile([0, 1, 1, 1], 10)
    score = y + rng.normal(0, 0.8, size=40)
    docs = np.repeat(np.arange(10), 4)
    b = document_bootstrap(y, (score > 0.5).astype(int), score, docs, n_boot=200, seed=1)
    assert b["n_documents"] == 10 and b["ci95"]["average_precision"] is not None
    lo, hi = b["ci95"]["average_precision"]
    assert 0 <= lo <= hi <= 1


def test_ambiguity_and_dedupe_masks():
    meta = pd.DataFrame({"text_sha256": ["a", "a", "b", "b", "c"], "source_sha256": ["s", "s", "s", "s", "t"],
                         "case_id": list("vwxyz")})
    y = pd.Series([0, 1, 1, 1, 0])
    el = pd.Series([True] * 5)
    assert D.ambiguous_mask(meta, y, el).tolist() == [True, True, False, False, False]
    assert D.dedupe_mask(meta, y, el).tolist() == [True, True, True, False, True]
    el2 = pd.Series([True, False, True, True, True])  # ineligible row cannot create a conflict
    assert not D.ambiguous_mask(meta, y, el2).any()


# ---------------------------------------------------------------------------
# Pipeline on the synthetic chain
# ---------------------------------------------------------------------------
EXPECTED = {"dataset_summary.json", "feature_sets.json", "baseline_results.csv", "model_results.csv",
            "per_category_results.csv", "threshold_selection.json", "confusion_matrices/confusion_matrices.json",
            "confusion_matrices/primary_confusion.png", "feature_importance.csv", "bootstrap_intervals.csv",
            "duplicate_ambiguity_analysis.json", "sensitivity_analysis.csv", "leakage_audit.json", "report.md",
            "manifest.json", "figures/pr_curves_primary.png", "figures/ap_full_vs_conservative.png"}


def _tree(path: Path) -> dict[str, bytes]:
    return {str(p.relative_to(path)): p.read_bytes() for p in sorted(Path(path).rglob("*")) if p.is_file()}


def test_pipeline_outputs_and_audit(chain, det):
    out = det["output_dir"]
    assert EXPECTED <= set(_tree(out))
    leak = json.loads((out / "leakage_audit.json").read_text())
    assert leak["passed"], {k: v for k, v in leak["checks"].items() if not v["ok"]}
    m = json.loads((out / "manifest.json").read_text())
    assert m["llm_or_api_calls"] == 0 and "none" in m["operational_or_hybrid_detectors"]
    for name, h in m["output_files_sha256"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == h
    res = pd.read_csv(out / "model_results.csv")
    assert set(res["feature_set"]) == {"full", "conservative"}
    base = pd.read_csv(out / "baseline_results.csv")
    assert set(base["model"]) == {"majority", "always_positive", "random"}
    assert {"prevalence", "average_precision", "specificity", "false_positive_rate", "roc_auc"} <= set(res.columns)
    rep = (out / "report.md").read_text()
    assert "not** (2) detection of actual quality failures" in rep and "Quality-only" in rep


def test_no_label_identifier_or_offline_column_reaches_models(det):
    ds, fit = det["dataset"], det["fit"]
    assert list(ds.X.columns) == RUNTIME_QUALITY_ALLOWLIST
    for col in ("injected_type", "degradation_type", "is_degraded", "case_id", "document_id", "split", "system_id"):
        assert col not in ds.X.columns
    for key, mdl in fit["fitted"].items():
        feats = getattr(mdl, "used_features", None) or getattr(mdl, "features", None) or []
        assert set(feats) <= set(RUNTIME_QUALITY_ALLOWLIST), key


def test_audit_detects_adversarial_leakage(det):
    ds, fit, tasks = det["dataset"], det["fit"], det["tasks"]
    leaky = replace(ds, X=ds.X.assign(rq_word_count=(ds.dtype != "none").astype(float)))
    assert AU.check_matrix_matches_6d_table(ds)["ok"]
    assert not AU.check_matrix_matches_6d_table(leaky)["ok"]          # label smuggled in under a feature name
    assert AU.check_no_feature_equals_target(leaky, tasks[:1])["exact_target_reproductions"]  # and reported
    labeled = replace(ds, X=ds.X.assign(degradation_type=0.0))
    assert not AU.check_feature_matrix(labeled, fit)["ok"]
    broken = ds.meta.copy()
    broken.loc[broken.index[0], "split"] = "test" if broken.loc[broken.index[0], "split"] != "test" else "train"
    assert not AU.check_document_groups(replace(ds, meta=broken))["ok"]


def test_test_labels_do_not_influence_any_decision(det, chain):
    ds, tasks, fit = det["dataset"], det["tasks"], det["fit"]
    st = R.det_settings(chain["config"])["settings"]
    res = AU.check_test_labels_do_not_influence_decisions(ds, tasks, fit, st, seed=7)
    assert res["ok"] and res["test_labels_permuted"] > 0
    # and validation labels DO matter (sanity: the check is not vacuous)
    va = (ds.meta["split"] == "validation").to_numpy()
    perm = ds.dtype.copy()
    perm.loc[va] = np.random.default_rng(3).permutation(perm[va].to_numpy())
    fit2 = E.fit_all(replace(ds, dtype=perm), tasks, st)
    assert E.decisions(fit) != E.decisions(fit2)


def test_document_groups_and_accounting(det, chain):
    ds = det["dataset"]
    assert ds.meta.groupby("document_id")["split"].nunique().max() == 1
    assert len(ds.dtype) == len(chain["fault"]["cases"])
    acc = AU.check_accounting(ds, det["tasks"], len(chain["fault"]["cases"]))
    assert acc["ok"] and acc["per_task"]["primary_any_vs_original"]["eligible"] == len(ds.dtype)
    n_orig = int((ds.dtype == "none").sum())
    for c in D.CATEGORIES:
        assert acc["per_task"][f"{c}_vs_original"]["eligible"] == n_orig + int((ds.dtype == c).sum())


def test_inputs_unchanged_and_reproducible(chain, det):
    proc = get_dataset_config(chain["config"], "summeval")["processed_dir"]
    snaps = {p: _tree(p) for p in (proc, chain["fault"]["output_dir"], chain["obs"]["output_dir"])}
    again = R.run(chain["config"])
    for p, before in snaps.items():
        assert _tree(p) == before
    a, b = det["output_dir"], again["output_dir"]
    assert a != b
    for f in ("model_results.csv", "baseline_results.csv", "feature_sets.json", "bootstrap_intervals.csv",
              "sensitivity_analysis.csv", "feature_importance.csv", "per_category_results.csv"):
        assert (a / f).read_bytes() == (b / f).read_bytes(), f


def test_refuses_tampered_observability_run(chain, tmp_path):
    import shutil
    src = Path(chain["obs"]["output_dir"])
    dst = tmp_path / src.name
    shutil.copytree(src, dst)
    p = dst / "runtime_quality_signals.csv"
    p.write_text(p.read_text().replace(",train,", ",test,", 1))
    with pytest.raises(D.DetectionInputError):
        D.load_dataset(dst)


def test_ambiguity_analysis_counts(det):
    amb = det["ambiguity"]
    assert amb["text_identical_across_splits"] == 0 and amb["source_article_across_splits"] == 0
    ds = det["dataset"]
    key = D.content_key(ds.meta)
    mixed = ds.dtype.groupby(key).nunique()
    assert amb["groups_with_mixed_injected_types"] == int((mixed > 1).sum())
    for name, v in amb["per_task"].items():
        assert v["unavoidable_errors_at_any_threshold"] <= v["rows_in_conflicting_groups"]


def test_operational_detectors_absent(det):
    res = det["results"]
    assert not any(c.startswith(("op_", "o_")) for c in det["dataset"].X.columns)
    assert set(res["feature_set"]) <= {"none", "full", "conservative"}


# ---------------------------------------------------------------------------
# Real inputs (read-only; skipped if absent)
# ---------------------------------------------------------------------------
REAL_OBS = R.det_settings(load_config())["observability_run_dir"]


@pytest.mark.skipif(REAL_OBS is None or not (Path(REAL_OBS) / "manifest.json").exists(), reason="6D run absent")
def test_real_inputs_load_and_split():
    ds = D.load_dataset(REAL_OBS)
    assert len(ds.dtype) == 9349 and int((ds.dtype == "none").sum()) == 1600
    assert ds.meta.groupby("split")["document_id"].nunique().to_dict() == {"test": 20, "train": 60, "validation": 20}
    assert list(ds.X.columns) == RUNTIME_QUALITY_ALLOWLIST
