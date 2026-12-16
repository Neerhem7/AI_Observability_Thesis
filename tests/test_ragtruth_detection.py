"""Tests for RAGTruth comparative hallucination detection (Milestone 7C).

Unit tests use a synthetic in-memory dataset. End-to-end tests build a small
synthetic RAGTruth (fake fetch, no network) and run 7A preprocessing, the 7B
signal run and the 7C detection run in a temporary directory.
"""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.ragtruth.download import download_ragtruth, ragtruth_settings
from src.data.ragtruth.labels import derive_response_labels
from src.data.ragtruth.pipeline import run_preprocess
from src.detection.ragtruth import audit as AU
from src.detection.ragtruth import data as D
from src.detection.ragtruth import experiment as E
from src.detection.ragtruth import featuresets as F
from src.detection.ragtruth import run as R
from src.detection.ragtruth.models import HallucinationRules, RTLogReg, RTSingleFeatureRule, ThresholdCfg
from src.detection.summeval.evaluate import document_bootstrap
from src.observability.ragtruth import run as OBS
from src.observability.ragtruth.features import ALL_FEATURES, ALL_TASKS, COMMON_ALLOWLIST, TASK_ALLOWLISTS, features_for_task
from tests.test_ragtruth_data import FakeFetch, jsonl, lab, resp, sha256_bytes, spec, src_d2t, src_qa, src_sum

GENS = ["gpt-3.5-turbo-0613", "gpt-4-0613", "llama-2-13b-chat", "llama-2-70b-chat", "llama-2-7b-chat",
        "mistral-7B-instruct"]
FAST = dict(n_boot=20, C_grid=(0.1, 1.0), lomo=False, top_k_single_features=2)


# ---------------------------------------------------------------------------
# Synthetic in-memory dataset
# ---------------------------------------------------------------------------
def record(rid, labels, quality="good"):
    r = {"response_id": rid, "original_labels": labels, "quality": quality}
    r.update(derive_response_labels(labels))
    return r


def span(implicit=False, label_type="Evident Baseless Info"):
    return {"start": 0, "end": 3, "text": "abc", "label_type": label_type, "implicit_true": implicit,
            "due_to_null": False, "meta": "x"}


def synth_ds(n_src=40, n_test=10, seed=0) -> D.Dataset:
    rng = np.random.default_rng(seed)
    meta, X, labels = [], [], []
    for task in ALL_TASKS:
        corpus = {"QA": "MARCO", "Summary": "CNN/DM", "Data2txt": "Yelp"}[task]
        for s in range(n_src):
            sid = f"{task[0]}{s}"
            difficulty = rng.normal()
            for g in GENS:
                rid = f"{sid}-{g}"
                y = rng.random() < 1 / (1 + np.exp(-(difficulty - 0.3)))
                impl = bool(y and rng.random() < 0.3)
                q = "truncated" if rng.random() < 0.05 else "good"
                labels.append(D.derive_targets(record(rid, [span(impl)] if y else [], q)))
                x = {f: np.nan for f in ALL_FEATURES}
                for f in features_for_task(task):
                    x[f] = rng.normal()
                x["rq_novel_content_word_ratio"] = rng.normal() + 1.5 * y
                x["rq_is_empty"] = 0.0                       # constant
                x["rq_novel_number_ratio"] = np.nan if rng.random() < 0.5 else rng.random()  # missing values
                X.append(x)
                meta.append({"response_id": rid, "source_id": sid, "task_type": task, "source_corpus": corpus,
                             "model": g, "temperature": 0.7, "split": "test" if s >= n_src - n_test else "train",
                             "response_sha256": f"r{rid}", "context_sha256": f"c{sid}"})
    meta = pd.DataFrame(meta)
    X = pd.DataFrame(X)[ALL_FEATURES].astype(float)
    lab = pd.DataFrame(labels)
    lab.insert(0, "response_id", meta["response_id"])
    split, man = D.make_split(meta, 42, 0.25)
    meta["split7c"] = meta["source_id"].map(split)
    man["duplicates"] = D.duplicate_report(meta, split)
    return D.Dataset(X=X, meta=meta, labels=lab, provenance={}, split_manifest=man)


IDENT = {"task_identifying": ["rq_char_count", "rq_context_word_count"],
         "model_identifying": {t: ["rq_paragraph_count", "rq_word_count"] for t in ALL_TASKS}}


def families(ds):
    return {t: F.build_families(t, IDENT, ds.X[((ds.meta.split7c == "train") & (ds.meta.task_type == t)).to_numpy()])
            for t in ALL_TASKS}


@pytest.fixture(scope="module")
def fitted():
    ds = synth_ds()
    st = E.Settings(**FAST)
    fam = families(ds)
    return ds, st, fam, E.fit_all(ds, fam, st)


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
def test_strict_and_alternative_labels():
    neg = D.derive_targets(record("1", []))
    assert neg["strict"] == 0 and neg["excluding_implicit_true"] == 0 and neg["eligible_strict"]
    impl_only = D.derive_targets(record("2", [span(True)]))
    assert impl_only["strict"] == 1 and impl_only["excluding_implicit_true"] == 0
    mixed = D.derive_targets(record("3", [span(True), span(False)]))
    assert mixed["strict"] == 1 and mixed["excluding_implicit_true"] == 1
    assert mixed["n_spans"] == 2 and mixed["n_implicit_true_spans"] == 1


def test_unknown_or_missing_labels_are_ineligible_not_negative():
    unk = D.derive_targets(record("1", [span(label_type="Made Up Type")]))
    assert not unk["eligible_strict"] and np.isnan(unk["strict"]) and "status" in unk["ineligible_reason"]
    missing = D.derive_targets({"response_id": "2", "original_labels": None, "quality": "good",
                                "derived_hallucination": None, "derived_label_status": None})
    assert not missing["eligible_strict"] and np.isnan(missing["strict"])
    tampered = record("3", [])
    tampered["derived_hallucination"] = True  # stored value disagrees with the 7A rule
    t = D.derive_targets(tampered)
    assert not t["eligible_strict"] and "disagrees" in t["ineligible_reason"]


def test_quality_is_not_merged_into_the_target():
    r = D.derive_targets(record("1", [], quality="incorrect_refusal"))
    assert r["strict"] == 0 and r["quality"] == "incorrect_refusal" and r["eligible_strict"]


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
def test_source_group_split_integrity():
    ds = synth_ds()
    per = ds.meta.groupby("source_id")["split7c"].nunique()
    assert (per == 1).all()
    off = ds.meta.groupby("source_id")["split"].first()
    new = ds.meta.groupby("source_id")["split7c"].first()
    assert ((off == "test") == (new == "test")).all()
    assert set(new[off == "train"]) == {"train", "validation"}
    for t in ALL_TASKS:  # stratified by task
        c = ds.split_manifest["counts"][t]
        assert c["validation"]["sources"] == 8 and c["test"]["sources"] == 10
    again, _ = D.make_split(ds.meta.drop(columns="split7c"), 42, 0.25)
    assert again.sort_index().equals(new.sort_index())
    other, _ = D.make_split(ds.meta.drop(columns="split7c"), 7, 0.25)
    assert not other.sort_index().equals(new.sort_index())


def test_identical_contexts_stay_together():
    ds = synth_ds()
    meta = ds.meta.drop(columns="split7c").copy()
    meta.loc[meta.source_id.isin(["Q0", "Q1", "Q2"]), "context_sha256"] = "shared"
    split, _ = D.make_split(meta, 42, 0.25)
    assert split.loc[["Q0", "Q1", "Q2"]].nunique() == 1


def test_split_refuses_source_in_two_official_splits():
    ds = synth_ds()
    meta = ds.meta.drop(columns="split7c").copy()
    meta.loc[meta.response_id == "Q0-gpt-4-0613", "split"] = "test"
    with pytest.raises(D.DetectionInputError):
        D.make_split(meta, 42, 0.25)


# ---------------------------------------------------------------------------
# Feature families and leakage controls
# ---------------------------------------------------------------------------
def test_task_specific_allowlists():
    ds = synth_ds()
    fam = families(ds)
    for t in ALL_TASKS:
        f = fam[t]["families"]
        assert f["full"] == features_for_task(t) and f["common"] == COMMON_ALLOWLIST
        assert f["task_specific"] == TASK_ALLOWLISTS[t]
        others = {x for o in ALL_TASKS if o != t for x in TASK_ALLOWLISTS[o]}
        assert all(not (set(v) & others) for v in f.values())
        assert "rq_paragraph_count" not in f["full_minus_model_identifying"]
        assert "rq_context_word_count" not in f["full_minus_input_only"]


@pytest.mark.parametrize("bad", [["quality"], ["model"], ["rq_word_count", "derived_hallucination"],
                                 ["rq_qa_refusal_exact", "rq_sum_exceeds_word_limit"], [], ["rq_word_count", "rq_word_count"]])
def test_feature_validator_rejects_leaky_or_mixed_sets(bad):
    with pytest.raises(F.FeatureSetError):
        F.validate_ragtruth_features(bad)


def test_feature_matrix_audit_catches_annotation_or_provenance_columns(fitted):
    ds, st, fam, fit = fitted
    assert AU.check_feature_matrix(ds, fit)["ok"]
    for col in ("quality", "derived_hallucination", "model", "source_id"):
        bad = replace(ds, X=ds.X.assign(**{col: 0.0}))
        assert not AU.check_feature_matrix(bad, fit)["ok"], col


def test_models_use_only_their_family(fitted):
    ds, st, fam, fit = fitted
    for (exp, task, fs, name), mdl in fit["fitted"].items():
        if isinstance(mdl, dict) or fs == "none":
            continue
        feats = mdl.features
        assert set(feats) <= set(fam[task]["families"][fs]) <= set(features_for_task(task))


# ---------------------------------------------------------------------------
# Fitting protocol
# ---------------------------------------------------------------------------
def test_preprocessing_fitted_on_train_only(fitted):
    ds, st, fam, fit = fitted
    assert AU.check_preprocessing_fitted_on_train(ds, fit)["ok"]
    mdl = fit["fitted"][(E.PRIMARY, "QA", "full", "logistic_regression")]
    Xtr = ds.X.loc[E.masks(ds, "QA", E.PRIMARY)["train"], mdl.used_features]
    assert np.allclose(mdl.pipeline.named_steps["impute"].statistics_, np.nanmedian(Xtr.to_numpy(), axis=0),
                       equal_nan=True)


def test_thresholds_selected_on_validation_only(fitted):
    ds, st, fam, fit = fitted
    assert AU.check_thresholds_from_validation(ds, fit)["ok"]
    for key, mdl in fit["fitted"].items():
        if hasattr(mdl, "threshold_selection"):
            assert mdl.threshold_selection["selected_on"] == "validation"
            assert fit["scores"][key]["secondary"]["selected_on"] == "validation"


def test_test_label_permutation_changes_nothing(fitted):
    ds, st, fam, fit = fitted
    r = AU.check_test_labels_do_not_influence_decisions(ds, fit, st)
    assert r["ok"] and r["test_labels_changed"] > 0


def test_reproducible(fitted):
    ds, st, fam, fit = fitted
    assert AU.check_reproducible(ds, fit, st)["ok"]


def test_missing_and_constant_features():
    ds = synth_ds()
    fam = families(ds)
    assert fam["QA"]["unusable_in_train"]["rq_is_empty"] == "constant in training data"
    m = E.masks(ds, "QA", E.PRIMARY)
    y = E.target(ds, E.PRIMARY)
    lr = RTLogReg(fam["QA"]["families"]["full"], C_grid=(1.0,)).fit(
        ds.X[m["train"]], y[m["train"]].astype(int), ds.X[m["validation"]], y[m["validation"]].astype(int))
    assert lr.dropped_features["rq_is_empty"] == "constant in training data"
    assert "missingindicator_rq_novel_number_ratio" in set(lr.coefficients()["term"])  # NaN imputed + flagged, not 0
    rule = RTSingleFeatureRule(["rq_novel_number_ratio"]).fit(
        ds.X[m["train"]], y[m["train"]].astype(int), ds.X[m["validation"]], y[m["validation"]].astype(int))
    nan_rows = ds.X["rq_novel_number_ratio"].isna().to_numpy() & m["test"]
    assert (rule.score(ds.X[nan_rows]) < rule.threshold).all()  # missing never fires
    hr = HallucinationRules(["rq_novel_number_ratio", "rq_novel_content_word_ratio"]).fit(
        ds.X[m["train"]], y[m["train"]].astype(int), ds.X[m["validation"]], y[m["validation"]].astype(int))
    assert not hr.fired(ds.X[nan_rows])["novel_numbers"].any()


def test_no_label_reaches_the_extractor_or_the_matrix(fitted):
    ds, st, fam, fit = fitted
    flipped = ds.labels.copy()
    flipped["strict"] = 1 - flipped["strict"]
    assert replace(ds, labels=flipped).X.equals(ds.X)
    assert not set(ds.labels.columns) & set(ds.X.columns)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def test_model_specific_reporting(fitted):
    ds, st, fam, fit = fitted
    pm = E.per_model(ds, fit, st)
    for t in ALL_TASKS:
        sub = pm[(pm.task == t) & (pm.feature_family == "full") & (pm.model == "logistic_regression")
                 & (pm.operating_point == "precision_target")]
        assert sorted(sub.generator_model) == sorted(GENS)
        assert (sub.n == 10).all() and (sub.n_sources == 10).all()
    prior = E.generator_prior(ds, st)
    assert set(prior.task) == set(ALL_TASKS)


def test_bootstrap_resamples_sources_not_responses(fitted):
    ds, st, fam, fit = fitted
    ev = E.evaluate_all(ds, fit, st)
    b = ev["bootstrap"]
    assert (b.bootstrap_unit == "source_id").all() and (b.n_sources == 10).all()
    assert (b[b.experiment == E.PRIMARY].n_responses == 60).all()  # 10 sources x 6 generators
    y = np.array([0, 1] * 30)
    src = np.repeat(np.arange(10), 6)
    r = document_bootstrap(y, y, y.astype(float), src, n_boot=10, seed=1)
    assert r["n_documents"] == 10


def test_evaluation_rows_cover_all_experiments_and_operating_points(fitted):
    ds, st, fam, fit = fitted
    res = E.evaluate_all(ds, fit, st)["results"]
    assert set(res.experiment) == set(E.EXPERIMENTS)
    lr = res[(res.model == "logistic_regression")]
    assert set(lr.operating_point) == {"precision_target", "validation_f1"}
    q = res[res.experiment == "sensitivity_quality_good"]
    assert (q.groupby("task").n.first() < res[res.experiment == E.PRIMARY].groupby("task").n.first()).any()


# ---------------------------------------------------------------------------
# End to end: synthetic raw -> 7A -> 7B -> 7C
# ---------------------------------------------------------------------------
def _synthetic_raw(n_src=24, n_test=6, seed=3):
    rng = np.random.default_rng(seed)
    sources, responses = [], []
    rid = 0
    for i in range(n_src):
        split = "test" if i >= n_src - n_test else "train"
        art = (f"Council {i} approved bridge number {i + 10} on Monday after a debate. "
               f"The project will cost {i + 3} million dollars. Residents of town {i} welcomed it.")
        srcs = [("QA", src_qa(f"q{i}", q=f"how long to boil dish {i}",
                               p=f"passage 1: boil dish {i} for {i + 5} minutes.\n\npassage 2: add salt to dish {i}.\n\n"
                                 f"passage 3: serve dish {i} warm.\n\n"),
                 f"Boil dish {i} for {i + 5} minutes."),
                ("Summary", src_sum(f"s{i}", art), f"Council {i} approved bridge number {i + 10} on Monday."),
                ("Data2txt", src_d2t(f"d{i}", name=f"Cafe {i}"), f"Cafe {i} has outdoor seating.")]
        for task, src, faithful in srcs:
            sources.append(src)
            for g in GENS:
                y = rng.random() < 0.45
                text = faithful + (f" A unicorn named Zed{rid} arrived in {1900 + rid}." if y else "")
                labs = [lab(f"A unicorn named Zed{rid} arrived in {1900 + rid}.", text, "Evident Baseless Info",
                            implicit_true=bool(rng.random() < 0.3), meta="EVIDENT BASELESS INFO\nnote")] if y else []
                responses.append(resp(str(rid), src["source_id"], text, labs, split=split, model=g,
                                      quality="truncated" if rid % 37 == 0 else "good"))
                rid += 1
    return sources, responses


@pytest.fixture(scope="module")
def pipeline(project_config, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rt7c")
    cfg = copy.deepcopy(project_config)
    for name, ds in cfg["datasets"].items():
        ds["raw_dir"] = str(tmp / "data" / "raw" / name)
        ds["processed_dir"] = str(tmp / "data" / "processed" / name)
    cfg["outputs"] = {k: str(tmp / v) for k, v in cfg["outputs"].items()}
    cfg["observability"]["logging"]["log_file"] = str(tmp / "logs" / "test.log")
    sources, responses = _synthetic_raw()
    payloads = {"dataset/response.jsonl": jsonl(responses), "dataset/source_info.jsonl": jsonl(sources),
                "LICENSE": b"MIT License\n", "paper.pdf": b"%PDF-1.5 fake"}
    rt = cfg["datasets"]["ragtruth"]
    rt["source_files"] = {"response.jsonl": spec(payloads["dataset/response.jsonl"], "dataset/response.jsonl"),
                          "source_info.jsonl": spec(payloads["dataset/source_info.jsonl"], "dataset/source_info.jsonl"),
                          "docs/LICENSE": spec(payloads["LICENSE"], "LICENSE")}
    rt["documents"] = {"docs/paper.pdf": {"url": "https://example.org/paper.pdf", "role": "paper",
                                          "size_bytes": len(payloads["paper.pdf"]),
                                          "sha256": sha256_bytes(payloads["paper.pdf"])}}
    s = ragtruth_settings(cfg)
    download_ragtruth(s["raw_dir"], s, fetch=FakeFetch(payloads))
    run_preprocess(cfg)
    cfg["ragtruth_observability"] = {**cfg["ragtruth_observability"], "expected_total": len(responses),
                                     "results_dir": str(tmp / "results" / "observability" / "ragtruth")}
    obs = OBS.run(cfg)
    assert obs["audit"]["passed"]
    cfg["ragtruth_detection"] = {**cfg["ragtruth_detection"], "observability_run_dir": str(obs["output_dir"]),
                                 "expected_total": len(responses), "n_boot": 20, "C_grid": [0.1, 1.0],
                                 "results_dir": str(tmp / "results" / "detection" / "ragtruth")}
    res = R.run(cfg)
    return cfg, s, obs, res


REQUIRED = ("experiment_config.json", "split_manifest.json", "feature_allowlists.json", "label_statistics.csv",
            "excluded_records.csv", "model_results.csv", "per_model_results.csv", "feature_analysis.csv",
            "threshold_metadata.json", "bootstrap_intervals.csv", "paired_comparisons.csv", "integrity_audit.json",
            "evaluation_report.md", "manifest.json", "figures/pr_curves_primary.png",
            "figures/confusion_matrices_primary_lr_full.png")


def test_end_to_end_outputs_and_audit(pipeline):
    cfg, s, obs, res = pipeline
    out = res["output_dir"]
    for name in REQUIRED:
        assert (out / name).exists(), name
    audit = json.loads((out / "integrity_audit.json").read_text())
    assert audit["passed"], {k: v for k, v in audit["checks"].items() if not v["ok"]}
    man = json.loads((out / "manifest.json").read_text())
    assert man["llm_or_api_calls"] == 0 and man["inputs"]["observability_run_id"] == obs["run_id"]
    assert man["inputs"]["processed_files_sha256"]["ragtruth_responses.jsonl"]
    mr = pd.read_csv(out / "model_results.csv")
    assert set(mr.task) == set(ALL_TASKS) and set(mr.experiment) == set(E.EXPERIMENTS)
    pm = pd.read_csv(out / "per_model_results.csv")
    assert set(pm.analysis) >= {"per_generator_primary", "exploratory_leave_one_model_out",
                                "diagnostic_generator_identity_prior"}
    excl = pd.read_csv(out / "excluded_records.csv")
    assert set(excl.experiment) == {"sensitivity_quality_good"} and (excl.quality != "good").all()
    report = (out / "evaluation_report.md").read_text()
    for heading in ("Primary results", "implicit_true", "quality == good", "confounding", "leave-one-model-out"):
        assert heading in report


def test_end_to_end_reproducible_and_never_overwrites(pipeline):
    cfg, s, obs, res = pipeline
    proc_before = {p.name: p.read_bytes() for p in Path(s["processed_dir"]).iterdir() if p.is_file()}
    res2 = R.run(cfg)
    assert res2["output_dir"] != res["output_dir"] and (res["output_dir"] / "manifest.json").exists()
    a = pd.read_csv(res["output_dir"] / "model_results.csv")
    b = pd.read_csv(res2["output_dir"] / "model_results.csv")
    pd.testing.assert_frame_equal(a, b)
    assert proc_before == {p.name: p.read_bytes() for p in Path(s["processed_dir"]).iterdir() if p.is_file()}


def test_refuses_tampered_7b_run(pipeline, tmp_path):
    cfg, s, obs, res = pipeline
    import shutil
    bad = tmp_path / "obs_copy"
    shutil.copytree(obs["output_dir"], bad)
    p = bad / "runtime_quality_signals.csv"
    p.write_text(p.read_text().replace(",0.5,", ",0.6,", 1) + "\n")
    with pytest.raises(D.DetectionInputError):
        R.run(cfg, observability_run_dir=bad)


def test_refuses_processed_files_that_differ_from_7b_inputs(pipeline):
    cfg, s, obs, res = pipeline
    p = Path(s["processed_dir"]) / "ragtruth_exclusions.jsonl"
    original = p.read_bytes()
    try:
        p.write_bytes(original + b"{}\n")
        with pytest.raises(D.DetectionInputError):
            D.verify_processed(Path(s["processed_dir"]), json.loads((obs["output_dir"] / "manifest.json").read_text()))
    finally:
        p.write_bytes(original)


def test_label_smuggled_into_a_feature_column_is_caught(pipeline):
    cfg, s, obs, res = pipeline
    ds = res["dataset"]
    assert AU.check_matrix_matches_7b_table(ds)["ok"]
    X2 = ds.X.copy()
    X2["rq_word_count"] = ds.labels["strict"].to_numpy()
    assert not AU.check_matrix_matches_7b_table(replace(ds, X=X2))["ok"]


def test_annotation_changes_do_not_change_features_end_to_end(pipeline):
    cfg, s, obs, res = pipeline
    r = AU.check_annotation_invariance(res["dataset"], Path(s["processed_dir"]), every=3)
    assert r["ok"] and r["labels_flipped"] > 0
