"""Tests for RAGTruth runtime-quality observability signals (Milestone 7B).

Synthetic inputs only (tmp paths). End-to-end tests build raw + processed files
through the 7A pipeline with a fake fetch (no network). One optional read-only
test checks the real processed files when present.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.ragtruth.download import RAGTruthIntegrityError, download_ragtruth, sha256_file
from src.data.ragtruth.pipeline import run_preprocess

from src.observability.ragtruth import analysis as A
from src.observability.ragtruth import integrity as I
from src.observability.ragtruth import run as R
from src.observability.ragtruth.common import (
    CONTEXT_KEYS,
    canonical_number,
    common_signals,
    numbers,
)
from src.observability.ragtruth.data2txt import data2txt_signals, source_numbers
from src.observability.ragtruth.extract import extract_signals
from src.observability.ragtruth.features import (
    ALL_FEATURES,
    ALL_TASKS,
    ANNOTATION_FIELDS,
    LeakageError,
    COMMON_ALLOWLIST,
    OPERATIONAL_INTERFACE,
    PROVENANCE_COLUMNS,
    REGISTRY,
    RUNTIME_QUALITY,
    TASK_ALLOWLISTS,
    audit_feature_columns,
    features_for_task,
    forbidden_reason,
)
from src.observability.ragtruth.inputs import (
    RUNTIME_INPUT_FIELDS,
    RuntimeInput,
    RuntimeInputError,
    build_runtime_input,
    flatten_structured,
)
from src.observability.ragtruth.qa import qa_signals
from src.observability.ragtruth.summary import requested_word_limit, summary_signals
from tests.test_ragtruth_data import rt_env  # noqa: F401  (fixture re-use)

REAL_PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed" / "ragtruth"

PASSAGES = ("passage 1: Rice is boiled in water for 18 minutes.\n\n"
            "passage 2: Brown rice needs 45 minutes.\n\npassage 3: Salt is optional.\n\n")
QA_PROMPT = ("Briefly answer the following question:\nhow long to boil rice\nBear in mind that your response "
             "should be strictly based on the following three passages:\n" + PASSAGES +
             "In case the passages do not contain the necessary information to answer the question, please reply "
             "with: \"Unable to answer based on given passages.\"\noutput:")
ARTICLE = ("The city council approved a new bridge on Monday. The project will cost 12 million dollars. "
           "Construction starts in 2025. Residents welcomed the decision. Critics worry about traffic.")
D2T = {"name": "Blue Cafe", "address": "1 Main St", "city": "Springfield", "state": "IL",
       "categories": "Coffee & Tea, Breakfast & Brunch",
       "hours": {"Monday": "7:0-15:0", "Tuesday": "7:0-15:0"},
       "attributes": {"WiFi": None, "OutdoorSeating": True, "RestaurantsTakeOut": True, "Alcohol": None},
       "business_stars": 4.5,
       "review_info": [{"review_stars": 5.0, "review_date": "2021-01-01", "review_text": "Great coffee."}]}


def qa_src(prompt=QA_PROMPT, q="how long to boil rice", p=PASSAGES):
    return {"source_id": "q1", "task_type": "QA", "prompt": prompt, "source_info": {"question": q, "passages": p}}


def sum_src(article=ARTICLE, limit=20):
    return {"source_id": "s1", "task_type": "Summary", "source_info": article,
            "prompt": f"Summarize the following news within {limit} words:\n{article}\noutput:"}


def d2t_src(data=None):
    return {"source_id": "d1", "task_type": "Data2txt", "prompt": "Write an overview.\nOverview:",
            "source_info": copy.deepcopy(D2T) if data is None else data}


def sig(src, text):
    return extract_signals(build_runtime_input(src, text))


# ---------------------------------------------------------------------------
# Runtime input object
# ---------------------------------------------------------------------------
def test_runtime_input_fields_per_task():
    qa = build_runtime_input(qa_src(), "x")
    assert (qa.question, qa.context_text, qa.structured_data) == ("how long to boil rice", PASSAGES, None)
    s = build_runtime_input(sum_src(), "x")
    assert s.question is None and s.context_text == ARTICLE
    d = build_runtime_input(d2t_src(), "x")
    assert d.structured_data == D2T and "Outdoor Seating" in d.context_text
    assert tuple(RuntimeInput.__dataclass_fields__) == RUNTIME_INPUT_FIELDS


def test_runtime_input_rejects_bad_shapes():
    with pytest.raises(RuntimeInputError):
        build_runtime_input({"task_type": "QA", "source_info": "text"}, "x")
    with pytest.raises(RuntimeInputError):
        build_runtime_input({"task_type": "Data2txt", "source_info": "text"}, "x")
    with pytest.raises(RuntimeInputError):
        build_runtime_input({"task_type": "Chat", "source_info": {}}, "x")


def test_extractor_accepts_only_runtime_input():
    with pytest.raises(TypeError):
        extract_signals({"task_type": "QA", "response": "x", "labels": []})


def test_flatten_structured_skips_json_null_and_bool():
    text = flatten_structured({"WiFi": None, "OutdoorSeating": True, "stars": 4.5, "name": "A"})
    assert text.split("\n") == ["Wi Fi", "Outdoor Seating", "stars", "4.5", "name", "A"]


def test_input_immutability_and_determinism():
    src = d2t_src()
    before = copy.deepcopy(src)
    inp = build_runtime_input(src, "Blue Cafe in Springfield opens Monday at 7.")
    inp.structured_data["name"] = "mutated"  # the runtime copy, not the source
    assert src == before
    a = sig(src, "Blue Cafe opens at 7.")
    b = sig(copy.deepcopy(src), "Blue Cafe opens at 7.")
    assert a == b and src == before


# ---------------------------------------------------------------------------
# Common signals
# ---------------------------------------------------------------------------
def test_structure_signals():
    s = common_signals("First sentence here. Second one is longer than the first.\n\n- item one\n- item two", None)
    assert s["sentence_count"] == 4 and s["paragraph_count"] == 2 and s["list_item_count"] == 2
    assert s["max_sentence_words"] == 7 and s["is_empty"] == 0 and s["is_near_empty"] == 0
    assert s["word_count"] == 14 and s["char_count"] == len(
        "First sentence here. Second one is longer than the first.\n\n- item one\n- item two")


def test_empty_and_short_responses():
    e = common_signals("   ", "some context")
    assert e["is_empty"] == 1 and e["is_near_empty"] == 1 and e["word_count"] == 0
    assert e["mean_sentence_words"] is None and e["flesch_reading_ease"] is None
    assert e["ends_with_terminal_punctuation"] is None and e["context_unigram_overlap"] is None
    s = common_signals("Yes.", "context")
    assert s["is_empty"] == 0 and s["is_near_empty"] == 1 and s["flesch_reading_ease"] is None
    assert s["sentence_words_std"] is None and s["ends_with_terminal_punctuation"] == 1


def test_repetition_signals():
    s = common_signals("The cat sat on the mat. The cat sat on the mat. A dog barked.", None)
    assert s["repeated_sentence_count"] == 1 and s["repeated_sentence_ratio"] == pytest.approx(1 / 3)
    assert s["duplicate_trigram_ratio"] > 0 and s["longest_repeated_phrase_words"] >= 6
    u = common_signals("Every word here is entirely different from others.", None)
    assert u["repeated_sentence_count"] == 0 and u["duplicate_trigram_ratio"] == 0


def test_linguistic_and_readability_signals():
    s = common_signals("NASA said 3 rockets (and 2 probes launched!! Really", None)
    assert s["unbalanced_brackets"] == 1 and s["unusual_punctuation_runs"] == 1
    assert s["numeric_token_count"] == 2 and s["ends_with_terminal_punctuation"] == 0
    assert 0 < s["uppercase_ratio"] < 1
    r = common_signals("The quick brown fox jumps over the lazy dog. It was a sunny day.", None)
    for k in ("flesch_reading_ease", "flesch_kincaid_grade", "automated_readability_index"):
        assert isinstance(r[k], float)


def test_numbers_are_canonicalised():
    assert canonical_number("1,200") == "1200" and canonical_number("3.0") == "3" and canonical_number("07") == "7"
    assert numbers("It cost $1,200 in 2021 and 3.0 more") == ["1200", "2021", "3"]


def test_context_overlap_signals():
    ctx = "The council approved the bridge on Monday at a cost of 12 million."
    copied = common_signals("The council approved the bridge on Monday.", ctx)
    assert copied["context_unigram_overlap"] == 1.0 and copied["novel_content_word_ratio"] == 0
    assert copied["novel_bigram_ratio"] == 0 and copied["novel_number_ratio"] is None
    novel = common_signals("Aliens built the bridge for 99 million.", ctx)
    assert novel["novel_content_word_ratio"] == 0.5  # aliens, built / aliens, built, bridge, million
    assert novel["novel_number_ratio"] == 1.0  # 99 is not in the context
    assert 0 < novel["context_content_coverage"] < 1
    assert copied["response_context_length_ratio"] == pytest.approx(7 / 13)


def test_null_context_gives_null_context_features():
    s = common_signals("Some answer text here.", None)
    assert all(s[k] is None for k in CONTEXT_KEYS)
    assert s["word_count"] == 4  # response-only features still computed


# ---------------------------------------------------------------------------
# Task-specific signals
# ---------------------------------------------------------------------------
def test_qa_signals():
    s = qa_signals("how long to boil rice", PASSAGES, QA_PROMPT,
                   "According to passage 1, rice is boiled for 18 minutes.")
    assert s["qa_question_word_count"] == 5 and s["qa_passage_citation_count"] == 1
    assert s["qa_refusal_exact"] == 0 and s["qa_refusal_phrase"] == 0
    assert s["qa_question_content_overlap"] == pytest.approx(1 / 3)  # {long, boil, rice} -> rice
    # content {according, passage, rice, boiled, minutes}; passage 1 text (label stripped) has 3 of 5
    assert s["qa_best_passage_content_overlap"] == pytest.approx(0.6)
    r = qa_signals("q", PASSAGES, QA_PROMPT, "Unable to answer based on given passages.")
    assert r["qa_refusal_exact"] == 1 and r["qa_refusal_phrase"] == 1
    p = qa_signals("q", PASSAGES, QA_PROMPT, "The passages do not provide this information.")
    assert p["qa_refusal_exact"] == 0 and p["qa_refusal_phrase"] == 1


def test_qa_missing_question_and_passages_are_null():
    s = qa_signals(None, None, None, "Some answer.")
    assert s["qa_question_word_count"] is None and s["qa_question_terms_in_context"] is None
    assert s["qa_best_passage_content_overlap"] is None and s["qa_refusal_exact"] == 0


def test_summary_signals():
    assert requested_word_limit("Summarize within 73 words:") == 73 and requested_word_limit("no limit") is None
    s = summary_signals(ARTICLE, "Summarize the news within 5 words:", "The council approved a new bridge on Monday.")
    assert s["sum_requested_word_limit"] == 5 and s["sum_exceeds_word_limit"] == 1
    assert s["sum_length_to_limit_ratio"] == pytest.approx(8 / 5)
    assert s["sum_lead_content_overlap"] == 1.0
    n = summary_signals(None, "no limit given", "Text.")
    assert n["sum_requested_word_limit"] is None and n["sum_exceeds_word_limit"] is None
    assert n["sum_lead_content_overlap"] is None


def test_data2txt_signals_and_json_nulls():
    text = "Blue Cafe in Springfield serves coffee & tea, has outdoor seating, take out and free WiFi. Open Monday at 7."
    s = data2txt_signals(copy.deepcopy(D2T), text)
    # leaves (excluding review_info): name address city state categories hours.Monday hours.Tuesday
    # 4 attributes + business_stars = 12, of which 2 null
    assert s["d2t_source_field_count"] == 12 and s["d2t_source_null_field_count"] == 2
    assert s["d2t_review_count"] == 1 and s["d2t_hours_available"] == 1
    assert s["d2t_name_mentioned"] == 1 and s["d2t_city_mentioned"] == 1
    assert s["d2t_category_mention_ratio"] == 0.5
    assert s["d2t_attribute_mention_ratio"] == 1.0  # OutdoorSeating, TakeOut
    assert s["d2t_null_attribute_mention_count"] == 1  # WiFi is JSON null in the source but mentioned
    assert s["d2t_novel_number_count"] == 0  # 7 appears in hours "7:0"
    assert s["d2t_day_name_mention_count"] == 1


def test_data2txt_numbers_include_12_hour_times_and_novel_numbers():
    assert {"15", "3", "7", "4.5"} <= source_numbers(D2T)
    s = data2txt_signals(copy.deepcopy(D2T), "Open until 3 pm, rated 4.5 by 250 people.")
    assert s["d2t_novel_number_count"] == 1 and s["d2t_novel_number_ratio"] == pytest.approx(1 / 3)


def test_data2txt_missing_source_attributes_are_null():
    s = data2txt_signals({"name": "X"}, "X is nice on sunday")
    assert s["d2t_city_mentioned"] is None and s["d2t_category_mention_ratio"] is None
    assert s["d2t_attribute_mention_ratio"] is None and s["d2t_hours_available"] == 0
    assert s["d2t_day_name_mention_count"] == 1
    none = data2txt_signals(None, "text")
    assert none["d2t_source_field_count"] is None and none["d2t_day_name_mention_count"] == 0


# ---------------------------------------------------------------------------
# Cross-task schema and allowlists
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("task,src", [("QA", qa_src()), ("Summary", sum_src()), ("Data2txt", d2t_src())])
def test_non_applicable_task_columns_are_null_not_zero(task, src):
    out = sig(src, "Blue Cafe approved rice for 18 minutes.")
    assert list(out) == ALL_FEATURES
    for other in ALL_TASKS:
        if other != task:
            assert all(out[f] is None for f in TASK_ALLOWLISTS[other]), other
    assert any(out[f] is not None for f in TASK_ALLOWLISTS[task])


def test_allowlists_are_common_plus_task_and_disjoint():
    assert ALL_FEATURES == COMMON_ALLOWLIST + [f for t in ALL_TASKS for f in TASK_ALLOWLISTS[t]]
    assert len(set(ALL_FEATURES)) == len(ALL_FEATURES)
    for t in ALL_TASKS:
        assert features_for_task(t) == COMMON_ALLOWLIST + TASK_ALLOWLISTS[t]
    assert all(REGISTRY[f].category == RUNTIME_QUALITY and REGISTRY[f].computed for f in ALL_FEATURES)
    assert all(forbidden_reason(f) is None for f in ALL_FEATURES)
    assert not (set(PROVENANCE_COLUMNS) & set(ALL_FEATURES))
    assert all(not op.computed for op in OPERATIONAL_INTERFACE)


@pytest.mark.parametrize("bad", ["quality", "derived_hallucination", "labels", "spans", "implicit_true",
                                 "due_to_null", "derived_official_baseline_eligible", "model", "temperature",
                                 "split", "response_id", "op_latency_ms"])
def test_feature_audit_rejects_annotation_and_identifier_columns(bad):
    assert forbidden_reason(bad) is not None
    with pytest.raises(LeakageError):
        audit_feature_columns(ALL_FEATURES + [bad], expected=ALL_FEATURES + [bad])


def test_annotation_fields_are_never_runtime_inputs():
    assert all(f.name not in RUNTIME_INPUT_FIELDS for f in ANNOTATION_FIELDS)
    assert I.check_extractor_structure()["ok"]


# ---------------------------------------------------------------------------
# Leakage: adversarial annotation perturbation
# ---------------------------------------------------------------------------
def synthetic_processed():
    sources = {s["source_id"]: s for s in (qa_src(), sum_src(), d2t_src())}
    texts = [("1", "q1", "Rice boils for 18 minutes.", "QA"), ("2", "q1", "Unable to answer based on given passages.", "QA"),
             ("3", "s1", "The council approved a bridge.", "Summary"), ("4", "d1", "Blue Cafe has WiFi.", "Data2txt")]
    responses = [{"response_id": rid, "source_id": sid, "task_type": t, "source": "X", "model": "m", "temperature": 0.7,
                  "split": "train", "response": text, "quality": "good", "original_labels": [], "spans": [],
                  "derived_hallucination": False, "derived_official_baseline_eligible": True}
                 for rid, sid, text, t in texts]
    return sources, responses


def test_changing_annotations_does_not_change_features():
    sources, responses = synthetic_processed()
    table = R.build_table(responses, sources)
    perturbed = I.perturb_annotations(responses)
    assert all(p["derived_hallucination"] != r["derived_hallucination"] for p, r in zip(perturbed, responses))
    assert all(p["response"] == r["response"] for p, r in zip(perturbed, responses))
    again = R.build_table(perturbed, sources)
    pd.testing.assert_frame_equal(table, again)
    assert I.check_annotation_invariance(table, lambda rs: R.build_table(rs, sources), responses)["ok"]


def test_table_contains_no_annotation_columns():
    sources, responses = synthetic_processed()
    table = R.build_table(responses, sources)
    assert list(table.columns) == PROVENANCE_COLUMNS + ALL_FEATURES
    assert I.check_feature_columns(list(table.columns))["ok"]
    assert not {"quality", "derived_hallucination", "spans", "original_labels"} & set(table.columns)


def test_changing_response_text_changes_features():
    sources, responses = synthetic_processed()
    r2 = copy.deepcopy(responses)
    r2[0]["response"] = "Rice boils for 99 minutes on Mars."
    a, b = R.build_table(responses, sources), R.build_table(r2, sources)
    assert I.same_values(a.iloc[0], b.iloc[0], ALL_FEATURES)  # the extractor really reads the response


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------
def test_identification_risk_flags_task_identifying_feature():
    rows = []
    for i in range(30):
        for t, val in (("QA", 1.0), ("Summary", 2.0), ("Data2txt", 3.0)):
            r = {f: None for f in ALL_FEATURES}
            r.update({"task_type": t, "model": f"m{i % 2}", "rq_word_count": val + i * 1e-3})
            rows.append(r)
    ident = A.identification_risk(pd.DataFrame(rows), 0.25)
    hit = ident[(ident["analysis"] == "identifies_task_eta2_ranks_train") & (ident["feature_a"] == "rq_word_count")]
    assert bool(hit["identification_flag"].iloc[0]) and hit["eta2"].iloc[0] > 0.8


# ---------------------------------------------------------------------------
# End to end (synthetic raw -> 7A processed -> 7B run)
# ---------------------------------------------------------------------------
@pytest.fixture
def obs_env(rt_env, tmp_path):  # noqa: F811
    cfg, s, fetch = rt_env
    download_ragtruth(s["raw_dir"], s, fetch=fetch)
    run_preprocess(cfg)
    cfg = copy.deepcopy(cfg)
    cfg["ragtruth_observability"] = {**cfg["ragtruth_observability"], "expected_total": 6,
                                     "results_dir": str(tmp_path / "results" / "observability" / "ragtruth")}
    return cfg, s


REQUIRED_OUTPUTS = ("runtime_quality_signals.csv", "feature_metadata.json", "feature_allowlists.json",
                    "summary_statistics.json", "distribution_by_split.csv", "distribution_by_task.csv",
                    "distribution_by_model.csv", "correlation_analysis.csv", "integrity_audit.json", "report.md",
                    "manifest.json")


def test_run_processes_all_records_and_writes_outputs(obs_env):
    cfg, s = obs_env
    raw_before = {p: p.read_bytes() for p in Path(s["raw_dir"]).rglob("*") if p.is_file()}
    proc_before = {p: p.read_bytes() for p in Path(s["processed_dir"]).rglob("*") if p.is_file()}
    res = R.run(cfg)
    out = res["output_dir"]
    for name in REQUIRED_OUTPUTS:
        assert (out / name).exists(), name
    audit = res["audit"]
    assert audit["passed"], json.dumps(audit, default=str)[:2000]
    table = pd.read_csv(out / "runtime_quality_signals.csv", dtype={"response_id": str})
    assert len(table) == 6 and sorted(table["response_id"]) == ["1", "2", "3", "4", "5", "6"]
    assert list(table.columns) == PROVENANCE_COLUMNS + ALL_FEATURES
    assert table.groupby("split").size().to_dict() == {"test": 2, "train": 4}
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["llm_or_api_calls"] == 0 and manifest["rows"] == 6
    for name, h in manifest["output_files_sha256"].items():
        assert sha256_file(out / name) == h
    assert raw_before == {p: p.read_bytes() for p in Path(s["raw_dir"]).rglob("*") if p.is_file()}
    assert proc_before == {p: p.read_bytes() for p in Path(s["processed_dir"]).rglob("*") if p.is_file()}
    # a second run never overwrites the first
    res2 = R.run(cfg)
    assert res2["output_dir"] != out and (out / "manifest.json").exists()
    t2 = pd.read_csv(res2["output_dir"] / "runtime_quality_signals.csv", dtype={"response_id": str})
    pd.testing.assert_frame_equal(table, t2)


def test_run_refuses_modified_processed_file(obs_env):
    cfg, s = obs_env
    p = Path(s["processed_dir"]) / "ragtruth_responses.jsonl"
    p.write_bytes(p.read_bytes().replace(b"Monday", b"Sunday", 1))
    with pytest.raises(R.InputIntegrityError):
        R.run(cfg)
    assert not Path(cfg["ragtruth_observability"]["results_dir"]).exists()


def test_run_refuses_modified_raw_file(obs_env):
    cfg, s = obs_env
    p = Path(s["raw_dir"]) / "source_info.jsonl"
    p.write_bytes(p.read_bytes() + b"\n")
    with pytest.raises(RAGTruthIntegrityError):
        R.run(cfg)


def test_run_refuses_tampered_manifest_counts(obs_env):
    cfg, s = obs_env
    m = Path(s["processed_dir"]) / "preprocessing_manifest.json"
    d = json.loads(m.read_text())
    d["counts"]["responses"] = 7
    m.write_text(json.dumps(d))
    with pytest.raises(R.InputIntegrityError):
        R.run(cfg)


def test_coverage_and_split_checks_detect_problems(obs_env):
    cfg, _ = obs_env
    inp = R.load_inputs(cfg)
    table = R.build_table(inp["responses"], inp["sources"])
    assert I.check_coverage(table, inp["responses"], 6, 6)["ok"]
    assert not I.check_coverage(table.iloc[:-1], inp["responses"], 6, 6)["ok"]
    assert I.check_split(table, inp["responses"], inp["sources"])["ok"]
    bad = table.copy()
    bad.loc[0, "split"] = "test" if bad.loc[0, "split"] == "train" else "train"
    assert not I.check_split(bad, inp["responses"], inp["sources"])["ok"]


def test_missing_processed_manifest_is_refused(obs_env):
    cfg, s = obs_env
    (Path(s["processed_dir"]) / "preprocessing_manifest.json").unlink()
    with pytest.raises(R.InputIntegrityError):
        R.load_inputs(cfg)


# ---------------------------------------------------------------------------
# Real processed data (read-only, optional)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not (REAL_PROCESSED / "preprocessing_manifest.json").exists(), reason="real RAGTruth not processed")
def test_real_processed_inputs_verify(project_config):
    inp = R.load_inputs(project_config)
    assert len(inp["responses"]) == 17790 and len(inp["sources"]) == 2965
