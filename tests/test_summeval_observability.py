"""Tests for the SummEval runtime quality signals (Milestone 6D).

Unit tests use small hand-written texts. Pipeline tests build a SYNTHETIC
processed SummEval fixture (shared with the 6C tests), run the 6C degradation
framework on it in a temp dir, then the 6D pipeline. One test reads the real
6C run (read-only) and is skipped if it is absent. No network or API access.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import pandas as pd
import pytest

from src.config import get_dataset_config, load_config
from src.faults.summeval import run as FR
from src.observability.summeval import features as F
from src.observability.summeval import integrity as I
from src.observability.summeval import run as R
from src.observability.summeval import signals as S
from src.observability.summeval.signals import compute_signals
from src.schemas import SummEvalOperationalSignals
from tests.test_summeval_faults import SPLIT_FR, _write_processed, make_fixture

ART = ("Striker Marcus Webb scored 3 goals as Rovers beat United on Saturday. "
       "Webb has scored 21 goals this season. The manager was delighted.")


def approx(a, b, tol=1e-9):
    return a is not None and abs(a - b) <= tol


# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------
def test_tokenisation_reattaches_clitics_and_keeps_numbers():
    assert S.words("team 's coach do n't care about 1,200 fans or 2.5 goals .") == \
        ["team's", "coach", "don't", "care", "about", "1,200", "fans", "or", "2.5", "goals"]
    # tokenised and untokenised forms of the same words give the same counts
    a = compute_signals("the team 's coach did n't care .", None)
    b = compute_signals("the team's coach didn't care.", None)
    assert a["word_count"] == b["word_count"] == 5  # the team's coach didn't care
    assert S.sentences("he left the u.s . then mr. smith came . ok") == ["he left the u.s .", "then mr. smith came .", "ok"]


def test_syllable_heuristic():
    assert [S.syllables(w) for w in ("cat", "table", "make", "beautiful", "2013", "the")] == [1, 2, 1, 3, 1, 1]


# ---------------------------------------------------------------------------
# A. Length and structure
# ---------------------------------------------------------------------------
def test_length_and_structure():
    t = "the cat sat on the mat . the dog barked loudly at night ."
    s = compute_signals(t, None)
    assert s["char_count"] == len(t) and s["word_count"] == 12 and s["sentence_count"] == 2
    assert s["mean_sentence_words"] == 6 and s["max_sentence_words"] == 6 and s["min_sentence_words"] == 6
    letters = sum(len(w) for w in t.replace(".", "").split())
    assert approx(s["mean_word_chars"], letters / 12)
    assert s["is_near_empty"] == 0


def test_empty_and_null_text():
    for t in ("", None, "   "):
        s = compute_signals(t, ART)
        assert s["word_count"] == 0 and s["sentence_count"] == 0 and s["is_near_empty"] == 1
        for k in ("mean_sentence_words", "mean_word_chars", "repeated_sentence_ratio", "flesch_reading_ease",
                  "uppercase_ratio", "numeric_token_ratio", "ends_with_terminal_punctuation",
                  "source_unigram_overlap", "novel_number_ratio"):
            assert s[k] is None, k
    assert compute_signals("ok then .", None)["is_near_empty"] == 1
    assert compute_signals("one two three four .", None)["is_near_empty"] == 0


def test_short_text_readability_is_null_not_fabricated():
    s = compute_signals("rovers won .", ART)
    assert s["flesch_reading_ease"] is None and s["flesch_kincaid_grade"] is None
    assert s["automated_readability_index"] is None
    assert compute_signals("!!! ...", None)["flesch_reading_ease"] is None


def test_readability_formulas():
    t = "the cat sat on the mat . the dog ran ."
    s = compute_signals(t, None)
    words, sents, syl = 9, 2, 9
    assert approx(s["flesch_reading_ease"], 206.835 - 1.015 * words / sents - 84.6 * syl / words)
    assert approx(s["flesch_kincaid_grade"], 0.39 * words / sents + 11.8 * syl / words - 15.59)
    chars = sum(len(w) for w in "the cat sat on the mat the dog ran".split())
    assert approx(s["automated_readability_index"], 4.71 * chars / words + 0.5 * words / sents - 21.43)


# ---------------------------------------------------------------------------
# B. Repetition
# ---------------------------------------------------------------------------
def test_repeated_sentences():
    t = "the club won the cup . fans cheered loudly . the club won the cup ."
    s = compute_signals(t, None)
    assert s["repeated_sentence_count"] == 1 and approx(s["repeated_sentence_ratio"], 1 / 3)
    assert s["longest_repeated_phrase_words"] == 5
    assert compute_signals("the club won . fans cheered .", None)["repeated_sentence_count"] == 0
    # case and tokenisation differences do not hide a repeat
    assert compute_signals("The club won. fans cheered . the club won .", None)["repeated_sentence_count"] == 1


def test_repeated_ngrams_and_words():
    s = compute_signals("a b c a b c d", None)
    # trigrams: abc bca cab abc bcd -> 5 occurrences, 4 distinct
    assert approx(s["duplicate_trigram_ratio"], 1 / 5)
    assert s["longest_repeated_phrase_words"] == 3
    s = compute_signals("police police police arrested the man .", None)
    # content words: police x3, arrested, man -> 5 occurrences, 3 distinct
    assert approx(s["repeated_content_word_ratio"], 2 / 5)
    assert compute_signals("one two", None)["duplicate_trigram_ratio"] is None


def test_longest_repeated_phrase_non_overlapping():
    assert S.longest_repeated_phrase("a a a".split()) == 1
    assert S.longest_repeated_phrase("a b a b".split()) == 2
    assert S.longest_repeated_phrase("a b c".split()) == 0
    assert S.longest_repeated_phrase([]) == 0


def test_repeated_sentence_start():
    t = "the police said one thing . the police said another thing . a judge agreed ."
    assert approx(compute_signals(t, None)["repeated_sentence_start_ratio"], 1 / 3)


# ---------------------------------------------------------------------------
# C. Punctuation, casing, numbers
# ---------------------------------------------------------------------------
def test_punctuation_uppercase_numeric():
    t = "Rovers won 3 - 1 , on Saturday !"
    s = compute_signals(t, None)
    non_space = [c for c in t if not c.isspace()]
    assert approx(s["punctuation_density"], 3 / len(non_space))
    letters = [c for c in t if c.isalpha()]
    assert approx(s["uppercase_ratio"], 2 / len(letters))
    assert approx(s["numeric_token_ratio"], 2 / 6)  # Rovers won 3 1 on Saturday
    assert compute_signals("1,200 people and 2.5 million", None)["numeric_token_ratio"] == 2 / 5


def test_format_signals():
    assert compute_signals("it rained , . again ; ; and !! stop .", None)["unusual_punctuation_runs"] == 3
    assert compute_signals("wait ... it rained .", None)["unusual_punctuation_runs"] == 0
    assert compute_signals("the man left the", None)["ends_with_terminal_punctuation"] == 0
    assert compute_signals("the man left .", None)["ends_with_terminal_punctuation"] == 1
    assert compute_signals('he said " go . "', None)["ends_with_terminal_punctuation"] == 1
    assert compute_signals("the man ( who left", None)["unbalanced_brackets"] == 1
    assert compute_signals("-lrb- cnn -rrb- the man left .", None)["unbalanced_brackets"] == 0
    assert compute_signals("-lrb- cnn the man left .", None)["unbalanced_brackets"] == 1


# ---------------------------------------------------------------------------
# D. Source-grounded
# ---------------------------------------------------------------------------
def test_source_overlap_calculations():
    src = "the cat sat on the mat today"
    s = compute_signals("the cat sat on a rug", src)
    # unigrams: the cat sat on a rug -> 4/6 in source
    assert approx(s["source_unigram_overlap"], 4 / 6)
    # bigrams: the-cat cat-sat sat-on on-a a-rug -> 3/5
    assert approx(s["source_bigram_overlap"], 3 / 5)
    # content words (not stopwords): cat sat rug -> rug novel -> 1/3
    assert approx(s["novel_content_word_ratio"], 1 / 3)
    # trigrams: the-cat-sat cat-sat-on sat-on-a on-a-rug -> 2 novel of 4
    assert approx(s["novel_trigram_ratio"], 2 / 4)
    # source content words: cat sat mat today -> summary covers cat sat -> 2/4
    assert approx(s["source_content_coverage"], 2 / 4)
    assert approx(s["summary_source_length_ratio"], 6 / 7)


def test_novel_numbers_and_missing_source():
    s = compute_signals("webb scored 4 goals , 21 this season , 1,200 fans", ART + " 1200 fans came.")
    assert approx(s["novel_number_ratio"], 1 / 3)  # 4 is novel; 21 and 1,200 (=1200) are in the source
    assert compute_signals("webb scored goals .", ART)["novel_number_ratio"] is None
    s = compute_signals("webb scored 3 goals .", None)
    assert all(s[k] is None for k in ("source_unigram_overlap", "source_bigram_overlap", "novel_content_word_ratio",
                                      "novel_trigram_ratio", "novel_number_ratio", "source_content_coverage",
                                      "summary_source_length_ratio"))
    assert compute_signals("webb scored 3 goals .", "   ")["source_unigram_overlap"] is None


def test_no_nan_or_inf_ever():
    for t in ("", ".", "!!!", "a", "1 2 3", "A" * 500, "x . " * 200, "-lrb- -rrb-"):
        for src in (None, "", "y", ART):
            for v in compute_signals(t, src).values():
                assert v is None or (isinstance(v, (int, float)) and math.isfinite(v))


def test_signal_keys_match_allowlist():
    keys = list(compute_signals("a b c .", ART))
    assert sorted(F.PREFIX + k for k in keys) == sorted(F.RUNTIME_QUALITY_ALLOWLIST)
    assert list(R.signal_fn("a b c .", ART)) == F.RUNTIME_QUALITY_ALLOWLIST


# ---------------------------------------------------------------------------
# Allowlist and leakage
# ---------------------------------------------------------------------------
def test_allowlist_is_clean_and_registered():
    assert F.audit_feature_columns(list(F.RUNTIME_QUALITY_ALLOWLIST))["passed"]
    assert len(F.RUNTIME_QUALITY_ALLOWLIST) == len(set(F.RUNTIME_QUALITY_ALLOWLIST)) == 30
    for f in F.RUNTIME_QUALITY_ALLOWLIST:
        assert F.REGISTRY[f].category == F.RUNTIME_QUALITY and F.forbidden_reason(f) is None
    assert not set(F.PROVENANCE_COLUMNS) & set(F.RUNTIME_QUALITY_ALLOWLIST)
    cats = {f.category for f in F.REGISTRY.values()}
    assert cats == set(F.CATEGORIES)


@pytest.mark.parametrize("bad", [
    "degradation_type", "is_degraded", "injection_label", "transformation_metadata", "case_id",
    "original_case_id", "document_id", "system_id", "split", "text_sha256", "expert_coherence_mean",
    "crowd_relevance", "rouge1_f_orig", "bertscore_f_multi11", "reference_overlap", "human_score",
    "rq_rouge_like", "rq_degraded_hint", "rq_label", "op_latency_ms", "rq_donor_overlap", "consistency",
])
def test_adversarial_columns_rejected(bad):
    with pytest.raises(F.LeakageError):
        F.audit_feature_columns(F.RUNTIME_QUALITY_ALLOWLIST + [bad])
    assert F.forbidden_reason(bad) is not None or F.REGISTRY.get(bad) is None or \
        F.REGISTRY[bad].category != F.RUNTIME_QUALITY


def test_unregistered_innocent_looking_column_rejected():
    with pytest.raises(F.LeakageError):
        F.audit_feature_columns(F.RUNTIME_QUALITY_ALLOWLIST + ["rq_sentence_entropy"])
    with pytest.raises(F.LeakageError):  # missing a column / reordered
        F.audit_feature_columns(F.RUNTIME_QUALITY_ALLOWLIST[1:])
    with pytest.raises(F.LeakageError):
        F.audit_feature_columns(list(reversed(F.RUNTIME_QUALITY_ALLOWLIST)))


def test_table_with_label_column_fails_audit():
    cols = F.PROVENANCE_COLUMNS + F.RUNTIME_QUALITY_ALLOWLIST
    assert I.check_feature_columns(cols)["ok"]
    assert not I.check_feature_columns(cols + ["degradation_type"])["ok"]
    assert not I.check_feature_columns(cols + ["is_degraded"])["ok"]
    assert not I.check_feature_columns(cols[1:] + ["case_id"])["ok"]  # provenance moved into features


def test_signal_function_receives_only_text_and_source():
    res = I.check_signal_function_inputs()
    assert res["ok"] and res["parameters"] == ["summary", "source"]
    assert set(res["imports"]) <= I.ALLOWED_SIGNAL_IMPORTS  # no src.faults / evaluation / references


def test_label_encoding_detector_catches_adversarial_feature():
    labels = pd.Series(["none", "repetition", "none", "truncation"])
    table = pd.DataFrame({f: [0.3, 0.1, 0.7, 0.2] for f in F.RUNTIME_QUALITY_ALLOWLIST})
    assert I.check_label_not_encoded(table, labels)["ok"]
    table["rq_word_count"] = [0.0, 1.0, 0.0, 1.0]  # equals is_degraded
    assert not I.check_label_not_encoded(table, labels)["ok"]


def test_same_text_same_features_regardless_of_label():
    t, src = "the club won the cup . the club won the cup .", ART
    a, b = R.signal_fn(t, src), R.signal_fn(t, src)
    assert a == b
    rows = pd.DataFrame([{"case_id": "x::repetition::s1", "text_sha256": "h", "source_sha256": "s", **a},
                         {"case_id": "y::original", "text_sha256": "h", "source_sha256": "s", **b}])
    assert I.check_text_identity(rows)["ok"]
    rows.loc[1, "rq_word_count"] = 999
    assert not I.check_text_identity(rows)["ok"]


def test_operational_interface_never_invented():
    o = SummEvalOperationalSignals()
    assert o.telemetry_source == "not_available" and o.latency_ms is None and o.input_tokens is None
    with pytest.raises(Exception):
        SummEvalOperationalSignals(latency_ms=12.0)
    assert SummEvalOperationalSignals(telemetry_source="real_inference", latency_ms=12.0).latency_ms == 12.0
    assert all(not f.computed and f.category == F.RUNTIME_OPERATIONAL for f in F.OPERATIONAL_INTERFACE)


# ---------------------------------------------------------------------------
# Pipeline on a synthetic 6C run
# ---------------------------------------------------------------------------
@pytest.fixture
def obs_config(tmp_config, tmp_path):
    cfg = copy.deepcopy(tmp_config)
    docs, recs = make_fixture()
    _write_processed(get_dataset_config(cfg, "summeval")["processed_dir"], docs, recs)
    cfg["summeval_faults"]["results_dir"] = str(tmp_path / "results" / "faults" / "summeval")
    cfg["summeval_faults"]["split"]["fractions"] = dict(SPLIT_FR)
    fr = FR.run(cfg, require_raw_check=False)
    cfg["summeval_observability"]["fault_run_dir"] = str(fr["output_dir"])
    cfg["summeval_observability"]["results_dir"] = str(tmp_path / "results" / "observability" / "summeval")
    cfg["summeval_observability"]["require_raw_check"] = False
    cfg["_fault_run"] = fr
    return cfg


EXPECTED_FILES = {"runtime_quality_signals.csv", "feature_metadata.json", "feature_allowlist.json",
                  "summary_statistics.json", "distribution_by_split.csv", "distribution_by_case_type.csv",
                  "correlation_analysis.csv", "integrity_audit.json", "report.md", "manifest.json"}


def _snapshot(path: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(Path(path).iterdir()) if p.is_file()}


def test_pipeline_end_to_end(obs_config):
    fr = obs_config["_fault_run"]
    processed = get_dataset_config(obs_config, "summeval")["processed_dir"]
    before_p, before_f = _snapshot(processed), _snapshot(fr["output_dir"])
    res = R.run(obs_config)
    out = res["output_dir"]
    assert EXPECTED_FILES == {p.name for p in out.iterdir()}
    # immutability of inputs
    assert _snapshot(processed) == before_p and _snapshot(fr["output_dir"]) == before_f
    audit = json.loads((out / "integrity_audit.json").read_text())
    assert audit["passed"], {k: v for k, v in audit["checks"].items() if not v["ok"]}
    # all records, nothing dropped, excluded stay excluded
    table = pd.read_csv(out / "runtime_quality_signals.csv")
    assert len(table) == len(fr["cases"]) == fr["statistics"]["total_cases"]
    assert set(table["case_id"]) == {c.case_id for c in fr["cases"]}
    excluded_pairs = {(e.original_record_id, e.degradation_type.value) for e in fr["excluded"]}
    assert excluded_pairs and not any(f"{r}::{t}::" in cid for cid in table["case_id"] for r, t in excluded_pairs)
    # feature matrix = allowlist; no label columns
    feats = [c for c in table.columns if c not in F.PROVENANCE_COLUMNS]
    assert feats == F.RUNTIME_QUALITY_ALLOWLIST
    assert json.loads((out / "feature_allowlist.json").read_text())["features"] == feats
    for col in ("degradation_type", "is_degraded", "injection_label", "transformation_method", "human_ratings_apply"):
        assert col not in table.columns
    # split integrity
    split = json.loads((fr["output_dir"] / "document_split.json").read_text())["document_ids"]
    doc_split = {d: s for s, ids in split.items() for d in ids}
    assert (table["document_id"].map(doc_split) == table["split"]).all()
    assert table.groupby("document_id")["split"].nunique().max() == 1
    # manifest hashes
    m = json.loads((out / "manifest.json").read_text())
    assert m["llm_or_api_calls"] == 0 and "not_available" in m["operational_telemetry"]
    for name, h in m["output_files_sha256"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == h
    assert set(m["output_files_sha256"]) == EXPECTED_FILES - {"manifest.json"}
    # case-type breakdown is marked offline-only
    bt = pd.read_csv(out / "distribution_by_case_type.csv")
    assert set(bt["use"]) == {"offline_analysis_only"}
    report = (out / "report.md").read_text()
    assert "proxies" in report and "NOT available" in report


def test_pipeline_is_deterministic(obs_config):
    a = R.run(obs_config)
    b = R.run(obs_config)
    assert a["output_dir"] != b["output_dir"]
    ta = (a["output_dir"] / "runtime_quality_signals.csv").read_bytes()
    tb = (b["output_dir"] / "runtime_quality_signals.csv").read_bytes()
    assert ta == tb


def test_duplicate_texts_have_identical_features(obs_config):
    res = R.run(obs_config)
    t = res["table"]
    # fixture: dm-test-000 M3 is an exact copy of M0
    a = t[t.case_id == "dm-test-000::M0::original"][F.RUNTIME_QUALITY_ALLOWLIST].iloc[0]
    b = t[t.case_id == "dm-test-000::M3::original"][F.RUNTIME_QUALITY_ALLOWLIST].iloc[0]
    assert a.equals(b)
    assert res["summary"]["duplicate_texts"]["identical_text_groups"] >= 1


def test_refuses_tampered_fault_run(obs_config):
    fr_dir = Path(obs_config["summeval_observability"]["fault_run_dir"])
    p = fr_dir / "cases.jsonl"
    p.write_text(p.read_text().replace("striker", "STRIKER", 1))
    with pytest.raises(R.InputIntegrityError):
        R.run(obs_config)


def test_refuses_fault_run_with_failed_audit(obs_config):
    fr_dir = Path(obs_config["summeval_observability"]["fault_run_dir"])
    a = fr_dir / "integrity_audit.json"
    audit = json.loads(a.read_text())
    audit["passed"] = False
    a.write_text(json.dumps(audit))
    m = json.loads((fr_dir / "run_manifest.json").read_text())
    m["output_files_sha256"]["integrity_audit.json"] = hashlib.sha256(a.read_bytes()).hexdigest()
    (fr_dir / "run_manifest.json").write_text(json.dumps(m))
    with pytest.raises(R.InputIntegrityError):
        R.run(obs_config)


def test_refuses_processed_data_differing_from_6c_inputs(obs_config):
    processed = get_dataset_config(obs_config, "summeval")["processed_dir"]
    docs, recs = make_fixture()
    recs[0] = recs[0].model_copy(update={"summary": recs[0].summary + " extra words here ."})
    _write_processed(processed, docs, recs)  # self-consistent manifest, but not what 6C used
    with pytest.raises(R.InputIntegrityError):
        R.run(obs_config)


def test_missing_fault_run_config(obs_config):
    obs_config["summeval_observability"]["fault_run_dir"] = None
    with pytest.raises(R.InputIntegrityError):
        R.run(obs_config)


def test_audit_detects_broken_split_and_coverage(obs_config):
    res = R.run(obs_config)
    t, fr = res["table"].copy(), obs_config["_fault_run"]
    split = json.loads((fr["output_dir"] / "document_split.json").read_text())["document_ids"]
    doc_split = {d: s for s, ids in split.items() for d in ids}
    assert I.check_split(t, doc_split, fr["cases"])["ok"]
    t.loc[0, "split"] = "b" if t.loc[0, "split"] == "a" else "a"
    assert not I.check_split(t, doc_split, fr["cases"])["ok"]
    short = res["table"].iloc[1:]
    assert not I.check_coverage(short, fr["cases"], fr["excluded"], len(fr["cases"]))["ok"]


def test_analysis_uses_train_split_only(obs_config):
    obs_config["summeval_observability"]["analysis_split"] = "a"
    res = R.run(obs_config)
    corr = res["correlation"]
    pair = corr[corr.analysis == "feature_pair_correlation_train"]
    n_train = int((res["table"]["split"] == "a").sum())
    assert pair["n"].max() <= n_train < len(res["table"])
    assoc = corr[corr.analysis == "feature_vs_injected_type_auc_train"]
    assert set(assoc["feature_a"]) == set(F.RUNTIME_QUALITY_ALLOWLIST)


# ---------------------------------------------------------------------------
# Real 6C run (read-only; skipped if absent)
# ---------------------------------------------------------------------------
REAL_RUN = (R.obs_settings(load_config())["fault_run_dir"])


@pytest.mark.skipif(REAL_RUN is None or not (Path(REAL_RUN) / "run_manifest.json").exists(),
                    reason="Milestone 6C run not available")
def test_real_fault_run_inputs_and_sample_signals():
    before = _snapshot(REAL_RUN)
    inp = R.load_inputs(load_config(), REAL_RUN)
    cases = inp["fault_run"]["cases"]
    assert len(cases) == 9349 and sum(not c.is_degraded for c in cases) == 1600
    sample = sorted(cases, key=lambda c: c.case_id)[:300]
    t = R.build_table(sample, inp["documents"])
    assert list(t.columns) == F.PROVENANCE_COLUMNS + F.RUNTIME_QUALITY_ALLOWLIST
    assert I.check_linkage(t, sample, inp["records"], inp["documents"])["ok"]
    assert _snapshot(REAL_RUN) == before
