"""Tests for SummEval controlled summary degradations (Milestone 6C).

Most tests use a small hand-written SYNTHETIC fixture (six short articles on
unrelated topics). It is test data only and never presented as SummEval. One
test uses the real processed files (read-only) and is skipped if they are
absent. No network or API access.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.config import get_dataset_config, load_config
from src.evaluation.summeval.data import ProcessedDataError, load_processed
from src.evaluation.summeval.splits import document_level_split
from src.faults.summeval import build as B
from src.faults.summeval import integrity as I
from src.faults.summeval import run as R
from src.faults.summeval import transforms as T
from src.faults.summeval.text import match_surface, sentence_spans, sentences, sha256_text, word_count
from src.schemas import (
    SummEvalAnnotation,
    SummEvalDegradationCase,
    SummEvalDegradationType as DT,
    SummEvalDocument,
    SummEvalSummaryRecord,
)

DIMS = ("coherence", "consistency", "fluency", "relevance")
S = T.DegradationSettings()
NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
TOK = {"lowercased": True, "tokenised": True}

ARTICLES = [
    "Striker Marcus Webb scored 3 goals as Rovers beat United at Hampden Park on Saturday. "
    "Webb has scored 21 goals this season for the Scottish club. "
    "Manager Gordon Hale was delighted with the performance of his young squad. "
    "Rovers will face Celtic in the cup semi-final next month.",
    "Heavy rainfall flooded 40 homes in the coastal village of Penmarth overnight. "
    "Emergency crews were called to rescue elderly residents trapped by rising water. "
    "The Environment Agency issued 12 flood warnings across Cornwall and Devon. "
    "Forecasters expect more storms throughout the coming weekend.",
    "Software company Lumina unveiled a smartphone with a folding screen in California. "
    "The device costs 1,200 dollars and ships to customers in September. "
    "Chief executive Priya Natarajan said demand had exceeded expectations. "
    "Analysts predicted strong quarterly revenue for the Silicon Valley firm.",
    "A rare snow leopard cub was born at Edinburgh Zoo after a pregnancy lasting 98 days. "
    "Keepers named the healthy female cub Aurora following a public vote. "
    "Snow leopards are classified as vulnerable by conservation groups worldwide. "
    "Visitors can watch the cub inside her enclosure from early April.",
    "A jury convicted former banker Neil Crawford of fraud after a trial lasting 6 weeks. "
    "Crawford had stolen 2.5 million pounds from pension savers over a decade. "
    "Judge Helen Morris will sentence him at Southwark Crown Court on Friday. "
    "Prosecutors described the scheme as cynical and deliberate.",
    "Astronomers detected water vapour on a distant exoplanet orbiting a red dwarf star. "
    "The planet lies 110 light years from Earth in the constellation Leo. "
    "Researchers used the Hubble telescope to analyse starlight passing through its atmosphere. "
    "Scientists hope future missions will search for signs of life.",
]


def _ann(group, pos, v):
    return SummEvalAnnotation(annotator_group=group, annotator_position=pos, ratings=dict(zip(DIMS, v)))


def make_fixture():
    docs, recs, line = [], [], 1
    for d, text in enumerate(ARTICLES):
        did = f"dm-test-{d:03d}"
        docs.append(SummEvalDocument(document_id=did, source_partition="cnn_dailymail_test", news_source="dailymail",
                                     story_filepath=f"cnndm/dailymail/stories/{d}.story", text=text,
                                     text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                                     references=["ref one .", "ref two ."], num_summaries=4))
        sents = sentences(text)
        summaries = {
            "M0": " ".join(match_surface(x, TOK) for x in sents[:3]),     # SummEval-like lower-cased, tokenised
            "M1": " ".join(sents[1:]),                                     # cased
            "M2": match_surface(" ".join(sents[0].split()[:6]) + ".", TOK),  # single sentence
        }
        summaries["M3"] = summaries["M0"] if d == 0 else " ".join(match_surface(x, TOK) for x in (sents[0], sents[3]))
        for i, (sid, summ) in enumerate(summaries.items()):
            recs.append(SummEvalSummaryRecord(
                record_id=f"{did}::{sid}", document_id=did, system_id=sid, summary=summ,
                source_partition="cnn_dailymail_test", raw_line_number=line,
                expert_annotations=[_ann("expert", k, [3, 4, 5, 2]) for k in range(3)],
                crowd_annotations=[_ann("crowd", k, [4, 4, 4, 4]) for k in range(5)]))
            line += 1
    return docs, recs


SPLIT_FR = {"a": 0.5, "b": 0.5}


@pytest.fixture
def fixture():
    docs, recs = make_fixture()
    documents = {d.document_id: d for d in docs}
    split = document_level_split(list(documents), SPLIT_FR, 7)
    return documents, recs, split


def _build(documents, recs, split, seed=42, **kw):
    return B.build_cases(recs, documents, split, base_seed=seed, fault_run_id="test_run", created_at=NOW, **kw)


def _audit(cases, excluded, recs, documents, split, rebuilt=None):
    return I.audit_cases(cases, excluded, {r.record_id: r for r in recs}, documents, split,
                         list(B.DEGRADATION_TYPES), True, S.min_words_out, rebuilt=rebuilt)


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------
def test_sentence_spans_tokenised_and_abbreviations():
    assert sentences("paul merson was here . he left the u.s . then") == \
        ["paul merson was here .", "he left the u.s .", "then"]
    assert sentences("Mr. Smith went to Washington. He said hi! Done") == \
        ["Mr. Smith went to Washington.", "He said hi!", "Done"]
    text = "  one two three .  four five six .  "
    assert [text[a:b] for a, b in sentence_spans(text)] == ["one two three .", "four five six ."]


# ---------------------------------------------------------------------------
# A. Information omission
# ---------------------------------------------------------------------------
def test_information_omission_removes_exactly_one_sentence():
    summ = "the club won the cup . the manager was happy with it . fans celebrated in the streets ."
    res = T.information_omission(summ, random.Random(1), S)
    assert isinstance(res, T.Injected)
    meta = res.metadata
    assert meta["method"] == "sentence_removal" and meta["removed_text"] in sentences(summ)
    a, b = meta["removed_char_span"]
    assert summ[a:b] == meta["removed_text"]
    assert sentences(res.payload) == [x for x in sentences(summ) if x != meta["removed_text"]]
    assert word_count(res.payload) >= S.min_words_out


def test_information_omission_exclusions():
    assert T.information_omission("only one sentence here .", random.Random(0), S).reason == "single_sentence_summary"
    r = T.information_omission("a b c . d e .", random.Random(0), S)
    assert isinstance(r, T.Excluded)  # nothing meaningful, or too short afterwards


# ---------------------------------------------------------------------------
# B. Contradiction
# ---------------------------------------------------------------------------
def test_contradiction_number_substitution_is_verified_against_source():
    art = ARTICLES[0]
    summ = "striker marcus webb scored 3 goals as rovers beat united ."
    res = T.contradiction(summ, art, random.Random(3), T.DegradationSettings(contradiction_methods=("number_substitution",)))
    assert isinstance(res, T.Injected)
    m = res.metadata
    assert m["method"] == "number_substitution" and m["original_text"] == "3"
    assert m["new_text"] != "3" and m["new_text"] not in {"21", "12"}
    v = m["verification"]
    assert v["verified_inconsistent"] and v["original_value_in_article"] and v["anchor_ngram_in_article"]
    assert not v["new_value_in_article"] and not v["modified_anchor_ngram_in_article"]
    assert res.payload == summ.replace("3", m["new_text"], 1)
    assert T.reverify_contradiction(summ, res.payload, art, m)["ok"]


def test_contradiction_negation_is_verified_against_source():
    art = ARTICLES[0]
    summ = "manager gordon hale was delighted with the performance of his young squad ."
    res = T.contradiction(summ, art, random.Random(0), T.DegradationSettings(contradiction_methods=("negation_insertion",)))
    assert isinstance(res, T.Injected)
    assert res.payload == "manager gordon hale was not delighted with the performance of his young squad ."
    v = res.metadata["verification"]
    assert v["support_ngram_in_article"] and not v["negated_ngram_in_article"] and v["negated_ngram_in_modified"]
    assert T.reverify_contradiction(summ, res.payload, art, res.metadata)["ok"]


def test_contradiction_excluded_when_not_verifiable():
    # Number not in the article, and no auxiliary inside a phrase copied from the article.
    summ = "the team scored 7 goals . everyone is very happy today ."
    res = T.contradiction(summ, ARTICLES[0], random.Random(0), S)
    assert isinstance(res, T.Excluded) and res.reason == "no_verifiable_contradiction"
    assert set(res.details["tried"]) == {"number_substitution", "negation_insertion"}
    assert T.contradiction(summ, None, random.Random(0), S).reason == "source_article_missing"


def test_contradiction_number_without_source_anchor_is_not_used():
    # "3" appears in the article, but not next to "points": no source-anchored fact.
    summ = "rovers earned 3 points against united ."
    res = T.contradiction(summ, ARTICLES[0], random.Random(0), T.DegradationSettings(contradiction_methods=("number_substitution",)))
    assert isinstance(res, T.Excluded)


def test_contradiction_replacement_never_a_value_in_the_article():
    # Regression: 1.7 -> "2.0" must count as 2, which the article contains.
    art = "The video has been viewed 1.7 million times. The couple have 2 children and 3 dogs. It was 1.8 metres."
    summ = "the video has been viewed 1.7 million times ."
    for seed in range(40):
        res = T.contradiction(summ, art, random.Random(seed), T.DegradationSettings(contradiction_methods=("number_substitution",)))
        if isinstance(res, T.Injected):
            assert res.metadata["new_text"] not in {"2.0", "1.8", "3.0", "1.7"}
            assert T.reverify_contradiction(summ, res.payload, art, res.metadata)["ok"]


def test_reverification_detects_invalid_contradiction():
    art = ARTICLES[0]
    summ = "striker marcus webb scored 3 goals as rovers beat united ."
    res = T.contradiction(summ, art, random.Random(3), T.DegradationSettings(contradiction_methods=("number_substitution",)))
    bad_meta = copy.deepcopy(res.metadata)
    bad_meta["new_text"] = "21"   # a value that IS in the article
    bad_mod = summ.replace("3", "21", 1)
    assert not T.reverify_contradiction(summ, bad_mod, art, bad_meta)["ok"]
    assert not T.reverify_contradiction(summ, res.payload + " x", art, res.metadata)["ok"]


# ---------------------------------------------------------------------------
# C. Irrelevant insertion
# ---------------------------------------------------------------------------
def test_irrelevant_insertion_uses_unrelated_donor_and_surface_style():
    summ = "striker marcus webb scored 3 goals . rovers will face celtic next month ."
    donors = [("dm-test-005", ARTICLES[5]), ("dm-test-003", ARTICLES[3])]
    res = T.irrelevant_insertion(summ, ARTICLES[0], donors, random.Random(2), S)
    assert isinstance(res, T.Injected)
    m = res.metadata
    assert m["donor_document_id"] in {"dm-test-005", "dm-test-003"}
    assert m["donor_sentence_original"] in dict(donors)[m["donor_document_id"]]
    assert m["inserted_text"] == match_surface(m["donor_sentence_original"], TOK)
    assert m["inserted_text"] in res.payload and m["inserted_text"].islower()
    assert m["content_word_jaccard_with_target_article"] <= S.irrelevant_max_overlap
    assert res.payload.replace(m["inserted_text"], " ", 1).split() == summ.split()


def test_irrelevant_insertion_exclusions():
    summ = "striker marcus webb scored 3 goals . rovers will face celtic next month ."
    assert T.irrelevant_insertion(summ, ARTICLES[0], [], random.Random(0), S).reason == "no_donor_document_in_split"
    # A donor that is the same text overlaps fully -> rejected.
    r = T.irrelevant_insertion(summ, ARTICLES[0], [("x", ARTICLES[0])], random.Random(0), S)
    assert r.reason == "no_unrelated_donor_sentence" and r.details["rejected"] > 0


# ---------------------------------------------------------------------------
# D. Repetition / E. Truncation
# ---------------------------------------------------------------------------
def test_repetition_duplicates_one_sentence():
    summ = "the club won the cup . the manager was happy ."
    res = T.repetition(summ, random.Random(0), S)
    dup = res.metadata["duplicated_text"]
    assert dup in sentences(summ) and res.payload.count(dup) == summ.count(dup) + 1
    assert res.payload.replace(dup + " " + dup, dup) == summ
    assert T.repetition("hi .", random.Random(0), S).reason == "no_meaningful_sentence_to_repeat"


def test_truncation_is_deterministic_rule():
    summ = " ".join(f"w{i}" for i in range(11)) + " ."
    a, b = T.truncation(summ, S), T.truncation(summ, S)
    assert a.payload == b.payload == " ".join(f"w{i}" for i in range(6))
    m = a.metadata
    assert (m["original_words"], m["modified_words"]) == (12, 6)
    assert summ.startswith(a.payload) and m["truncation_char_position"] == len(a.payload)
    assert m["original_chars"] == len(summ) and m["modified_chars"] == len(a.payload)
    assert T.truncation("one two three four five six .", S).reason == "summary_too_short_to_truncate"


def test_invalid_settings_rejected():
    with pytest.raises(ValueError):
        T.DegradationSettings(truncation_keep_fraction=1.5)
    with pytest.raises(ValueError):
        T.DegradationSettings(irrelevant_position="middle")
    with pytest.raises(ValueError):
        T.contradiction("a 3 goals b .", ARTICLES[0], random.Random(0), T.DegradationSettings(contradiction_methods=("bogus",)))


# ---------------------------------------------------------------------------
# Build: originals, labels, linkage, immutability
# ---------------------------------------------------------------------------
def test_build_outputs_originals_and_all_types(fixture):
    documents, recs, split = fixture
    cases, excluded = _build(documents, recs, split)
    originals = [c for c in cases if not c.is_degraded]
    assert len(originals) == len(recs)
    assert all(c.human_ratings_apply and c.modified_summary == c.original_summary for c in originals)
    got = {c.degradation_type for c in cases if c.is_degraded}
    assert got == set(B.DEGRADATION_TYPES)
    for c in cases:
        if c.is_degraded:
            assert c.case_id == f"{c.original_record_id}::{c.degradation_type.value}::s42"
            assert c.original_case_id == f"{c.original_record_id}::original"
            assert c.injection_label == c.degradation_type and c.label_source == "controlled_transformation"
            assert not c.human_ratings_apply and c.quality_evaluation is None
            assert "not an independently verified human quality judgement" in c.label_semantics


def test_source_document_linkage(fixture):
    documents, recs, split = fixture
    cases, _ = _build(documents, recs, split)
    by_id = {r.record_id: r for r in recs}
    for c in cases:
        r = by_id[c.original_record_id]
        assert (c.document_id, c.system_id, c.original_summary) == (r.document_id, r.system_id, r.summary)
        assert c.document_id in documents
    assert I.check_source_linkage(cases, by_id, documents)["ok"]


def test_original_data_not_mutated(fixture):
    documents, recs, split = fixture
    before_r = [r.model_dump_json() for r in recs]
    before_d = {k: v.model_dump_json() for k, v in documents.items()}
    before_s = copy.deepcopy(split)
    _build(documents, recs, split)
    assert [r.model_dump_json() for r in recs] == before_r
    assert {k: v.model_dump_json() for k, v in documents.items()} == before_d
    assert split == before_s


def test_no_human_annotations_copied(fixture):
    documents, recs, split = fixture
    cases, _ = _build(documents, recs, split)
    for c in cases:
        dumped = json.dumps(c.model_dump(mode="json"))
        for key in ("expert_annotations", "crowd_annotations", '"ratings"'):
            assert key not in dumped
    assert I.check_no_annotations(cases)["ok"]
    assert "expert_annotations" not in SummEvalDegradationCase.model_fields


def test_schema_rejects_invalid_cases(fixture):
    documents, recs, split = fixture
    cases, _ = _build(documents, recs, split)
    deg = next(c for c in cases if c.is_degraded).model_dump()
    orig = next(c for c in cases if not c.is_degraded).model_dump()
    for bad in (
        {**deg, "human_ratings_apply": True},                         # ratings never transfer
        {**deg, "modified_summary": deg["original_summary"]},         # must differ
        {**deg, "label_source": "human"},                             # only controlled labels
        {**deg, "injection_label": DT.TRUNCATION if deg["degradation_type"] != DT.TRUNCATION else DT.REPETITION},
        {**deg, "case_id": deg["original_case_id"]},
        {**orig, "removed_content": ["x"]},                           # originals carry no edit
        {**orig, "human_ratings_apply": False},
        {**deg, "expert_annotations": []},                            # extra fields forbidden
    ):
        with pytest.raises(Exception):
            SummEvalDegradationCase.model_validate(bad)


def test_hash_integrity(fixture):
    documents, recs, split = fixture
    cases, _ = _build(documents, recs, split)
    for c in cases:
        assert c.original_sha256 == sha256_text(c.original_summary)
        assert c.modified_sha256 == sha256_text(c.modified_summary)
    assert I.check_hashes(cases)["ok"]
    tampered = cases[1].model_copy(update={"modified_summary": cases[1].modified_summary + " extra"})
    assert not I.check_hashes([tampered])["ok"]


# ---------------------------------------------------------------------------
# Reproducibility, duplicates, exclusions
# ---------------------------------------------------------------------------
def _key(cases):
    return [(c.case_id, c.modified_sha256, c.random_seed, json.dumps(c.transformation_metadata, sort_keys=True))
            for c in cases]


def test_reproducible_same_seed(fixture):
    documents, recs, split = fixture
    a, ea = _build(documents, recs, split)
    b, eb = _build(documents, recs[::-1], split)  # input order does not matter
    assert _key(a) == _key(b)
    assert [e.model_dump() for e in ea] == [e.model_dump() for e in eb]
    assert I.check_reproducible(a, b)["ok"]
    c, _ = _build(documents, recs, split, seed=43)
    assert not I.check_reproducible(a, c)["ok"]


def test_case_independent_of_other_records(fixture):
    documents, recs, split = fixture
    full, _ = _build(documents, recs, split)
    one = [r for r in recs if r.record_id == "dm-test-002::M1"]
    sub, _ = _build(documents, one, split)
    full_map = {c.case_id: c.modified_sha256 for c in full}
    assert sub and all(full_map[c.case_id] == c.modified_sha256 for c in sub)


def test_duplicate_transformations_are_documented(fixture):
    documents, recs, split = fixture
    cases, _ = _build(documents, recs, split)
    # dm-test-000 M3 is an exact copy of M0 (as with duplicate SummEval system outputs)
    pair = [c for c in cases if c.document_id == "dm-test-000" and c.degradation_type == DT.TRUNCATION]
    assert len({c.modified_sha256 for c in pair if c.system_id in ("M0", "M3")}) == 1
    for c in pair:
        if c.system_id in ("M0", "M3"):
            dup = c.transformation_metadata["duplicate_modified_text"]
            assert dup["group_size"] == 2 and dup["originals_identical"]
    st = I.duplicate_stats(cases)
    assert st["ok"] and st["identical_degraded_text_groups"] >= 1 and st["groups_with_identical_originals"] >= 1
    ids = [c.case_id for c in cases]
    assert len(ids) == len(set(ids))


def test_degraded_text_equal_to_an_original_is_excluded():
    docs, _ = make_fixture()
    documents = {d.document_id: d for d in docs[:2]}
    long = "one two three four five six seven eight nine ten ."
    recs = [SummEvalSummaryRecord(record_id=f"dm-test-000::{s}", document_id="dm-test-000", system_id=s, summary=t,
                                  source_partition="x", raw_line_number=i + 1)
            for i, (s, t) in enumerate([("M0", long), ("M1", "one two three four five six")])]
    split = {"a": ["dm-test-000", "dm-test-001"]}
    cases, excluded = _build(documents, recs, split, types=[DT.TRUNCATION])
    reasons = {(e.original_record_id, e.reason) for e in excluded}
    assert ("dm-test-000::M0", B.EQUALS_ORIGINAL) in reasons
    assert not any(c.is_degraded and c.modified_summary in {r.summary for r in recs} for c in cases)


def test_exclusions_recorded_and_coverage_complete(fixture):
    documents, recs, split = fixture
    cases, excluded = _build(documents, recs, split)
    # Single-sentence M2 summaries cannot lose a sentence.
    assert any(e.degradation_type == DT.INFORMATION_OMISSION and e.reason == "single_sentence_summary"
               for e in excluded)
    assert all(e.reason and "random_seed" in e.details for e in excluded)
    assert not {(c.original_record_id, c.degradation_type) for c in cases} & \
        {(e.original_record_id, e.degradation_type) for e in excluded}
    assert I.check_coverage(cases, excluded, {r.record_id: r for r in recs}, list(B.DEGRADATION_TYPES), True)["ok"]


def test_single_document_split_excludes_insertion(fixture):
    documents, recs, split = fixture
    split = document_level_split(list(documents), {"train": 0.6, "validation": 0.2, "test": 0.2}, 7)
    assert min(len(v) for v in split.values()) == 1
    cases, excluded = _build(documents, recs, split, types=[DT.IRRELEVANT_INSERTION])
    lone = {d for v in split.values() if len(v) == 1 for d in v}
    assert {e.reason for e in excluded if e.document_id in lone} == {"no_donor_document_in_split"}
    assert I.check_split_integrity(cases, excluded, split, documents)["ok"]


# ---------------------------------------------------------------------------
# Split integrity
# ---------------------------------------------------------------------------
def test_split_integrity(fixture):
    documents, recs, split = fixture
    cases, excluded = _build(documents, recs, split)
    doc_split = {d: s for s, ids in split.items() for d in ids}
    for c in cases:
        assert c.split == doc_split[c.document_id]
        if c.degradation_type == DT.IRRELEVANT_INSERTION:
            donor = c.transformation_metadata["donor_document_id"]
            assert donor != c.document_id and doc_split[donor] == c.split
    assert I.check_split_integrity(cases, excluded, split, documents)["ok"]
    # A case moved to the other partition is caught.
    moved = [c.model_copy(update={"split": "b" if c.split == "a" else "a"}) if i == 0 else c
             for i, c in enumerate(cases)]
    assert not I.check_split_integrity(moved, excluded, split, documents)["ok"]
    # A document listed in two partitions is caught.
    d0 = split["a"][0]
    assert not I.check_split_integrity(cases, excluded, {"a": split["a"], "b": split["b"] + [d0]}, documents)["ok"]


def test_full_audit_passes_on_fixture(fixture):
    documents, recs, split = fixture
    cases, excluded = _build(documents, recs, split)
    rebuilt, _ = _build(documents, recs, split)
    checks = _audit(cases, excluded, recs, documents, split, rebuilt)
    assert all(v["ok"] for v in checks.values()), {k: v for k, v in checks.items() if not v["ok"]}


def test_audit_detects_metadata_mismatch(fixture):
    documents, recs, split = fixture
    cases, _ = _build(documents, recs, split)
    i = next(k for k, c in enumerate(cases) if c.degradation_type == DT.TRUNCATION)
    meta = {**cases[i].transformation_metadata, "truncation_char_position": 3}
    bad = cases[:i] + [cases[i].model_copy(update={"transformation_metadata": meta})] + cases[i + 1:]
    assert not I.check_transformation_specific(bad)["ok"]


# ---------------------------------------------------------------------------
# End-to-end run and output manifest
# ---------------------------------------------------------------------------
def _write_processed(processed: Path, docs, recs):
    processed.mkdir(parents=True, exist_ok=True)
    (processed / "summeval_summaries.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in recs))
    (processed / "summeval_documents.jsonl").write_text("".join(d.model_dump_json() + "\n" for d in docs))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    (processed / "preprocessing_manifest.json").write_text(json.dumps({
        "annotations_sha256": "fixture", "created_at": "fixture", "validation_passed": True,
        "output_files_sha256": {f: sha(processed / f) for f in ("summeval_summaries.jsonl", "summeval_documents.jsonl")}}))


@pytest.fixture
def fault_config(tmp_config, tmp_path):
    cfg = copy.deepcopy(tmp_config)
    docs, recs = make_fixture()
    _write_processed(get_dataset_config(cfg, "summeval")["processed_dir"], docs, recs)
    cfg["summeval_faults"]["results_dir"] = str(tmp_path / "results" / "faults" / "summeval")
    cfg["summeval_faults"]["split"]["fractions"] = dict(SPLIT_FR)
    return cfg


def test_run_end_to_end_and_manifest(fault_config):
    processed = get_dataset_config(fault_config, "summeval")["processed_dir"]
    before = {p.name: p.read_bytes() for p in processed.iterdir()}
    res = R.run(fault_config, require_raw_check=False)
    out = res["output_dir"]
    expected = {"cases.jsonl", "excluded.jsonl", "document_split.json", "cases_summary.csv", "statistics.json",
                "integrity_audit.json", "report.md", "run_manifest.json"}
    assert expected <= {p.name for p in out.iterdir()}
    assert {p.name: p.read_bytes() for p in processed.iterdir()} == before     # processed data unchanged
    audit = json.loads((out / "integrity_audit.json").read_text())
    assert audit["passed"] and audit["processed_data_unchanged"]["status"] == "PASS"
    assert audit["raw_data_unchanged"]["status"] == "NOT_AVAILABLE"
    m = json.loads((out / "run_manifest.json").read_text())
    assert m["llm_or_api_calls"] == 0 and m["is_real_data"] is False and m["seed"] == fault_config["random_seed"]
    for name, h in m["output_files_sha256"].items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == h
    assert set(m["output_files_sha256"]) == expected - {"run_manifest.json"}
    cases = [SummEvalDegradationCase.model_validate_json(l) for l in (out / "cases.jsonl").read_text().splitlines()]
    st = json.loads((out / "statistics.json").read_text())
    assert st["total_cases"] == len(cases) and st["original_cases"] == 24
    assert sum(p["succeeded"] for p in st["per_type"].values()) == st["degraded_cases"]
    assert all(p["attempted"] == 24 for p in st["per_type"].values())
    report = (out / "report.md").read_text()
    assert "does not prove" in report and "No LLM" in report
    with pytest.raises(FileExistsError):
        R.write_outputs(out, res["fault_run_id"], [], [], {}, st, audit, R.fault_settings(fault_config),
                        {"provenance": {}}, fault_config, NOW)


def test_run_audit_fails_when_raw_check_required_but_missing(fault_config):
    res = R.run(fault_config, require_raw_check=True)
    assert res["audit"]["passed"] is False


def test_run_refuses_tampered_processed_data(fault_config):
    p = get_dataset_config(fault_config, "summeval")["processed_dir"] / "summeval_summaries.jsonl"
    p.write_text(p.read_text().replace("striker", "STRIKER", 1))
    with pytest.raises(ProcessedDataError):
        R.run(fault_config, require_raw_check=False)


def test_two_runs_same_seed_identical_cases(fault_config):
    a = R.run(fault_config, require_raw_check=False)
    b = R.run(fault_config, require_raw_check=False)
    assert a["output_dir"] != b["output_dir"]
    assert _key(a["cases"]) == _key(b["cases"])


def test_qasper_summary_interface_untouched(project_config):
    from src.faults.common import SCENARIOS
    from src.faults.summary_faults import get_summary_injector
    from src.schemas import FailureType

    assert SCENARIOS[FailureType.SUMMARY_DEGRADATION].implemented is False
    with pytest.raises(NotImplementedError):
        get_summary_injector("entity_swap")
    assert project_config["fault_injection"]["scenarios"]["summary_degradation"]["enabled"] is False


# ---------------------------------------------------------------------------
# Real processed dataset (read-only; skipped if not preprocessed)
# ---------------------------------------------------------------------------
REAL_DIR = get_dataset_config(load_config(), "summeval")["processed_dir"]


@pytest.mark.skipif(not (REAL_DIR / "preprocessing_manifest.json").exists(), reason="SummEval not preprocessed")
def test_real_data_subset_audit_passes():
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in REAL_DIR.iterdir() if p.is_file()}
    data = load_processed(REAL_DIR)
    docs = sorted(data["documents"])[:20]
    documents = {d: data["documents"][d] for d in docs}
    recs = [r for r in data["records"] if r.document_id in documents]
    split = document_level_split(docs, SPLIT_FR, 42)
    cases, excluded = _build(documents, recs, split)
    rebuilt, _ = _build(documents, recs, split)
    checks = _audit(cases, excluded, recs, documents, split, rebuilt)
    assert all(v["ok"] for v in checks.values()), {k: v for k, v in checks.items() if not v["ok"]}
    assert sum(c.degradation_type == DT.CONTRADICTION for c in cases) > 0
    after = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in REAL_DIR.iterdir() if p.is_file()}
    assert before == after
