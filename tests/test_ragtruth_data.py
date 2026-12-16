"""Tests for the RAGTruth data pipeline (Milestone 7A).

Synthetic fixtures only (tmp paths); one optional read-only test checks the real
raw files when they have been downloaded. No network access: downloads use a
fake ``fetch``.
"""

from __future__ import annotations

import copy
import io
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.data.ragtruth import download as dl
from src.data.ragtruth.download import (
    RAGTruthDownloadError,
    RAGTruthIntegrityError,
    download_ragtruth,
    file_url,
    git_blob_sha1,
    ragtruth_settings,
    require_raw_integrity,
    sha256_bytes,
    verify_raw_integrity,
)
from src.data.ragtruth.integrity import (
    near_duplicate_pairs,
    offset_convention_evidence,
    span_integrity_report,
    split_integrity_report,
)
from src.data.ragtruth.labels import (
    LABEL_RULE_VERSION,
    derive_response_labels,
    meta_header_disagrees,
)
from src.data.ragtruth.loader import iter_jsonl, parse_line
from src.data.ragtruth.pipeline import run_preprocess
from src.data.ragtruth.preprocessing import check_spans, convert
from src.data.ragtruth.statistics import compare_with_official, compute_statistics
from src.schemas import RAGTruthResponseRecord

REAL_RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "ragtruth"


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------
def lab(text, response, label_type="Evident Conflict", start=None, end=None, **kw):
    s = response.index(text) if start is None else start
    e = s + len(text) if end is None else end
    return {"start": s, "end": e, "text": text, "meta": kw.pop("meta", "EVIDENT CONFLICT\nnote"),
            "label_type": label_type, "due_to_null": kw.pop("due_to_null", False),
            "implicit_true": kw.pop("implicit_true", False), **kw}


def src_qa(sid, q="how to cook rice", p="passage 1: boil water.\n\npassage 2: add rice.\n\n"):
    return {"source_id": sid, "task_type": "QA", "source": "MARCO",
            "source_info": {"question": q, "passages": p}, "prompt": f"Briefly answer: {q}\n{p}\noutput:"}


def src_sum(sid, article):
    return {"source_id": sid, "task_type": "Summary", "source": "CNN/DM", "source_info": article,
            "prompt": f"Summarize the following news within 20 words:\n{article}\n\noutput:"}


def src_d2t(sid, name="Cafe Ünï"):
    return {"source_id": sid, "task_type": "Data2txt", "source": "Yelp",
            "source_info": {"name": name, "address": "1 Main St", "city": "X", "state": "CA",
                            "attributes": {"WiFi": None, "OutdoorSeating": True},
                            "review_info": [{"review_stars": 5.0, "review_text": "Great coffee and friendly staff."}]},
            "prompt": "Instruction:\nWrite an overview...\nOverview:"}


def resp(rid, sid, text, labels=(), split="train", quality="good", model="gpt-4-0613", temperature=0.7):
    return {"id": rid, "source_id": sid, "model": model, "temperature": temperature,
            "labels": list(labels), "split": split, "quality": quality, "response": text}


ART_A = ("The council approved the new bridge on Monday after a long debate about costs and the "
         "environmental impact on the river valley, officials said in a statement on Tuesday.")
ART_B = ("A storm hit the coastal town overnight, cutting power to thousands of homes, while rescue "
         "teams worked through the morning to clear fallen trees from the main road.")


def base_records():
    r_qa = "Boil water, then add rice. Season with salt — café style."
    r_sum = "The council approved the bridge on Monday."
    r_d2t = "Café Ünï has free WiFi and outdoor seating. Great coffee."
    sources = [src_qa("s1"), src_sum("s2", ART_A), src_d2t("s3"), src_sum("s4", ART_B)]
    responses = [
        resp("1", "s1", r_qa, [lab("café style", r_qa, "Subtle Baseless Info", implicit_true=True)]),
        resp("2", "s1", "Unable to answer based on given passages.", quality="incorrect_refusal", model="mistral-7B-instruct"),
        resp("3", "s2", r_sum, []),
        resp("4", "s2", r_sum + " It cost $5m.", [lab("It cost $5m.", r_sum + " It cost $5m.", "Evident Baseless Info")],
             model="llama-2-7b-chat"),
        resp("5", "s3", r_d2t, [lab("has free WiFi", r_d2t, "Evident Baseless Info", due_to_null=True),
                                lab("Great coffee", r_d2t, "Subtle Conflict")], split="test"),
        resp("6", "s4", "A storm cut power to thousands.", [], split="test"),
    ]
    return sources, responses


def jsonl(rows) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def as_lines(rows):
    return [(i, *parse_line(json.dumps(r, ensure_ascii=False) if not isinstance(r, str) else r))
            for i, r in enumerate(rows, start=1)]


def conv(sources, responses):
    return convert(as_lines(sources), as_lines(responses))


class FakeFetch:
    def __init__(self, payloads: dict[str, bytes]):
        self.payloads, self.calls = payloads, []

    def __call__(self, url):
        self.calls.append(url)
        for key, data in self.payloads.items():
            if url.endswith(key):
                return io.BytesIO(data)
        raise AssertionError(f"unexpected URL {url}")


def spec(data: bytes, repo_path: str, role="x") -> dict:
    return {"repo_path": repo_path, "role": role, "size_bytes": len(data),
            "git_blob_sha1": git_blob_sha1(data), "sha256": sha256_bytes(data)}


@pytest.fixture
def rt_env(tmp_config):
    """tmp config whose pinned hashes describe synthetic files, plus a fake fetch serving them."""
    sources, responses = base_records()
    payloads = {"dataset/response.jsonl": jsonl(responses), "dataset/source_info.jsonl": jsonl(sources),
                "LICENSE": b"MIT License\n", "paper.pdf": b"%PDF-1.5 fake"}
    cfg = copy.deepcopy(tmp_config)
    ds = cfg["datasets"]["ragtruth"]
    ds["source_files"] = {
        "response.jsonl": spec(payloads["dataset/response.jsonl"], "dataset/response.jsonl"),
        "source_info.jsonl": spec(payloads["dataset/source_info.jsonl"], "dataset/source_info.jsonl"),
        "docs/LICENSE": spec(payloads["LICENSE"], "LICENSE"),
    }
    ds["documents"] = {"docs/paper.pdf": {"url": "https://example.org/paper.pdf", "role": "paper",
                                          "size_bytes": len(payloads["paper.pdf"]),
                                          "sha256": sha256_bytes(payloads["paper.pdf"])}}
    s = ragtruth_settings(cfg)
    return cfg, s, FakeFetch(payloads)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def test_parse_line_reports_malformed_lines():
    assert parse_line("") == (None, "blank_line")
    assert parse_line("{not json")[1].startswith("invalid_json")
    assert parse_line("[1, 2]")[1] == "invalid_json: line is not a JSON object"
    assert parse_line('{"id": "1", "id": "2"}')[1].startswith("duplicate_json_key")
    row, err = parse_line('{"a": "x\\u00e9"}')
    assert err is None and row == {"a": "xé"}


def test_iter_jsonl_missing_file_raises(tmp_path):
    with pytest.raises(RAGTruthIntegrityError):
        list(iter_jsonl(tmp_path / "nope.jsonl"))


def test_iter_jsonl_keeps_line_numbers_and_errors(tmp_path):
    p = tmp_path / "f.jsonl"
    p.write_text('{"a": 1}\n\nbroken\n{"b": 2}\n', encoding="utf-8")
    lines = list(iter_jsonl(p))
    assert [(n, e is None) for n, _, e in lines] == [(1, True), (2, False), (3, False), (4, True)]


# ---------------------------------------------------------------------------
# Download / hashes
# ---------------------------------------------------------------------------
def test_git_blob_sha1_matches_git():
    assert git_blob_sha1(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_file_url_is_commit_pinned_and_refuses_unpinned(rt_env):
    _, s, _ = rt_env
    assert file_url(s, "dataset/response.jsonl") == (
        f"https://raw.githubusercontent.com/ParticleMedia/RAGTruth/{s['source_commit']}/dataset/response.jsonl")
    with pytest.raises(RAGTruthDownloadError):
        file_url({**s, "source_commit": None}, "dataset/response.jsonl")


def test_real_config_pins_release_commit(project_config):
    s = ragtruth_settings(project_config)
    assert s["source_commit"] == "a7e058e092713a9fe080ca36b50e23b9f8bd0f5d"
    assert set(s["source_files"]) >= {"response.jsonl", "source_info.jsonl"}
    for v in s["source_files"].values():
        assert len(v["sha256"]) == 64 and len(v["git_blob_sha1"]) == 40


def test_download_writes_manifest_and_is_idempotent(rt_env):
    _, s, fetch = rt_env
    m = download_ragtruth(s["raw_dir"], s, fetch=fetch)
    assert set(m["files"]) == {"response.jsonl", "source_info.jsonl", "docs/LICENSE", "docs/paper.pdf"}
    for rel, entry in m["files"].items():
        data = (s["raw_dir"] / rel).read_bytes()
        assert entry["sha256"] == sha256_bytes(data) and entry["size_bytes"] == len(data)
        assert entry["git_blob_sha1"] == git_blob_sha1(data)
    assert m["source_commit"] == s["source_commit"]
    n = len(fetch.calls)
    download_ragtruth(s["raw_dir"], s, fetch=fetch)
    assert len(fetch.calls) == n  # nothing re-downloaded
    assert verify_raw_integrity(s["raw_dir"], s)["ok"]


def test_download_rejects_bytes_that_differ_from_pinned_source(rt_env):
    _, s, fetch = rt_env
    fetch.payloads["dataset/response.jsonl"] = b'{"tampered": true}\n'
    with pytest.raises(RAGTruthDownloadError, match="pinned"):
        download_ragtruth(s["raw_dir"], s, fetch=fetch)
    assert not (s["raw_dir"] / "response.jsonl").exists()


def test_download_never_overwrites_modified_raw_file(rt_env):
    _, s, fetch = rt_env
    download_ragtruth(s["raw_dir"], s, fetch=fetch)
    p = s["raw_dir"] / "response.jsonl"
    p.write_bytes(p.read_bytes() + b"\n")
    with pytest.raises(RAGTruthIntegrityError):
        download_ragtruth(s["raw_dir"], s, fetch=fetch)


def test_integrity_detects_modified_missing_and_unlisted_files(rt_env):
    _, s, fetch = rt_env
    download_ragtruth(s["raw_dir"], s, fetch=fetch)
    p = s["raw_dir"] / "source_info.jsonl"
    original = p.read_bytes()
    p.write_bytes(original.replace(b"rice", b"RICE", 1))
    res = verify_raw_integrity(s["raw_dir"], s)
    assert not res["ok"] and any("source_info.jsonl" in m for m in res["mismatch"])
    with pytest.raises(RAGTruthIntegrityError):
        require_raw_integrity(s["raw_dir"], s)
    p.write_bytes(original)
    (s["raw_dir"] / "docs" / "paper.pdf").unlink()  # optional document: missing is allowed
    assert verify_raw_integrity(s["raw_dir"], s)["ok"]
    (s["raw_dir"] / "response.jsonl").unlink()
    assert verify_raw_integrity(s["raw_dir"], s)["missing"] == ["response.jsonl"]


def test_integrity_requires_manifest(rt_env):
    _, s, _ = rt_env
    s["raw_dir"].mkdir(parents=True)
    assert not verify_raw_integrity(s["raw_dir"], s)["ok"]


# ---------------------------------------------------------------------------
# Conversion: fields, malformed records, duplicates, preservation
# ---------------------------------------------------------------------------
def test_clean_conversion_counts_and_task_specific_sources():
    res = conv(*base_records())
    assert (len(res.sources), len(res.responses), len(res.exclusions)) == (4, 6, 0)
    by_id = {s.source_id: s for s in res.sources}
    assert type(by_id["s1"]).__name__ == "RAGTruthQASource" and by_id["s1"].question == "how to cook rice"
    assert type(by_id["s2"]).__name__ == "RAGTruthSummarySource" and by_id["s2"].article == ART_A
    assert type(by_id["s3"]).__name__ == "RAGTruthData2TextSource"
    assert by_id["s3"].structured_data["attributes"]["WiFi"] is None  # null preserved, not coerced
    assert by_id["s3"].split == "test" and by_id["s1"].split == "train"


def test_text_and_annotations_preserved_exactly():
    sources, responses = base_records()
    weird = "  Leading space,\ttab, newline\nand unicode: naïve café — 你好  "
    responses.append(resp("7", "s4", weird, [lab("naïve café", weird, "Evident Conflict", meta=None)], split="test"))
    res = conv(sources, responses)
    r7 = next(r for r in res.responses if r.response_id == "7")
    assert r7.response == weird
    assert r7.original_labels == responses[-1]["labels"]
    assert r7.spans[0].meta is None and r7.spans[0].integrity.text_matches
    d2t = next(s for s in res.sources if s.source_id == "s3")
    assert list(d2t.source_info) == list(sources[2]["source_info"])  # key order kept
    assert d2t.prompt == sources[2]["prompt"]
    dumped = r7.model_dump(mode="json")
    assert dumped["response"] == weird and dumped["original_labels"] == responses[-1]["labels"]


@pytest.mark.parametrize("field", ["id", "source_id", "model", "split", "quality", "response", "labels"])
def test_missing_required_response_field_is_excluded_with_reason(field):
    sources, responses = base_records()
    del responses[2][field]
    res = conv(sources, responses)
    assert len(res.responses) == 5
    (e,) = res.exclusions
    assert e.reason == f"missing_required_field:{field}" and e.file == "response.jsonl" and e.raw_line_number == 3


def test_missing_labels_is_not_treated_as_negative():
    sources, responses = base_records()
    responses[2]["labels"] = None
    res = conv(sources, responses)
    assert "3" not in {r.response_id for r in res.responses}
    assert res.exclusions[0].reason == "missing_required_field:labels"


def test_wrong_types_and_malformed_sources_are_excluded():
    sources, responses = base_records()
    responses[0]["labels"] = "none"
    responses[1]["response"] = 42
    sources.append({**src_qa("s5"), "source_info": "just a string"})
    sources.append({**src_sum("s6", ART_A), "source_info": {"article": ART_A}})
    sources.append({**src_d2t("s7"), "source_info": ["not", "a", "dict"]})
    sources.append({**src_qa("s8"), "task_type": "Dialogue"})
    sources.append({k: v for k, v in src_qa("s9").items() if k != "prompt"})
    res = conv(sources, responses)
    reasons = sorted((e.file, e.record_key, e.reason) for e in res.exclusions)
    assert ("response.jsonl", "1", "wrong_type:labels") in reasons
    assert ("response.jsonl", "2", "wrong_type:response") in reasons
    for sid in ("s5", "s6", "s7"):
        assert ("source_info.jsonl", sid, "malformed_source_info") in reasons
    assert ("source_info.jsonl", "s8", "unknown_task_type") in reasons
    assert ("source_info.jsonl", "s9", "missing_required_field:prompt") in reasons


def test_invalid_json_and_unknown_source_are_excluded_and_accounted_for():
    sources, responses = base_records()
    responses.append("{broken json")
    responses.append(resp("8", "s404", "orphan"))
    res = conv(sources, responses)
    reasons = {e.reason for e in res.exclusions}
    assert {"unknown_source_id"} <= reasons and any(r.startswith("invalid_json") for r in reasons)
    assert len(res.responses) + len(res.exclusions) == res.response_lines


def test_duplicate_records():
    sources, responses = base_records()
    responses.append(copy.deepcopy(responses[2]))                       # exact duplicate line
    responses.append({**copy.deepcopy(responses[3]), "response": "different text"})  # conflicting id "4"
    sources.append(copy.deepcopy(sources[0]))                            # exact duplicate source
    res = conv(sources, responses)
    ids = [r.response_id for r in res.responses]
    assert ids.count("3") == 1 and "4" not in ids
    reasons = {(e.record_key, e.reason) for e in res.exclusions}
    assert ("3", "exact_duplicate_line") in reasons and ("4", "conflicting_duplicate_id") in reasons
    assert ("s1", "exact_duplicate_line") in reasons
    assert len([s for s in res.sources if s.source_id == "s1"]) == 1


def test_optional_fields_and_unknown_values_are_flagged_not_mapped():
    sources, responses = base_records()
    del responses[0]["temperature"]
    responses[1]["quality"] = "weird"
    responses[2]["split"] = "dev"
    responses[3]["extra_field"] = 1
    res = conv(sources, responses)
    r = {x.response_id: x for x in res.responses}
    assert r["1"].temperature is None and "missing_temperature" in r["1"].integrity_flags
    assert r["2"].quality == "weird" and "unknown_quality_value" in r["2"].integrity_flags
    assert r["3"].split == "dev" and "unknown_split_value" in r["3"].integrity_flags
    assert "unexpected_fields:extra_field" in r["4"].integrity_flags


def test_quality_is_preserved_separately_from_hallucination():
    res = conv(*base_records())
    r2 = next(r for r in res.responses if r.response_id == "2")
    assert r2.quality == "incorrect_refusal"
    assert r2.derived_hallucination is False and r2.derived_official_baseline_eligible is False


# ---------------------------------------------------------------------------
# Spans and offsets
# ---------------------------------------------------------------------------
def test_zero_based_end_exclusive_codepoint_offsets():
    text = "naïve café — résumé"
    target = "café"
    s = text.index(target)
    (sp,) = check_spans(text, [lab(target, text, start=s, end=s + 4)])
    assert sp.integrity.text_matches and sp.integrity.in_range
    assert len(text[:s + 4].encode("utf-8")) != s + 4  # byte offsets would differ here


def test_inclusive_or_one_based_offsets_are_flagged_not_repaired():
    text = "The cat sat on the mat."
    inclusive = {"start": 4, "end": 6, "text": "cat", "label_type": "Evident Conflict"}  # end inclusive
    one_based = {"start": 5, "end": 7, "text": "cat", "label_type": "Evident Conflict"}
    a, b = check_spans(text, [inclusive, one_based])
    assert not a.integrity.text_matches and not b.integrity.text_matches
    assert (a.start, a.end, b.start, b.end) == (4, 6, 5, 7)  # unchanged
    ev = offset_convention_evidence([(text, inclusive)])
    assert ev["conventions_matching_all_spans"] == ["zero_based_end_inclusive_codepoints"]


def test_span_boundaries_and_invalid_offsets():
    text = "abcdef"
    labels = [
        {"start": 0, "end": 6, "text": "abcdef", "label_type": "Evident Conflict"},   # whole response
        {"start": 4, "end": 9, "text": "ef", "label_type": "Evident Conflict"},       # out of range
        {"start": 3, "end": 2, "text": "", "label_type": "Evident Conflict"},         # end < start
        {"start": "1", "end": 2, "text": "b", "label_type": "Evident Conflict"},      # string offset
        {"start": True, "end": 2, "text": "b", "label_type": "Evident Conflict"},     # bool offset
        {"start": 2, "end": 2, "text": "", "label_type": "Evident Conflict"},         # empty span
        {"start": -1, "end": 2, "text": "ab", "label_type": "Evident Conflict"},      # negative
    ]
    sp = check_spans(text, labels)
    g = [x.integrity for x in sp]
    assert g[0].in_range and g[0].text_matches
    assert not g[1].in_range and not g[2].in_range and not g[6].in_range
    assert not g[3].offsets_are_int and not g[4].offsets_are_int
    assert g[5].in_range and not g[5].non_empty
    assert sp[3].start == "1"  # never coerced


def test_overlapping_duplicate_and_ambiguous_spans():
    text = "Red car and red car again."
    labels = [
        {"start": 0, "end": 7, "text": "Red car", "label_type": "Evident Conflict", "implicit_true": False},
        {"start": 0, "end": 7, "text": "Red car", "label_type": "Evident Conflict", "implicit_true": True},
        {"start": 4, "end": 11, "text": "car and", "label_type": "Subtle Conflict"},
        {"start": 12, "end": 19, "text": "red car", "label_type": "Evident Baseless Info"},
    ]
    sp = check_spans(text, labels)
    assert sp[0].integrity.exact_duplicate_of_other_span and sp[1].integrity.exact_duplicate_of_other_span
    assert sp[2].integrity.overlaps_other_span and not sp[2].integrity.exact_duplicate_of_other_span
    assert not sp[3].integrity.overlaps_other_span
    assert sp[3].integrity.occurrences_of_text == 1 and text.lower().count("red car") == 2
    res = conv([src_sum("s1", ART_A)], [resp("1", "s1", text, labels)])
    r = res.responses[0]
    assert {"overlapping_spans", "duplicate_spans"} <= set(r.integrity_flags)
    assert r.derived_n_spans == 4 and r.derived_n_distinct_spans == 3  # nothing dropped
    rep = span_integrity_report(res)
    assert rep["overlap_pairs_by_kind"]["identical_offsets_same_type"] == 1
    assert rep["duplicate_span_pairs_differ_in"] == {"implicit_true": 1}


def test_repeated_substring_is_counted_as_ambiguous():
    text = "yes and yes"
    (sp,) = check_spans(text, [{"start": 8, "end": 11, "text": "yes", "label_type": "Evident Conflict"}])
    assert sp.integrity.text_matches and sp.integrity.occurrences_of_text == 2


def test_span_report_counts_invalid_spans():
    text = "abc"
    res = conv([src_sum("s1", ART_A)], [resp("1", "s1", text, [
        {"start": 0, "end": 2, "text": "xx", "label_type": "Evident Conflict", "meta": None},
        {"start": 0, "end": 9, "text": "abc", "label_type": "Evident Conflict", "meta": None}])])
    rep = span_integrity_report(res)
    assert rep["invalid_spans"] == 2 and rep["counts"]["text_mismatch"] == 1 and rep["counts"]["out_of_range"] == 1
    r = res.responses[0]
    assert {"span_text_mismatch", "invalid_span_offsets"} <= set(r.integrity_flags)
    assert r.derived_hallucination is True  # annotation says hallucinated; offsets don't change that


# ---------------------------------------------------------------------------
# Derived labels
# ---------------------------------------------------------------------------
def test_derived_label_positive_negative():
    neg = derive_response_labels([])
    assert neg["derived_hallucination"] is False and neg["derived_label_status"] == "negative_no_annotated_span"
    pos = derive_response_labels([{"start": 0, "end": 1, "text": "a", "label_type": "Subtle Conflict",
                                   "implicit_true": False}])
    assert pos["derived_hallucination"] is True and pos["derived_label_rule_version"] == LABEL_RULE_VERSION
    assert pos["derived_span_counts_by_label_type"] == {"Subtle Conflict": 1}


def test_unknown_or_missing_label_category_gives_undetermined_label():
    for bad in ({"start": 0, "end": 1, "label_type": "Made Up"}, {"start": 0, "end": 1}, "not-an-object"):
        d = derive_response_labels([bad])
        assert d["derived_hallucination"] is None
        assert d["derived_label_status"] == "undetermined_unknown_or_missing_label_type"
    text = "abc"
    res = conv([src_sum("s1", ART_A)], [resp("1", "s1", text, [
        {"start": 0, "end": 1, "text": "a", "label_type": "Made Up"}])])
    r = res.responses[0]
    assert r.derived_hallucination is None and "unknown_label_type" in r.integrity_flags
    assert r.original_labels[0]["label_type"] == "Made Up"  # preserved


def test_implicit_true_variant():
    a = {"start": 0, "end": 1, "text": "a", "label_type": "Evident Baseless Info", "implicit_true": True}
    b = {**a, "implicit_true": False}
    assert derive_response_labels([a])["derived_hallucination_excluding_implicit_true"] is False
    assert derive_response_labels([a])["derived_hallucination"] is True  # strict label unchanged
    assert derive_response_labels([a, b])["derived_hallucination_excluding_implicit_true"] is True
    assert derive_response_labels([{**a, "implicit_true": "yes"}])["derived_hallucination_excluding_implicit_true"] is None


def test_derived_labels_are_separate_fields_and_schema_enforces_consistency():
    res = conv(*base_records())
    rec = next(r for r in res.responses if r.response_id == "4").model_dump()
    assert rec["original_labels"] and rec["derived_hallucination"] is True
    bad = {**rec, "original_labels": [], "spans": []}
    with pytest.raises(ValidationError):
        RAGTruthResponseRecord(**bad)
    with pytest.raises(ValidationError):
        RAGTruthResponseRecord(**{**rec, "derived_hallucination": False})


def test_derivation_never_looks_at_text():
    res = conv([src_qa("s1")], [resp("1", "s1", "I am not sure; this may be fabricated.", [])])
    assert res.responses[0].derived_hallucination is False


def test_meta_header_diagnostic():
    assert meta_header_disagrees("Evident Conflict", "EVIDENT CONFLICT\nx") is False
    assert meta_header_disagrees("Evident Conflict", "LOW INTRO OF NEW INFO\nx") is True
    assert meta_header_disagrees("Evident Conflict", "free text only") is None
    assert meta_header_disagrees("Evident Conflict", None) is None


# ---------------------------------------------------------------------------
# Split integrity
# ---------------------------------------------------------------------------
def test_split_integrity_clean():
    rep = split_integrity_report(conv(*base_records()), k=3, threshold=0.5)
    assert rep["official_splits"] == ["test", "train"]
    assert not rep["sources_with_mixed_response_splits"]
    assert rep["responses_whose_split_differs_from_source"] == 0


def test_source_with_mixed_split_is_detected():
    sources, responses = base_records()
    responses[3]["split"] = "test"  # s2 now has one test and one train response
    res = conv(sources, responses)
    rep = split_integrity_report(res, k=3, threshold=0.5)
    assert rep["sources_with_mixed_response_splits"] == ["s2"]
    assert next(s for s in res.sources if s.source_id == "s2").split is None


def test_cross_split_duplicates_detected():
    sources, responses = base_records()
    sources[3] = src_sum("s4", ART_A)  # test article identical to train article s2
    responses[5]["response"] = "The council approved the bridge on Monday."  # same as response 3 (train)
    rep = split_integrity_report(conv(sources, responses), k=3, threshold=0.5)
    art = rep["content_duplicates_between_sources"]["summary_article"]
    assert art["cross_split_groups"] == 1 and art["cross_split_examples"] == [["s2", "s4"]]
    assert rep["identical_responses"]["cross_split_groups"] == 1
    assert rep["near_duplicate_sources"]["cross_split_pairs"] == 1


def test_near_duplicate_detection_is_deterministic():
    res = conv([src_sum("a", ART_A), src_sum("b", ART_A + " Extra sentence here."), src_sum("c", ART_B)],
               [resp("1", "a", "x"), resp("2", "b", "y"), resp("3", "c", "z")])
    p1 = near_duplicate_pairs(res.sources, 4, 0.5)
    p2 = near_duplicate_pairs(res.sources, 4, 0.5)
    assert p1 == p2 and [p["source_ids"] for p in p1] == [["a", "b"]]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def test_statistics_counts():
    res = conv(*base_records())
    st = compute_statistics(res)
    assert st["counts"]["positive_responses"] == 3 and st["counts"]["negative_responses"] == 3
    assert st["counts"]["spans"] == 4 and st["counts"]["responses_with_multiple_spans"] == 1
    assert st["responses_by_split"]["test"]["responses"] == 2
    assert compare_with_official(res)["all_match"] is False  # synthetic data != README


# ---------------------------------------------------------------------------
# End-to-end pipeline (synthetic raw files)
# ---------------------------------------------------------------------------
def test_pipeline_end_to_end_deterministic_and_raw_unchanged(rt_env):
    cfg, s, fetch = rt_env
    download_ragtruth(s["raw_dir"], s, fetch=fetch)
    raw_before = {p: p.read_bytes() for p in s["raw_dir"].rglob("*") if p.is_file()}
    out = run_preprocess(cfg)
    run_dir = out["run_dir"]
    for name in ("download_manifest.json", "inspection_report.json", "inspection_report.md",
                 "dataset_statistics.json", "dataset_statistics.md", "annotation_mapping.json",
                 "annotation_mapping.md", "span_integrity_report.json", "split_integrity_report.json",
                 "exclusion_report.json", "official_statistics_check.json", "validation.json",
                 "processing_manifest.json", "README.md"):
        assert (run_dir / name).exists(), name
    checks = out["validation"]["checks"]
    for k in ("raw_integrity_before", "raw_integrity_after", "every_raw_line_accounted_for",
              "response_text_and_labels_verbatim", "source_prompt_and_context_verbatim",
              "all_spans_valid_against_response", "derived_label_consistent_with_annotation",
              "each_source_in_exactly_one_split", "deterministic_rerun", "offset_convention_identified"):
        assert checks[k], k
    assert checks["official_readme_statistics_reproduced"] is False  # synthetic

    pm = json.loads((run_dir / "processing_manifest.json").read_text())
    proc = s["processed_dir"]
    for name, h in pm["processed_files_sha256"].items():
        assert sha256_bytes((proc / name).read_bytes()) == h
    for name, h in pm["report_files_sha256"].items():
        assert sha256_bytes((run_dir / name).read_bytes()) == h
    assert pm["llm_or_paid_api_calls"] == 0
    raw_after = {p: p.read_bytes() for p in s["raw_dir"].rglob("*") if p.is_file()}
    assert raw_before == raw_after

    first = {p.name: p.read_bytes() for p in proc.iterdir()}
    out2 = run_preprocess(cfg)
    assert out2["run_dir"] != run_dir and out2["processed_status"].startswith("unchanged")
    assert first == {p.name: p.read_bytes() for p in proc.iterdir()}

    rows = [json.loads(line) for line in (proc / "ragtruth_responses.jsonl").read_text(encoding="utf-8").splitlines()]
    raw_rows = [json.loads(line) for line in (s["raw_dir"] / "response.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["response"] for r in rows] == [r["response"] for r in raw_rows]
    assert [r["original_labels"] for r in rows] == [r["labels"] for r in raw_rows]


def test_pipeline_refuses_modified_source_data(rt_env):
    cfg, s, fetch = rt_env
    download_ragtruth(s["raw_dir"], s, fetch=fetch)
    p = s["raw_dir"] / "response.jsonl"
    p.write_bytes(p.read_bytes().replace(b"Monday", b"Sunday", 1))
    with pytest.raises(RAGTruthIntegrityError):
        run_preprocess(cfg)
    assert not s["processed_dir"].exists() or not any(s["processed_dir"].iterdir())


def test_pipeline_refuses_to_overwrite_different_processed_files(rt_env):
    cfg, s, fetch = rt_env
    download_ragtruth(s["raw_dir"], s, fetch=fetch)
    run_preprocess(cfg)
    f = s["processed_dir"] / "ragtruth_responses.jsonl"
    f.write_text("tampered\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_preprocess(cfg)
    assert f.read_text(encoding="utf-8") == "tampered\n"


def test_pipeline_never_writes_into_raw_dir(rt_env):
    cfg, s, fetch = rt_env
    download_ragtruth(s["raw_dir"], s, fetch=fetch)
    cfg = copy.deepcopy(cfg)
    cfg["datasets"]["ragtruth"]["processed_dir"] = str(s["raw_dir"] / "processed")
    with pytest.raises(PermissionError):
        run_preprocess(cfg)


def test_annotation_mapping_is_documentation_only(rt_env):
    cfg, s, fetch = rt_env
    download_ragtruth(s["raw_dir"], s, fetch=fetch)
    out = run_preprocess(cfg)
    m = json.loads((out["run_dir"] / "annotation_mapping.json").read_text())
    assert m["mapping_applied_to_stored_labels"] is False
    assert set(m["label_types"]) == {"Evident Conflict", "Subtle Conflict", "Evident Baseless Info", "Subtle Baseless Info"}
    assert "never be used" in m["separation_of_concerns"]["rule"]


# ---------------------------------------------------------------------------
# Real raw data (read-only; skipped when not downloaded)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not (REAL_RAW / "response.jsonl").exists(), reason="real RAGTruth raw data not downloaded")
def test_real_raw_files_match_pinned_hashes_and_official_statistics(project_config):
    s = ragtruth_settings(project_config)
    assert verify_raw_integrity(s["raw_dir"], s)["ok"]
    from src.data.ragtruth.loader import read_lines
    res = convert(*read_lines(s["raw_dir"]))
    assert len(res.exclusions) == 0
    assert compare_with_official(res)["all_match"]
    rep = span_integrity_report(res)
    assert rep["invalid_spans"] == 0
    assert "zero_based_end_exclusive_codepoints" in rep["offset_convention"]["evidence"]["conventions_matching_all_spans"]
    assert rep["offset_convention"]["evidence"]["discriminating_spans"]["utf8_byte_offsets_would_differ"] > 0
