"""Tests for the SummEval download / parsing / preprocessing pipeline (Milestone 6A).

Most tests use small synthetic fixtures written to a temporary directory. These
fixtures only exercise the code paths and are never written to the real data
directories. Tests marked ``real_data`` check the downloaded dataset and are
skipped when it is absent. No test touches the network.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import tarfile
import urllib.error
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from src.config import load_config
from src.data import summeval_loader as L
from src.data import summeval_pipeline as P
from src.data.summeval_preprocessing import convert, ratings_long_rows
from src.data.summeval_statistics import summarize_summeval, validate
from src.schemas import (
    SummEvalAnnotation,
    SummEvalAnnotatorGroup,
    SummEvalSummaryRecord,
)

DIMS = ("coherence", "consistency", "fluency", "relevance")


# ---------------------------------------------------------------------------
# Synthetic fixtures (shape copied from the real file; content invented)
# ---------------------------------------------------------------------------
def _ann(c, s, f, r):
    return {"coherence": c, "consistency": s, "fluency": f, "relevance": r}


def make_row(doc="dm-test-aaa", model="M0", source="dailymail", decoded="a summary .", **kw):
    row = {
        "id": doc,
        "decoded": decoded,
        "expert_annotations": [_ann(1, 2, 3, 4), _ann(2, 3, 4, 5), _ann(5, 5, 5, 5)],
        "turker_annotations": [_ann(i % 5 + 1, 3, 4, 2) for i in range(5)],
        "references": ["Original highlight one. Highlight two.", "crowd ref"],
        "model_id": model,
        "filepath": f"cnndm/{source}/stories/{doc.split('-')[-1]}.story",
    }
    row.update(kw)
    return row


STORY = "First line of article.\n\n  Second line.  \n\n@highlight\n\nOriginal highlight one.\n\n@highlight\n\nHighlight two.\n"


def write_raw(raw: Path, rows, stories=True, extra_lines=()):
    raw.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r) for r in rows] + list(extra_lines)
    (raw / L.ANNOTATIONS_FILENAME).write_text("\n".join(lines) + "\n", encoding="utf-8")
    if stories:
        for r in rows:
            p = raw / r["filepath"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(STORY, encoding="utf-8")


def default_rows():
    return [make_row(doc=d, model=m, source=src)
            for d, src in (("dm-test-aaa", "dailymail"), ("cnn-test-bbb", "cnn"))
            for m in ("M0", "M1")]


def make_tgz(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class FakeHost:
    """Serves the annotation file and story archives from memory; counts requests."""

    def __init__(self, rows, missing_story=False, html=False):
        self.ann = ("\n".join(json.dumps(r) for r in rows) + "\n").encode()
        by_src: dict[str, dict[str, bytes]] = {}
        for r in rows:
            src = r["filepath"].split("/")[1]
            member = "/".join(r["filepath"].split("/")[1:])
            by_src.setdefault(src, {})[member] = STORY.encode()
        by_src.setdefault("cnn", {})["cnn/stories/unrelated.story"] = b"not needed"
        if missing_story:
            by_src["dailymail"] = {}
        self.archives = {s: (b"<html>confirm</html>" if html else make_tgz(m)) for s, m in by_src.items()}
        self.calls: list[str] = []

    def settings(self, raw: Path):
        return {
            "annotations_url": "https://example.invalid/ann.jsonl",
            "annotations_md5_base64": base64.b64encode(hashlib.md5(self.ann).digest()).decode(),
            "story_archives": {s: f"https://example.invalid/{s}.tgz" for s in ("cnn", "dailymail")},
            "source_repo": "https://github.com/Yale-LILY/SummEval", "source_repo_commit": "x",
        }

    def fetch(self, url):
        self.calls.append(url)
        if url.endswith("ann.jsonl"):
            return io.BytesIO(self.ann)
        src = url.rsplit("/", 1)[1].split(".")[0]
        return io.BytesIO(self.archives[src])


@pytest.fixture
def raw_dir(tmp_path):
    raw = tmp_path / "data" / "raw" / "summeval"
    write_raw(raw, default_rows())
    return raw


def lines_of(raw: Path):
    return L.iter_annotation_lines(raw)


# ---------------------------------------------------------------------------
# Download behaviour
# ---------------------------------------------------------------------------
def test_download_saves_raw_files_verbatim_with_manifest(tmp_path):
    host = FakeHost(default_rows())
    raw = tmp_path / "raw"
    m = L.download_summeval(raw, host.settings(raw), fetch=host.fetch)
    assert (raw / L.ANNOTATIONS_FILENAME).read_bytes() == host.ann  # unmodified
    stories = sorted(p for p in m["files"] if p.startswith("cnndm/"))
    assert len(stories) == 2 and not (raw / "cnndm/cnn/stories/unrelated.story").exists()
    for rel, entry in m["files"].items():
        assert L.sha256_file(raw / rel) == entry["sha256"]
    assert (raw / stories[0]).read_text() == STORY
    ann = m["files"][L.ANNOTATIONS_FILENAME]
    assert ann["url"] and ann["retrieved_at"] and ann["md5_base64"] == ann["md5_base64_expected"]
    assert set(m["story_archives"]) == {"cnn", "dailymail"}
    for a in m["story_archives"].values():
        assert len(a["sha256"]) == 64 and a["size_bytes"] > 0 and a["retrieved_at"]
    assert m["license"] and m["citation"] and m["source_repo"]


def test_download_rerun_makes_no_requests(tmp_path):
    host = FakeHost(default_rows())
    raw = tmp_path / "raw"
    L.download_summeval(raw, host.settings(raw), fetch=host.fetch)
    n = len(host.calls)
    L.download_summeval(raw, host.settings(raw), fetch=host.fetch)
    assert len(host.calls) == n == 3


def test_download_rejects_md5_mismatch_and_writes_nothing(tmp_path):
    host = FakeHost(default_rows())
    raw = tmp_path / "raw"
    s = host.settings(raw) | {"annotations_md5_base64": "AAAAAAAAAAAAAAAAAAAAAA=="}
    with pytest.raises(L.SummEvalDownloadError, match="MD5 mismatch"):
        L.download_summeval(raw, s, fetch=host.fetch)
    assert not (raw / L.ANNOTATIONS_FILENAME).exists()


def test_download_rejects_html_instead_of_archive(tmp_path):
    host = FakeHost(default_rows(), html=True)
    with pytest.raises(L.SummEvalDownloadError, match="not gzip"):
        L.download_summeval(tmp_path / "raw", host.settings(tmp_path), fetch=host.fetch)


def test_download_reports_stories_missing_from_archive(tmp_path):
    host = FakeHost(default_rows(), missing_story=True)
    with pytest.raises(L.SummEvalDownloadError, match="not found in the dailymail archive"):
        L.download_summeval(tmp_path / "raw", host.settings(tmp_path), fetch=host.fetch)


def test_download_never_overwrites_altered_raw_file(tmp_path):
    host = FakeHost(default_rows())
    raw = tmp_path / "raw"
    L.download_summeval(raw, host.settings(raw), fetch=host.fetch)
    ann = raw / L.ANNOTATIONS_FILENAME
    ann.write_bytes(ann.read_bytes() + b"\n")
    with pytest.raises(L.SummEvalIntegrityError, match="not overwriting"):
        L.download_summeval(raw, host.settings(raw), fetch=host.fetch)
    assert ann.read_bytes().endswith(b"\n\n")


def test_network_errors_are_reported_clearly(monkeypatch):
    def boom(*a, **k):
        raise urllib.error.URLError("no route")
    monkeypatch.setattr(L.urllib.request, "urlopen", boom)
    with pytest.raises(L.SummEvalDownloadError, match="Could not download"):
        L.open_url("https://example.invalid/x")


def test_non_json_download_rejected(tmp_path):
    host = FakeHost(default_rows())
    host.ann = b"<html>error</html>"
    s = host.settings(tmp_path) | {"annotations_md5_base64": None}
    with pytest.raises(L.SummEvalDownloadError, match="do not look like JSONL"):
        L.download_summeval(tmp_path / "raw", s, fetch=host.fetch)


# ---------------------------------------------------------------------------
# Source-data integrity
# ---------------------------------------------------------------------------
def test_integrity_check_detects_tampering_and_missing_files(tmp_path):
    host = FakeHost(default_rows())
    raw = tmp_path / "raw"
    s = host.settings(raw)
    L.download_summeval(raw, s, fetch=host.fetch)
    assert L.verify_raw_integrity(raw, s)["ok"]
    story = next(raw.glob("cnndm/*/stories/*.story"))
    story.write_text("changed")
    res = L.verify_raw_integrity(raw, s)
    assert not res["ok"] and res["hash_mismatch"]
    story.unlink()
    assert L.verify_raw_integrity(raw, s)["missing"]


def test_preprocess_refuses_tampered_raw_data(tmp_path, tmp_config):
    host = FakeHost(default_rows())
    s = L.summeval_settings(tmp_config)
    L.download_summeval(s["raw_dir"], host.settings(s["raw_dir"]), fetch=host.fetch)
    (s["raw_dir"] / L.ANNOTATIONS_FILENAME).write_text("{}\n")
    with pytest.raises(RuntimeError, match="integrity"):
        P.run_preprocess(tmp_config)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def test_parse_story_file_matches_official_pair_data_logic():
    # pair_data.py: split on @highlight, strip lines, drop empties, join with " ".
    assert L.parse_story_file(STORY) == "First line of article. Second line."
    assert L.story_highlights(STORY) == ["Original highlight one.", "Highlight two."]


def test_iter_lines_reports_invalid_json_and_skips_blank(tmp_path):
    raw = tmp_path / "raw"
    write_raw(raw, [make_row()], extra_lines=["", "{not json", "[1, 2]"])
    out = list(L.iter_annotation_lines(raw))
    assert [e is None for _, _, e in out] == [True, False, False]
    res = convert(out, raw, DIMS)
    assert len(res.records) == 1 and len(res.exclusions) == 2
    assert all(e.reason.startswith("invalid_json") for e in res.exclusions)


def test_conversion_keeps_text_ids_and_order(raw_dir):
    res = convert(lines_of(raw_dir), raw_dir, DIMS)
    assert [r.record_id for r in res.records] == [
        "dm-test-aaa::M0", "dm-test-aaa::M1", "cnn-test-bbb::M0", "cnn-test-bbb::M1"]
    r = res.records[0]
    assert r.summary == "a summary ." and r.system_id == "M0" and r.raw_line_number == 1
    assert r.source_partition == "cnn_dailymail_test"
    d = res.documents[0]
    assert d.text == "First line of article. Second line." and d.news_source == "dailymail"
    assert d.references == ["Original highlight one. Highlight two.", "crowd ref"]
    assert d.num_summaries == 2 and d.text_sha256 == hashlib.sha256(d.text.encode()).hexdigest()


def test_missing_required_field_is_excluded_with_reason(tmp_path):
    raw = tmp_path / "raw"
    bad = make_row(model="M9")
    del bad["model_id"]
    write_raw(raw, [make_row(), bad])
    res = convert(lines_of(raw), raw, DIMS)
    assert len(res.records) == 1
    assert res.exclusions[0].reason.startswith("missing_required_field: model_id")


def test_missing_story_leaves_text_null(tmp_path):
    raw = tmp_path / "raw"
    write_raw(raw, [make_row()], stories=False)
    res = convert(lines_of(raw), raw, DIMS)
    assert res.documents[0].text is None
    assert any("not found" in i for i in res.issues)


def test_unexpected_raw_field_is_preserved_in_metadata(tmp_path):
    raw = tmp_path / "raw"
    write_raw(raw, [make_row(note="extra")])
    rec = convert(lines_of(raw), raw, DIMS).records[0]
    assert rec.metadata["raw_extra_fields"] == {"note": "extra"}


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------
def _rec(**kw):
    base = dict(record_id="d::M0", document_id="d", system_id="M0", summary="s",
                source_partition="cnn_dailymail_test", raw_line_number=1)
    base.update(kw)
    return SummEvalSummaryRecord(**base)


def test_schema_rejects_unknown_fields_and_bad_annotations():
    with pytest.raises(ValidationError):
        _rec(average_score=3.0)
    ok = SummEvalAnnotation(annotator_group="expert", annotator_position=0, ratings={"coherence": 3})
    assert ok.annotator_id is None
    with pytest.raises(ValidationError):  # expert list holding a crowd annotation
        _rec(expert_annotations=[ok.model_copy(update={"annotator_group": SummEvalAnnotatorGroup.CROWD})])
    with pytest.raises(ValidationError):  # positions must be 0..n-1
        _rec(expert_annotations=[ok.model_copy(update={"annotator_position": 1})])
    with pytest.raises(ValidationError):  # ratings are integers, not averages
        SummEvalAnnotation(annotator_group="expert", annotator_position=0, ratings={"coherence": 3.5})


def test_summeval_schemas_are_separate_from_qasper():
    from src.schemas import QasperRecord
    assert not issubclass(SummEvalSummaryRecord, QasperRecord)
    assert "answers" not in SummEvalSummaryRecord.model_fields
    assert "evidence" not in str(SummEvalSummaryRecord.model_fields)


# ---------------------------------------------------------------------------
# Missing values, multiple annotators, rating preservation
# ---------------------------------------------------------------------------
def test_missing_ratings_stay_null_and_are_never_imputed(tmp_path):
    raw = tmp_path / "raw"
    row = make_row()
    del row["expert_annotations"][0]["fluency"]
    row["turker_annotations"][2]["relevance"] = None
    write_raw(raw, [row])
    res = convert(lines_of(raw), raw, DIMS)
    r = res.records[0]
    assert r.expert_annotations[0].ratings["fluency"] is None
    assert r.crowd_annotations[2].ratings["relevance"] is None
    assert r.expert_annotations[1].ratings["fluency"] == 4  # others untouched
    long = pd.DataFrame(ratings_long_rows(res.records))
    assert long["rating"].isna().sum() == 2
    v = validate(res, DIMS, 1, 5, {"expert": 3, "crowd": 5}, None)
    assert {c["check"]: c["status"] for c in v["checks"]}["no_missing_ratings"] == "fail"
    s = summarize_summeval(res, DIMS, 1, 5)
    assert s["missing_values"]["ratings_missing"]["expert"]["fluency"] == 1
    assert s["rating_distributions"]["crowd"]["relevance"]["distribution"]["null"]["count"] == 1


def test_multiple_annotators_kept_separately_and_in_order(raw_dir):
    r = convert(lines_of(raw_dir), raw_dir, DIMS).records[0]
    assert len(r.expert_annotations) == 3 and len(r.crowd_annotations) == 5
    assert [a.annotator_position for a in r.crowd_annotations] == [0, 1, 2, 3, 4]
    assert all(a.annotator_group == SummEvalAnnotatorGroup.EXPERT for a in r.expert_annotations)
    assert [a.ratings["coherence"] for a in r.crowd_annotations] == [1, 2, 3, 4, 5]


def test_every_individual_rating_is_preserved_exactly(raw_dir):
    res = convert(lines_of(raw_dir), raw_dir, DIMS)
    raw_rows = [row for _, row, _ in lines_of(raw_dir)]
    for row, rec in zip(raw_rows, res.records):
        assert [a.ratings for a in rec.expert_annotations] == row["expert_annotations"]
        assert [a.ratings for a in rec.crowd_annotations] == row["turker_annotations"]
    long = ratings_long_rows(res.records)
    assert len(long) == 4 * (3 + 5) * 4  # nothing averaged away
    assert all(isinstance(x["rating"], int) for x in long)  # no binarisation / no floats


@pytest.mark.parametrize("value,ok", [(4.0, True), (0, False), (6, False), (3.5, False), ("4", False), (True, False)])
def test_rating_range_and_type_follow_documented_scale(tmp_path, value, ok):
    raw = tmp_path / "raw"
    row = make_row()
    row["expert_annotations"][1]["coherence"] = value
    write_raw(raw, [row, make_row(model="M1")])
    res = convert(lines_of(raw), raw, DIMS)
    if ok:
        assert len(res.records) == 2 and res.records[0].expert_annotations[1].ratings["coherence"] == 4
    else:
        assert len(res.records) == 1 and res.exclusions[0].reason.startswith("invalid_rating")


def test_unexpected_dimension_excludes_line(tmp_path):
    raw = tmp_path / "raw"
    row = make_row()
    row["turker_annotations"][0]["overall"] = 3
    write_raw(raw, [row])
    res = convert(lines_of(raw), raw, DIMS)
    assert not res.records and "unexpected rating dimension" in res.exclusions[0].reason


# ---------------------------------------------------------------------------
# Duplicates
# ---------------------------------------------------------------------------
def test_exact_duplicate_key_keeps_first(tmp_path):
    raw = tmp_path / "raw"
    write_raw(raw, [make_row(), make_row(model="M1"), make_row()])
    res = convert(lines_of(raw), raw, DIMS)
    assert [r.raw_line_number for r in res.records] == [1, 2]
    assert res.exclusions[0].raw_line_number == 3
    assert res.exclusions[0].reason == "exact_duplicate: identical to line 1"


def test_conflicting_duplicate_key_excludes_all_copies(tmp_path):
    raw = tmp_path / "raw"
    write_raw(raw, [make_row(), make_row(decoded="different"), make_row(model="M1")])
    res = convert(lines_of(raw), raw, DIMS)
    assert [r.system_id for r in res.records] == ["M1"]
    assert {e.raw_line_number for e in res.exclusions} == {1, 2}
    assert all(e.reason.startswith("conflicting_duplicate_key") for e in res.exclusions)


def test_identical_summaries_from_different_systems_are_kept(tmp_path):
    raw = tmp_path / "raw"
    write_raw(raw, [make_row(model="M0", decoded="same ."), make_row(model="M2", decoded="same .")])
    res = convert(lines_of(raw), raw, DIMS)
    assert len(res.records) == 2 and not res.exclusions
    dup = summarize_summeval(res, DIMS, 1, 5)["duplicates"]
    assert dup["identical_summary_text_within_document"]["system_pairs"] == {"M0 = M2": 1}


# ---------------------------------------------------------------------------
# Pipeline: reproducibility, reports, raw/processed separation
# ---------------------------------------------------------------------------
@pytest.fixture
def pipeline_config(tmp_config, monkeypatch):
    host = FakeHost(default_rows())
    s = L.summeval_settings(tmp_config)
    tmp_config = copy.deepcopy(tmp_config)
    tmp_config["datasets"]["summeval"].update(host.settings(s["raw_dir"]))
    L.download_summeval(s["raw_dir"], L.summeval_settings(tmp_config), fetch=host.fetch)
    monkeypatch.setattr(P, "EXPECTED_COUNTS", {"summary_records": 4, "documents": 2, "systems": 2})
    return tmp_config


def _snapshot(d: Path) -> dict[str, str]:
    return {p.name: L.sha256_file(p) for p in sorted(d.iterdir()) if p.name != "preprocessing_manifest.json"}


def test_preprocessing_is_reproducible_and_leaves_raw_untouched(pipeline_config):
    s = L.summeval_settings(pipeline_config)
    raw_before = {str(p): L.sha256_file(p) for p in s["raw_dir"].rglob("*") if p.is_file()}
    first = P.run_preprocess(pipeline_config)
    snap1 = _snapshot(s["processed_dir"])
    second = P.run_preprocess(pipeline_config)
    assert _snapshot(s["processed_dir"]) == snap1
    assert first["validation"]["passed"] and second["validation"]["passed"]
    checks = {c["check"]: c["status"] for c in first["validation"]["checks"]}
    assert checks["preprocessing_reproducible"] == "pass"
    assert checks["source_data_integrity"] == "pass"
    assert {str(p): L.sha256_file(p) for p in s["raw_dir"].rglob("*") if p.is_file()} == raw_before
    assert not any(s["raw_dir"].rglob("summeval_*"))


def test_pipeline_writes_reports_and_processed_files(pipeline_config):
    assert P.main.__name__  # CLI exists
    P.run_inspect(pipeline_config)
    P.run_preprocess(pipeline_config)
    rep = P.reports_dir(pipeline_config)
    for name in ("summeval_raw_structure.json", "summeval_raw_structure.md", "summeval_summary.json",
                 "summeval_summary.md", "summeval_validation.json"):
        assert (rep / name).exists(), name
    s = L.summeval_settings(pipeline_config)
    recs = [json.loads(x) for x in (s["processed_dir"] / "summeval_summaries.jsonl").read_text().splitlines()]
    assert len(recs) == 4 and SummEvalSummaryRecord.model_validate(recs[0])
    long = pd.read_csv(s["processed_dir"] / "summeval_ratings_long.csv")
    assert len(long) == 4 * 8 * 4 and set(long["annotator_group"]) == {"expert", "crowd"}
    md = (rep / "summeval_summary.md").read_text()
    for section in ("## Counts", "## Rating distributions", "## Missing values", "## Duplicates",
                    "## Annotator consistency", "## Lengths", "## Systems", "## Validation"):
        assert section in md
    man = json.loads((s["processed_dir"] / "preprocessing_manifest.json").read_text())
    assert man["annotations_sha256"] and man["output_files_sha256"]


def test_validation_flags_count_and_annotator_inconsistencies(tmp_path):
    raw = tmp_path / "raw"
    row = make_row(model="M1")
    row["turker_annotations"] = row["turker_annotations"][:4]
    write_raw(raw, [make_row(), row])
    res = convert(lines_of(raw), raw, DIMS)
    v = validate(res, DIMS, 1, 5, {"expert": 3, "crowd": 5}, None,
                 expected_counts={"summary_records": 1600, "documents": 100, "systems": 16})
    status = {c["check"]: c["status"] for c in v["checks"]}
    assert status["crowd_annotators_per_summary_consistent"] == "fail"
    assert status["expert_annotators_per_summary_consistent"] == "pass"
    assert status["record_counts_match_documentation"] == "fail"
    assert not v["passed"]


def test_summeval_does_not_touch_qasper_or_generic_loader_stub(tmp_config):
    from src.data_loader import get_loader
    assert "summeval" in load_config()["datasets"]
    loader = get_loader("summeval", tmp_config)
    assert loader.dataset_name.value == "summeval"


# ---------------------------------------------------------------------------
# Real downloaded dataset (skipped when not downloaded)
# ---------------------------------------------------------------------------
REAL = L.summeval_settings(load_config())
real_data = pytest.mark.skipif(
    not (REAL["raw_dir"] / L.MANIFEST_FILENAME).exists(), reason="SummEval not downloaded")


@real_data
def test_real_raw_data_integrity():
    res = L.verify_raw_integrity(REAL["raw_dir"], REAL)
    assert res["ok"] and res["annotations_md5_matches_published"]
    assert res["story_files_referenced"] == 100


@real_data
def test_real_dataset_structure_matches_documentation():
    res = convert(L.iter_annotation_lines(REAL["raw_dir"]), REAL["raw_dir"], REAL["dimensions"])
    assert res.raw_lines == 1600 and len(res.records) == 1600 and not res.exclusions
    assert len(res.documents) == 100 and all(d.text for d in res.documents)
    assert len({r.system_id for r in res.records}) == 16
    assert {r.system_id for r in res.records} <= set(L.SYSTEM_DESCRIPTIONS)
    assert all(len(r.expert_annotations) == 3 and len(r.crowd_annotations) == 5 for r in res.records)
    vals = {v for r in res.records for a in r.expert_annotations + r.crowd_annotations for v in a.ratings.values()}
    assert vals <= {1, 2, 3, 4, 5}
    assert all(len(d.references) == 11 for d in res.documents)
