"""Tests for QASPER preprocessing, missing-value handling and statistics.

All data here is synthetic and built in the two layouts the converter accepts
(HF dict-of-parallel-lists and official-JSON list-of-dicts). No network access.
"""

from __future__ import annotations

import copy
import json

import pytest

from src.data.dataset_statistics import missing_value_stats, summarize_qasper
from src.data.qasper_preprocessing import (
    ConversionReport,
    MalformedRecordError,
    answers_to_rows,
    attach_full_text,
    convert_annotation,
    convert_paper,
    convert_split,
    derive_answer_type,
    find_unmapped_fields,
    struct_to_rows,
)
from src.schemas import QasperRecord


# ---------------------------------------------------------------------------
# Synthetic raw data (HF layout: Sequence of dicts -> dict of parallel lists)
# ---------------------------------------------------------------------------
def make_answer(
    unanswerable=False, spans=None, free_form="", yes_no=None, evidence=None, highlighted=None
):
    return {
        "unanswerable": unanswerable,
        "extractive_spans": spans or [],
        "yes_no": yes_no,
        "free_form_answer": free_form,
        "evidence": evidence or [],
        "highlighted_evidence": highlighted or [],
    }


def make_question(qid, question, answers, worker_ids=None):
    return {
        "question": question,
        "question_id": qid,
        "nlp_background": "five",
        "topic_background": "unfamiliar",
        "paper_read": "no",
        "search_query": "",
        "question_writer": "writer-1",
        "answers": {
            "answer": answers,
            "annotation_id": [f"{qid}-a{i}" for i in range(len(answers))],
            "worker_id": worker_ids or [f"w{i}" for i in range(len(answers))],
        },
    }


def hf_layout(rows):
    """List of dicts -> dict of parallel lists (how HF returns Sequence(dict))."""
    keys = dict.fromkeys(k for r in rows for k in r)  # union, first-seen order
    return {k: [r.get(k) for r in rows] for k in keys}


PARA_1 = "We use  a BiLSTM encoder.\n"  # irregular whitespace must survive verbatim
PARA_2 = "Results are in Table 2."


def make_paper(paper_id="p1", questions=None, **overrides):
    paper = {
        "id": paper_id,
        "title": "A Paper",
        "abstract": "An abstract.",
        "full_text": {
            # Duplicate and missing section names must both be preserved.
            "section_name": ["Introduction", "Method", "Method", None],
            "paragraphs": [[PARA_1], [PARA_2], ["Second method section."], ["Orphan."]],
        },
        "qas": hf_layout(questions if questions is not None else default_questions()),
        "figures_and_tables": {"caption": ["Table 2: Results."], "file": ["2-Table2-1.png"]},
    }
    paper.update(overrides)
    return paper


def default_questions():
    return [
        make_question(
            "q1",
            "Which encoder is used?",
            [
                make_answer(spans=["BiLSTM encoder"], evidence=[PARA_1], highlighted=["BiLSTM"]),
                make_answer(free_form="A BiLSTM", evidence=[PARA_1]),
                make_answer(unanswerable=True),
            ],
        ),
        make_question(
            "q2",
            "Do they report results?",
            [make_answer(yes_no=True, evidence=["FLOAT SELECTED: Table 2: Results."])],
        ),
    ]


# ---------------------------------------------------------------------------
# Answer type derivation
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "kwargs, expected_type, expected_text",
    [
        (dict(unanswerable=True, extractive_spans=[], free_form_answer=None, yes_no=None),
         "unanswerable", "Unanswerable"),
        (dict(unanswerable=False, extractive_spans=["a", "b"], free_form_answer=None, yes_no=None),
         "extractive", "a, b"),
        (dict(unanswerable=False, extractive_spans=[], free_form_answer="free", yes_no=None),
         "abstractive", "free"),
        (dict(unanswerable=False, extractive_spans=[], free_form_answer=None, yes_no=True),
         "yes_no", "Yes"),
        (dict(unanswerable=False, extractive_spans=[], free_form_answer=None, yes_no=False),
         "yes_no", "No"),
    ],
)
def test_derive_answer_type_each_type(kwargs, expected_type, expected_text):
    answer_type, text, issues = derive_answer_type(**kwargs)
    assert (answer_type, text, issues) == (expected_type, expected_text, [])


def test_yes_no_false_is_not_treated_as_missing():
    """`False` is a valid "No" answer and must not be confused with a missing value."""
    answer, issues = convert_annotation({"answer": make_answer(yes_no=False)})
    assert answer.answer_type == "yes_no" and answer.yes_no is False and answer.answer_text == "No"


def test_precedence_follows_official_evaluator_and_conflict_is_recorded():
    answer_type, _, issues = derive_answer_type(
        unanswerable=False, extractive_spans=["span"], free_form_answer="free", yes_no=True
    )
    assert answer_type == "extractive"
    assert "multiple_answer_fields_populated" in issues


def test_annotation_without_answer_is_kept_not_made_wrong():
    answer, issues = convert_annotation({"answer": make_answer(), "annotation_id": "x"})
    assert answer.answer_type is None and answer.answer_text is None
    assert answer.yes_no is None and not answer.unanswerable  # not turned into "No"/"Unanswerable"
    assert "annotation_without_answer" in issues


# ---------------------------------------------------------------------------
# Missing values
# ---------------------------------------------------------------------------
def test_empty_and_whitespace_strings_become_none():
    answer, _ = convert_annotation(
        {"answer": make_answer(spans=["s"], free_form="   "), "annotation_id": "", "worker_id": None}
    )
    assert answer.free_form_answer is None
    assert answer.annotation_id is None and answer.worker_id is None


def test_missing_title_abstract_full_text_are_none_and_counted():
    report = ConversionReport()
    paper, records = convert_paper(
        make_paper(title="", abstract=None, full_text=None), "train", report
    )
    assert paper.title is None and paper.abstract is None and paper.full_text is None
    assert {"title_missing", "abstract_missing", "full_text_missing"} <= set(report.issue_counts)
    assert records and "title_missing" in records[0].metadata["data_quality_issues"]


def test_none_items_in_lists_are_removed_and_counted():
    answer, issues = convert_annotation(
        {"answer": make_answer(spans=["s"], evidence=["e1", None, "e2"])}
    )
    assert answer.evidence == ["e1", "e2"]
    assert "evidence_none_item_removed" in issues


def test_missing_unanswerable_flag_is_recorded():
    raw = make_answer(spans=["s"])
    raw["unanswerable"] = None
    answer, issues = convert_annotation({"answer": raw})
    assert answer.unanswerable is False and "unanswerable_flag_missing" in issues


def test_question_without_answers_is_kept_and_flagged():
    report = ConversionReport()
    _, records = convert_paper(
        make_paper(questions=[make_question("q9", "Q?", [])]), "train", report
    )
    assert len(records) == 1 and records[0].answers == []
    assert "question_without_answers" in records[0].metadata["data_quality_issues"]


def test_missing_value_stats_counts_none_empty_and_lists():
    items = [{"a": None, "b": []}, {"a": "  ", "b": ["x"]}, {"a": "ok", "b": []}]
    stats = missing_value_stats(items, {"a": lambda i: i["a"], "b": lambda i: i["b"]})
    assert stats["a"] == {"missing": 2, "total": 3, "missing_pct": 66.67}
    assert stats["b"]["missing"] == 2


# ---------------------------------------------------------------------------
# Preservation of annotations and text
# ---------------------------------------------------------------------------
def test_all_answers_and_evidence_preserved_verbatim():
    papers, records, report = convert_split([make_paper()], "validation")
    q1 = next(r for r in records if r.question_id == "q1")
    assert len(q1.answers) == 3
    assert [a.answer_type for a in q1.answers] == ["extractive", "abstractive", "unanswerable"]
    assert q1.answers[0].evidence == [PARA_1]  # exact string, whitespace included
    assert q1.answers[0].highlighted_evidence == ["BiLSTM"]
    assert [a.annotation_id for a in q1.answers] == ["q1-a0", "q1-a1", "q1-a2"]
    assert q1.sample_id == "q1" and q1.split == "validation"
    assert q1.metadata["nlp_background"] == "five"
    assert q1.metadata["search_query"] is None  # empty string -> None
    assert report.answers_converted == 4


def test_full_text_keeps_duplicate_and_missing_section_names_in_order():
    paper, _ = convert_paper(make_paper(), "train", ConversionReport())
    assert [s.section_name for s in paper.full_text] == ["Introduction", "Method", "Method", None]
    assert paper.full_text[0].paragraphs == [PARA_1]
    assert paper.figures_and_tables[0].caption == "Table 2: Results."


def test_hf_and_json_layouts_give_identical_records():
    hf_paper = make_paper()
    json_paper = copy.deepcopy(hf_paper)
    json_paper["full_text"] = struct_to_rows(hf_paper["full_text"], "full_text")
    json_paper["figures_and_tables"] = struct_to_rows(hf_paper["figures_and_tables"], "f")
    json_paper["qas"] = [
        {**q, "answers": struct_to_rows(q["answers"], "answers")}
        for q in struct_to_rows(hf_paper["qas"], "qas")
    ]
    a = convert_split([hf_paper], "train")
    b = convert_split([json_paper], "train")
    assert [p.model_dump() for p in a[0]] == [p.model_dump() for p in b[0]]
    assert [r.model_dump() for r in a[1]] == [r.model_dump() for r in b[1]]


def test_attach_full_text_and_jsonl_roundtrip():
    papers, records, _ = convert_split([make_paper()], "train")
    full = attach_full_text(records, papers)
    assert full[0].full_text == papers[0].full_text and records[0].full_text is None
    line = json.dumps(records[0].model_dump(mode="json", exclude={"full_text", "figures_and_tables"}))
    assert QasperRecord.model_validate_json(line) == records[0]


def test_answers_to_rows_one_row_per_annotation():
    _, records, _ = convert_split([make_paper()], "train")
    rows = answers_to_rows(records)
    assert len(rows) == 4
    assert rows[0]["extractive_spans"] == ["BiLSTM encoder"] and rows[0]["num_annotations"] == 3


# ---------------------------------------------------------------------------
# Malformed records
# ---------------------------------------------------------------------------
def test_paper_without_id_is_skipped_and_reported():
    papers, records, report = convert_split([make_paper(paper_id=None), make_paper("p2")], "train")
    assert [p.paper_id for p in papers] == ["p2"]
    assert len(report.skipped_papers) == 1 and "no 'id'" in report.skipped_papers[0]["reason"]


def test_unequal_parallel_lists_are_malformed_not_truncated():
    with pytest.raises(MalformedRecordError, match="unequal length"):
        struct_to_rows({"a": [1, 2], "b": [1]}, "x")
    bad = make_paper(full_text={"section_name": ["A", "B"], "paragraphs": [["x"]]})
    papers, _, report = convert_split([bad], "train")
    assert papers == [] and report.skipped_papers


def test_bad_question_is_skipped_but_rest_of_paper_kept():
    questions = default_questions()
    questions.append(make_question(None, "No id?", [make_answer(yes_no=True)]))
    questions.append(make_question("q4", "   ", [make_answer(yes_no=True)]))
    questions.append(make_question("q1", "Duplicate id", [make_answer(yes_no=True)]))
    papers, records, report = convert_split([make_paper(questions=questions)], "train")
    assert [r.question_id for r in records] == ["q1", "q2"]
    assert papers[0].question_ids == ["q1", "q2"]
    reasons = [s["reason"] for s in report.skipped_questions]
    assert len(reasons) == 3
    assert any("question_id" in r for r in reasons)
    assert any("text is missing" in r for r in reasons)
    assert any("duplicate" in r for r in reasons)


def test_wrong_types_are_malformed():
    with pytest.raises(MalformedRecordError):
        convert_annotation({"answer": make_answer(yes_no="yes")})
    with pytest.raises(MalformedRecordError):
        convert_annotation({"answer": make_answer(spans="not a list")})
    with pytest.raises(MalformedRecordError):
        convert_annotation({"no_answer_key": {}})


def test_unknown_fields_are_reported_and_question_fields_preserved():
    questions = default_questions()
    questions[0]["new_field"] = "kept"
    paper = make_paper(questions=questions, extra_paper_field=1)
    _, records, report = convert_split([paper], "train")
    assert {"paper.extra_paper_field", "question.new_field"} <= report.unmapped_fields
    assert records[0].metadata["unmapped_raw_fields"] == {"new_field": "kept"}


def test_find_unmapped_fields():
    tree = {"id": None, "qas": {"question": None, "answers": {"answer": {"yes_no": None, "new": None}}}}
    assert find_unmapped_fields(tree) == ["qas.answers.answer.new"]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def test_summary_counts():
    papers, records, report = convert_split([make_paper("p1"), make_paper("p2", questions=[])], "train")
    summary = summarize_qasper(
        {"train": papers}, {"train": records}, {"train": report.to_dict()}, {"train": 10}, {"mode": "test"}
    )
    assert summary["num_papers"] == 2 and summary["total_records"] == 2
    assert summary["num_answer_annotations"] == 4
    dist = summary["overall"]["answer_type_distribution"]
    assert {k: v["count"] for k, v in dist.items()} == {
        "extractive": 1, "abstractive": 1, "yes_no": 1, "unanswerable": 1
    }
    assert summary["split_sizes"]["train"]["raw_papers"] == 10
    ev = summary["overall"]["evidence"]
    assert ev["evidence_items"] == 3
    assert ev["figure_or_table_evidence (FLOAT SELECTED)"] == 1
    assert ev["paragraph_evidence_found_verbatim_in_full_text"] == 2
    assert summary["overall"]["answer_type_agreement"]["questions_annotators_differ_in_type"] == 1
    paper_missing = summary["overall"]["missing_values"]["paper_level"]
    assert paper_missing["questions"]["missing"] == 1  # p2 has no questions


# ---------------------------------------------------------------------------
# Loader + pipeline integration (tiny synthetic DatasetDict in tmp_path; no network)
# ---------------------------------------------------------------------------
def _save_tiny_snapshot(raw_dir, n_train=30):
    datasets = pytest.importorskip("datasets")
    from src.data.qasper_loader import MANIFEST_FILENAME, snapshot_dir

    def rows(prefix, n):
        out = []
        for i in range(n):
            qs = [make_question(f"{prefix}q{i}", f"Question {i}?", [make_answer(spans=["x"], evidence=[PARA_1])])]
            out.append(make_paper(f"{prefix}p{i}", questions=qs))
        return out

    dd = datasets.DatasetDict(
        {"train": datasets.Dataset.from_list(rows("t", n_train)),
         "validation": datasets.Dataset.from_list(rows("v", 5))}
    )
    target = snapshot_dir(raw_dir)
    dd.save_to_disk(str(target))
    (target / MANIFEST_FILENAME).write_text(json.dumps({"hf_dataset_id": "test", "hf_revision": None}))
    return dd


def test_download_refuses_to_overwrite_existing_snapshot(tmp_path):
    from src.data.qasper_loader import QasperSnapshotError, download_qasper, snapshot_dir

    snapshot_dir(tmp_path).mkdir(parents=True)
    with pytest.raises(QasperSnapshotError, match="never overwritten"):
        download_qasper(tmp_path)  # raises before any network access


def test_pilot_selection_is_reproducible_and_sized():
    from src.data.qasper_loader import select_pilot_indices

    a = select_pilot_indices(888, 20, seed=42)
    assert a == select_pilot_indices(888, 20, seed=42) and len(a) == 20 and a == sorted(a)
    assert select_pilot_indices(5, 20, seed=42) == list(range(5))


def test_qasper_loader_reads_snapshot(tmp_config):
    from src.data_loader import get_loader

    loader = get_loader("qasper", tmp_config)
    _save_tiny_snapshot(loader.raw_dir)
    loader.split = "validation"
    records = loader.load()
    assert len(records) == 5 and all(r.split == "validation" for r in records)
    assert records[0].full_text is not None  # full text attached for experiments


def test_qasper_loader_without_snapshot_raises(tmp_config):
    from src.data_loader import DatasetNotAvailableError, get_loader

    loader = get_loader("qasper", tmp_config)
    loader.raw_dir.mkdir(parents=True)
    (loader.raw_dir / "something.json").write_text("{}")
    with pytest.raises(DatasetNotAvailableError, match="qasper_pipeline download"):
        loader.load()


def test_pipeline_pilot_writes_processed_files_not_raw(tmp_config):
    from src.config import get_dataset_config
    from src.data.qasper_pipeline import reports_dir, run_preprocess

    ds = get_dataset_config(tmp_config, "qasper")
    _save_tiny_snapshot(ds["raw_dir"])
    tmp_config["datasets"]["qasper"]["hf_revision"] = None
    raw_before = sorted(p.name for p in ds["raw_dir"].rglob("*"))

    summary = run_preprocess(tmp_config, pilot=True, examples_per_split=20)
    assert summary["split_sizes"]["train"] == {
        "raw_papers": 30, "selected_papers": 20, "processed_papers": 20,
        "processed_questions": 20, "answer_annotations": 20,
    }
    assert summary["split_sizes"]["validation"]["selected_papers"] == 5
    out = ds["processed_dir"] / "pilot"
    lines = (out / "qasper_train_questions.jsonl").read_text().splitlines()
    assert len(lines) == 20 and "full_text" not in json.loads(lines[0])
    assert (out / "qasper_train_answers.csv").exists()
    assert (reports_dir(tmp_config) / "pilot" / "qasper_summary.md").exists()
    assert sorted(p.name for p in ds["raw_dir"].rglob("*")) == raw_before  # raw untouched
