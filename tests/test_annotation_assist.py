"""Milestone 7M: AI annotation assistant: batching, blinding, proposal / review formats, immutability.

No network, no model call. A synthetic 180-item run folder is built under ``tmp_path``; the real pilot export
is used read-only when present.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.experiments.hybrid import annotation_assist as aa
from src.experiments.hybrid.annotation_schema import Annotation, reject_model_annotations

REAL_RUN = Path("results/experiments/hybrid/real/hybrid_real_pilot_20261215T234144Z_61163c")
NOW = datetime(2026, 12, 16, 9, 0, tzinfo=timezone.utc)
SRC = Path(aa.__file__)


# ------------------------------------------------------------------------------------------------ fixtures
def _row(i, task):
    ctx = f"passage 1: The bridge in town {i} opened in 1990 and is 300 metres long."
    resp = f"The bridge in town {i} opened in 1990. It is 500 metres long."
    sd = {"name": f"Cafe {i}", "city": "Town"} if task == "Data2txt" else None
    return {"annotation_item_id": f"req_{hashlib.sha256(f'{task}{i}'.encode()).hexdigest()[:24]}",
            "task_type": task, "question": f"tell me about bridge {i}" if task == "QA" else None,
            "instruction_prompt": f"Answer using only the context.\n{ctx}", "context_text": ctx,
            "structured_data": sd, "response_text": resp,
            "response_sha256": hashlib.sha256(resp.encode()).hexdigest(), "guidelines_version": "hybrid-annotation-v1"}


@pytest.fixture
def run(tmp_path):
    d = tmp_path / "hybrid_real_pilot_TEST_aaaaaa"
    d.mkdir()
    rows = [_row(i, t) for t in aa.TASKS for i in range(60)]
    data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    (d / "annotation_export.jsonl").write_bytes(data)
    (d / "file_hashes.json").write_text(json.dumps({"annotation_export.jsonl": hashlib.sha256(data).hexdigest()}))
    (d / "integrity_audit.json").write_text(json.dumps(
        {"all_passed": True, "checks": [{"check": "annotation_export_is_blind", "ok": True}]}))
    return d


def first_item(run):
    manifest, _, items = aa.build_plan(run)
    return manifest, items, aa.batch_items(manifest, items, "batch_01")[0]


def proposal(item, **kw):
    r = item["response_text"]
    s = r.index("500 metres long")
    base = {"annotation_id": item["annotation_id"], "batch_id": "batch_01", "response_sha256": item["response_sha256"],
            "model_provider": "anthropic", "model_name": "claude-test", "created_at": NOW.isoformat(),
            "decision": "hallucinated", "confidence": 3, "rationale": "Length conflicts with the context.",
            "spans": [{"start": s, "end": s + len("500 metres long"), "text": "500 metres long",
                       "category": "contradicts_context", "context_evidence": "is 300 metres long",
                       "context_evidence_location": "passage 1"}],
            "supported_spans": [{"start": 0, "end": r.index("."), "text": r[:r.index(".")],
                                 "context_evidence": "opened in 1990", "context_evidence_location": "passage 1"}],
            "is_synthetic": True}
    base.update(kw)
    return base


def ann(item, decision="not_hallucinated", spans=None, annotator="h1", **kw):
    return {"request_id": item["annotation_id"], "response_sha256": item["response_sha256"], "annotator_id": annotator,
            "annotator_type": "human", "guidelines_version": "hybrid-annotation-v1", "annotated_at": NOW.isoformat(),
            "decision": decision, "spans": spans if spans is not None else [], "is_synthetic": True, **kw}


def rec(item, role="primary", **kw):
    return {"annotation_id": item["annotation_id"], "role": role, "saved_at": NOW.isoformat(),
            "annotation": ann(item, annotator="h1" if role == "primary" else "h2", **kw)}


def ws_for(run, tmp_path):
    out = tmp_path / "ann"
    aa.main(["plan", "--run-dir", str(run), "--out-dir", str(out)])
    return aa.AnnotationWorkspace(run, out)


def contradiction_spans(item):
    return [{k: v for k, v in proposal(item)["spans"][0].items()}]


# ------------------------------------------------------------------------------------------------ export + batches
def test_180_items_become_nine_balanced_batches_of_twenty(run):
    manifest, id_map, items = aa.build_plan(run)
    ids = [i for b in manifest["batches"] for i in b["annotation_ids"]]
    assert len(manifest["batches"]) == 9 and all(len(b["annotation_ids"]) == 20 for b in manifest["batches"])
    assert len(ids) == len(set(ids)) == 180 and set(ids) == set(items)
    for b in manifest["batches"]:
        assert sum(b["task_counts"].values()) == 20 and set(b["task_counts"].values()) <= {6, 7}
    assert len(id_map) == 180 and {m["annotation_id"] for m in id_map} == set(items)


def test_plan_is_deterministic_and_independent_of_row_order(run):
    m1, _, _ = aa.build_plan(run)
    rows = [json.loads(x) for x in (run / "annotation_export.jsonl").read_text().splitlines()]
    assert aa.plan_batches(rows) == aa.plan_batches(list(reversed(rows))) == [b["annotation_ids"] for b in m1["batches"]]
    assert aa.build_plan(run)[0] == m1


def test_annotation_ids_are_stable_and_anonymised(run):
    _, id_map, items = aa.build_plan(run)
    for m in id_map:
        assert m["annotation_id"] == aa.annotation_id(m["request_id"]) and m["annotation_id"].startswith("ann_")
    text = json.dumps(list(items.values()))
    assert not any(m["request_id"] in text for m in id_map)                 # no pipeline id reaches annotators


def test_blind_items_contain_only_the_generator_input_and_response(run):
    _, _, items = aa.build_plan(run)
    for it in items.values():
        assert tuple(it) == aa.BLIND_FIELDS and not (aa.FORBIDDEN_KEYS & set(it))


@pytest.mark.parametrize("tamper, match", [
    (lambda d: (d / "annotation_export.jsonl").write_text("x\n"), "file_hashes"),
    (lambda d: (d / "integrity_audit.json").write_text(json.dumps({"all_passed": False, "checks": []})), "audit"),
])
def test_export_must_match_its_recorded_hash_and_audit(run, tamper, match):
    tamper(run)
    with pytest.raises(aa.AssistError, match=match):
        aa.load_export(run)


def test_extra_export_fields_are_refused_as_possible_leakage(run):
    rows = [json.loads(x) for x in (run / "annotation_export.jsonl").read_text().splitlines()]
    rows[0]["hallucination_labels"] = ["leak"]
    data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    (run / "annotation_export.jsonl").write_bytes(data)
    (run / "file_hashes.json").write_text(json.dumps({"annotation_export.jsonl": hashlib.sha256(data).hexdigest()}))
    with pytest.raises(aa.AssistError, match="unexpected export fields"):
        aa.load_export(run)


def test_plan_and_prepare_never_modify_the_export_and_never_overwrite(run, tmp_path):
    before = (run / "annotation_export.jsonl").read_bytes()
    out = tmp_path / "ann"
    assert aa.main(["plan", "--run-dir", str(run), "--out-dir", str(out)]) == 0
    assert aa.main(["prepare-batch", "--run-dir", str(run), "--out-dir", str(out), "--batch", "batch_01"]) == 0
    assert (run / "annotation_export.jsonl").read_bytes() == before
    assert len((out / "batches" / "batch_01_input.jsonl").read_text().splitlines()) == 20
    with pytest.raises(aa.AssistError, match="never overwritten"):
        aa.main(["plan", "--run-dir", str(run), "--out-dir", str(out)])
    with pytest.raises(aa.AssistError, match="never overwritten"):
        aa.main(["prepare-batch", "--run-dir", str(run), "--out-dir", str(out), "--batch", "batch_01"])


def test_dry_run_writes_nothing(run, tmp_path, capsys):
    out = tmp_path / "ann"
    assert aa.main(["dry-run", "--run-dir", str(run), "--out-dir", str(out)]) == 0
    res = json.loads(capsys.readouterr().out)
    assert res["n_items"] == 180 and len(res["batches"]) == 9 and res["all_ids_assigned_once"]
    assert res["second_annotator_sample"] == {"Data2txt": 18, "QA": 18, "Summary": 18, "total": 54}
    assert not out.exists()


def test_a_changed_manifest_is_refused(run, tmp_path):
    out = tmp_path / "ann"
    aa.main(["plan", "--run-dir", str(run), "--out-dir", str(out)])
    m = json.loads((out / "batch_manifest.json").read_text())
    m["batches"][0]["annotation_ids"].reverse()
    (out / "batch_manifest.json").write_text(json.dumps(m))
    with pytest.raises(aa.AssistError, match="not reproduced"):
        aa.main(["prepare-batch", "--run-dir", str(run), "--out-dir", str(out), "--batch", "batch_01"])


@pytest.mark.skipif(not REAL_RUN.exists(), reason="real pilot run not present")
def test_real_pilot_export_plans_into_nine_batches_without_leakage():
    manifest, id_map, items = aa.build_plan(REAL_RUN)
    assert manifest["n_items"] == 180 and len(manifest["batches"]) == 9
    assert all(len(b["annotation_ids"]) == 20 and set(b["task_counts"].values()) <= {6, 7}
               for b in manifest["batches"])
    text = json.dumps(list(items.values()), ensure_ascii=False)
    assert not any(m["request_id"] in text for m in id_map)
    assert "gpt-6.2" not in text.lower()                                     # no model identity in what is shown


# ------------------------------------------------------------------------------------------------ proposals
def test_a_valid_proposal_passes_with_exact_spans_and_verbatim_evidence(run):
    _, _, it = first_item(run)
    p = aa.validate_proposal(proposal(it), it, "batch_01")
    assert p.annotation_method == "ai_assisted_proposal" and p.is_ground_truth is False
    assert p.base_schema_version == "hybrid-annotation-v1" and p.guidelines_version == "hybrid-annotation-v1"


@pytest.mark.parametrize("change, match", [
    (lambda p: p["spans"][0].update(text="600 metres long"), "does not match the response"),
    (lambda p: p["spans"][0].update(context_evidence="is 999 metres long"), "not verbatim"),
    (lambda p: p["supported_spans"][0].update(context_evidence="invented support"), "not verbatim"),
    (lambda p: p["supported_spans"][0].update(start=p["spans"][0]["start"], end=p["spans"][0]["end"],
                                              text=p["spans"][0]["text"]), "overlap"),
    (lambda p: p.update(batch_id="batch_02"), "batch_id"),
    (lambda p: p.update(response_sha256="0" * 64), "do not match the item"),
])
def test_proposal_content_errors_are_rejected(run, change, match):
    _, _, it = first_item(run)
    raw = proposal(it)
    change(raw)
    with pytest.raises(aa.AssistError, match=match):
        aa.validate_proposal(raw, it, "batch_01")


@pytest.mark.parametrize("change", [
    lambda p: p.update(spans=[]),                                             # hallucinated without spans
    lambda p: p.update(decision="not_hallucinated"),                          # spans without hallucinated
    lambda p: p["spans"][0].update(context_evidence=None),                    # 7D: a contradiction cites evidence
    lambda p: p["spans"][0].update(category="supported"),                     # not a 7D category
    lambda p: p.update(is_ground_truth=True),
    lambda p: p.update(annotation_method="human"),
    lambda p: p.update(created_at="2026-12-16T09:00:00"),                     # naive timestamp
    lambda p: p.update(confidence=None),
    lambda p: p.update(extra_field=1),
    lambda p: p.update(annotation_id="req_abc"),                              # pipeline ids are not accepted
])
def test_proposal_schema_errors_are_rejected(run, change):
    _, _, it = first_item(run)
    raw = proposal(it)
    change(raw)
    with pytest.raises(aa.AssistError, match="invalid proposal"):
        aa.validate_proposal(raw, it, "batch_01")


def test_a_proposal_can_never_be_read_as_a_human_annotation(run):
    _, _, it = first_item(run)
    raw = proposal(it)
    with pytest.raises(ValueError):
        Annotation(**raw)
    with pytest.raises(ValueError):
        Annotation(**{**ann(it), "annotator_type": "ai_assisted_proposal"})
    with pytest.raises(ValueError):
        reject_model_annotations({"annotator_type": "llm"})


def test_proposals_are_append_only_and_immutable(run, tmp_path):
    _, _, it = first_item(run)
    p = aa.validate_proposal(proposal(it), it, "batch_01")
    path = tmp_path / "ai_proposals" / "batch_01.jsonl"
    assert aa.append_proposals(path, [p]) == 1
    before = path.read_bytes()
    with pytest.raises(aa.AssistError, match="immutable"):
        aa.append_proposals(path, [p.model_copy(update={"decision": aa.Decision.NOT_HALLUCINATED, "spans": []})])
    assert path.read_bytes() == before


# ------------------------------------------------------------------------------------------------ protocol v2
LATER = datetime(2026, 12, 16, 9, 5, tzinfo=timezone.utc)


def test_second_annotator_sample_is_54_seeded_and_task_stratified(run, tmp_path):
    ws = ws_for(run, tmp_path)
    assert len(ws.sample) == 54 and 45 <= len(ws.sample) <= 60
    assert {t: sum(ws.items[i]["task_type"] == t for i in ws.sample) for t in aa.TASKS} == {t: 18 for t in aa.TASKS}
    assert ws.sample == aa.AnnotationWorkspace(run, tmp_path / "ann").sample           # deterministic
    doc = json.loads(ws.write_protocol().read_text())
    assert doc["second_annotator_sample"] == ws.sample and doc["protocol_version"] == "m7m-protocol-v2"
    with pytest.raises(aa.AssistError, match="never overwritten"):
        ws.write_protocol()


def test_blind_inputs_for_both_humans_contain_no_proposal_or_label(run, tmp_path):
    ws = ws_for(run, tmp_path)
    _, _, it = first_item(run)
    ws.add_proposals([proposal(it)])
    prim = [json.loads(x) for x in ws.write_primary_input("batch_01").read_text().splitlines()]
    sec = [json.loads(x) for x in ws.write_secondary_input().read_text().splitlines()]
    assert len(prim) == 20 and len(sec) == 54
    for row in prim + sec:
        assert sorted(row) == sorted(aa.BLIND_FIELDS)        # no decision, span, rationale or label field


def test_proposals_are_sealed_until_the_primary_record_is_locked(run, tmp_path):
    ws = ws_for(run, tmp_path)
    _, _, it = first_item(run)
    assert ws.add_proposals([proposal(it)]) == 1
    assert ws.reveal("batch_01", now=LATER) == {"revealed": 0, "still_sealed_no_primary_lock": 20}
    assert ws.p("reveals", "batch_01_revealed.jsonl").read_text() == ""             # nothing shown
    ws.save_human("primary", [rec(it)], now=NOW)
    assert ws.reveal("batch_01", now=LATER)["revealed"] == 1
    (log,) = aa._jsonl(ws.p("reveals", "reveal_log.jsonl"))
    assert log["revealed_at"] > log["primary_locked_at"]
    (cmp,) = aa._jsonl(ws.p("comparisons", "ai_vs_primary.jsonl"))
    assert cmp["decision_match"] is False and cmp["ai_decision"] == "hallucinated"
    assert ws.reveal("batch_01", now=LATER)["revealed"] == 0                         # each item revealed once


def test_reveal_cannot_precede_the_lock(run, tmp_path):
    ws = ws_for(run, tmp_path)
    _, _, it = first_item(run)
    ws.add_proposals([proposal(it)])
    ws.save_human("primary", [rec(it)], now=LATER)
    with pytest.raises(aa.AssistError, match="after the primary lock"):
        ws.reveal("batch_01", now=NOW)


def test_locked_human_records_are_never_replaced_and_edits_are_detected(run, tmp_path):
    ws = ws_for(run, tmp_path)
    _, _, it = first_item(run)
    ws.save_human("primary", [rec(it)], now=NOW)
    with pytest.raises(aa.AssistError, match="never replaced"):
        ws.save_human("primary", [rec(it, decision="hallucinated", spans=contradiction_spans(it))], now=NOW)
    path = ws.p("human", "primary.jsonl")
    path.write_text(path.read_text().replace("not_hallucinated", "not_assessable"))     # tamper on disk
    with pytest.raises(aa.AssistError, match="record changed"):
        ws.verify_locks()
    with pytest.raises(aa.AssistError, match="record changed"):
        ws.reveal("batch_01", now=LATER)


@pytest.mark.parametrize("change, match", [
    (lambda r: r.update(saw_ai_proposal=True), "invalid human record"),
    (lambda r: r.update(saw_other_human_labels=True), "invalid human record"),
    (lambda r: r["annotation"].update(annotator_type="llm"), "invalid human record"),
    (lambda r: r["annotation"].update(request_id="req_0123456789abcdef01234567"), "invalid human record"),
    (lambda r: r.update(saved_at="2026-12-16T09:00:00"), "invalid human record"),
    (lambda r: r["annotation"].update(response_sha256="0" * 64), "does not match the item"),
    (lambda r: r["annotation"].update(decision="hallucinated", spans=[{"start": 0, "end": 3, "text": "xyz",
                                                                       "category": "unsupported"}]), "span"),
])
def test_invalid_human_records_are_refused(run, tmp_path, change, match):
    ws = ws_for(run, tmp_path)
    _, _, it = first_item(run)
    raw = rec(it)
    change(raw)
    with pytest.raises(aa.AssistError, match=match):
        ws.save_human("primary", [raw], now=NOW)
    assert not ws.p("human", "primary.jsonl").exists()


def test_second_annotator_rules(run, tmp_path):
    ws = ws_for(run, tmp_path)
    inside = ws.items[ws.sample[0]]
    outside = next(ws.items[i] for i in ws.items if i not in ws.sample)
    with pytest.raises(aa.AssistError, match="not in the second-annotator sample"):
        ws.save_human("secondary", [rec(outside, "secondary")], now=NOW)
    ws.save_human("primary", [rec(inside)], now=NOW)
    same_person = rec(inside, "secondary")
    same_person["annotation"]["annotator_id"] = "h1"
    with pytest.raises(aa.AssistError, match="different person"):
        ws.save_human("secondary", [same_person], now=NOW)
    assert ws.save_human("secondary", [rec(inside, "secondary")], now=NOW) == 1


def test_a_revealed_item_can_no_longer_get_a_blind_second_annotation(run, tmp_path):
    ws = ws_for(run, tmp_path)
    it = ws.items[ws.sample[0]]
    ws.add_proposals([proposal(it, batch_id=ws.batch_of[it["annotation_id"]])])
    ws.save_human("primary", [rec(it)], now=NOW)
    ws.reveal(ws.batch_of[it["annotation_id"]], now=LATER)
    with pytest.raises(aa.AssistError, match="impossible"):
        ws.save_human("secondary", [rec(it, "secondary")], now=LATER)


def _complete_humans(ws, disagree_first=True):
    prim, sec = [], []
    for k, i in enumerate(ws.sample):
        it = ws.items[i]
        prim.append(rec(it))
        if disagree_first and k == 0:
            sec.append(rec(it, "secondary", decision="hallucinated", spans=contradiction_spans(it)))
        else:
            sec.append(rec(it, "secondary"))
    ws.save_human("primary", prim, now=NOW)
    ws.save_human("secondary", sec, now=NOW)


def test_agreement_uses_only_the_two_human_sets_and_precedes_adjudication(run, tmp_path):
    ws = ws_for(run, tmp_path)
    with pytest.raises(aa.AssistError, match="lack a primary or secondary"):
        ws.compute_agreement(now=LATER)
    for i in ws.sample:                                       # AI proposals exist but must not matter
        ws.add_proposals([proposal(ws.items[i], batch_id=ws.batch_of[i])])
    _complete_humans(ws)
    res = ws.compute_agreement(now=LATER)
    assert res["n_items"] == 54 and res["decision_percent_agreement"] == pytest.approx(53 / 54)
    assert res["primary_annotator"] == ["h1"] and res["secondary_annotator"] == ["h2"]
    assert "no AI proposal" in res["sources"]
    with pytest.raises(aa.AssistError, match="never overwritten"):
        ws.compute_agreement(now=LATER)                       # computed once, from the originals


def test_adjudication_is_separate_and_originals_are_preserved(run, tmp_path):
    ws = ws_for(run, tmp_path)
    _complete_humans(ws)
    first = ws.items[ws.sample[0]]
    prim, sec = ws._records("primary"), ws._records("secondary")
    aid = first["annotation_id"]
    adj = {"annotation_id": aid, "primary_record_sha256": aa.record_sha256(prim[aid]),
           "secondary_record_sha256": aa.record_sha256(sec[aid]), "adjudicated_at": LATER.isoformat(),
           "reason": "length conflicts with passage 1",
           "annotation": ann(first, decision="hallucinated", spans=contradiction_spans(first), annotator="adj1")}
    with pytest.raises(aa.AssistError, match="agreement .*first"):
        ws.adjudicate([adj])                                  # agreement must come first
    ws.compute_agreement(now=LATER)
    before = {f: ws.p("human", f).read_bytes() for f in ("primary.jsonl", "secondary.jsonl", "locks.jsonl")}
    assert ws.adjudicate([adj]) == 1
    assert {f: ws.p("human", f).read_bytes() for f in before} == before            # originals untouched
    with pytest.raises(aa.AssistError, match="adjudication has started"):
        aa.AnnotationWorkspace(ws.run_dir, ws.out).compute_agreement(now=LATER)
    lab = ws.final_labels()[aid]
    assert lab["original"]["status"] == "unresolved" and lab["final"]["status"] == "adjudicated"
    assert lab["final"]["decision"] == "hallucinated" and lab["final"]["adjudicator_id"] == "adj1"
    other = ws.final_labels()[ws.sample[1]]
    assert other["final"]["status"] == "agreed" and other["final"] == other["original"]
    with pytest.raises(aa.AssistError, match="already adjudicated"):
        ws.adjudicate([adj])
    bad = {**adj, "annotation_id": ws.sample[1], "primary_record_sha256": "0" * 64,
           "annotation": ann(ws.items[ws.sample[1]], annotator="adj1")}
    with pytest.raises(aa.AssistError, match="primary_record_sha256"):
        ws.adjudicate([bad])


def test_adjudication_may_cite_only_a_revealed_unchanged_proposal(run, tmp_path):
    ws = ws_for(run, tmp_path)
    it = ws.items[ws.sample[0]]
    b = ws.batch_of[it["annotation_id"]]
    p = aa.validate_proposal(proposal(it, batch_id=b), it, b)
    ws.add_proposals([proposal(it, batch_id=b)])
    _complete_humans(ws, disagree_first=False)
    ws.compute_agreement(now=LATER)
    aid = it["annotation_id"]
    adj = {"annotation_id": aid, "primary_record_sha256": aa.record_sha256(ws._records("primary")[aid]),
           "secondary_record_sha256": aa.record_sha256(ws._records("secondary")[aid]),
           "ai_proposal_sha256": aa.proposal_sha256(p), "adjudicated_at": LATER.isoformat(), "reason": "AI check",
           "annotation": ann(it, annotator="adj1")}
    with pytest.raises(aa.AssistError, match="revealed, unchanged proposal"):
        ws.adjudicate([adj])                                  # not revealed yet
    ws.reveal(b, now=LATER)
    assert ws.adjudicate([adj]) == 1
    assert ws.final_labels()[aid]["adjudication_consulted_ai"] is True


def test_final_labels_never_use_ai_proposals(run, tmp_path):
    ws = ws_for(run, tmp_path)
    _, _, it = first_item(run)
    ws.add_proposals([proposal(it)])                           # AI says hallucinated
    ws.save_human("primary", [rec(it)], now=NOW)               # human says not_hallucinated
    ws.reveal("batch_01", now=LATER)
    labels = ws.final_labels()
    lab = labels[it["annotation_id"]]
    assert lab["final"]["decision"] == "not_hallucinated" and lab["final"]["status"] == "single_annotation"
    assert set(labels) == {it["annotation_id"]}                # only items with a human record get a label


def test_status_and_cli_flow(run, tmp_path, capsys):
    out = tmp_path / "ann"
    base = ["--run-dir", str(run), "--out-dir", str(out)]
    aa.main(["plan", *base])
    assert aa.main(["protocol", *base]) == 0 and aa.main(["prepare-secondary", *base]) == 0
    _, _, it = first_item(run)
    f = tmp_path / "p.jsonl"
    f.write_text(json.dumps(proposal(it)) + "\n")
    assert aa.main(["add-proposals", *base, "--file", str(f)]) == 0
    capsys.readouterr()
    aa.main(["status", *base])
    st = json.loads(capsys.readouterr().out)
    assert st["ai_proposals_sealed"] == 1 and st["primary_locked"] == 0 and st["second_sample"] == 54
    with pytest.raises(SystemExit):
        aa.main(["save-human", *base, "--role", "reviewer", "--file", str(f)])


# ------------------------------------------------------------------------------------------------ safety by construction
def test_module_imports_no_network_or_provider_sdk():
    tree = ast.parse(SRC.read_text())
    mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module} | \
           {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not {m for m in mods if m.split(".")[0] in {"openai", "anthropic", "httpx", "requests", "urllib",
                                                       "socket", "src"} and not m.startswith("src.schemas")}


def test_module_never_reads_historical_labels_or_pipeline_metadata():
    text = SRC.read_text()
    for name in ("ragtruth_responses", "ragtruth_spans", "telemetry.jsonl", "requests.jsonl", "source_manifest",
                 "responses.jsonl", "labels.py"):
        assert name not in text


def test_feature_code_does_not_reference_the_assistant():
    base = SRC.parent
    for mod in ("features.py", "telemetry.py", "instrumentation.py"):
        assert "annotation_assist" not in (base / mod).read_text()
