"""Milestone 7N: local Streamlit human annotation app (blindness, locking, reveal, second annotator, resume).

Synthetic 180-item run folders under ``tmp_path`` only (``is_synthetic`` records are never written to the real
annotation folder). The real pilot export is used read-only, against a temporary output folder. No network.
"""

from __future__ import annotations

import ast
import hashlib
import json
import shutil
import socket
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.experiments.hybrid import annotation_app_core as core
from src.experiments.hybrid import annotation_app_launch as launch
from src.experiments.hybrid import annotation_assist as aa

REAL_RUN = Path("results/experiments/hybrid/real/hybrid_real_pilot_20261215T234144Z_61163c")
REAL_OUT = Path("results/annotation/hybrid_real_pilot_20261215T234144Z_61163c")
APP = Path(aa.__file__).with_name("annotation_app.py")
T0 = datetime(2026, 12, 17, 9, 0, tzinfo=timezone.utc)
SEALED_MARKER = "SEALED-RATIONALE-MARKER-7N"
PRIMARY_NOTE_MARKER = "PRIMARY-NOTE-MARKER-7N"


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


@pytest.fixture
def out(run, tmp_path):
    o = tmp_path / "ann"
    aa.main(["plan", "--run-dir", str(run), "--out-dir", str(o)])
    aa.main(["protocol", "--run-dir", str(run), "--out-dir", str(o)])
    return o


def _proposal(item, batch_id):
    r = item["response_text"]
    s = r.index("500 metres long")
    return {"annotation_id": item["annotation_id"], "batch_id": batch_id, "response_sha256": item["response_sha256"],
            "model_provider": "anthropic", "model_name": "claude-test", "created_at": T0.isoformat(),
            "decision": "hallucinated", "confidence": 3, "rationale": f"{SEALED_MARKER} length conflicts.",
            "spans": [{"start": s, "end": s + len("500 metres long"), "text": "500 metres long",
                       "category": "contradicts_context", "context_evidence": "is 300 metres long",
                       "context_evidence_location": "passage 1"}],
            "supported_spans": [], "is_synthetic": True}


@pytest.fixture
def sealed(run, out):
    ws = aa.AnnotationWorkspace(run, out)
    ws.add_proposals([_proposal(ws.items[i], ws.batch_of[i]) for i in ws.items])
    return out


def S(run, out, role="primary", who=None):
    return core.AnnotationSession(run, out, role, who or ("A1" if role == "primary" else "B2"))


def good_draft(sess, aid, decision="hallucinated", notes="length conflicts"):
    resp = sess.item(aid)["response_text"]
    if decision != "hallucinated":
        return {"decision": decision, "spans": [], "notes": notes}
    s, e = core.locate_span(resp, "500 metres long")
    return {"decision": "hallucinated", "notes": notes,
            "spans": [core.make_span(resp, s, e, "contradicts_context", "is 300 metres long", "passage 1")]}


def lock(sess, aid, k=0, **kw):
    return sess.lock(aid, good_draft(sess, aid, **kw), now=T0 + timedelta(minutes=k))


def tree_bytes(d: Path) -> dict[str, bytes]:
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(Path(d).rglob("*")) if p.is_file()}


# ------------------------------------------------------------------------------------------------ blind primary
def test_primary_sees_only_blind_fields(run, sealed):
    sess = S(run, sealed)
    ws = sess.ws
    request_ids = {m["request_id"] for m in ws.id_map}
    assert len(sess.order) == 180
    for aid in sess.order:
        it = sess.item(aid)
        assert tuple(it) == aa.BLIND_FIELDS and not (aa.FORBIDDEN_KEYS & set(it))
        text = json.dumps(it)
        assert SEALED_MARKER not in text and "claude-test" not in text
        assert not any(r in text for r in request_ids)


def test_unlocked_items_never_expose_a_proposal(run, sealed):
    sess = S(run, sealed)
    aid = sess.order[0]
    assert sess.proposal_status(aid) == "not_locked"
    with pytest.raises(core.AppError, match="lock your annotation"):
        sess.reveal(aid)
    with pytest.raises(core.AppError, match="still sealed"):
        sess.revealed(aid)
    assert not (sealed / "reveals").exists()


# ------------------------------------------------------------------------------------------------ locking + fingerprints
def test_lock_uses_the_workspace_and_fingerprint_matches(run, sealed):
    sess = S(run, sealed)
    aid = sess.order[0]
    res = lock(sess, aid)
    locks = [json.loads(x) for x in (sealed / "human" / "locks.jsonl").read_text().splitlines()]
    recs = [json.loads(x) for x in (sealed / "human" / "primary.jsonl").read_text().splitlines()]
    assert len(locks) == len(recs) == 1 and locks[0]["record_sha256"] == res["record_sha256"]
    rec = aa.HumanAnnotationRecord(**recs[0])
    assert aa.record_sha256(rec) == res["record_sha256"]
    assert rec.annotation.annotator_type.value == "human" and rec.annotation.is_synthetic is False
    assert rec.saw_ai_proposal is False and rec.annotation.request_id == aid
    assert sess.ws.verify_locks()["locked"] == {"primary": 1, "secondary": 0}
    assert sess.is_locked(aid) and sess.own_record(aid)["record_sha256"] == res["record_sha256"]


def test_tampering_with_a_locked_record_blocks_the_app(run, sealed):
    sess = S(run, sealed)
    lock(sess, sess.order[0])
    p = sealed / "human" / "primary.jsonl"
    p.write_text(p.read_text().replace("length conflicts", "edited later", 1))
    with pytest.raises(aa.AssistError, match="lock verification failed"):
        S(run, sealed)
    p.write_text(p.read_text().replace('"decision": "hallucinated"', '"decision": "not_hallucinated"', 1))
    with pytest.raises(ValueError):                                   # schema-invalid edits are refused too
        S(run, sealed)


def test_locked_annotation_cannot_be_modified_or_relocked(run, sealed):
    sess = S(run, sealed)
    aid = sess.order[0]
    lock(sess, aid)
    before = tree_bytes(sealed / "human")
    with pytest.raises(core.AppError, match="locked"):
        sess.save_draft(aid, good_draft(sess, aid, decision="not_hallucinated"))
    with pytest.raises(core.AppError, match="already locked"):
        sess.lock(aid, good_draft(sess, aid, decision="not_hallucinated"), now=T0 + timedelta(hours=1))
    with pytest.raises(aa.AssistError):                         # the workspace itself also refuses
        sess.ws.save_human("primary", [sess.build_record(aid, good_draft(sess, aid))])
    assert tree_bytes(sealed / "human") == before


def test_records_are_append_only(run, sealed):
    sess = S(run, sealed)
    lock(sess, sess.order[0])
    first = (sealed / "human" / "primary.jsonl").read_bytes()
    lock(sess, sess.order[1], k=1)
    assert (sealed / "human" / "primary.jsonl").read_bytes().startswith(first)


# ------------------------------------------------------------------------------------------------ reveal restrictions
def _non_sample(sess, n=2):
    return [i for i in sess.order if i not in sess.ws.sample][:n]


def test_reveal_only_the_matching_proposal_after_the_lock_and_log_it(run, sealed):
    sess = S(run, sealed)
    a, b = [i for i in sess.groups["batch_01"] if i not in sess.ws.sample][:2]
    lock(sess, a, 0)
    lock(sess, b, 1)
    shown = sess.reveal(a, now=T0 + timedelta(minutes=5))
    assert shown["proposal"]["annotation_id"] == a and SEALED_MARKER in shown["proposal"]["rationale"]
    assert "model_name" not in shown["proposal"] and "model_provider" not in shown["proposal"]
    log = [json.loads(x) for x in (sealed / "reveals" / "reveal_log.jsonl").read_text().splitlines()]
    assert [x["annotation_id"] for x in log] == [a]                   # b stays sealed although it is locked
    assert sess.proposal_status(b) == "available"
    assert log[0]["primary_locked_at"] < log[0]["revealed_at"]
    comps = (sealed / "comparisons" / "ai_vs_primary.jsonl").read_text().splitlines()
    assert len(comps) == 1 and json.loads(comps[0])["decision_match"] is True
    views = (sealed / "app_state" / "primary" / "proposal_views.jsonl").read_text().splitlines()
    assert len(views) == 1
    sess.revealed(a)                                                  # re-viewing is logged again
    assert len((sealed / "app_state" / "primary" / "proposal_views.jsonl").read_text().splitlines()) == 2
    assert len((sealed / "reveals" / "reveal_log.jsonl").read_text().splitlines()) == 1


def test_reveal_does_not_change_human_records_or_labels(run, sealed):
    sess = S(run, sealed)
    a = _non_sample(sess, 1)[0]
    lock(sess, a, decision="not_hallucinated")
    before = tree_bytes(sealed / "human")
    shown = sess.reveal(a, now=T0 + timedelta(minutes=5))
    assert shown["comparison"]["decision_match"] is False
    assert tree_bytes(sealed / "human") == before
    final = sess.ws.final_labels()[a]["final"]
    assert final["decision"] == "not_hallucinated"                  # AI proposal never becomes a label


def test_sample_items_stay_sealed_until_the_second_annotator_locked_them(run, sealed):
    p = S(run, sealed)
    aid = next(i for i in p.order if i in p.ws.sample)
    lock(p, aid)
    assert p.proposal_status(aid) == "held_for_second_annotator"
    with pytest.raises(core.AppError, match="second annotator"):
        p.reveal(aid, now=T0 + timedelta(minutes=5))
    s = S(run, sealed, "secondary")
    lock(s, aid, 2, decision="not_hallucinated")
    assert p.proposal_status(aid) == "available"
    p.reveal(aid, now=T0 + timedelta(minutes=5))
    assert p.proposal_status(aid) == "revealed"


def test_item_without_a_proposal(run, out):
    sess = S(run, out)
    aid = sess.order[0]
    lock(sess, aid)
    assert sess.proposal_status(aid) == "no_proposal"
    with pytest.raises(core.AppError, match="no sealed"):
        sess.reveal(aid)


# ------------------------------------------------------------------------------------------------ second annotator
def test_secondary_workspace_holds_exactly_the_predetermined_54(run, sealed):
    s = S(run, sealed, "secondary")
    protocol = json.loads((sealed / "annotation_protocol.json").read_text())
    assert sorted(s.order) == protocol["second_annotator_sample"] == s.ws.sample and len(s.order) == 54
    assert list(s.groups) == ["set_1", "set_2", "set_3"] and all(len(v) == 18 for v in s.groups.values())
    order = sorted(s.ws.sample, key=lambda i: hashlib.sha256(f"secondary-order|{i}".encode()).hexdigest())
    assert s.order == order                                           # same order as secondary_input.jsonl
    outside = next(i for i in s.ws.items if i not in s.ws.sample)
    for fn in (s.item, s.is_locked, s.load_draft):
        with pytest.raises(core.AppError, match="not part"):
            fn(outside)


def test_secondary_never_sees_proposals_or_primary_labels(run, sealed):
    p = S(run, sealed)
    aid = next(i for i in p.order if i in p.ws.sample)
    lock(p, aid, notes=PRIMARY_NOTE_MARKER)
    s = S(run, sealed, "secondary")
    for fn in (s.proposal_status, s.reveal, s.revealed):
        with pytest.raises(core.AppError, match="not available"):
            fn(aid)
    assert s.own_record(aid) is None and not s.is_locked(aid)       # primary's lock is not visible
    assert s.progress()["completed"] == 0
    exposed = json.dumps([s.item(i) for i in s.order]) + json.dumps(s.load_draft(aid)) + json.dumps(s.progress())
    assert PRIMARY_NOTE_MARKER not in exposed and SEALED_MARKER not in exposed


def test_annotators_must_differ_and_one_id_per_role(run, sealed):
    p = S(run, sealed)
    lock(p, p.order[0])
    with pytest.raises(core.AppError, match="different people"):
        S(run, sealed, "secondary", "A1")
    with pytest.raises(core.AppError, match="another annotator"):
        S(run, sealed, "primary", "Z9")
    with pytest.raises(core.AppError, match="pseudonymous"):
        S(run, sealed, "primary", "Jane Doe")


def test_original_labels_of_both_annotators_stay_independent(run, sealed):
    p, s = S(run, sealed), S(run, sealed, "secondary")
    aid = s.order[0]
    lock(p, aid, 0, decision="hallucinated")
    lock(s, aid, 1, decision="not_hallucinated")
    assert p.own_record(aid)["record"]["annotation"]["decision"] == "hallucinated"
    assert s.own_record(aid)["record"]["annotation"]["decision"] == "not_hallucinated"
    assert s.own_record(aid)["record"]["saw_other_human_labels"] is False


# ------------------------------------------------------------------------------------------------ resume
def test_resume_restores_drafts_position_and_progress(run, sealed):
    s1 = S(run, sealed)
    a, b, c = s1.order[:3]
    lock(s1, a)
    draft = good_draft(s1, b)
    draft["notes"] = "half done"
    s1.save_draft(b, draft)
    s1.save_position(b)
    del s1                                                            # "close the app"
    s2 = S(run, sealed)
    assert s2.resume_position() == b
    assert s2.load_draft(b)["notes"] == "half done" and s2.load_draft(b)["spans"] == draft["spans"]
    assert s2.progress()["completed"] == 1 and s2.next_unlocked() == b
    s2.lock(b, s2.load_draft(b), now=T0 + timedelta(minutes=1))
    assert not (sealed / "app_state" / "primary" / "drafts" / f"{b}.json").exists()
    assert s2.next_unlocked(b) == c


def test_resume_without_position_starts_at_first_open_item(run, sealed):
    s = S(run, sealed)
    lock(s, s.order[0])
    assert S(run, sealed).resume_position() == s.order[1]


def test_draft_writes_are_atomic(run, sealed, monkeypatch):
    s = S(run, sealed)
    aid = s.order[0]
    s.save_draft(aid, {"decision": "not_hallucinated", "notes": "v1"})
    path = sealed / "app_state" / "primary" / "drafts" / f"{aid}.json"

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(core.os, "replace", boom)
    with pytest.raises(OSError):
        s.save_draft(aid, {"decision": "not_hallucinated", "notes": "v2"})
    assert json.loads(path.read_text())["draft"]["notes"] == "v1"
    assert [p.name for p in path.parent.iterdir()] == [path.name]   # no temp file left behind


# ------------------------------------------------------------------------------------------------ no overwriting
def test_workflow_never_modifies_run_folder_manifest_or_id_map(run, sealed):
    run_before = tree_bytes(run)
    fixed = {n: (sealed / n).read_bytes() for n in ("batch_manifest.json", "annotation_id_map.jsonl",
                                                    "annotation_protocol.json")}
    sealed_before = tree_bytes(sealed / "ai_proposals_sealed")
    p, s = S(run, sealed), S(run, sealed, "secondary")
    for k, aid in enumerate(p.order[:25]):
        lock(p, aid, k)
    for k, aid in enumerate(s.order[:5]):
        lock(s, aid, 100 + k)
    for aid in p.order[:25]:
        if p.proposal_status(aid) == "available":
            p.reveal(aid, now=T0 + timedelta(hours=5))
    assert tree_bytes(run) == run_before
    assert {n: (sealed / n).read_bytes() for n in fixed} == fixed
    assert tree_bytes(sealed / "ai_proposals_sealed") == sealed_before
    written = {str(x.relative_to(sealed)).split("/")[0] for x in sealed.rglob("*") if x.is_file()}
    assert written <= {"batch_manifest.json", "annotation_id_map.jsonl", "annotation_protocol.json",
                       "ai_proposals_sealed", "human", "reveals", "comparisons", "app_state"}
    assert not (sealed / "adjudication").exists()


def test_changed_id_map_or_missing_protocol_is_refused(run, out):
    (out / "annotation_protocol.json").rename(out / "p.json")
    with pytest.raises(core.AppError, match="protocol"):
        S(run, out)
    (out / "p.json").rename(out / "annotation_protocol.json")
    m = out / "annotation_id_map.jsonl"
    lines = m.read_text().splitlines()
    m.write_text("\n".join(lines[1:]) + "\n")
    with pytest.raises(core.AppError, match="id_map"):
        S(run, out)


# ------------------------------------------------------------------------------------------------ navigation
def test_batch_navigation_matches_the_manifest(run, sealed):
    s = S(run, sealed)
    manifest = json.loads((sealed / "batch_manifest.json").read_text())
    assert s.groups == {b["batch_id"]: b["annotation_ids"] for b in manifest["batches"]}
    assert s.order == [i for b in manifest["batches"] for i in b["annotation_ids"]]
    assert s.neighbour(s.order[0], -1) == s.order[0] and s.neighbour(s.order[-1], 1) == s.order[-1]
    assert s.neighbour(s.order[19], 1) == manifest["batches"][1]["annotation_ids"][0]   # crosses batch boundary
    assert s.neighbour(s.order[20], -1) == s.order[19]
    for k, aid in enumerate(s.groups["batch_02"][:3]):
        lock(s, aid, k)
    pr = s.progress()
    assert pr["completed"] == 3 and pr["remaining"] == 177
    assert pr["groups"]["batch_02"] == {"total": 20, "completed": 3} and pr["groups"]["batch_01"]["completed"] == 0
    assert s.next_unlocked(s.groups["batch_02"][0]) == s.groups["batch_02"][3]
    assert s.next_unlocked(s.order[-1]) == s.order[0]                # wraps around


# ------------------------------------------------------------------------------------------------ schema validation
@pytest.mark.parametrize("draft, match", [
    ({"decision": None}, "choose a decision"),
    ({"decision": "hallucinated", "spans": []}, "at least one span"),
    ({"decision": "bogus"}, "unknown decision"),
    ({"decision": "not_hallucinated", "confidence": 5}, "confidence"),
])
def test_invalid_drafts_are_refused(run, sealed, draft, match):
    s = S(run, sealed)
    with pytest.raises(core.AppError, match=match):
        s.lock(s.order[0], draft)
    assert not (sealed / "human").exists()


def test_span_validation(run, sealed):
    s = S(run, sealed)
    aid = s.order[0]
    resp = s.item(aid)["response_text"]
    with pytest.raises(core.AppError, match="verbatim"):
        core.locate_span(resp, "600 metres")
    with pytest.raises(core.AppError, match="occurs 1 time"):
        core.locate_span(resp, "500 metres", 2)
    st, en = core.locate_span(resp, "The bridge")
    assert resp[st:en] == "The bridge"
    with pytest.raises(core.AppError, match="contradiction must cite"):
        core.make_span(resp, st, en, "contradicts_context")
    with pytest.raises(core.AppError, match="outside"):
        core.make_span(resp, 0, len(resp) + 5, "unsupported")
    spans_with_bad_text = [{**core.make_span(resp, st, en, "unsupported"), "text": "XXX"}]
    with pytest.raises(core.AppError, match="does not match"):
        s.lock(aid, {"decision": "hallucinated", "spans": spans_with_bad_text})
    with pytest.raises(core.AppError, match="only allowed"):
        s.lock(aid, {"decision": "not_hallucinated", "spans": [core.make_span(resp, st, en, "unsupported")]})
    sp = [core.make_span(resp, st, en, "unsupported", "not in the input"), core.make_span(resp, st, en + 2, "unsupported")]
    w = core.span_warnings(s.item(aid), sp)
    assert any("overlap" in x for x in w) and any("verbatim" in x for x in w)


def test_annotator_id_required_before_locking(run, sealed):
    s = core.AnnotationSession(run, sealed, "primary")
    with pytest.raises(core.AppError, match="annotator ID"):
        s.lock(s.order[0], {"decision": "not_hallucinated"})


# ------------------------------------------------------------------------------------------------ no network / local only
APP_MODULES = [Path(core.__file__), Path(launch.__file__), APP]
FORBIDDEN_IMPORTS = {"requests", "httpx", "urllib", "urllib3", "aiohttp", "socket", "http", "openai", "anthropic",
                     "smtplib", "ftplib", "websocket", "websockets", "src.llm"}


@pytest.mark.parametrize("path", APP_MODULES, ids=lambda p: p.name)
def test_app_modules_import_no_network_or_provider_code(path):
    tree = ast.parse(path.read_text())
    names = {n.name for x in ast.walk(tree) if isinstance(x, ast.Import) for n in x.names}
    names |= {x.module for x in ast.walk(tree) if isinstance(x, ast.ImportFrom) and x.module}
    assert not {n for n in names if n.split(".")[0] in FORBIDDEN_IMPORTS or n in FORBIDDEN_IMPORTS}


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def test_full_session_workflow_makes_no_network_call(run, sealed, no_network):
    p, s = S(run, sealed), S(run, sealed, "secondary")
    aid = next(i for i in p.order if i not in p.ws.sample)
    lock(p, aid)
    p.reveal(aid, now=T0 + timedelta(minutes=5))
    lock(s, s.order[0], 1)
    p.save_draft(p.order[1], {"decision": "not_hallucinated"})


def test_launcher_binds_loopback_only_with_stats_off():
    cmd = launch.streamlit_command("primary", 8501)
    s = " ".join(cmd)
    assert cmd[cmd.index("--server.address") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--browser.gatherUsageStats") + 1] == "false"
    assert cmd[cmd.index("--server.headless") + 1] == "true"
    assert "0.0.0.0" not in s and "--share" not in s and "tunnel" not in s
    with pytest.raises(SystemExit):
        launch.main(["--role", "primary", "--address", "0.0.0.0", "--print-only"])
    with pytest.raises(ValueError):
        launch.streamlit_command("admin")
    cfg = Path(".streamlit/config.toml")
    if cfg.exists():
        txt = cfg.read_text()
        assert 'address = "127.0.0.1"' in txt and "gatherUsageStats = false" in txt


# ------------------------------------------------------------------------------------------------ Streamlit UI (headless)
st_testing = pytest.importorskip("streamlit.testing.v1")


@pytest.fixture
def app(monkeypatch, run, sealed, no_network):
    import streamlit.config as stc

    def make(role="primary", address="127.0.0.1"):
        monkeypatch.setenv("ANNOTATION_APP_ROLE", role)
        monkeypatch.setenv("ANNOTATION_APP_RUN_DIR", str(run))
        monkeypatch.setenv("ANNOTATION_APP_OUT_DIR", str(sealed))
        monkeypatch.setattr(sys, "argv", ["annotation_app.py"])
        stc.set_option("server.address", address)
        stc.set_option("browser.gatherUsageStats", False)
        at = st_testing.AppTest.from_file(str(APP), default_timeout=60)
        at.run()
        return at
    yield make
    stc.set_option("server.address", None)


def page_text(at) -> str:
    parts = []
    for kind in ("markdown", "caption", "success", "info", "warning", "error", "subheader", "title", "json",
                 "metric", "text"):
        for el in getattr(at, kind, []):
            parts.append(str(getattr(el, "value", "")) + " " + str(getattr(el, "label", "")))
    for el in at.sidebar:
        parts.append(str(getattr(el, "value", "")))
    for el in at.radio:
        parts += [str(o) for o in el.options]
    return "\n".join(parts)


def login(at, who):
    at.text_input(key="login_id").input(who)
    at.button[0].click()
    at.run()


def test_ui_refuses_non_loopback_binding(app):
    at = app(address="0.0.0.0")
    assert any("Refusing to run" in e.value for e in at.error)
    assert not at.text_input


def test_ui_primary_blind_then_lock_then_reveal(app, run, sealed):
    at = app("primary")
    login(at, "A1")
    assert not at.exception
    sess = at.session_state["session"]
    aid = at.session_state["current"]
    batch_aid = [i for i in sess.groups["batch_01"] if i not in sess.ws.sample][0]
    if aid != batch_aid:
        at.session_state["current"] = batch_aid
        at.run()
        aid = batch_aid
    text = page_text(at)
    assert aid in text and sess.ws.items[aid]["context_text"].split(": ", 1)[1][:30] in text
    assert SEALED_MARKER not in text and "claude-test" not in text
    assert not any(m["request_id"] in text for m in sess.ws.id_map)
    assert not any("Reveal" in b.label for b in at.button)            # no reveal control before the lock
    at.radio(key=f"decision::{aid}").set_value("not_hallucinated")
    at.text_area(key=f"notes::{aid}").input("nothing unsupported")
    at.run()
    assert at.button(key=f"save::{aid}").disabled                      # needs explicit confirmation
    at.checkbox(key=f"confirm::{aid}").check()
    at.run()
    at.button(key=f"save::{aid}").click()
    at.run()
    assert not at.exception
    assert any("Locked" in s.value and aid in s.value for s in at.success)
    assert sess.is_locked(aid) and at.session_state["current"] != aid
    assert SEALED_MARKER not in page_text(at)
    at.session_state["current"] = aid                                   # go back to the locked item
    at.run()
    assert any("can no longer be modified" in s.value for s in at.success)
    assert not any(k.startswith("decision::") for k in [getattr(w, "key", "") or "" for w in at.radio])
    assert SEALED_MARKER not in page_text(at)                          # still sealed until the reveal click
    at.button(key=f"reveal::{aid}").click()
    at.run()
    assert SEALED_MARKER in page_text(at)
    assert len((sealed / "reveals" / "reveal_log.jsonl").read_text().splitlines()) == 1


def test_ui_resume_after_reopen(app, run, sealed):
    at = app("primary")
    login(at, "A1")
    aid = at.session_state["current"]
    at.radio(key=f"decision::{aid}").set_value("not_hallucinated")
    at.text_area(key=f"notes::{aid}").input("draft in progress")
    at.run()
    at.button[[b.label for b in at.button].index("Next ▶")].click()
    at.run()
    nxt = at.session_state["current"]
    assert nxt != aid
    at2 = app("primary")                                                # a fresh browser session
    login(at2, "A1")
    assert at2.session_state["current"] == nxt                           # last position
    at2.session_state["current"] = aid
    at2.run()
    assert at2.radio(key=f"decision::{aid}").value == "not_hallucinated"
    assert at2.text_area(key=f"notes::{aid}").value == "draft in progress"


def test_ui_secondary_shows_only_sample_and_no_primary_or_ai(app, run, sealed):
    p = S(run, sealed)
    s_ids = S(run, sealed, "secondary").order
    lock(p, s_ids[0], notes=PRIMARY_NOTE_MARKER)
    at = app("secondary")
    login(at, "B2")
    assert not at.exception
    sess = at.session_state["session"]
    assert sess.role == "secondary" and at.session_state["current"] == s_ids[0]
    text = page_text(at)
    assert PRIMARY_NOTE_MARKER not in text and SEALED_MARKER not in text
    assert "54" in text and not any("Reveal" in b.label for b in at.button)
    items = [o.rsplit(" · ", 1)[1] for r in at.sidebar.radio for o in r.options]
    assert len(items) == 18 and set(items) <= {i[4:12] for i in sess.ws.sample}
    aid = s_ids[0]
    at.radio(key=f"decision::{aid}").set_value("not_hallucinated")
    at.checkbox(key=f"confirm::{aid}").check()
    at.run()
    at.button(key=f"save::{aid}").click()
    at.run()
    assert sess.is_locked(aid)
    at.session_state["current"] = aid
    at.run()
    text = page_text(at)
    assert PRIMARY_NOTE_MARKER not in text and SEALED_MARKER not in text
    assert not any("Reveal" in b.label for b in at.button)


def test_ui_same_person_cannot_be_both_annotators(app, run, sealed):
    lock(S(run, sealed), S(run, sealed).order[0])
    at = app("secondary")
    login(at, "A1")
    assert any("different people" in e.value for e in at.error)


# ------------------------------------------------------------------------------------------------ real pilot (read only)
@pytest.mark.skipif(not (REAL_RUN / "annotation_export.jsonl").exists() or not (REAL_OUT / "batch_manifest.json").exists(),
                    reason="real pilot not present")
def test_real_pilot_opens_blind_and_read_only(tmp_path):
    run_before = tree_bytes(REAL_RUN)
    out_before = tree_bytes(REAL_OUT)
    o = tmp_path / "real_ann"
    o.mkdir()
    for n in ("batch_manifest.json", "annotation_id_map.jsonl"):
        shutil.copy2(REAL_OUT / n, o / n)
    aa.AnnotationWorkspace(REAL_RUN, o).write_protocol()
    p, s = core.AnnotationSession(REAL_RUN, o, "primary"), core.AnnotationSession(REAL_RUN, o, "secondary")
    assert len(p.order) == 180 and len(p.groups) == 9 and len(s.order) == 54
    rids = [m["request_id"] for m in p.ws.id_map]
    blob = json.dumps([p.item(i) for i in p.order])
    assert not any(r in blob for r in rids)
    assert all(tuple(p.item(i)) == aa.BLIND_FIELDS for i in p.order)
    assert p.progress()["completed"] == 0
    assert tree_bytes(REAL_RUN) == run_before and tree_bytes(REAL_OUT) == out_before
