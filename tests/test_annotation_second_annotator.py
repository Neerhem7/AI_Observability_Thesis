"""Milestone 7N: second annotator on another computer (blind package, return file, verified import).

Synthetic run folders under ``tmp_path`` only; the friend's side runs the PACKAGE's own code copy in a subprocess.
No network.
"""

from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
import textwrap
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.experiments.hybrid import annotation_app_core as core
from src.experiments.hybrid import annotation_assist as aa
from src.experiments.hybrid import annotation_second_annotator as sa

RUN = Path("results/experiments/hybrid/real/hybrid_real_pilot_TEST_aaaaaa")
OUT = Path("results/annotation/hybrid_real_pilot_TEST_aaaaaa")
T0 = datetime(2026, 12, 17, 9, 0, tzinfo=timezone.utc)
SEALED = "SEALED-RATIONALE-MARKER-2ND"
PRIMARY_NOTE = "PRIMARY-NOTE-MARKER-2ND"
PROJECT = Path(sa.__file__).resolve().parents[3]


def _row(i, task):
    ctx = f"passage 1: The bridge in town {i} opened in 1990 and is 300 metres long."
    resp = f"The bridge in town {i} opened in 1990. It is 500 metres long."
    return {"annotation_item_id": f"req_{hashlib.sha256(f'{task}{i}'.encode()).hexdigest()[:24]}",
            "task_type": task, "question": f"tell me about bridge {i}" if task == "QA" else None,
            "instruction_prompt": f"Answer using only the context.\n{ctx}", "context_text": ctx,
            "structured_data": {"name": f"Cafe {i}"} if task == "Data2txt" else None, "response_text": resp,
            "response_sha256": hashlib.sha256(resp.encode()).hexdigest(), "guidelines_version": "hybrid-annotation-v1"}


@pytest.fixture
def proj(tmp_path, monkeypatch):
    """A synthetic project root (cwd) with the run at the real relative layout, plan + protocol, sealed proposals,
    and a few primary locks (one with a marker note)."""
    monkeypatch.chdir(tmp_path)
    RUN.mkdir(parents=True)
    rows = [_row(i, t) for t in aa.TASKS for i in range(60)]
    data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    (RUN / "annotation_export.jsonl").write_bytes(data)
    (RUN / "file_hashes.json").write_text(json.dumps({"annotation_export.jsonl": hashlib.sha256(data).hexdigest()}))
    (RUN / "integrity_audit.json").write_text(json.dumps(
        {"all_passed": True, "checks": [{"check": "annotation_export_is_blind", "ok": True}]}))
    for extra in ("responses.jsonl", "telemetry.jsonl", "config.json"):
        (RUN / extra).write_text("{\"model\": \"secret-model\"}\n")
    aa.main(["plan", "--run-dir", str(RUN), "--out-dir", str(OUT)])
    aa.main(["protocol", "--run-dir", str(RUN), "--out-dir", str(OUT)])
    ws = aa.AnnotationWorkspace(RUN, OUT)
    props = []
    for i, it in ws.items.items():
        s = it["response_text"].index("500 metres long")
        props.append({"annotation_id": i, "batch_id": ws.batch_of[i], "response_sha256": it["response_sha256"],
                      "model_provider": "anthropic", "model_name": "claude-test", "created_at": T0.isoformat(),
                      "decision": "hallucinated", "confidence": 3, "rationale": SEALED,
                      "spans": [{"start": s, "end": s + 15, "text": "500 metres long", "category": "contradicts_context",
                                 "context_evidence": "is 300 metres long"}], "is_synthetic": True})
    ws.add_proposals(props)
    p = core.AnnotationSession(RUN, OUT, "primary", "A1")
    for k, aid in enumerate(p.order[:5]):
        p.lock(aid, {"decision": "not_hallucinated", "notes": PRIMARY_NOTE}, now=T0 + timedelta(minutes=k))
    (tmp_path / "backups").mkdir()
    (tmp_path / "backups" / "x.json").write_text("{}")
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-secret\n")
    return tmp_path


def tree(d: Path) -> dict[str, bytes]:
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(Path(d).rglob("*")) if p.is_file()}


def friend(pkg: Path, script: str) -> str:
    """Run Python inside the package with the PACKAGE's code (not the project's)."""
    r = subprocess.run([sys.executable, "-I", "-c", "import sys; sys.path.insert(0, '.')\n" + textwrap.dedent(script)],
                       cwd=pkg, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return r.stdout


def friend_locks(pkg: Path, n: int, who: str = "B2", start: int = 0, decision: str = "not_hallucinated") -> list[str]:
    out = friend(pkg, f"""
        from datetime import datetime, timedelta, timezone
        from src.experiments.hybrid.annotation_app_core import AnnotationSession
        s = AnnotationSession("{RUN}", "{OUT}", role="secondary", annotator_id="{who}")
        assert s.ws.run_dir.parts[0] == "results"
        t0 = datetime(2026, 12, 18, 9, 0, tzinfo=timezone.utc)
        ids = s.order[{start}:{start + n}]
        for k, aid in enumerate(ids):
            s.lock(aid, {{"decision": "{decision}", "notes": "friend"}}, now=t0 + timedelta(minutes=k))
        print(",".join(ids))
    """)
    return out.strip().split(",")


def export(pkg: Path) -> Path:
    friend(pkg, """
        from src.experiments.hybrid.annotation_second_annotator import main
        raise SystemExit(main(["export-return", "--out-dir", "OUTP"]))
    """.replace("OUTP", str(OUT)))
    zs = sorted(pkg.glob("second_annotator_return_*.zip"))
    assert len(zs) == 1
    return zs[0]


@pytest.fixture
def pkg(proj):
    z = sa.build_package(RUN, OUT, Path("pkgs"))
    return z.with_suffix("")


# ------------------------------------------------------------------------------------------------ package
def test_package_holds_only_the_allowlist(proj, pkg):
    files = set(tree(pkg))
    expected = set(sa.CODE_FILES) | {str(RUN / f) for f in sa.RUN_FILES} | {str(OUT / f) for f in sa.OUT_FILES} | {
        "README_SECOND_ANNOTATOR.md", "requirements.txt", "start_mac.command", "return_results.command",
        "start_windows.bat", "return_results.bat", "PACKAGE_MANIFEST.json"}
    assert files == expected
    blob = b"".join(tree(pkg).values())
    for secret in (SEALED.encode(), PRIMARY_NOTE.encode(), b"secret-model", b"sk-secret", b"claude-test"):
        assert secret not in blob
    man = json.loads((pkg / "PACKAGE_MANIFEST.json").read_text())
    assert man["files"] == {k: hashlib.sha256(v).hexdigest() for k, v in tree(pkg).items() if k != "PACKAGE_MANIFEST.json"}
    assert (pkg / "start_mac.command").stat().st_mode & 0o111
    with zipfile.ZipFile(pkg.with_suffix(".zip")) as z:
        assert {n.split("/", 1)[1] for n in z.namelist()} == files
        info = z.getinfo(f"{pkg.name}/start_mac.command")
        assert (info.external_attr >> 16) & 0o111


def test_package_is_never_overwritten_and_needs_a_clean_secondary(proj, pkg):
    with pytest.raises(aa.AssistError, match="never overwritten"):
        sa.build_package(RUN, OUT, Path("pkgs"))
    aid = core.AnnotationSession(RUN, OUT, "secondary", "B2").order[0]
    core.AnnotationSession(RUN, OUT, "secondary", "B2").lock(aid, {"decision": "not_hallucinated"})
    with pytest.raises(aa.AssistError, match="already exist"):
        sa.build_package(RUN, OUT, Path("pkgs2"))


def test_package_opens_blind_on_the_54_with_its_own_code(proj, pkg):
    out = friend(pkg, """
        import json
        from src.experiments.hybrid.annotation_app_core import AnnotationSession
        s = AnnotationSession("RUNP", "OUTP", role="secondary", annotator_id="B2")
        print(json.dumps({"n": len(s.order), "file": __import__("src").__file__,
                          "items": [s.item(i) for i in s.order], "done": s.progress()["completed"]}))
    """.replace("RUNP", str(RUN)).replace("OUTP", str(OUT)))
    r = json.loads(out)
    assert r["n"] == 54 and r["done"] == 0 and str(pkg.resolve()) in r["file"]
    assert SEALED not in out and PRIMARY_NOTE not in out
    cmd = friend(pkg, """
        from src.experiments.hybrid.annotation_app_launch import main
        main(["--role", "secondary", "--print-only"])
    """)
    assert "--server.address 127.0.0.1" in cmd and "--browser.gatherUsageStats false" in cmd
    assert str(pkg.resolve()) in cmd


# ------------------------------------------------------------------------------------------------ round trip
def test_round_trip_imports_through_save_human_and_logs_provenance(proj, pkg):
    ids = friend_locks(pkg, 3)
    z = export(pkg)
    with zipfile.ZipFile(z) as zf:
        assert set(zf.namelist()) == {"human/secondary.jsonl", "human/locks.jsonl", "RETURN_INFO.json"}
    friend_recs = {json.loads(x)["annotation_id"]: json.loads(x)
                   for x in (pkg / OUT / "human" / "secondary.jsonl").read_text().splitlines()}
    log = sa.import_records(z, RUN, OUT, now=T0 + timedelta(days=2))
    assert log["imported"] == sorted(ids) and log["skipped_identical"] == []
    ws = aa.AnnotationWorkspace(RUN, OUT)
    assert ws.verify_locks()["locked"]["secondary"] == 3
    sec = ws._records("secondary")
    for aid in ids:
        assert json.loads(sec[aid].model_dump_json()) == json.loads(
            aa.HumanAnnotationRecord(**friend_recs[aid]).model_dump_json())           # record unchanged
    logs = list((OUT / "imports").glob("secondary_import_*.json"))
    assert len(logs) == 1
    saved = json.loads(logs[0].read_text())
    assert set(saved["original_locks"]) == set(ids) and saved["source_sha256"]["human/secondary.jsonl"]
    p = core.AnnotationSession(RUN, OUT, "primary", "A1")
    target = next((i for i in ids if i in p.order[:5]), None)
    if target is None:                                                  # make the primary lock one of them
        target = ids[0]
        p.lock(target, {"decision": "hallucinated", "spans": [core.make_span(
            p.item(target)["response_text"], 0, 3, "unsupported")]}, now=T0 + timedelta(days=3))
    assert p.proposal_status(target) == "available"                      # hold released by the import

    # re-import: identical -> skipped, nothing written
    before = tree(OUT)
    log2 = sa.import_records(z, RUN, OUT)
    assert log2["imported"] == [] and sorted(log2["skipped_identical"]) == sorted(ids) and tree(OUT) == before

    # later return with more items -> only the new ones
    more = friend_locks(pkg, 2, start=3)
    z.unlink()
    z2 = export(pkg)
    log3 = sa.import_records(z2, RUN, OUT, now=T0 + timedelta(days=4))
    assert sorted(log3["imported"]) == sorted(more) and len(log3["skipped_identical"]) == 3
    assert aa.AnnotationWorkspace(RUN, OUT).verify_locks()["locked"]["secondary"] == 5


def test_dry_run_writes_nothing(proj, pkg):
    friend_locks(pkg, 2)
    z = export(pkg)
    before = tree(OUT)
    log = sa.import_records(z, RUN, OUT, dry_run=True)
    assert log["dry_run"] and len(log["imported"]) == 2
    assert tree(OUT) == before


def test_import_from_a_folder(proj, pkg):
    friend_locks(pkg, 1)
    assert len(sa.import_records(pkg / OUT, RUN, OUT)["imported"]) == 1


# ------------------------------------------------------------------------------------------------ refusals
def _rewrite(z: Path, fn) -> Path:
    with zipfile.ZipFile(z) as zf:
        files = {n: zf.read(n) for n in zf.namelist()}
    files = fn(files)
    out = z.with_name("tampered.zip")
    with zipfile.ZipFile(out, "w") as zf:
        for n, b in files.items():
            zf.writestr(n, b)
    return out


def _refused(z, match, proj_out=OUT):
    before = tree(proj_out)
    with pytest.raises(aa.AssistError, match=match):
        sa.import_records(z, RUN, OUT)
    assert tree(proj_out) == before


def test_edited_record_is_refused(proj, pkg):
    friend_locks(pkg, 2)
    z = _rewrite(export(pkg), lambda f: {**f, "human/secondary.jsonl":
                                          f["human/secondary.jsonl"].replace(b'"friend"', b'"edited"', 1)})
    _refused(z, "does not match its lock")


def test_primary_entries_or_two_annotators_are_refused(proj, pkg):
    friend_locks(pkg, 2)
    z = export(pkg)
    bad = _rewrite(z, lambda f: {**f, "human/locks.jsonl": f["human/locks.jsonl"].replace(
        b'"role": "secondary"', b'"role": "primary"', 1)})
    _refused(bad, "non-secondary")
    _refused(_rewrite(z, lambda f: {**f, "human/locks.jsonl": b""}), "does not match its lock")


def test_same_person_as_primary_is_refused(proj, pkg):
    friend_locks(pkg, 1, who="A1")
    _refused(export(pkg), "different person")


def test_items_revealed_locally_cannot_take_a_second_annotation(proj, pkg):
    ids = friend_locks(pkg, 1)
    p = core.AnnotationSession(RUN, OUT, "primary", "A1")
    if not p.is_locked(ids[0]):
        p.lock(ids[0], {"decision": "not_hallucinated"}, now=T0 + timedelta(hours=1))
    p.ws.reveal(p.group_of[ids[0]], now=T0 + timedelta(hours=2), only={ids[0]})   # e.g. via the 7M CLI
    _refused(export(pkg), "already revealed")


def test_conflicting_reimport_is_refused(proj, pkg):
    friend_locks(pkg, 1)
    z = export(pkg)
    sa.import_records(z, RUN, OUT)
    # a different (validly locked) record for the same item from a second package copy
    with zipfile.ZipFile(z) as zf:
        rec = json.loads(zf.read("human/secondary.jsonl").decode().splitlines()[0])
    rec["annotation"]["notes"] = "different"
    lock = {"role": "secondary", "annotation_id": rec["annotation_id"], "annotator_id": rec["annotation"]["annotator_id"],
            "record_sha256": aa.record_sha256(aa.HumanAnnotationRecord(**rec)), "locked_at": T0.isoformat()}
    other = z.with_name("other.zip")
    with zipfile.ZipFile(other, "w") as zf:
        zf.writestr("human/secondary.jsonl", json.dumps(rec) + "\n")
        zf.writestr("human/locks.jsonl", json.dumps(lock) + "\n")
    _refused(other, "different record")


def test_non_sample_item_is_refused(proj, pkg):
    ws = aa.AnnotationWorkspace(RUN, OUT)
    aid = next(i for i in ws.items if i not in ws.sample)
    it = ws.items[aid]
    rec = {"annotation_id": aid, "role": "secondary", "saved_at": T0.isoformat(),
           "annotation": {"request_id": aid, "response_sha256": it["response_sha256"], "annotator_id": "B2",
                          "annotator_type": "human", "guidelines_version": "hybrid-annotation-v1",
                          "annotated_at": T0.isoformat(), "decision": "not_hallucinated", "is_synthetic": False}}
    lock = {"role": "secondary", "annotation_id": aid, "annotator_id": "B2",
            "record_sha256": aa.record_sha256(aa.HumanAnnotationRecord(**rec)), "locked_at": T0.isoformat()}
    z = proj / "ns.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("human/secondary.jsonl", json.dumps(rec) + "\n")
        zf.writestr("human/locks.jsonl", json.dumps(lock) + "\n")
    _refused(z, "not in the second-annotator sample")


def test_module_imports_no_network_or_provider_code():
    tree_ = ast.parse(Path(sa.__file__).read_text())
    names = {n.name for x in ast.walk(tree_) if isinstance(x, ast.Import) for n in x.names}
    names |= {x.module for x in ast.walk(tree_) if isinstance(x, ast.ImportFrom) and x.module}
    bad = {"requests", "httpx", "urllib", "urllib3", "socket", "http", "openai", "anthropic", "smtplib"}
    assert not {n for n in names if n.split(".")[0] in bad}
