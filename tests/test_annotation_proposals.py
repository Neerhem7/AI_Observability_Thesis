"""Milestone 7O: single-human-annotator amendment + blind AI proposal generation and sealing.

Synthetic runs under ``tmp_path``; the real annotation folder is only read (hash checks). No network, no model call:
the "drafts" here are written by the test, standing in for the model's output.
"""

from __future__ import annotations

import ast
import hashlib
import json
import shutil
import subprocess
import sys
import textwrap
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.experiments.hybrid import annotation_app_core as core
from src.experiments.hybrid import annotation_assist as aa
from src.experiments.hybrid import annotation_proposals as gp
from src.experiments.hybrid import annotation_second_annotator as sa
from src.experiments.hybrid.annotation_schema import Annotation

PROJECT = Path(gp.__file__).resolve().parents[3]
RUN = Path("results/experiments/hybrid/real/hybrid_real_pilot_TEST_aaaaaa")
OUT = Path("results/annotation/hybrid_real_pilot_TEST_aaaaaa")
REAL_OUT = Path("results/annotation/hybrid_real_pilot_20261215T234144Z_61163c")
REAL_RUN = Path("results/experiments/hybrid/real/hybrid_real_pilot_20261215T234144Z_61163c")
T0 = datetime(2026, 12, 16, 9, 0, tzinfo=timezone.utc)
HUMAN_MARKER = "HUMAN-EXPLANATION-MARKER-7O"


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
    """Project root (cwd): run, plan, protocol, design docs, all 180 items locked by one human."""
    monkeypatch.chdir(tmp_path)
    RUN.mkdir(parents=True)
    rows = [_row(i, t) for t in aa.TASKS for i in range(60)]
    data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    (RUN / "annotation_export.jsonl").write_bytes(data)
    (RUN / "file_hashes.json").write_text(json.dumps({"annotation_export.jsonl": hashlib.sha256(data).hexdigest()}))
    (RUN / "integrity_audit.json").write_text(json.dumps(
        {"all_passed": True, "checks": [{"check": "annotation_export_is_blind", "ok": True}]}))
    aa.main(["plan", "--run-dir", str(RUN), "--out-dir", str(OUT)])
    aa.main(["protocol", "--run-dir", str(RUN), "--out-dir", str(OUT)])
    gp.DESIGN_DIR.mkdir(parents=True)
    for d in gp.DOCS:
        shutil.copy2(PROJECT / gp.DESIGN_DIR / d, gp.DESIGN_DIR / d)
    ws = aa.AnnotationWorkspace(RUN, OUT)
    recs = [{"annotation_id": i, "role": "primary", "saved_at": T0.isoformat(),
             "annotation": {"request_id": i, "response_sha256": it["response_sha256"], "annotator_id": "H1",
                            "annotator_type": "human", "guidelines_version": "hybrid-annotation-v1",
                            "annotated_at": T0.isoformat(), "decision": "not_hallucinated", "confidence": 3,
                            "notes": HUMAN_MARKER, "is_synthetic": True}} for i, it in ws.items.items()]
    ws.save_human("primary", recs, now=T0)
    return tmp_path


@pytest.fixture
def amended(proj):
    aa.AnnotationWorkspace(RUN, OUT).write_single_annotator_amendment(now=T0 + timedelta(hours=1))
    return proj


def human_bytes() -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted((OUT / "human").iterdir())}


def write_drafts(gen: Path, mutate=None):
    """Stand-in for the model: one draft per blind item (reads only the generation inputs)."""
    for f in sorted((gen / "inputs").glob("batch_*_input.jsonl")):
        bid = f.name[:8]
        lines = []
        for x in (json.loads(l) for l in f.read_text().splitlines()):
            d = {"annotation_id": x["annotation_id"], "decision": "hallucinated", "confidence": 3,
                 "rationale": "The length conflicts with passage 1.",
                 "spans": [{"text": "500 metres long", "category": "contradicts_context",
                            "context_evidence": "is 300 metres long", "context_evidence_location": "passage 1"}],
                 "supported_spans": [{"text": "opened in 1990", "context_evidence": "opened in 1990"}]}
            if mutate:
                d = mutate(bid, d) or d
            lines.append(json.dumps(d))
        (gen / "drafts").mkdir(exist_ok=True)
        (gen / "drafts" / f"{bid}.jsonl").write_text("\n".join(lines) + "\n")


def full_run(gen: Path, model="claude-test-model"):
    gp.prepare(gen, RUN, OUT)
    write_drafts(gen)
    reports = [gp.validate(gen, f"batch_{k:02d}", model) for k in range(1, 10)]
    return reports, gp.seal(gen, RUN, OUT, now=T0 + timedelta(hours=2))


# ------------------------------------------------------------------------------------------------ blindness
@pytest.mark.parametrize("path", [
    "results/annotation/x/human/primary.jsonl", "results/annotation/x/human/locks.jsonl", "/any/where/locks.jsonl",
    "results/annotation/x/app_state/primary/drafts/a.json", "results/annotation/x/reveals/reveal_log.jsonl",
    "results/annotation/x/comparisons/ai_vs_primary.jsonl", "results/annotation/x/adjudication/a.jsonl",
    "results/annotation/x/agreement/human_agreement.json", "/mnt/user-data/uploads/attachment.txt",
    "results/annotation/x/annotation_protocol_amendment_01.json"])
def test_guarded_path_refuses_human_and_comparison_data(path):
    with pytest.raises(gp.BlindnessError):
        gp.guarded_path(Path(path))


def test_generation_never_opens_human_data(amended, tmp_path):
    """Run prepare → validate ×9 → seal in a separate interpreter with an audit hook on every file open and
    directory listing. Human records, explanations, confidence, locks, app state, reveals, comparisons,
    adjudication and the amendment (which holds the lock snapshot) must never be touched."""
    script = textwrap.dedent(f"""
        import json, sys
        sys.path.insert(0, {str(PROJECT)!r})
        seen = []
        def hook(event, args):
            if event in ("open", "os.listdir", "os.scandir") and args and isinstance(args[0], (str, bytes)):
                seen.append(str(args[0]))
        sys.addaudithook(hook)
        from pathlib import Path
        from src.experiments.hybrid import annotation_proposals as gp
        sys.path.insert(0, {str(Path(__file__).parent)!r})
        from test_annotation_proposals import write_drafts
        gen = Path("gen")
        gp.prepare(gen, Path({str(RUN)!r}), Path({str(OUT)!r}))
        write_drafts(gen)
        for k in range(1, 10):
            assert not gp.validate(gen, f"batch_{{k:02d}}", "claude-test-model")["errors"]
        print(json.dumps({{"sealed": gp.seal(gen, Path({str(RUN)!r}), Path({str(OUT)!r}))["n_sealed"], "seen": seen}}))
    """)
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert res["sealed"] == 180
    touched = [p for p in res["seen"] if str(tmp_path) in str(Path(p).resolve()) or not Path(p).is_absolute()]
    assert any("annotation_export.jsonl" in p for p in touched)                 # the audit hook works
    bad = [p for p in touched
           if set(Path(p).parts) & {"human", "app_state", "reveals", "comparisons", "adjudication", "agreement"}
           or Path(p).name in gp.FORBIDDEN_NAMES]
    assert bad == []


def test_generation_inputs_hold_only_blind_fields_and_match_prepare_batch(amended):
    doc = gp.prepare(Path("gen"), RUN, OUT)
    assert doc["n_items"] == 180 and doc["blind_fields"] == list(aa.BLIND_FIELDS)
    other = Path("results/annotation/copy")
    shutil.copytree(OUT, other, ignore=shutil.ignore_patterns("human", "*amendment*"))
    ws = aa.AnnotationWorkspace(RUN, other)
    blob = ""
    for k in range(1, 10):
        b = f"batch_{k:02d}"
        mine = Path("gen/inputs") / f"{b}_input.jsonl"
        assert mine.read_bytes() == ws.write_primary_input(b).read_bytes()      # identical to 7M prepare-batch
        blob += mine.read_text()
        for x in map(json.loads, mine.read_text().splitlines()):
            assert set(x) == set(aa.BLIND_FIELDS)
    assert HUMAN_MARKER not in blob and '"decision"' not in blob and '"confidence"' not in blob
    assert not any(m["request_id"] in blob for m in ws.id_map)
    files = {str(p.relative_to("gen")) for p in Path("gen").rglob("*") if p.is_file()}
    assert files == {f"inputs/batch_{k:02d}_input.jsonl" for k in range(1, 10)} | {
        f"docs/{d}" for d in gp.DOCS} | {"GENERATION_MANIFEST.json"}
    with pytest.raises(aa.AssistError, match="prepared once"):
        gp.prepare(Path("gen"), RUN, OUT)


def test_generator_module_never_calls_human_accessors():
    src = Path(gp.__file__).read_text()
    tree = ast.parse(src)
    attrs = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not attrs & {"_records", "_locks", "verify_locks", "final_labels", "human_snapshot", "_revealed",
                        "verify_human_snapshot", "reveal", "compute_agreement", "adjudicate", "save_human"}
    names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert not {x for x in names if x.split(".")[0] in {"requests", "httpx", "urllib", "socket", "http", "openai",
                                                         "anthropic"}}
    assert "src.llm" not in src


# ------------------------------------------------------------------------------------------------ human locks unchanged
def test_sealing_leaves_all_180_human_lock_hashes_unchanged(amended):
    before = human_bytes()
    ws = aa.AnnotationWorkspace(RUN, OUT)
    locks_before = [(x["annotation_id"], x["record_sha256"]) for x in ws._locks()]
    reports, res = full_run(Path("gen"))
    assert all(r["n_valid"] == 20 and r["n_invalid"] == 0 for r in reports) and res["n_sealed"] == 180
    assert human_bytes() == before
    ws = aa.AnnotationWorkspace(RUN, OUT)
    assert [(x["annotation_id"], x["record_sha256"]) for x in ws._locks()] == locks_before
    assert ws.verify_locks()["locked"] == {"primary": 180, "secondary": 0}
    assert ws.verify_human_snapshot()["n_primary_locked"] == 180
    st = ws.status()
    assert st["ai_proposals_sealed"] == 180 and st["revealed"] == 0 and st["design"] == "single_human_annotator"
    assert not (OUT / "reveals").exists() and not (OUT / "comparisons").exists()


def test_snapshot_detects_any_change_to_human_files(amended):
    p = OUT / "human" / "locks.jsonl"
    p.write_bytes(p.read_bytes() + b"\n")                        # even a blank line changes the file hash
    with pytest.raises(aa.AssistError, match="changed since the amendment"):
        aa.AnnotationWorkspace(RUN, OUT).verify_human_snapshot()


# ------------------------------------------------------------------------------------------------ proposals: AI, sealed
def test_sealed_proposals_are_ai_and_not_ground_truth(amended):
    full_run(Path("gen"))
    sealed = [json.loads(l) for f in sorted((OUT / "ai_proposals_sealed").glob("batch_*.jsonl"))
              for l in f.read_text().splitlines()]
    assert len(sealed) == 180 and len({x["annotation_id"] for x in sealed}) == 180
    for x in sealed:
        assert x["is_ground_truth"] is False and x["annotation_method"] == "ai_assisted_proposal"
        assert x["is_synthetic"] is False and x["model_name"] == "claude-test-model"
        with pytest.raises(ValueError):
            Annotation(**x)                                       # can never be read as a human annotation
    rec = json.loads((OUT / "ai_proposal_generation" / "generation_record.json").read_text())
    assert rec["n_sealed"] == 180 and rec["revealed"] is False and rec["is_ground_truth"] is False
    with pytest.raises(aa.AssistError, match="already exist|immutable"):
        gp.seal(Path("gen"), RUN, OUT)


@pytest.mark.parametrize("mutate, match", [
    (lambda b, d: {**d, "spans": [{**d["spans"][0], "text": "600 metres long"}]}, "not found verbatim"),
    (lambda b, d: {**d, "spans": [{**d["spans"][0], "category": "made_up"}]}, "category"),
    (lambda b, d: {**d, "spans": [{**d["spans"][0], "context_evidence": None}]}, "must cite"),
    (lambda b, d: {**d, "spans": [{**d["spans"][0], "context_evidence": "is 900 metres long"}]}, "verbatim"),
    (lambda b, d: {**d, "spans": []}, "at least one span"),
    (lambda b, d: {**d, "decision": "not_hallucinated"}, "only allowed"),
    (lambda b, d: {**d, "supported_spans": [{"text": "500 metres", "context_evidence": "opened in 1990"}]}, "overlap"),
    (lambda b, d: {**d, "confidence": 7}, "confidence"),
    (lambda b, d: {**d, "human_label": "x"}, "unexpected draft fields"),
    (lambda b, d: {**d, "spans": [{**d["spans"][0], "occurrence": 2}]}, "occurs 1 time"),
])
def test_invalid_drafts_are_rejected_and_never_sealed(amended, mutate, match):
    gen = Path("gen")
    gp.prepare(gen, RUN, OUT)
    first = {}

    def once(b, d):
        if b == "batch_01" and "x" not in first:
            first["x"] = d["annotation_id"]
            return mutate(b, d)
    write_drafts(gen, once)
    r = gp.validate(gen, "batch_01", "m")
    assert r["n_invalid"] == 1 and r["n_valid"] == 19 and match in r["errors"][first["x"]]
    assert not (gen / "proposals" / "batch_01.jsonl").exists() and (gen / "reports" / "batch_01_errors.json").exists()
    with pytest.raises(aa.AssistError, match="no validated proposals"):
        gp.seal(gen, RUN, OUT)
    assert not (OUT / "ai_proposals_sealed").exists()


def test_missing_items_and_mixed_models_are_refused(amended):
    gen = Path("gen")
    gp.prepare(gen, RUN, OUT)
    write_drafts(gen, lambda b, d: None if not (b == "batch_02" and d["annotation_id"] < "ann_8") else {"skip": 1})
    lines = [l for l in (gen / "drafts" / "batch_02.jsonl").read_text().splitlines() if '"skip"' not in l]
    (gen / "drafts" / "batch_02.jsonl").write_text("\n".join(lines) + "\n")
    assert "missing draft" in json.dumps(gp.validate(gen, "batch_02", "m")["errors"])
    write_drafts(gen)
    for k in range(1, 10):
        gp.validate(gen, f"batch_{k:02d}", "model-a" if k < 9 else "model-b")
    with pytest.raises(aa.AssistError, match="model identities"):
        gp.seal(gen, RUN, OUT)


def test_tampered_generation_input_is_refused(amended):
    gen = Path("gen")
    gp.prepare(gen, RUN, OUT)
    write_drafts(gen)
    f = gen / "inputs" / "batch_03_input.jsonl"
    f.write_text(f.read_text().replace("300 metres", "500 metres", 1))
    with pytest.raises(aa.AssistError, match="differs"):
        gp.validate(gen, "batch_03", "m")


# ------------------------------------------------------------------------------------------------ amendment gates
def test_amendment_requires_all_180_locked_and_nothing_revealed(tmp_path, monkeypatch, proj):
    ws = aa.AnnotationWorkspace(RUN, OUT)
    other = Path("results/annotation/partial")
    shutil.copytree(OUT, other)
    lines = (other / "human" / "primary.jsonl").read_text().splitlines()[:-1]
    locks = (other / "human" / "locks.jsonl").read_text().splitlines()[:-1]
    (other / "human" / "primary.jsonl").write_text("\n".join(lines) + "\n")
    (other / "human" / "locks.jsonl").write_text("\n".join(locks) + "\n")
    with pytest.raises(aa.AssistError, match="179 of 180"):
        aa.AnnotationWorkspace(RUN, other).write_single_annotator_amendment()
    p = ws.write_single_annotator_amendment()
    doc = json.loads(p.read_text())
    assert doc["design"] == "single_human_annotator" and doc["human_snapshot"]["n_primary_locked"] == 180
    assert any("no Cohen's kappa" in c for c in doc["changes"])
    with pytest.raises(aa.AssistError, match="never overwritten"):
        ws.write_single_annotator_amendment()
    doc["design"] = "two"
    p.write_text(json.dumps(doc))
    with pytest.raises(aa.AssistError, match="not a valid, unchanged amendment"):
        aa.AnnotationWorkspace(RUN, OUT).single_annotator()


def test_amendment_closes_second_annotator_agreement_and_reveal(amended):
    ws = aa.AnnotationWorkspace(RUN, OUT)
    it = ws.items[ws.sample[0]]
    rec = {"annotation_id": ws.sample[0], "role": "secondary", "saved_at": T0.isoformat(),
           "annotation": {"request_id": ws.sample[0], "response_sha256": it["response_sha256"], "annotator_id": "H2",
                          "annotator_type": "human", "guidelines_version": "hybrid-annotation-v1",
                          "annotated_at": T0.isoformat(), "decision": "not_hallucinated", "is_synthetic": True}}
    with pytest.raises(aa.AssistError, match="no second-annotator records"):
        ws.save_human("secondary", [rec])
    with pytest.raises(aa.AssistError, match="no inter-annotator agreement"):
        ws.compute_agreement()
    with pytest.raises(aa.AssistError, match="no second-annotator package"):
        sa.build_package(RUN, OUT, Path("pkgs"))
    with pytest.raises(core.AppError, match="second-annotator workspace is closed"):
        core.AnnotationSession(RUN, OUT, "secondary", "H2")
    full_run(Path("gen"))
    before = human_bytes()
    with pytest.raises(aa.AssistError, match="not been approved"):
        ws.reveal("batch_01")
    app = core.AnnotationSession(RUN, OUT, "primary", "H1")
    aid = app.order[0]
    assert app.proposal_status(aid) == "reveal_not_approved"
    with pytest.raises(core.AppError, match="explicitly approved"):
        app.reveal(aid)
    assert not (OUT / "reveals").exists() and not (OUT / "comparisons").exists() and human_bytes() == before
    with pytest.raises(aa.AssistError, match="approval phrase"):
        ws.approve_reveal("yes")
    ws.approve_reveal(aa.REVEAL_APPROVAL_PHRASE)                  # only in this synthetic test
    assert app.proposal_status(aid) == "available"                # no second-annotator hold under the amendment


# ------------------------------------------------------------------------------------------------ real folder (read only)
@pytest.mark.skipif(not (Path(PROJECT) / REAL_OUT / "annotation_protocol_amendment_01.json").exists(),
                    reason="real amendment not present")
def test_real_human_lock_hashes_match_the_amendment_snapshot(monkeypatch):
    monkeypatch.chdir(PROJECT)
    before = {p.name: p.read_bytes() for p in (REAL_OUT / "human").iterdir()}
    ws = aa.AnnotationWorkspace(REAL_RUN, REAL_OUT)
    snap = ws.verify_human_snapshot()
    assert snap["ok"] and snap["n_primary_locked"] == 180 and snap["n_secondary_locked"] == 0
    assert ws.verify_locks()["locked"] == {"primary": 180, "secondary": 0}
    assert not ws.reveal_approved() and not (REAL_OUT / "reveals").exists() and not (REAL_OUT / "comparisons").exists()
    assert {p.name: p.read_bytes() for p in (REAL_OUT / "human").iterdir()} == before
