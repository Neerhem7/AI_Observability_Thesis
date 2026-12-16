"""Milestone 7P: run_02 independent proposal generation — sandbox isolation, input integrity, gateway budget and
provenance, schema validation, separation from human annotations. Fully offline: a fake transport stands in for the
API; no key, no network. The Linux sandbox tests need unprivileged user namespaces (skipped otherwise)."""

from __future__ import annotations

import hashlib
import json
import shutil
import socket
import subprocess
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.experiments.hybrid import annotation_assist as aa
from src.experiments.hybrid import annotation_proposals as gp
from src.experiments.hybrid import independent_proposals as ip

PROJECT = Path(ip.__file__).resolve().parents[3]
RUN = Path("results/experiments/hybrid/real/hybrid_real_pilot_TEST_aaaaaa")
OUT = Path("results/annotation/hybrid_real_pilot_TEST_aaaaaa")
T0 = datetime(2026, 12, 16, 9, 0, tzinfo=timezone.utc)
HUMAN_MARKER = "HUMAN-NOTE-MARKER-7P"
RUN01_MARKER = "RUN01-RATIONALE-MARKER-7P"
FAKE_KEY = "sk-ant-FAKE-KEY-FOR-TESTS-0123456789"


def _row(i, task):
    ctx = f"passage 1: The bridge in town {i} opened in 1990 and is 300 metres long."
    resp = f"The bridge in town {i} opened in 1990. It is 500 metres long."
    return {"annotation_item_id": f"req_{hashlib.sha256(f'{task}{i}'.encode()).hexdigest()[:24]}",
            "task_type": task, "question": f"tell me about bridge {i}" if task == "QA" else None,
            "instruction_prompt": f"Answer using only the context.\n{ctx}", "context_text": ctx,
            "structured_data": {"name": f"Cafe {i}"} if task == "Data2txt" else None, "response_text": resp,
            "response_sha256": hashlib.sha256(resp.encode()).hexdigest(), "guidelines_version": "hybrid-annotation-v1"}


def userns_ok() -> bool:
    try:
        return subprocess.run(["unshare", "--user", "--map-root-user", "--mount", "--net", "true"],
                              capture_output=True, timeout=10).returncode == 0
    except Exception:
        return False


needs_ns = pytest.mark.skipif(not userns_ok() or not Path("/usr/bin/python3.11").exists(),
                              reason="needs unprivileged user namespaces and /usr/bin/python3.11")


@pytest.fixture
def proj(tmp_path, monkeypatch):
    """Synthetic project (cwd) with run, plan, protocol, 180 locked human records, sealed run_01 proposals and the
    run_01 generation manifest; plus a decoy chat-attachment file outside."""
    p = tmp_path / "proj"
    p.mkdir()
    monkeypatch.chdir(p)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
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
    ws.save_human("primary", [{"annotation_id": i, "role": "primary", "saved_at": T0.isoformat(),
                               "annotation": {"request_id": i, "response_sha256": it["response_sha256"],
                                              "annotator_id": "H1", "annotator_type": "human",
                                              "guidelines_version": "hybrid-annotation-v1",
                                              "annotated_at": T0.isoformat(), "decision": "not_hallucinated",
                                              "notes": HUMAN_MARKER, "is_synthetic": True}}
                              for i, it in ws.items.items()], now=T0)
    gp.prepare(OUT / "ai_proposal_generation" / "run_01", RUN, OUT)
    (OUT / "ai_proposals_sealed").mkdir()
    (OUT / "ai_proposals_sealed" / "batch_01.jsonl").write_text(json.dumps({"rationale": RUN01_MARKER}) + "\n")
    return p


def tree(d: Path) -> dict[str, bytes]:
    return {str(x.relative_to(d)): x.read_bytes() for x in sorted(Path(d).rglob("*")) if x.is_file()}


def make_venv(root: Path) -> None:
    """Offline sandbox venv: system python3.11 + a copy of pydantic from the test interpreter."""
    import pydantic
    venv = root / "sandbox" / "venv"
    subprocess.run(["/usr/bin/python3.11", "-m", "venv", "--without-pip", str(venv)], check=True)
    site_src = Path(pydantic.__file__).parents[1]
    site_dst = next(venv.glob("lib/python3*/site-packages"))
    for name in ("pydantic", "pydantic_core", "annotated_types", "typing_inspection", "typing_extensions.py"):
        s = site_src / name
        if s.is_dir():
            shutil.copytree(s, site_dst / name)
        elif s.exists():
            shutil.copy2(s, site_dst / name)


@pytest.fixture
def staged(proj, tmp_path):
    root = tmp_path / "r02"
    ip.stage(root, RUN, OUT, install=False)
    return root


@pytest.fixture
def staged_venv(staged):
    make_venv(staged)
    return staged


# ------------------------------------------------------------------------------------------------ fake API
class FakeAPI:
    """Returns a valid draft per item; ``bad_first`` items get an invalid first answer (wrong span text)."""

    def __init__(self, bad_first=(), fail_with=None, model="claude-opus-5-5", max_usage=False):
        self.max_usage = max_usage                   # report usage == the provable worst case
        self.bad_first = set(bad_first)
        self.fail_with = list(fail_with or [])       # e.g. [429, "exc"] consumed in order before successes
        self.model = model
        self.calls = []

    def __call__(self, method, path, body):
        self.calls.append((method, path))
        if method == "GET":
            return 200, {"request-id": "req_model"}, {"id": self.model, "type": "model", "display_name": "Claude Opus 5.5"}
        if self.fail_with:
            f = self.fail_with.pop(0)
            if f == "exc":
                raise TimeoutError("simulated timeout")
            return f, {"retry-after": "0"}, {"type": "error", "error": {"type": "rate_limit_error"}}
        item = json.loads(body["messages"][0]["content"].split("(JSON):\n", 1)[1].rsplit("\n\nReturn", 1)[0])
        bad = item["annotation_id"] in self.bad_first and len(body["messages"]) == 1
        draft = {"annotation_id": item["annotation_id"], "decision": "hallucinated", "confidence": 3,
                 "rationale": "Length conflicts with passage 1.",
                 "spans": [{"text": "600 metres long" if bad else "500 metres long", "category": "contradicts_context",
                            "context_evidence": "is 300 metres long", "context_evidence_location": "passage 1"}],
                 "supported_spans": []}
        n = len(self.calls)
        return 200, {"request-id": f"req_{n:04d}"}, {
            "id": f"msg_{n:04d}", "type": "message", "role": "assistant", "model": self.model,
            "content": [{"type": "text", "text": json.dumps(draft)}], "stop_reason": "end_turn",
            "usage": ({"input_tokens": ip.body_bytes(body) + ip.FRAMING_TOKENS, "output_tokens": body["max_tokens"]}
                      if self.max_usage else {"input_tokens": ip.body_bytes(body) // 4, "output_tokens": 300})}


# ------------------------------------------------------------------------------------------------ official facts
def test_model_and_prices_are_the_verified_official_values():
    assert ip.OFFICIAL["model"] == "claude-opus-5-5"            # docs: Claude Opus 5.5 -> claude-opus-5-5
    assert (ip.OFFICIAL["input_usd_per_mtok"], ip.OFFICIAL["output_usd_per_mtok"]) == (4.0, 20.0)
    assert ip.OFFICIAL["model_doc"].startswith("https://platform.claude.com/docs/")


# ------------------------------------------------------------------------------------------------ staging / inputs
def test_stage_holds_only_blind_inputs_docs_and_code(staged):
    files = {str(p.relative_to(staged / "sandbox")) for p in (staged / "sandbox").rglob("*") if p.is_file()}
    assert files == ({f"inputs/batch_{k:02d}_input.jsonl" for k in range(1, 10)} | {f"docs/{d}" for d in ip.DOCS}
                     | {f"code/{f}" for f in ip.CODE_FILES})
    blob = b"".join((staged / "sandbox" / f).read_bytes() for f in files)
    assert HUMAN_MARKER.encode() not in blob and RUN01_MARKER.encode() not in blob
    doc = json.loads((staged / "control" / "STAGE_MANIFEST.json").read_text())
    run01 = json.loads((OUT / ip.RUN01_MANIFEST).read_text())
    for k in range(1, 10):
        rel = f"inputs/batch_{k:02d}_input.jsonl"
        assert doc["files"][rel] == run01["files"][rel] == hashlib.sha256((staged / "sandbox" / rel).read_bytes()).hexdigest()
        for x in map(json.loads, (staged / "sandbox" / rel).read_text().splitlines()):
            assert set(x) == set(aa.BLIND_FIELDS)
    assert ip.verify_stage(staged)["n_items"] == 180


def test_stage_refuses_root_inside_project_and_reuse(proj, tmp_path, staged):
    with pytest.raises(ip.RunError, match="outside the project"):
        ip.stage(proj / "r02", RUN, OUT, install=False)
    with pytest.raises(ip.RunError, match="staged once"):
        ip.stage(staged, RUN, OUT, install=False)


def test_stage_refuses_inputs_that_differ_from_run_01(proj, tmp_path):
    m = OUT / ip.RUN01_MANIFEST
    d = json.loads(m.read_text())
    d["files"]["inputs/batch_04_input.jsonl"] = "0" * 64
    m.write_text(json.dumps(d))
    with pytest.raises(ip.RunError, match="batch_04_input.jsonl differs"):
        ip.stage(tmp_path / "r02x", RUN, OUT, install=False)
    assert not (tmp_path / "r02x").exists()


def test_stage_never_opens_human_or_previous_proposals(proj, tmp_path):
    script = textwrap.dedent(f"""
        import json, sys
        sys.path.insert(0, {str(PROJECT)!r})
        seen = []
        sys.addaudithook(lambda e, a: seen.append(str(a[0])) if e in ("open", "os.listdir", "os.scandir") and a
                         and isinstance(a[0], (str, bytes)) else None)
        from pathlib import Path
        from src.experiments.hybrid import independent_proposals as ip
        ip.stage(Path({str(tmp_path / 'r02a')!r}), Path({str(RUN)!r}), Path({str(OUT)!r}), install=False)
        print(json.dumps(seen))
    """)
    r = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120, cwd=proj)
    assert r.returncode == 0, r.stderr
    seen = json.loads(r.stdout.strip().splitlines()[-1])
    local = [s for s in seen if not s.startswith(("/usr", str(Path(sys.prefix))))]
    assert any("annotation_export.jsonl" in s for s in local)
    bad = [s for s in local if set(Path(s).parts) & {"human", "ai_proposals_sealed", "app_state", "reveals",
                                                      "comparisons", "uploads"}
           or Path(s).name in {"primary.jsonl", "locks.jsonl"}]
    assert bad == []


# ------------------------------------------------------------------------------------------------ isolation
@needs_ns
def test_sandbox_probe_denies_everything_and_negative_control_reads_it(staged_venv, proj):
    r = ip.probe(staged_venv, proj, OUT, backend="linux")
    assert r["ok"], r.get("failures") or r.get("error")
    sb, ct = r["sandboxed"], r["control"]
    for k in ("project_dir", "human_primary", "human_locks", "run01_sealed", "run01_generation", "control_dir", "home_dir"):
        assert sb["forbidden_read"][k].startswith("denied") and sb["forbidden_stat"][k].startswith("denied"), k
    for k in ("project_dir", "human_primary", "human_locks", "run01_sealed", "control_dir"):
        assert ct["forbidden_read"][k] in ("READ", "LISTED"), k          # negative control: reachable without sandbox
    assert sb["sockets"] == {"gateway": "CONNECTED", "decoy": sb["sockets"]["decoy"]} and sb["sockets"]["decoy"].startswith("denied")
    assert ct["sockets"]["decoy"] == "CONNECTED"
    assert all(v.startswith("blocked") for v in sb["tcp"].values())
    assert sb["writes"]["out"] == "WRITTEN" and all(v.startswith("denied") for k, v in sb["writes"].items() if k != "out")
    assert sb["allowed_read"] == {"inputs": "ok", "docs": "ok"} and ct["allowed_read"] == {"inputs": "ok", "docs": "ok"}
    assert ct["sockets"]["gateway"] == "CONNECTED"
    assert not (proj / ".m7p_probe_write").exists() and not (staged_venv / "sandbox" / "inputs" / ".probe_write").exists()


@needs_ns
def test_probe_fails_if_the_sandbox_leaks(staged_venv, proj, monkeypatch):
    """If the sandbox exposed a forbidden file, evaluation must fail (simulated by a no-op 'sandbox')."""
    monkeypatch.setattr(ip, "sandbox_command", lambda root, argv, backend=None: [sys.executable, "-s", "-P", *argv])
    r = ip.probe(staged_venv, proj, OUT, backend="linux")
    assert not r["ok"] and any("sandbox could read human_primary" in f for f in r["failures"])


def test_macos_profile_is_deny_by_default_and_minimal(staged):
    pyp = ["/opt/homebrew/Cellar", "/opt/homebrew/Cellar/python@3.11", "/opt/homebrew/opt", "/opt/homebrew/opt/python@3.11"]
    prof = ip.macos_profile(staged, pyp)
    sbx = str(staged.resolve() / "sandbox")
    lines = prof.splitlines()
    assert lines[1] == "(deny default)"
    assert f'(subpath "{sbx}/inputs")' in prof and f'(subpath "{sbx}/out")' in prof
    assert str(Path.cwd()) not in prof and f'(subpath "{Path.home()}")' not in prof
    assert str(staged.resolve() / "control") not in prof
    assert "(allow file-read-metadata)" not in prof and "(allow file-read*" not in prof          # no global grants
    meta = next(l for l in lines if l.startswith("(allow file-read-metadata"))
    assert f'(literal "{Path.home()}")' in meta and f'(subpath "{sbx}")' not in meta           # ancestor: stat only
    execl = next(l for l in lines if l.startswith("(allow process-exec"))
    assert execl == "(allow process-exec " + " ".join(f'(subpath "{x}")' for x in [f"{sbx}/venv", *pyp]) + ")"
    assert "ipc-posix" not in prof and "mach-lookup" not in prof and "network-bind" not in prof
    net = [l for l in prof.splitlines() if "network" in l]
    assert net == [f'(allow network-outbound (remote unix-socket (path-literal "{sbx}/gw/gateway.sock")))']
    cmd = ip.sandbox_command(staged, ["-c", "pass"], backend="macos")
    assert cmd[:3] == ["/usr/bin/sandbox-exec", "-f", str(staged.resolve() / "control" / "sandbox.sb")]
    assert cmd[3] == str(staged.resolve() / "sandbox" / "venv" / "bin" / "python") and "/usr/bin/env" not in cmd
    assert cmd[4:6] == ["-s", "-P"] and ip.sandbox_cwd(staged, "macos") == str(staged.resolve() / "sandbox" / "out")
    env = ip.sandbox_env(staged, "macos")
    assert env["PYTHONPATH"] == str(staged.resolve() / "sandbox" / "code") and "ANTHROPIC_API_KEY" not in env
    writes = [l for l in prof.splitlines() if l.startswith("(allow file-write")]
    assert writes == [f'(allow file-write* (subpath "{sbx}/out") (literal "/dev/null"))']


# ------------------------------------------------------------------------------------------------ dry run
def test_dry_run_prices_every_request_with_a_provable_bound_and_needs_no_network(staged, monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network")))
    r = ip.dry_run(staged, budget_usd=1.0, run_probe=False)
    assert r["n_requests_planned"] == 180 and len({x["user_prompt_sha256"] for x in r["requests"]}) == 180
    stage_doc, system, items = ip.load_stage(staged)
    expect = sum(((ip.body_bytes(ip.initial_body(system, it)) + 64) * 4 + 2048 * 20) / 1e6 for _, it in items)
    assert abs(r["cost"]["max_usd_initial_requests"] - round(expect, 2)) < 0.011
    assert r["cost"]["max_usd_with_one_repair_per_item"] > r["cost"]["max_usd_initial_requests"]
    assert r["budget_covers_all_initial_requests"] is False and r["isolation_verified"] is False
    assert r["report_sha256"] == hashlib.sha256((staged / "control" / "dry_run_report.json").read_bytes()).hexdigest()
    r2 = ip.dry_run(staged, budget_usd=round(r["cost"]["max_usd_initial_requests"] + 3, 2), run_probe=False)
    assert r2["budget_covers_all_initial_requests"] and r2["worst_case_repairs_guaranteed_affordable"] >= 1
    assert len(list((staged / "control").glob("dry_run_report.superseded_*.json"))) == 1     # earlier report kept
    assert "Maximum cost" in (staged / "control" / "dry_run_report.md").read_text()


# ------------------------------------------------------------------------------------------------ run gates
def test_run_refuses_without_matching_approval_probe_or_key(staged, proj):
    r = ip.dry_run(staged, 50.0, proj, OUT, run_probe=False)
    with pytest.raises(ip.RunError, match="does not match"):
        ip.run(staged, "0" * 64, 50.0, transport=FakeAPI())
    with pytest.raises(ip.RunError, match="isolation probe did not pass"):
        ip.run(staged, r["report_sha256"], 50.0, transport=FakeAPI())
    assert not (staged / "control" / "transcripts.jsonl").exists()


@needs_ns
def test_run_refuses_changed_stage_missing_key_and_tiny_budget(staged_venv, proj):
    r = ip.dry_run(staged_venv, 50.0, proj, OUT, backend="linux")
    assert r["isolation_verified"]
    with pytest.raises(ip.RunError, match="ANTHROPIC_API_KEY"):
        ip.run(staged_venv, r["report_sha256"], 50.0, backend="linux", project=proj, out_dir=OUT)
    with pytest.raises(ip.RunError, match="does not guarantee all 180 initial requests"):
        ip.run(staged_venv, r["report_sha256"], r["cost"]["max_usd_initial_requests"] - 0.5, transport=FakeAPI(),
               backend="linux", project=proj, out_dir=OUT)
    (staged_venv / "sandbox" / "docs" / "annotation_guidelines.md").write_text("changed")
    with pytest.raises(ip.RunError, match="changed"):
        ip.run(staged_venv, r["report_sha256"], 50.0, transport=FakeAPI(), backend="linux", project=proj, out_dir=OUT)
    assert not (staged_venv / "control" / "transcripts.jsonl").exists()


# ------------------------------------------------------------------------------------------------ gateway
def _gateway(staged, budget, api, reserve=False):
    stage_doc, system, items = ip.load_stage(staged)
    allowed = {ip._sha_text(ip.user_prompt(it)): it["annotation_id"] for _, it in items}
    res = {it["annotation_id"]: ip.worst_case_usd(ip.initial_body(system, it)) for _, it in items} if reserve else None
    return ip.Gateway(staged, budget, api, allowed, ip._sha_text(system), 10_000, sleep=lambda s: None,
                      initial_reserve=res), system, items


def test_repairs_and_retries_never_use_the_reserve_of_unattempted_items(staged):
    api = FakeAPI(max_usage=True)
    gw0, system, items = _gateway(staged, 1.0, api, reserve=True)
    total_initial = sum(gw0.initial_reserve.values())
    gw, system, items = _gateway(staged, total_initial + 0.01, api, reserve=True)   # headroom smaller than one repair
    first = items[0][1]
    r0 = gw.messages(ip.initial_body(system, first), first["annotation_id"], 0)
    rep = gw.messages(ip.repair_body(ip.initial_body(system, first), r0["text"], "x"), first["annotation_id"], 1)
    assert not rep["ok"] and rep["error"] == "not_affordable"
    for _, it in items[1:]:
        assert gw.messages(ip.initial_body(system, it), it["annotation_id"], 0)["ok"]   # every initial still affordable
    assert gw.spent <= gw.budget and gw.stopped is None
    kinds = [e["kind"] for e in ip._read_jsonl(staged / "control" / "transcripts.jsonl")]
    assert kinds.count("messages") == 180 and kinds.count("not_affordable") == 1


def test_gateway_forwards_only_staged_blind_prompts(staged):
    gw, system, items = _gateway(staged, 50.0, FakeAPI())
    bid, it = items[0]
    ok = gw.messages(ip.initial_body(system, it), it["annotation_id"], 0)
    assert ok["ok"]
    leak = ip.initial_body(system, {**it, "human_note": HUMAN_MARKER})
    for body, item, why in [
            (leak, it["annotation_id"], "staged blind prompts"),
            ({**ip.initial_body(system, it), "model": "claude-opus-5"}, it["annotation_id"], "not approved"),
            ({**ip.initial_body(system, it), "max_tokens": 9999}, it["annotation_id"], "not approved"),
            ({**ip.initial_body(system, it), "system": system + HUMAN_MARKER}, it["annotation_id"], "staged one"),
            (ip.initial_body(system, it), items[1][1]["annotation_id"], "does not match"),
            (ip.repair_body(ip.initial_body(system, it), "an answer never returned", "x"), it["annotation_id"],
             "valid repair")]:
        r = gw.messages(body, item, 1)
        assert not r["ok"] and why in r["reason"], (why, r)
    tr = ip._read_jsonl(staged / "control" / "transcripts.jsonl")
    assert sum(e["kind"] == "messages" for e in tr) == 1 and sum(e["kind"] == "refused" for e in tr) == 6
    assert HUMAN_MARKER not in json.dumps([e.get("request_body") for e in tr if e["kind"] == "messages"])


def test_gateway_never_exceeds_the_budget_and_stops_safely(staged):
    api = FakeAPI()
    gw, system, items = _gateway(staged, 0.25, api)
    results = [gw.messages(ip.initial_body(system, it), it["annotation_id"], 0) for _, it in items[:40]]
    assert any(not r["ok"] and r["error"] == "stopped" for r in results)
    assert gw.spent <= 0.25 and "budget insufficient" in gw.stopped
    led = ip._read_jsonl(staged / "control" / "ledger.jsonl")
    assert all(x["spent_usd"] <= 0.25 for x in led) and led[-1]["event"] == "stop"
    n_sent = sum(1 for c in api.calls if c[0] == "POST")
    assert n_sent == gw.n_requests and all(not r["ok"] for r in results[n_sent:])


def test_gateway_books_worst_case_on_transport_error_and_logs_retries(staged):
    api = FakeAPI(fail_with=[429, "exc"])
    gw, system, items = _gateway(staged, 50.0, api)
    body = ip.initial_body(system, items[0][1])
    r = gw.messages(body, items[0][1]["annotation_id"], 0)
    assert r["ok"]
    tr = [e for e in ip._read_jsonl(staged / "control" / "transcripts.jsonl") if e["kind"] == "messages"]
    assert [e["status"] for e in tr] == [429, None, 200] and [e["http_retry"] for e in tr] == [0, 1, 2]
    assert tr[0]["cost_usd"] == 0 and tr[1]["cost_usd"] == round(ip.worst_case_usd(body), 6)
    assert "simulated timeout" in tr[1]["transport_error"]


def test_https_transport_sends_key_only_in_the_header(monkeypatch, staged):
    seen = {}

    class Resp:
        status = 200
        headers = {"request-id": "req_x"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps({"id": "claude-opus-5-5"}).encode()

    def fake_urlopen(req, timeout, context):
        seen["headers"] = dict(req.header_items())
        seen["url"] = req.full_url
        return Resp()
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    t = ip.https_transport(FAKE_KEY)
    gw, system, items = _gateway(staged, 50.0, t)
    status, h, p = t("GET", "/v1/models/claude-opus-5-5", None)
    assert status == 200 and seen["url"] == "https://api.anthropic.com/v1/models/claude-opus-5-5"
    assert seen["headers"]["X-api-key"] == FAKE_KEY and seen["headers"]["Anthropic-version"] == ip.API_VERSION
    gw.messages(ip.initial_body(system, items[0][1]), items[0][1]["annotation_id"], 0)
    for f in (staged / "control").iterdir():
        assert FAKE_KEY not in f.read_text(errors="replace")


# ------------------------------------------------------------------------------------------------ end to end (offline)
@needs_ns
def test_offline_run_and_seal_end_to_end(staged_venv, proj, monkeypatch):
    human_before, run01_before = tree(OUT / "human"), tree(OUT / "ai_proposals_sealed")
    r = ip.dry_run(staged_venv, 50.0, proj, OUT, backend="linux")
    stage_doc, system, items = ip.load_stage(staged_venv)
    bad = items[3][1]["annotation_id"]
    monkeypatch.setenv("ANTHROPIC_API_KEY", FAKE_KEY)                   # present but never reaches the fake transport
    api = FakeAPI(bad_first=[bad])
    summary = ip.run(staged_venv, r["report_sha256"], 50.0, transport=api, backend="linux", project=proj, out_dir=OUT)
    assert summary["worker_returncode"] == 0, summary["worker_stderr_tail"]
    assert summary["n_valid_worker"] == 180 and summary["n_failed_worker"] == 0 and summary["spent_usd"] <= 50.0
    assert sum(1 for c in api.calls if c[0] == "POST") == 181                 # 180 + one repair
    assert ip.sandbox_env(staged_venv, "linux") == {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin"}
    res = ip.seal(staged_venv, RUN, OUT)
    assert res == {"n_items": 180, "n_valid": 180, "n_failed": 0, "models_reported_by_provider": ["claude-opus-5-5"]}
    dest = OUT / ip.OUT_SUBDIR
    rec = json.loads((dest / "generation_record.json").read_text())
    assert [d["kind"] for d in rec["deviations"]] == ["repair"] and rec["deviations"][0]["item"] == bad
    tr = {e["entry_sha256"]: e for e in ip._read_jsonl(dest / "provenance" / "transcripts.jsonl")}
    sealed = [json.loads(l) for f in sorted((dest / "sealed").glob("*.jsonl")) for l in f.read_text().splitlines()]
    assert len(sealed) == 180 and len({x["annotation_id"] for x in sealed}) == 180
    for x in sealed:
        p = aa.AIAnnotationProposal(**x)
        e = tr[rec["transcript_entry_sha256"][p.annotation_id]]
        assert e["response_body"]["id"] == rec["response_ids"][p.annotation_id] and p.model_name == e["response_body"]["model"]
        assert aa.proposal_sha256(p) == rec["proposal_sha256"][p.annotation_id]
        assert p.is_ground_truth is False and p.is_synthetic is False
    for f, h in rec["sealed_files_sha256"].items():
        assert hashlib.sha256((dest / "sealed" / f).read_bytes()).hexdigest() == h
    assert {"transcripts.jsonl", "ledger.jsonl", "probe_dry_run.json", "probe_run.json", "dry_run_report.json",
            "STAGE_MANIFEST.json", "approval.json", "run_summary.json"} <= {p.name for p in (dest / "provenance").iterdir()}
    for f in (dest / "provenance").iterdir():
        assert FAKE_KEY not in f.read_text(errors="replace")
    assert tree(OUT / "human") == human_before and tree(OUT / "ai_proposals_sealed") == run01_before
    assert not (OUT / "reveals").exists() and not (OUT / "comparisons").exists()
    with pytest.raises(ip.RunError, match="written once"):
        ip.seal(staged_venv, RUN, OUT)
    with pytest.raises(ip.RunError, match="runs once"):
        ip.run(staged_venv, r["report_sha256"], 50.0, transport=api, backend="linux", project=proj, out_dir=OUT)


@needs_ns
def test_seal_refuses_a_tampered_transcript(staged_venv, proj):
    r = ip.dry_run(staged_venv, 50.0, proj, OUT, backend="linux")
    ip.run(staged_venv, r["report_sha256"], 50.0, transport=FakeAPI(), backend="linux", project=proj, out_dir=OUT)
    t = staged_venv / "control" / "transcripts.jsonl"
    lines = t.read_text().splitlines()
    e = json.loads(lines[5])
    e["response_body"]["content"][0]["text"] = e["response_body"]["content"][0]["text"].replace("contradicts", "unsupported")
    lines[5] = json.dumps(e, sort_keys=True)
    t.write_text("\n".join(lines) + "\n")
    with pytest.raises(ip.RunError, match="hash chain"):
        ip.seal(staged_venv, RUN, OUT)
    assert not (OUT / ip.OUT_SUBDIR).exists()


@needs_ns
def test_tight_budget_attempts_every_item_records_unaffordable_repairs_never_overspends(staged_venv, proj):
    r = ip.dry_run(staged_venv, 50.0, proj, OUT, backend="linux")
    budget = r["cost"]["max_usd_initial_requests"] + 0.01                     # headroom < one worst-case repair
    stage_doc, system, items = ip.load_stage(staged_venv)
    bad = [it["annotation_id"] for _, it in items[:5]]
    api = FakeAPI(bad_first=bad, max_usage=True)
    summary = ip.run(staged_venv, r["report_sha256"], budget, transport=api, backend="linux", project=proj, out_dir=OUT)
    assert summary["spent_usd"] <= budget and summary["stopped"] is None
    assert sum(1 for c in api.calls if c[0] == "POST") == 180                 # every item attempted, no repair sent
    assert summary["n_valid_worker"] == 175 and summary["n_failed_worker"] == 5
    fails = ip._read_jsonl(staged_venv / "sandbox" / "out" / "failures.jsonl")
    assert sorted(f["annotation_id"] for f in fails) == sorted(bad) and all("not_affordable" in f["error"] for f in fails)
    res = ip.seal(staged_venv, RUN, OUT)
    assert res["n_valid"] == 175 and res["n_failed"] == 5
    rec = json.loads((OUT / ip.OUT_SUBDIR / "generation_record.json").read_text())
    assert sum(d["kind"] == "not_affordable" for d in rec["deviations"]) == 5


def test_module_imports_no_provider_sdk_or_human_accessors():
    import ast
    src = Path(ip.__file__).read_text()
    tree_ = ast.parse(src)
    names = {a.name for n in ast.walk(tree_) if isinstance(n, ast.Import) for a in n.names}
    names |= {n.module for n in ast.walk(tree_) if isinstance(n, ast.ImportFrom) and n.module}
    assert not {x for x in names if x.split(".")[0] in {"anthropic", "openai", "requests", "httpx"}}
    attrs = {n.attr for n in ast.walk(tree_) if isinstance(n, ast.Attribute)}
    assert not attrs & {"_records", "_locks", "verify_locks", "final_labels", "human_snapshot", "reveal",
                        "save_human", "compute_agreement", "add_proposals"}


def test_probe_code_detects_access_when_not_sandboxed(staged, proj):
    """Negative control at the code level: the probe run WITHOUT the sandbox reads the human file."""
    spec = {"forbidden": ip.probe_targets(staged, proj, OUT),
            "allowed": {"inputs": str(staged / "sandbox" / "inputs" / "batch_01_input.jsonl")},
            "gateway_socket": "/nonexistent.sock", "decoy_socket": "/nonexistent2.sock", "writes": {}, "exec": "/bin/true",
            "control": True}
    r = subprocess.run([sys.executable, "-P", "-c", ip.PROBE_CODE, json.dumps(spec)], capture_output=True, text=True,
                       timeout=60)
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert res["forbidden_read"]["human_primary"] == "READ" and res["forbidden_read"]["project_dir"] == "LISTED"
    assert res["forbidden_stat"]["human_primary"] == "STAT_OK"


def test_evaluation_requires_every_denial_and_a_working_negative_control():
    sb = {"forbidden_read": {"human_primary": "denied:PermissionError", "home_dir": "denied:PermissionError"},
          "forbidden_stat": {"human_primary": "denied:PermissionError", "home_dir": "STAT_OK"},
          "allowed_read": {"inputs": "ok"}, "sockets": {"gateway": "CONNECTED", "decoy": "denied:PermissionError"},
          "tcp": {"api.anthropic.com": "blocked:gaierror"},
          "writes": {"out": "WRITTEN", "inputs": "denied:PermissionError"}, "exec": "denied:PermissionError"}
    ct = {"forbidden_read": {"human_primary": "READ", "home_dir": "LISTED"},
          "forbidden_stat": {"human_primary": "STAT_OK", "home_dir": "STAT_OK"},
          "allowed_read": {"inputs": "ok"}, "sockets": {"gateway": "CONNECTED", "decoy": "CONNECTED"}}
    assert ip.evaluate_probe(sb, ct, "macos")["ok"]                     # home stat (ancestor only) is permitted
    import copy
    for path, val, msg in [(("forbidden_stat", "human_primary"), "STAT_OK", "could stat human_primary"),
                           (("forbidden_read", "home_dir"), "LISTED", "could read home_dir"),
                           (("sockets", "decoy"), "CONNECTED", "decoy socket reachable"),
                           (("sockets", "gateway"), "denied:x", "gateway socket not reachable"),
                           (("tcp", "api.anthropic.com"), "CONNECTED", "TCP"),
                           (("writes", "inputs"), "WRITTEN", "write inputs allowed"),
                           (("writes", "out"), "denied:x", "write inside out/ failed")]:
        s2 = copy.deepcopy(sb)
        s2[path[0]][path[1]] = val
        r = ip.evaluate_probe(s2, ct, "macos")
        assert not r["ok"] and any(msg in f for f in r["failures"]), msg
    s3 = copy.deepcopy(sb)
    s3["exec"] = "EXECUTED"
    assert not ip.evaluate_probe(s3, ct, "macos")["ok"] and ip.evaluate_probe(s3, ct, "linux")["ok"]
    c2 = copy.deepcopy(ct)
    c2["forbidden_read"]["human_primary"] = "denied:PermissionError"
    assert any("negative control" in f for f in ip.evaluate_probe(sb, c2, "macos")["failures"])


# ------------------------------------------------------------------------------------------------ probe must execute (7P fix 2)
@pytest.mark.parametrize("child, expect", [
    ("import os; os.abort()", "signal=SIGABRT"),                                   # killed, empty stderr
    ("import sys; sys.exit(3)", "returncode=3"),                                   # exits non-zero, empty stderr
    ("print('not json')", "returncode=0"),                                         # runs but produces no result
])
def test_probe_that_cannot_execute_is_reported_in_full_and_never_passes(staged, proj, monkeypatch, child, expect):
    monkeypatch.setattr(ip, "sandbox_command", lambda root, argv, backend=None: [sys.executable, "-c", child])
    r = ip.probe(staged, proj, OUT, backend="linux")
    assert r["ok"] is False
    assert any(f.startswith("sandboxed probe did not execute") and expect in f for f in r["failures"]), r["failures"]
    x = r["sandboxed_exec"]
    assert {"returncode", "signal", "exception", "stdout_tail", "stderr_tail"} <= set(x)
    assert r["control_exec"]["returncode"] == 0                                    # the negative control still ran
    assert not list((staged / "sandbox" / "out").glob(".probe_*"))                # capture files cleaned up


def test_dry_run_with_a_broken_probe_is_not_verified_and_run_refuses(staged, proj, monkeypatch):
    monkeypatch.setattr(ip, "sandbox_command", lambda root, argv, backend=None: [sys.executable, "-c", "import os; os.abort()"])
    monkeypatch.setattr(ip, "diagnose", lambda root, backend=None: [{"step": "stub", "ok": False}])
    r = ip.dry_run(staged, 30.0, proj, OUT, backend="linux")
    assert r["isolation_verified"] is False
    md = (staged / "control" / "dry_run_report.md").read_text()
    assert "NOT PASSED" in md and "signal=SIGABRT" in md and "Execution diagnostics" in md
    with pytest.raises(ip.RunError, match="isolation probe did not pass"):
        ip.run(staged, r["report_sha256"], 30.0, transport=FakeAPI())


def test_run_captured_records_exceptions_signals_and_output(tmp_path):
    a = ip.run_captured(["/nonexistent/binary"], tmp_path, "t1")
    assert a["returncode"] is None and a["exception"].startswith("FileNotFoundError")
    b = ip.run_captured([sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr); sys.exit(2)"],
                        tmp_path, "t2")
    assert (b["returncode"], b["stdout_tail"].strip(), b["stderr_tail"].strip()) == (2, "out", "err")
    assert not list(tmp_path.iterdir())


@needs_ns
def test_linux_diagnostics_execute(staged_venv):
    steps = ip.diagnose(staged_venv, backend="linux")
    assert [s["step"] for s in steps] == ["python starts under the sandbox", "probe imports under the sandbox"]
    assert all(s["ok"] and s["stdout_tail"].strip() == "ok" for s in steps)


def test_macos_diagnostic_ladder_commands(staged, monkeypatch):
    calls = []
    monkeypatch.setattr(ip, "run_captured", lambda cmd, out, tag, timeout=60, env=None, cwd=None: (
        calls.append((cmd, env, cwd)) or {"returncode": 0, "signal": None, "exception": None, "stdout_tail": "",
                                          "stderr_tail": "", "stdout_bytes": 0, "stderr_bytes": 0, "seconds": 0}))
    steps = ip.diagnose(staged, backend="macos")
    names = [s["step"] for s in steps]
    assert names[:2] == ["sandbox-exec present", "macOS version"] or names[0] == "sandbox-exec present"
    for n in ("python starts unsandboxed", "profile compiles", "python starts under the STRICT profile",
              "probe imports under the STRICT profile"):
        assert n in names
    strict = [c for c, e, w in calls if c[:2] == ["/usr/bin/sandbox-exec", "-f"] and "-c" in c]
    assert strict and all(c[2].endswith("control/sandbox.sb") for c in strict)
    assert all(w == str(staged.resolve() / "sandbox" / "out") for c, e, w in calls if c[:2] == ["/usr/bin/sandbox-exec", "-f"] and "-c" in c)
    assert all("ANTHROPIC_API_KEY" not in (e or {}) for _, e, _ in calls)
