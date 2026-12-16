"""Milestone 7E: real-inference pilot runner, tested without any network call.

The "real" code path is exercised with the project's own ``OpenAIProvider`` on a
fake in-memory client (no SDK import, no HTTP). Those records are written only
to ``tmp_path``. ``MockProvider`` runs exercise the simulated path.
"""

from __future__ import annotations

import copy
import json
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.llm.base import LLMRequest, ProviderError, ProviderErrorKind
from src.llm.mock_provider import MockProvider
from src.llm.openai_provider import OpenAIProvider
from src.experiments.hybrid import pilot_runner as pr
from src.experiments.hybrid.budget import (BudgetConfigError, Ledger, attempt_cost_bound, input_token_upper_bound,
                                           normalise_pricing, require_complete_pricing)
from src.experiments.hybrid.experiment_spec import APPROVAL_PHRASE, GateRefused, PilotSpec
from src.experiments.hybrid.features import family_allowlist
from tests.conftest import REFERENCE_RETRY, isolate_hybrid

MODEL = "gpt-6.2-sol"
KEY = "sk-test-0123456789abcdefghijKLMN"     # fake value used to prove it never reaches any output
ENV = {"OPENAI_API_KEY": KEY}


# --------------------------------------------------------------------------- fixtures
def _sources():
    out = []
    for i in range(40):
        for task, corpus in (("QA", "MARCO"), ("Summary", "CNN/DM"), ("Data2txt", "Yelp")):
            split = "test" if i >= 30 else "train"
            if task == "QA":
                info = {"question": f"what is item {i}?", "passages": f"passage {i % 28}: item facts"}
                prompt = f"Briefly answer the following question:\nwhat is item {i}?\n{info['passages']}"
            elif task == "Summary":
                info = f"Article number {i}. Something happened."
                prompt = f"Summarize the following news within 50 words:\n{info}"
            else:
                info = {"name": f"Business {i}", "city": "Town"}
                prompt = f"Write an objective overview about the following local business: {json.dumps(info)}"
            out.append({"source_id": f"{task}{i}", "task_type": task, "source": corpus, "split": split,
                        "prompt": prompt, "source_info": info})
    return out


@pytest.fixture
def cfg(project_config, tmp_path):
    c = copy.deepcopy(project_config)
    src = tmp_path / "sources.jsonl"
    src.write_text("".join(json.dumps(s) + "\n" for s in _sources()), encoding="utf-8")
    hx = c["hybrid_experiment"]
    hx["sources_file"] = str(src)
    hx["runner"]["results_dir"] = str(tmp_path / "results")
    hx["pilot"]["sources_per_task"] = {"QA": 4, "Summary": 4, "Data2txt": 4}
    hx["pilot"]["partition_fractions"] = {"train": 0.5, "validation": 0.25, "test": 0.25}
    isolate_hybrid(c, retry={**REFERENCE_RETRY, "initial_backoff_seconds": 0.0})   # closed gates, 3 retries
    return c


def pilot_root(c):
    return Path(c["hybrid_experiment"]["runner"]["results_dir"])


def ensure_pilot_ledger(c):
    """Test setup equivalent of the one-time `pilot-ledger-init` (real pilot runs fail closed without it)."""
    if not (pilot_root(c) / "real_budget_ledger.jsonl").exists():
        pr.cl.init_ledger(pilot_root(c), pr.PILOT_HARD_CEILINGS, pr.cl.PILOT)


def approve(c, max_requests=12, max_cost=5.0, ack=None):
    """Open the pilot gate with the fresh acknowledgement for the CURRENT ledger state."""
    c = copy.deepcopy(c)
    ensure_pilot_ledger(c)
    c["hybrid_experiment"]["pilot"]["gate"] = {
        "approved": True, "max_requests": max_requests, "max_cost": max_cost, "currency": "USD",
        "acknowledgement": ack or pr.pilot_approval_phrase(max_requests, float(max_cost), "USD",
                                                           pr.cl.head(pilot_root(c)))}
    return c


def renew(c):
    """Re-acknowledge for the current ledger head (what the user does before each new session)."""
    g = c["hybrid_experiment"]["pilot"]["gate"]
    if not g.get("approved"):
        return c
    return approve(c, g["max_requests"], g["max_cost"])


def ok(text="A new generated answer.", inp=100, out=20, usage=True, incomplete=None):
    u = (SimpleNamespace(input_tokens=inp, output_tokens=out, total_tokens=inp + out,
                         input_tokens_details=SimpleNamespace(cached_tokens=0),
                         output_tokens_details=SimpleNamespace(reasoning_tokens=7)) if usage else None)
    return SimpleNamespace(output_text=text, usage=u, status="incomplete" if incomplete else "completed",
                           incomplete_details=SimpleNamespace(reason=incomplete) if incomplete else None,
                           model=MODEL + "-2026-06-01", id="resp_fake")


class FakeClient:
    """``client.responses.create(**kw)``: pops a scripted item per call (default: ``ok()``)."""

    def __init__(self, script=()):
        self.script = deque(script)
        self.calls = []
        self.responses = self

    def create(self, **kw):
        self.calls.append(kw)
        item = self.script.popleft() if self.script else ok()
        if isinstance(item, BaseException):
            raise item
        return item


def real(script=()):
    client = FakeClient(script)
    return OpenAIProvider(MODEL, client=client), client


def run(c, provider, **kw):
    return pr.execute(renew(c), provider=provider, confirm_real_run=True, env=ENV, sleep=lambda s: None, **kw)


def folder_text(folder):
    return "".join(p.read_text(encoding="utf-8") for p in Path(folder).iterdir() if p.is_file())


# --------------------------------------------------------------------------- configuration
def test_project_config_model_pricing_and_closed_gate(project_config):
    spec, settings, _ = pr.load_settings(project_config)
    assert (spec.provider, spec.model, spec.api_key_env, spec.seed) == ("openai", MODEL, "OPENAI_API_KEY", 42)
    assert spec.sources_per_task == {"QA": 60, "Summary": 60, "Data2txt": 60} and spec.n_requests == 180
    p = require_complete_pricing(spec.pricing, MODEL)
    assert p["input_per_1k_tokens"] == pytest.approx(0.002) and p["output_per_1k_tokens"] == pytest.approx(0.010)
    assert "developers.openai.com/api/docs/pricing" in p["source"] and p["retrieved"]
    assert spec.gate.approved is False and spec.gate.max_cost is None and spec.gate.max_requests is None
    assert spec.generation.temperature is None and settings.capabilities.temperature == "unknown"


def test_pricing_normalisation_and_cost():
    with pytest.raises(BudgetConfigError):
        normalise_pricing({"input_per_1m_tokens": 2, "input_per_1k_tokens": 0.002})
    with pytest.raises(BudgetConfigError):
        require_complete_pricing({"input_per_1m_tokens": 2.0}, MODEL)
    with pytest.raises(BudgetConfigError):
        require_complete_pricing({"input_per_1m_tokens": 2, "output_per_1m_tokens": 10, "currency": "USD",
                                  "source": "x", "applies_to_model": "other"}, MODEL)
    p = normalise_pricing({"input_per_1m_tokens": 2.0, "output_per_1m_tokens": 10.0})
    assert attempt_cost_bound(1_000_000, 1_000_000, p) == pytest.approx(12.0)
    assert input_token_upper_bound(["héllo", None], 10) == 6 + 10     # UTF-8 bytes + overhead


def test_unsupported_generation_parameters_refused(cfg):
    c = copy.deepcopy(cfg)
    c["hybrid_experiment"]["pilot"]["generation"]["temperature"] = 0.0
    with pytest.raises(pr.UnsupportedParameter):
        pr.dry_run(c, env={})
    c["hybrid_experiment"]["runner"]["capabilities"]["temperature"] = "unsupported"
    with pytest.raises(pr.UnsupportedParameter):
        pr.dry_run(c, env={})
    c["hybrid_experiment"]["runner"]["capabilities"]["temperature"] = "supported"
    s = pr.dry_run(c, env={})
    rec = json.loads(Path(s["folder"], "requests.jsonl").read_text().splitlines()[0])
    assert rec["parameters_sent"]["temperature"] == 0.0


def test_openai_body_has_no_instructions_without_system_prompt():
    prov, _ = real()
    body = prov.build_kwargs(LLMRequest(system_prompt="", user_prompt="u", model=MODEL, max_output_tokens=10))
    assert "instructions" not in body and "temperature" not in body and "top_p" not in body
    assert prov.build_kwargs(LLMRequest(system_prompt="s", user_prompt="u", model=MODEL))["instructions"] == "s"


# --------------------------------------------------------------------------- dry run
def test_dry_run_makes_no_calls_and_is_deterministic(cfg, monkeypatch):
    import src.llm.openai_provider as op

    def boom():
        raise AssertionError("SDK imported during dry run")
    monkeypatch.setattr(op, "_import_openai", boom)
    monkeypatch.setattr(pr, "make_real_provider", lambda spec: (_ for _ in ()).throw(AssertionError("provider built")))
    a = pr.dry_run(cfg, stamp="20000101T000000Z", env={})
    b = pr.dry_run(cfg, stamp="20000101T000001Z", env={})
    assert a["api_calls_made"] == 0 and a["all_checks_passed"] and a["planned_requests"] == 12
    ma = json.loads(Path(a["folder"], "source_manifest.json").read_text())
    mb = json.loads(Path(b["folder"], "source_manifest.json").read_text())
    assert ma == mb and ma["seed"] == 42
    assert a["gate"]["would_allow_real_run"] is False
    with pytest.raises(FileExistsError):
        pr.dry_run(cfg, stamp="20000101T000000Z", env={})


def test_dry_run_reports_required_acknowledgement(cfg):
    s = pr.dry_run(approve(cfg), env=ENV)
    assert s["gate"]["would_allow_real_run"] is True
    head = pr.cl.head(pilot_root(cfg))
    assert s["gate"]["required_acknowledgement"] == pr.pilot_approval_phrase(12, 5.0, "USD", head)
    assert head[:16] in s["gate"]["required_acknowledgement"]


def test_request_construction_and_hashes(cfg):
    s = pr.dry_run(cfg, env={})
    sources = {x["source_id"]: x for x in _sources()}
    recs = [json.loads(x) for x in Path(s["folder"], "requests.jsonl").read_text().splitlines()]
    assert {r["task_type"] for r in recs} == {"QA", "Summary", "Data2txt"}
    for r in recs:
        prompt = sources[r["source_id"]]["prompt"]
        assert r["prompt_sha256"] == pr.sha256_text(prompt)
        assert r["request_sha256"] == pr.canonical_sha({**r["parameters_sent"], "input": prompt})
        assert r["system_prompt_sent"] is False and r["template_sha256"] == pr.TEMPLATE_SHA256
        assert r["parameters_sent"] == {"model": MODEL, "max_output_tokens": 4096, "store": False, "timeout": 120.0}
    assert len({r["request_id"] for r in recs}) == len(recs)


def test_test_set_excluded_and_groups_intact(cfg):
    s = pr.dry_run(cfg, env={})
    man = json.loads(Path(s["folder"], "source_manifest.json").read_text())
    assert all(int(i["source_id"][len(i["task_type"]):]) < 30 for i in man["items"])
    sources = {x["source_id"]: x for x in _sources()}
    assert all(c["ok"] for c in pr.plan_checks(man, sources))
    bad = copy.deepcopy(man)
    bad["items"][0]["source_id"] = "QA35"                                  # an official test source
    bad["items"][0]["context_group"] = pr._context_hash(sources["QA35"])[:16]
    assert not pr.plan_checks(bad, sources)[0]["ok"]
    bad = copy.deepcopy(man)
    g = bad["items"][0]["context_group"]
    bad["items"][1]["context_group"] = g
    bad["items"][1]["pilot_partition"] = "other"
    assert not all(c["ok"] for c in pr.plan_checks(bad, sources))


# --------------------------------------------------------------------------- execution gate
def test_real_execution_blocked_without_approval(cfg, monkeypatch):
    monkeypatch.setattr(pr, "make_real_provider", lambda spec: (_ for _ in ()).throw(AssertionError("built")))
    with pytest.raises(GateRefused):
        pr.execute(cfg, confirm_real_run=True, env=ENV)                     # gate closed
    with pytest.raises(GateRefused):
        pr.execute(approve(cfg), confirm_real_run=False, env=ENV)          # no CLI confirmation
    with pytest.raises(GateRefused):
        pr.execute(approve(cfg), confirm_real_run=True, env={})            # key variable absent
    c = approve(cfg, max_requests=5)
    with pytest.raises(GateRefused):
        pr.execute(c, confirm_real_run=True, env=ENV)                      # limit below planned requests
    prov, client = real()
    with pytest.raises(GateRefused):
        pr.execute(cfg, provider=prov, confirm_real_run=True, env=ENV)
    assert client.calls == []


# --------------------------------------------------------------------------- real path (fake client)
def test_real_run_telemetry_cost_and_outputs(cfg):
    prov, client = real()
    s = run(approve(cfg), prov)
    assert s["status"] == "complete" and s["succeeded"] == 12 and len(client.calls) == 12 and s["audit_passed"]
    f = Path(s["folder"])
    assert f.parent.name == "real" and f.name.startswith("hybrid_real_pilot_")
    tel = [json.loads(x) for x in (f / "telemetry.jsonl").read_text().splitlines()]
    for e in tel:
        t = e["telemetry"]
        assert t["data_origin"] == "real" and t["provider"] == "openai" and t["model"] == MODEL
        assert (t["input_tokens"], t["output_tokens"], t["total_tokens"]) == (100, 20, 120)
        assert t["provenance"]["input_tokens"] == "provider_reported" and t["provenance"]["cost"] == "derived"
        assert t["cost"] == pytest.approx(100 / 1e6 * 2 + 20 / 1e6 * 10)
        assert t["time_to_first_token_ms"] is None and t["unavailable_reasons"]["time_to_first_token_ms"]
        assert t["resolved_model"] == MODEL + "-2026-06-01" and t["provider_response_id"] == "resp_fake"
        assert e["source_id"] and e["task_type"]
    cost = json.loads((f / "cost_report.json").read_text())
    assert cost["ledger"]["reconciled_cost"] == pytest.approx(12 * 0.0004)
    assert cost["ledger"]["unreconciled_bound"] == 0 and cost["ledger"]["attempts_used"] == 12
    resp = [json.loads(x) for x in (f / "responses.jsonl").read_text().splitlines()]
    assert resp[0]["usage_details_provider_reported"] == {"cached_input_tokens": 0, "reasoning_tokens": 7}
    for kw in client.calls:
        assert "instructions" not in kw and "temperature" not in kw and kw["model"] == MODEL
    hashes = json.loads((f / "file_hashes.json").read_text())
    assert {"config.json", "source_manifest.json", "requests.jsonl", "telemetry.jsonl", "responses.jsonl",
            "cost_report.json", "integrity_audit.json", "run_summary.json", "annotation_export.jsonl"} <= set(hashes)


def test_response_text_unchanged(cfg):
    weird = "  Leading spaces,\ttabs, ünïcode and a trailing newline\n"
    prov, _ = real([ok(text=weird)])
    s = run(approve(cfg), prov)
    first = json.loads(Path(s["folder"], "responses.jsonl").read_text().splitlines()[0])
    assert first["response_text"] == weird


def test_missing_usage_is_null_and_charged_conservatively(cfg):
    prov, _ = real([ok(usage=False)])
    s = run(approve(cfg), prov)
    f = Path(s["folder"])
    t = json.loads((f / "telemetry.jsonl").read_text().splitlines()[0])["telemetry"]
    assert t["input_tokens"] is None and t["cost"] is None and t["provenance"]["input_tokens"] == "unavailable"
    assert t["unavailable_reasons"]["input_tokens"] == "provider returned no usage metadata"
    rep = json.loads((f / "cost_report.json").read_text())
    first_bound = json.loads((f / "requests.jsonl").read_text().splitlines()[0])["preflight_attempt_cost_bound"]
    assert rep["ledger"]["unreconciled_bound"] == pytest.approx(first_bound)


def test_budget_preflight_stops_before_any_call(cfg):
    prov, client = real()
    with pytest.raises(pr.cl.PilotLedgerError, match="budget exhausted"):     # refused before any folder / client
        run(approve(cfg, max_cost=0.001), prov)
    assert client.calls == [] and not (pilot_root(cfg) / "real").exists()


def test_budget_stops_midway_and_never_exceeds(cfg):
    prov, client = real([ok(usage=False)] * 20)        # every request charged its full bound
    probe = pr.dry_run(cfg, env={})
    bounds = [json.loads(x)["preflight_attempt_cost_bound"]
              for x in Path(probe["folder"], "requests.jsonl").read_text().splitlines()]
    cap = round(sum(bounds[:3]) + bounds[3] / 2, 6)
    s = run(approve(cfg, max_cost=cap), prov)
    assert len(client.calls) == 3 and s["stop_reason"].startswith("budget")
    assert s["cost"]["committed_upper_bound"] <= cap


def test_request_limit_counts_retries(cfg):
    prov, client = real([ProviderError(ProviderErrorKind.TIMEOUT, "t")])   # first request needs 2 attempts
    s = run(approve(cfg, max_requests=12), prov)
    assert len(client.calls) == 12 and s["stop_reason"].startswith("request limit")
    assert s["succeeded"] == 11 and s["cost"]["attempts_used"] == 12


def test_authentication_error_stops_immediately_without_storing_message(cfg):
    prov, client = real([ProviderError(ProviderErrorKind.AUTHENTICATION, f"Incorrect API key {KEY}", status_code=401)])
    s = run(approve(cfg), prov)
    assert len(client.calls) == 1 and s["stop_reason"] == "fatal provider error: authentication"
    f = Path(s["folder"])
    fail = json.loads((f / "failures.jsonl").read_text())
    assert fail["final_error_kind"] == "authentication" and fail["http_status"] == 401 and fail["attempts"] == 1
    assert KEY not in folder_text(f) and s["audit_passed"]


def test_retry_behaviour_and_consecutive_failure_stop(cfg):
    timeout = ProviderError(ProviderErrorKind.TIMEOUT, "t")
    bad = ProviderError(ProviderErrorKind.BAD_REQUEST, "b", status_code=400)
    prov, client = real([timeout, ok(), bad, bad, bad])
    s = run(approve(cfg, max_requests=20), prov)
    tel = [json.loads(x)["telemetry"] for x in Path(s["folder"], "telemetry.jsonl").read_text().splitlines()]
    assert tel[0]["attempts"] == 2 and tel[0]["request_success"] and tel[0]["retry_count"] == 1
    assert [t["attempts"] for t in tel[1:]] == [1, 1, 1]                     # non-retryable: no retry
    assert s["stop_reason"] == "3 consecutive failed requests" and len(client.calls) == 5


def test_resume_without_duplicates(cfg):
    prov, client = real([ok(), ok(), ok(), KeyboardInterrupt()])        # crash in flight on request 4
    c = approve(cfg, max_requests=40)
    with pytest.raises(KeyboardInterrupt):
        run(c, prov)
    folder = next(Path(cfg["hybrid_experiment"]["runner"]["results_dir"], "real").iterdir())
    prov2, client2 = real()
    s = run(c, prov2, resume_dir=folder)
    sent_ids = [kw["input"] for kw in client.calls[:3]]
    assert not set(sent_ids) & {kw["input"] for kw in client2.calls}       # completed ones not re-sent
    assert len(client2.calls) == 8 and s["unresolved_in_flight"] == 1     # in-flight one kept, not re-sent
    assert s["skipped_this_session"] == {"done": 3, "failed_kept": 0, "uncertain_kept": 1}
    assert s["cost"]["attempts_used"] == 3 + 4 + 8                          # in-flight charged its full allowance
    prov3, client3 = real()
    s = run(c, prov3, resume_dir=folder, retry_uncertain=True)
    assert len(client3.calls) == 1 and s["status"] == "complete" and s["audit_passed"]
    prov4, client4 = real()
    run(c, prov4, resume_dir=folder)
    assert client4.calls == []


def test_resume_refuses_changed_configuration(cfg):
    prov, _ = real()
    c = approve(cfg, max_requests=40)
    s = run(c, prov)
    c2 = copy.deepcopy(c)
    c2["hybrid_experiment"]["pilot"]["generation"]["max_output_tokens"] = 100
    with pytest.raises(pr.ResumeMismatch):
        run(c2, real()[0], resume_dir=Path(s["folder"]))


# --------------------------------------------------------------------------- real / simulated separation
def test_mock_run_is_simulated_and_separate(cfg):
    s = pr.execute(cfg, use_mock=True, sleep=lambda x: None, env={})
    f = Path(s["folder"])
    assert f.parent.name == "mock" and f.name.startswith("hybrid_mock_pilot_") and s["data_origin"] == "simulated"
    assert (f / "SIMULATED_DATA.txt").exists() and s["cost"]["unreconciled_bound"] == 0
    tel = [json.loads(x)["telemetry"] for x in (f / "telemetry.jsonl").read_text().splitlines()]
    assert all(t["data_origin"] == "simulated" and t["cost"] is None and t["input_tokens"] is None for t in tel)
    assert s["audit_passed"]
    with pytest.raises(pr.ResumeMismatch):
        run(approve(cfg), real()[0], resume_dir=f)                         # real provider into a mock run
    with pytest.raises(GateRefused):
        pr.execute(cfg, provider=real()[0], use_mock=True, env=ENV)


def test_audit_detects_mixed_origin(cfg):
    s = pr.execute(cfg, use_mock=True, sleep=lambda x: None, env={})
    f = Path(s["folder"])
    lines = (f / "telemetry.jsonl").read_text().splitlines()
    e = json.loads(lines[0])
    e["telemetry"]["data_origin"], e["telemetry"]["provider_is_mock"] = "real", False
    (f / "telemetry.jsonl").write_text("\n".join([json.dumps(e)] + lines[1:]) + "\n")
    a = pr.audit_run(f, Path(cfg["hybrid_experiment"]["sources_file"]), env={})
    failed = {c["check"] for c in a["checks"] if not c["ok"]}
    assert {"single_data_origin", "origin_matches_run_kind"} <= failed


# --------------------------------------------------------------------------- annotation / leakage / secrets
def test_annotation_export_is_blind(cfg):
    prov, _ = real()
    s = run(approve(cfg), prov)
    rows = [json.loads(x) for x in Path(s["folder"], "annotation_export.jsonl").read_text().splitlines()]
    assert len(rows) == 12 and all(set(r) <= pr.ANNOTATION_EXPORT_KEYS for r in rows)
    text = json.dumps(rows)
    for forbidden in (MODEL, "source_id", "telemetry", "latency", "pilot_partition", "label", "hallucinat"):
        assert forbidden not in text
    assert [r["task_type"] for r in rows] != sorted(r["task_type"] for r in rows)   # not grouped by task


def test_feature_allowlists_unchanged():
    assert pr.feature_allowlist_check()["ok"]
    assert [len(family_allowlist("quality_only", t)) for t in ("QA", "Summary", "Data2txt")] == [42, 38, 47]
    assert len(family_allowlist("operational_only", "QA")) == 11


def test_runner_reads_no_historical_files():
    assert pr.no_historical_inputs_check()["ok"]


def test_secrets_never_written(cfg):
    prov, _ = real()
    s = run(approve(cfg), prov)
    assert KEY not in folder_text(s["folder"])
    audit = json.loads(Path(s["folder"], "integrity_audit.json").read_text())
    assert next(c for c in audit["checks"] if c["check"] == "no_credentials_in_outputs")["ok"]


def test_ledger_allowed_attempts():
    led = Ledger(max_cost=1.0, max_requests=10)
    assert led.allowed_attempts(4, 0.3) == (3, None)
    led.record("r", 3, 0, 0.5, 0.3)
    assert led.allowed_attempts(4, 0.3)[0] == 1
    led.record("r2", 1, 1, None, 0.3)
    n, why = led.allowed_attempts(4, 0.3)
    assert n == 0 and why.startswith("budget")
    led2 = Ledger(max_cost=None, max_requests=2)
    led2.record("r", 2, 0, None, 0.0)
    assert led2.allowed_attempts(4, 0.0)[1].startswith("request limit")


# =========================================================================== Stage 1: three-request smoke test
SMOKE = "smoke_test"


def approve_smoke(c, max_requests=12, max_cost=1.0, ack=None):
    c = copy.deepcopy(c)
    c["hybrid_experiment"]["smoke_test"]["gate"] = {
        "approved": True, "max_requests": max_requests, "max_cost": max_cost, "currency": "USD",
        "acknowledgement": ack or pr.SMOKE_APPROVAL_PHRASE.format(n=max_requests, cost=float(max_cost),
                                                                  currency="USD")}
    return c


def smoke_root(c):
    return Path(c["hybrid_experiment"]["runner"]["results_dir"]) / "smoke_test"


def ensure_ledger(c):
    """Test setup equivalent of the one-time `smoke-ledger-init` (real smoke runs fail closed without it)."""
    if not (smoke_root(c) / "real_budget_ledger.jsonl").exists():
        pr.sl.init_ledger(smoke_root(c), pr.SMOKE_HARD_CEILINGS)


def smoke_run(c, provider, **kw):
    ensure_ledger(c)
    return pr.execute(c, provider=provider, confirm_real_run=True, env=ENV, sleep=lambda s: None, mode=SMOKE, **kw)


def smoke_plan_of(c, sources=None):
    ctx = pr.mode_context(c, SMOKE)
    return pr.smoke_plan(ctx.spec, sources or _sources(), ctx.smoke)


def test_smoke_project_config_limits_and_closed_gate(project_config):
    sm = pr.load_smoke(project_config)
    g = sm.gate
    assert (g.approved, g.max_requests, g.max_cost, g.currency, g.acknowledgement) == (False, 12, 1.0, "USD", None)
    assert sm.max_sources == 3 and sm.selection_seed == 42
    assert (pr.SMOKE_MAX_ATTEMPTS_CEILING, pr.SMOKE_MAX_COST_CEILING) == (12, 1.0)
    with pytest.raises(GateRefused):                                       # key present, still closed
        pr.mode_context(project_config, SMOKE).check_gate(ENV)
    # the full pilot's 180-source configuration is untouched
    spec, _, _ = pr.load_settings(project_config)
    assert spec.sources_per_task == {"QA": 60, "Summary": 60, "Data2txt": 60} and spec.gate.max_requests is None


def test_smoke_selects_exactly_one_train_source_per_task_deterministically(cfg):
    plan = smoke_plan_of(cfg)
    items = plan["items"]
    assert len(items) == 3 and [i["task_type"] for i in items] == ["QA", "Summary", "Data2txt"]
    assert len({i["source_id"] for i in items}) == 3
    assert all(i["source_id"].startswith(i["task_type"]) for i in items)            # assigned to its own task
    assert all(i["official_split"] == "train" and i["pilot_partition"] == "train" for i in items)
    assert all(int(i["source_id"][len(i["task_type"]):]) < 30 for i in items)       # never an official test source
    assert plan["selection_seed"] == 42 and plan["seed"] == 42 and "sha256" in plan["selection_method"]
    assert plan == smoke_plan_of(cfg)                                                # deterministic
    full = pr.plan_pilot(pr.load_settings(cfg)[0], _sources())
    assert all(i in full["items"] for i in items)                                   # drawn from the pilot plan
    assert plan["full_pilot_manifest_sha256"] == pr.canonical_sha(full)
    # selection ignores everything but ids: label-like fields on the sources change nothing
    tagged = [{**s, "hallucination_label": i % 2, "response": "old", "score": 0.1 * i} for i, s in
              enumerate(_sources())]
    assert smoke_plan_of(cfg, tagged)["items"] == items


def test_smoke_selection_seed_is_used_and_recorded(cfg):
    plans = []
    for seed in range(8):
        c = copy.deepcopy(cfg)
        c["hybrid_experiment"]["smoke_test"]["selection_seed"] = seed
        p = smoke_plan_of(c)
        assert p["selection_seed"] == seed and len(p["items"]) == 3
        plans.append(tuple(i["source_id"] for i in p["items"]))
    assert len(set(plans)) > 1


def test_smoke_context_groups_intact(cfg):
    plan = smoke_plan_of(cfg)
    sources = {x["source_id"]: x for x in _sources()}
    assert all(c["ok"] for c in pr.plan_checks(plan, sources))
    for i in plan["items"]:
        assert pr._context_hash(sources[i["source_id"]])[:16] == i["context_group"]
    bad = copy.deepcopy(plan)
    bad["items"][1]["context_group"] = bad["items"][0]["context_group"]
    with pytest.raises(pr.SmokePlanError):
        pr.check_smoke_plan(bad)


def test_smoke_plan_shape_refused(cfg):
    plan = smoke_plan_of(cfg)
    for mutate in (lambda p: p["items"].pop(),
                   lambda p: p["items"].append(dict(p["items"][0], source_id="QA1", context_group="x")),
                   lambda p: p["items"][1].update(task_type="QA"),
                   lambda p: p["items"][0].update(pilot_partition="validation"),
                   lambda p: p["items"][0].update(official_split="test")):
        bad = copy.deepcopy(plan)
        mutate(bad)
        with pytest.raises(pr.SmokePlanError):
            pr.check_smoke_plan(bad)


def test_smoke_requests_are_original_prompts_only(cfg):
    s = pr.dry_run(cfg, env={}, mode=SMOKE)
    sources = {x["source_id"]: x for x in _sources()}
    recs = [json.loads(x) for x in Path(s["folder"], "requests.jsonl").read_text().splitlines()]
    assert len(recs) == 3
    for r in recs:
        assert r["request_sha256"] == pr.canonical_sha({**r["parameters_sent"],
                                                        "input": sources[r["source_id"]]["prompt"]})
        assert r["parameters_sent"] == {"model": MODEL, "max_output_tokens": 4096, "store": False, "timeout": 120.0}
        assert r["system_prompt_sent"] is False
    tmpl = json.loads(Path(s["folder"], "request_template.json").read_text())
    assert "hallucination labels" in tmpl["excluded_from_requests"]


def test_smoke_dry_run_makes_no_calls_and_reports_everything(cfg, monkeypatch, capsys):
    import src.config
    import src.llm.openai_provider as op
    monkeypatch.setattr(op, "_import_openai", lambda: (_ for _ in ()).throw(AssertionError("SDK imported")))
    monkeypatch.setattr(pr, "make_real_provider", lambda spec: (_ for _ in ()).throw(AssertionError("built")))
    s = pr.dry_run(cfg, env=ENV, mode=SMOKE, stamp="20000101T000000Z")
    f = Path(s["folder"])
    assert s["api_calls_made"] == 0 and s["all_checks_passed"] and s["planned_requests"] == 3
    assert f.parent.name == "dry_run" and f.parent.parent.name == "smoke_test"
    assert f.name.startswith("hybrid_smoke_dryrun_")
    assert [p["task_type"] for p in s["planned_sources"]] == ["QA", "Summary", "Data2txt"]
    pf = s["preflight"]
    assert pf["max_api_attempts_configured"] == 12 and pf["max_cost_configured"] == 1.0 and pf["currency"] == "USD"
    assert pf["max_attempts_total"] == 12 and pf["first_attempts_fit_budget"] is True
    assert pf["cost_upper_bound_within_attempt_limit"] <= 1.0
    assert s["gate"]["required_acknowledgement"] == pr.SMOKE_APPROVAL_PHRASE.format(n=12, cost=1.0, currency="USD")
    assert s["gate"]["gate_section"] == "hybrid_experiment.smoke_test.gate" and not s["gate"]["would_allow_real_run"]
    assert any(c["check"] == "smoke_exactly_one_train_source_per_task_reproducible" and c["ok"] for c in s["checks"])
    # CLI prints the plan, limits, phrase and the no-call confirmation
    monkeypatch.setattr(src.config, "load_config", lambda *a, **k: cfg)
    assert pr.main(["smoke-dry-run"]) == 0
    out = capsys.readouterr().out
    for needle in ("QA", "Summary", "Data2txt", MODEL, "max API attempts (retries included): 12", "max cost: 1.0 USD",
                   pr.SMOKE_APPROVAL_PHRASE.format(n=12, cost=1.0, currency="USD"), "no API calls were made"):
        assert needle in out


def test_smoke_real_execution_blocked_without_approval(cfg, monkeypatch):
    monkeypatch.setattr(pr, "make_real_provider", lambda spec: (_ for _ in ()).throw(AssertionError("built")))
    prov, client = real()
    cases = [
        (cfg, dict(confirm_real_run=True, env=ENV)),                                  # gate closed
        (approve_smoke(cfg), dict(confirm_real_run=False, env=ENV)),                  # no CLI confirmation
        (approve_smoke(cfg), dict(confirm_real_run=True, env={})),                    # key variable absent
        (approve(cfg, max_requests=12, max_cost=1.0), dict(confirm_real_run=True, env=ENV)),   # pilot gate only
        (approve_smoke(cfg, ack=APPROVAL_PHRASE.format(n=12, cost=1.0, currency="USD")),       # pilot phrase
         dict(confirm_real_run=True, env=ENV)),
        (approve_smoke(cfg, max_requests=2), dict(confirm_real_run=True, env=ENV)),   # < 3 planned requests
    ]
    for c, kw in cases:
        with pytest.raises(GateRefused):
            pr.execute(c, provider=prov, mode=SMOKE, sleep=lambda s: None, **kw)
    assert client.calls == []
    with pytest.raises(GateRefused):                     # a smoke approval never opens the full pilot
        pr.execute(approve_smoke(cfg), provider=prov, confirm_real_run=True, env=ENV)
    assert client.calls == []


def test_smoke_hard_ceilings_and_no_fallback(cfg):
    for key, val in (("max_cost", 1.01), ("max_requests", 13)):
        c = approve_smoke(cfg)
        c["hybrid_experiment"]["smoke_test"]["gate"][key] = val
        with pytest.raises(pr.SmokeConfigError):
            pr.dry_run(c, env={}, mode=SMOKE)
    c = copy.deepcopy(cfg)
    c["hybrid_experiment"]["smoke_test"]["max_sources"] = 4
    with pytest.raises(ValueError):
        pr.load_smoke(c)
    c = copy.deepcopy(cfg)
    del c["hybrid_experiment"]["smoke_test"]
    for call in (lambda: pr.dry_run(c, env={}, mode=SMOKE),
                 lambda: pr.execute(c, provider=real()[0], confirm_real_run=True, env=ENV, mode=SMOKE),
                 lambda: pr.execute(c, use_mock=True, env={}, mode=SMOKE)):
        with pytest.raises(pr.SmokeConfigError):
            call()
    assert not Path(cfg["hybrid_experiment"]["runner"]["results_dir"]).exists()  # nothing ran, nothing written


def test_smoke_unsupported_parameters_refused(cfg):
    c = approve_smoke(cfg)
    c["hybrid_experiment"]["pilot"]["generation"]["top_p"] = 0.9
    with pytest.raises(pr.UnsupportedParameter):
        pr.dry_run(c, env={}, mode=SMOKE)
    prov, client = real()
    with pytest.raises(pr.UnsupportedParameter):
        smoke_run(c, prov)
    assert client.calls == []


def test_smoke_real_run_with_fake_client(cfg, monkeypatch):
    prov, client = real()
    s = smoke_run(approve_smoke(cfg), prov)
    f = Path(s["folder"])
    assert len(client.calls) == 3 and s["status"] == "complete" and s["succeeded"] == 3 and s["audit_passed"]
    assert s["mode"] == SMOKE and s["data_origin"] == "real"
    assert f.parent.name == "real" and f.parent.parent.name == "smoke_test" and f.name.startswith("hybrid_smoke_real_")
    plan = smoke_plan_of(cfg)
    sources = {x["source_id"]: x for x in _sources()}
    assert [kw["input"] for kw in client.calls] == [sources[i["source_id"]]["prompt"] for i in plan["items"]]
    assert all(set(kw) == {"model", "input", "store", "max_output_tokens", "timeout"} for kw in client.calls)
    resp = [json.loads(x) for x in (f / "responses.jsonl").read_text().splitlines()]
    assert len(resp) == 3 and len({r["request_id"] for r in resp}) == 3              # one response per source
    assert s["cost"]["committed_upper_bound"] <= 1.0 and s["cost"]["attempts_used"] == 3
    cfg_json = json.loads((f / "config.json").read_text())
    assert cfg_json["mode"] == SMOKE and cfg_json["effective_gate_limits"]["max_cost"] == 1.0
    audit = json.loads((f / "integrity_audit.json").read_text())
    assert {c["check"] for c in audit["checks"]} >= {"smoke_exactly_one_train_source_per_task_reproducible",
                                                    "origin_matches_run_kind", "no_credentials_in_outputs",
                                                    "annotation_export_is_blind", "feature_allowlists_unchanged"}
    assert KEY not in folder_text(f)
    import src.config
    monkeypatch.setattr(src.config, "load_config", lambda *a, **k: cfg)
    assert pr.main(["audit", str(f)]) == 0


def test_smoke_attempt_cap_counts_retries(cfg):
    t = ProviderError(ProviderErrorKind.TIMEOUT, "t")
    prov, client = real([t] * 40)
    s = smoke_run(approve_smoke(cfg, max_requests=12), prov)
    assert len(client.calls) == 12 and s["cost"]["attempts_used"] == 12              # 3 sources x 4 attempts
    prov, client = real([t] * 40)                                                   # same results: cumulative
    with pytest.raises(pr.sl.SmokeLedgerError, match="attempt limit exhausted"):
        smoke_run(approve_smoke(cfg, max_requests=5), prov, stamp="20000101T000001Z")
    assert client.calls == []
    fresh = copy.deepcopy(cfg)                                                      # a fresh results tree
    fresh["hybrid_experiment"]["runner"]["results_dir"] += "_fresh"
    s = smoke_run(approve_smoke(fresh, max_requests=5), prov, stamp="20000101T000001Z")
    assert len(client.calls) == 5 and s["stop_reason"].startswith("request limit")  # 4 + 1, then refused


def test_smoke_budget_preflight_and_ceiling(cfg):
    prov, client = real()
    with pytest.raises(pr.sl.SmokeLedgerError, match="budget exhausted"):          # refused before any folder
        smoke_run(approve_smoke(cfg, max_cost=0.0001), prov, stamp="20000101T000000Z")
    assert client.calls == [] and not (smoke_root(cfg) / "real").exists()
    probe = pr.dry_run(cfg, env={}, mode=SMOKE)
    bounds = [json.loads(x)["preflight_attempt_cost_bound"]
              for x in Path(probe["folder"], "requests.jsonl").read_text().splitlines()]
    cap = round(bounds[0] + bounds[1] / 2, 6)
    prov, client = real([ok(usage=False)] * 5)                                      # charged at the full bound
    s = smoke_run(approve_smoke(cfg, max_cost=cap), prov, stamp="20000101T000001Z")
    assert len(client.calls) == 1 and s["stop_reason"].startswith("budget")
    assert s["cost"]["committed_upper_bound"] <= cap


def test_smoke_source_limit_enforced_in_loop(cfg, monkeypatch):
    """Defence in depth: even if planning were broken, no fourth source is ever sent."""
    ctx = pr.mode_context(cfg, SMOKE)
    four = pr.smoke_plan(ctx.spec, _sources(), ctx.smoke)
    extra = next(i for i in pr.plan_pilot(ctx.spec, _sources())["items"]
                 if i["source_id"] not in {x["source_id"] for x in four["items"]})
    four["items"].append(extra)
    monkeypatch.setattr(pr, "smoke_plan", lambda *a: four)
    monkeypatch.setattr(pr, "check_smoke_plan", lambda plan: None)
    prov, client = real()
    s = smoke_run(approve_smoke(cfg), prov)
    assert len(client.calls) == 3 and s["stop_reason"].startswith("source limit")


def test_smoke_cannot_execute_full_pilot(cfg, monkeypatch):
    prov, client = real()
    ctx = pr.mode_context(cfg, SMOKE)
    monkeypatch.setattr(pr, "smoke_plan", lambda *a: pr.plan_pilot(ctx.spec, _sources()))   # a 12-item plan
    with pytest.raises(pr.SmokePlanError):
        smoke_run(approve_smoke(cfg), prov)
    assert client.calls == []
    monkeypatch.undo()
    pilot = run(approve(cfg, max_requests=40), real()[0])
    with pytest.raises(pr.ResumeMismatch):                                          # smoke into a pilot folder
        smoke_run(approve_smoke(cfg), real()[0], resume_dir=Path(pilot["folder"]))
    smoke = smoke_run(approve_smoke(cfg), real()[0])
    with pytest.raises(pr.ResumeMismatch):                                          # pilot into a smoke folder
        run(approve(cfg, max_requests=40), real()[0], resume_dir=Path(smoke["folder"]))


def test_smoke_mock_is_simulated_and_separate(cfg):
    s = pr.execute(cfg, use_mock=True, sleep=lambda x: None, env={}, mode=SMOKE)
    f = Path(s["folder"])
    assert f.parent.name == "mock" and f.parent.parent.name == "smoke_test" and f.name.startswith("hybrid_smoke_mock_")
    assert (f / "SIMULATED_DATA.txt").exists() and s["data_origin"] == "simulated" and s["audit_passed"]
    assert s["succeeded"] == 3 and s["cost"]["unreconciled_bound"] == 0
    with pytest.raises(pr.ResumeMismatch):
        smoke_run(approve_smoke(cfg), real()[0], resume_dir=f)                       # real into a mock run
    # tampering with the recorded smoke manifest is caught by the audit
    man = json.loads((f / "source_manifest.json").read_text())
    man["items"][0]["source_id"] = "QA3"
    (f / "source_manifest.json").write_text(json.dumps(man))
    audit = pr.audit_run(f, Path(cfg["hybrid_experiment"]["sources_file"]), env={})
    assert not next(c for c in audit["checks"]
                    if c["check"] == "smoke_exactly_one_train_source_per_task_reproducible")["ok"]


def test_smoke_resume_without_duplicates(cfg):
    c = approve_smoke(cfg)
    prov, client = real([ok(), KeyboardInterrupt()])                                 # crash in flight on source 2
    with pytest.raises(KeyboardInterrupt):
        smoke_run(c, prov)
    folder = next(Path(cfg["hybrid_experiment"]["runner"]["results_dir"], "smoke_test", "real").iterdir())
    prov2, client2 = real()
    s = smoke_run(c, prov2, resume_dir=folder)
    assert len(client2.calls) == 1 and client2.calls[0]["input"] not in {k["input"] for k in client.calls}
    assert s["skipped_this_session"] == {"done": 1, "failed_kept": 0, "uncertain_kept": 1}
    assert s["unresolved_in_flight"] == 1 and s["cost"]["attempts_used"] == 1 + 4 + 1
    prov3, client3 = real()
    s = smoke_run(c, prov3, resume_dir=folder, retry_uncertain=True)
    assert len(client3.calls) == 1 and s["status"] == "complete" and s["audit_passed"]
    prov4, client4 = real()
    smoke_run(c, prov4, resume_dir=folder, retry_uncertain=True, retry_failed=True)
    assert client4.calls == []                                                       # every source already done
    succ = [json.loads(x)["request_id"] for x in (folder / "telemetry.jsonl").read_text().splitlines()
            if json.loads(x)["telemetry"]["request_success"]]
    assert len(succ) == len(set(succ)) == 3


def test_full_pilot_behaviour_unchanged(reference_pilot_config):
    """The 180-source plan and its run-id hash are identical to the 7E dry run recorded before stage 1
    (reference configuration: 3 retries, closed gates; the real config's retry choice is checked separately)."""
    project_config = reference_pilot_config
    spec, settings, sources_file = pr.load_settings(project_config)
    ref = Path("results/experiments/hybrid/dry_run/hybrid_dryrun_pilot_20261214T202842Z_099beb")
    if not ref.exists() or not sources_file.exists():
        pytest.skip("reference dry run or sources file not present")
    assert pr.spec_hash(spec, settings)[:6] == "099beb"
    assert pr.plan_pilot(spec, pr.load_sources(sources_file)) == json.loads((ref / "source_manifest.json").read_text())
    assert pr.mode_context(project_config).smoke is None and pr.mode_context(project_config).gate == spec.gate


def test_cli_loads_env_file_before_gate_check(cfg, monkeypatch, capsys):
    """The CLI must load .env (as run_qa / run_faults do), or a configured key is reported as missing."""
    import os
    import src.config
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(src.config, "load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(src.config, "load_env_file", lambda *a, **k: os.environ.__setitem__("OPENAI_API_KEY", KEY))
    assert pr.main(["smoke-dry-run"]) == 0
    out = capsys.readouterr().out
    assert "OPENAI_API_KEY is not set" not in out and KEY not in out


# =========================================================================== sanitised OpenAI error diagnostics
import shutil

import httpx
import openai

from src.llm.openai_provider import error_diagnostics, map_openai_error

RL_HEADERS = {"retry-after": "2", "x-request-id": "req_abc123XYZ",
              "x-ratelimit-limit-requests": "500", "x-ratelimit-remaining-requests": "0",
              "x-ratelimit-reset-requests": "1m30.5s", "x-ratelimit-limit-tokens": "30000",
              "x-ratelimit-remaining-tokens": "29000", "x-ratelimit-reset-tokens": "120ms"}


def sdk_error(cls=openai.RateLimitError, status=429, headers=None, body=None, message="Error code: 429"):
    req = httpx.Request("POST", "https://api.openai.com/v1/responses")
    return cls(message, response=httpx.Response(status, headers=headers or {}, request=req), body=body)


def test_429_rate_limit_is_retryable_with_full_diagnostics():
    e = map_openai_error(sdk_error(headers=RL_HEADERS, body={"code": "rate_limit_exceeded", "type": "requests",
                                                             "message": "Rate limit reached"}))
    assert e.kind == ProviderErrorKind.RATE_LIMIT and e.retryable and e.retry_after_seconds == 2.0
    d = e.diagnostics
    assert d == {"http_status": 429, "error_code": "rate_limit_exceeded", "error_type": "requests",
                 "retry_after_seconds": 2.0, "ratelimit_limit_requests": 500, "ratelimit_remaining_requests": 0,
                 "ratelimit_reset_requests": "1m30.5s", "ratelimit_limit_tokens": 30000,
                 "ratelimit_remaining_tokens": 29000, "ratelimit_reset_tokens": "120ms",
                 "provider_request_id": "req_abc123XYZ", "error_category": "rate_limit",
                 "classification_basis": "error_code", "malformed": []}


@pytest.mark.parametrize("body", [
    {"code": "insufficient_quota", "type": "insufficient_quota"},
    {"code": None, "type": "insufficient_quota"},
    {"error": {"code": "billing_hard_limit_reached", "type": "invalid_request_error"}},   # nested body
    {"code": "billing_not_active", "type": "invalid_request_error"},
])
def test_429_quota_and_billing_are_fatal_and_not_retried(body):
    e = map_openai_error(sdk_error(body=body))
    assert e.kind == ProviderErrorKind.QUOTA and not e.retryable and e.fatal


def test_runner_stops_on_quota_429_after_one_attempt(cfg):
    q = map_openai_error(sdk_error(headers=RL_HEADERS, body={"code": "insufficient_quota", "type": "insufficient_quota"}))
    prov, client = real([q])
    s = smoke_run(approve_smoke(cfg), prov)
    assert len(client.calls) == 1 and s["stop_reason"] == "fatal provider error: insufficient_quota"
    fail = json.loads(Path(s["folder"], "failures.jsonl").read_text().splitlines()[0])
    assert fail["attempt_error_diagnostics"][0]["error_code"] == "insufficient_quota"


def test_runner_records_rate_limit_diagnostics_per_attempt(cfg):
    rl = map_openai_error(sdk_error(headers=RL_HEADERS, body={"code": "rate_limit_exceeded", "type": "tokens"}))
    prov, client = real([rl, rl, ok()])
    s = smoke_run(approve_smoke(cfg), prov)
    f = Path(s["folder"])
    first = json.loads((f / "telemetry.jsonl").read_text().splitlines()[0])["telemetry"]
    log = first["attempt_log"]
    assert [a["error_diagnostics"] is None for a in log] == [False, False, True]     # success has none
    assert log[0]["error_diagnostics"]["ratelimit_remaining_requests"] == 0
    assert log[0]["error_diagnostics"]["error_type"] == "tokens" and s["audit_passed"]


def test_diagnostics_with_missing_headers_and_no_response():
    d = error_diagnostics(sdk_error(body=None))
    assert d["http_status"] == 429 and d["malformed"] == []
    assert all(d[k] is None for k in d if k not in ("http_status", "malformed"))
    d = error_diagnostics(ValueError("no response at all"))
    assert d["http_status"] is None and d["malformed"] == [] and d["error_code"] is None

    class BrokenHeaders:
        def __bool__(self):
            return True

        def items(self):
            raise RuntimeError("unreadable")
    exc = SimpleNamespace(status_code=429, response=SimpleNamespace(headers=BrokenHeaders()), body=None)
    assert error_diagnostics(exc)["retry_after_seconds"] is None


def test_diagnostics_drop_malformed_values():
    # 7I: a valid HTTP-date Retry-After is now honoured (tests/test_retry_after.py); a negative one is malformed
    bad = {"retry-after": "-30", "x-ratelimit-limit-requests": "abc",
           "x-ratelimit-remaining-tokens": "-5", "x-ratelimit-reset-tokens": "1s; drop table",
           "x-request-id": "req_abc-def"}
    d = error_diagnostics(sdk_error(headers=bad, body={"code": "Has Spaces!", "type": 7.5}))
    assert d["retry_after_seconds"] is None and d["ratelimit_limit_requests"] is None
    assert d["ratelimit_remaining_tokens"] is None and d["ratelimit_reset_tokens"] is None
    assert d["provider_request_id"] is None and d["error_code"] is None and d["error_type"] is None
    assert set(d["malformed"]) == {"retry_after_seconds", "ratelimit_limit_requests", "ratelimit_remaining_tokens",
                                   "ratelimit_reset_tokens", "provider_request_id", "error_code", "error_type"}


def test_diagnostics_never_expose_secrets(cfg):
    leaky = {"authorization": f"Bearer {KEY}", "x-request-id": KEY, "openai-organization": "org-secret",
             "set-cookie": "session=abc", "x-ratelimit-limit-requests": KEY, "retry-after": KEY}
    exc = sdk_error(headers=leaky, body={"code": KEY, "type": "sk_live_type", "message": f"bad key {KEY}"},
                    message=f"Incorrect API key provided: {KEY}")
    d = error_diagnostics(exc)
    text = json.dumps(d)
    assert KEY not in text and "Bearer" not in text and "org-secret" not in text and "session" not in text
    assert set(d) == set(pr_diag_keys())
    prov, _ = real([map_openai_error(exc)] * 12)
    s = smoke_run(approve_smoke(cfg), prov)
    blob = folder_text(s["folder"])
    assert KEY not in blob and "Bearer" not in blob and "org-secret" not in blob and "Incorrect API key" not in blob


def pr_diag_keys():
    from src.llm.openai_provider import DIAGNOSTIC_KEYS
    return DIAGNOSTIC_KEYS


def test_auth_and_permission_errors_still_fatal_with_diagnostics():
    a = map_openai_error(sdk_error(openai.AuthenticationError, 401, body={"code": "invalid_api_key"}))
    p = map_openai_error(sdk_error(openai.PermissionDeniedError, 403, body={"code": "model_not_permitted"}))
    assert a.kind == ProviderErrorKind.AUTHENTICATION and a.fatal and not a.retryable
    assert p.kind == ProviderErrorKind.PERMISSION and p.fatal and a.diagnostics["error_code"] == "invalid_api_key"


# =========================================================================== cumulative smoke-test ledger
REAL_SMOKE_RUN = Path("results/experiments/hybrid/smoke_test/real/hybrid_smoke_real_20261215T203344Z_37df1e")


def ledger_path(c):
    return smoke_root(c) / "real_budget_ledger.jsonl"


def no_network(monkeypatch):
    import src.llm.openai_provider as op
    monkeypatch.setattr(pr, "make_real_provider", lambda spec: (_ for _ in ()).throw(AssertionError("client built")))
    monkeypatch.setattr(op, "_import_openai", lambda: (_ for _ in ()).throw(AssertionError("SDK imported")))


def real_execute(c, **kw):
    return pr.execute(c, confirm_real_run=True, env=ENV, sleep=lambda s: None, mode=SMOKE, **kw)


def with_existing_real_run(cfg):
    """Copy the actual 2026-12-15 real smoke run (evidence, read only) into the test tree."""
    if not REAL_SMOKE_RUN.exists():
        pytest.skip("the recorded real smoke run is not present")
    dst = smoke_root(cfg) / "real" / REAL_SMOKE_RUN.name
    shutil.copytree(REAL_SMOKE_RUN, dst)
    return dst


def test_existing_real_run_is_migrated_with_all_12_attempts_and_its_reservation(cfg):
    with_existing_real_run(cfg)
    out = pr.sl.init_ledger(smoke_root(cfg), pr.SMOKE_HARD_CEILINGS)
    assert out["migrated_runs"] == [REAL_SMOKE_RUN.name]
    st = pr.sl.status(smoke_root(cfg), pr.SMOKE_HARD_CEILINGS, pr.SMOKE_HARD_CEILINGS)
    assert st["ok"] and st["attempts_used"] == 12 and st["remaining_attempts"] == 0
    assert st["usage_derived_cost"] == 0 and st["worst_case_reservation"] == pytest.approx(0.52856)
    assert st["committed_upper_bound"] == pytest.approx(0.52856) and st["billing_confirmed_cost"] is None
    with pytest.raises(pr.sl.SmokeLedgerError, match="already exists"):           # never re-initialised
        pr.sl.init_ledger(smoke_root(cfg), pr.SMOKE_HARD_CEILINGS)


def test_exhausted_allowance_refuses_new_run_before_network_client(cfg, monkeypatch):
    with_existing_real_run(cfg)
    pr.sl.init_ledger(smoke_root(cfg), pr.SMOKE_HARD_CEILINGS)
    before = ledger_path(cfg).read_bytes()
    no_network(monkeypatch)
    for stamp in ("20300101T000000Z", "20300101T000001Z"):                       # new folders cannot reset
        with pytest.raises(pr.sl.SmokeLedgerError, match="attempt limit exhausted: 12/12"):
            real_execute(approve_smoke(cfg), stamp=stamp)
    assert [d.name for d in (smoke_root(cfg) / "real").iterdir()] == [REAL_SMOKE_RUN.name]
    assert ledger_path(cfg).read_bytes() == before
    s = pr.dry_run(approve_smoke(cfg), env=ENV, mode=SMOKE, stamp="20300101T000002Z")   # dry run still usable
    assert not s["gate"]["would_allow_real_run"]
    assert any("attempt limit exhausted" in p for p in s["gate"]["problems"])
    # closing and reopening the gate changes nothing
    closed = copy.deepcopy(cfg)
    with pytest.raises(GateRefused):
        real_execute(closed)
    with pytest.raises(pr.sl.SmokeLedgerError, match="exhausted"):
        real_execute(approve_smoke(cfg))
    # audit of the migrated real run includes the cumulative reconciliation
    real_sources = Path("data/processed/ragtruth/ragtruth_sources.jsonl")    # the run's own sources (read only)
    audit = pr.audit_run(smoke_root(cfg) / "real" / REAL_SMOKE_RUN.name, real_sources, env=ENV)
    assert next(c for c in audit["checks"] if c["check"] == "cumulative_smoke_ledger_reconciles")["ok"]


def test_cumulative_budget_includes_previous_reservations(cfg):
    prov, client = real([ok(usage=False)] * 3)              # no usage: every attempt reserved at its bound
    s1 = smoke_run(approve_smoke(cfg), prov, stamp="20000101T000000Z")
    first = s1["cumulative_smoke_ledger"]["committed_upper_bound"]
    assert s1["cumulative_smoke_ledger"]["worst_case_reservation"] == pytest.approx(first) and first > 0
    bounds = [json.loads(x)["preflight_attempt_cost_bound"]
              for x in Path(s1["folder"], "requests.jsonl").read_text().splitlines()]
    cap = round(first + max(bounds) * 1.5, 6)               # room for exactly one more attempt
    prov2, client2 = real([ok(usage=False)] * 5)
    s2 = smoke_run(approve_smoke(cfg, max_cost=cap), prov2, stamp="20000101T000001Z")   # new folder, same ledger
    assert len(client2.calls) == 1 and s2["stop_reason"].startswith("budget")
    cum = s2["cumulative_smoke_ledger"]
    assert cum["committed_upper_bound"] <= cap and cum["attempts_used"] == 4 and len(cum["runs"]) == 2
    assert cum["usage_derived_cost"] == 0                   # confirmed usage kept apart from reservations


def test_cumulative_attempts_span_run_folders(cfg):
    t = ProviderError(ProviderErrorKind.TIMEOUT, "t")
    prov, client = real([t] * 4 + [ok()] * 2)
    s1 = smoke_run(approve_smoke(cfg), prov, stamp="20000101T000000Z")   # 4 + 1 + 1 = 6 attempts
    assert s1["cumulative_smoke_ledger"]["attempts_used"] == 6
    prov2, client2 = real([t] * 40)
    s2 = smoke_run(approve_smoke(cfg), prov2, stamp="20000101T000001Z")
    assert len(client2.calls) == 6 and s2["cumulative_smoke_ledger"]["attempts_used"] == 12   # 12 in total
    with pytest.raises(pr.sl.SmokeLedgerError, match="exhausted"):
        smoke_run(approve_smoke(cfg), real()[0], stamp="20000101T000002Z")


def _corrupt_cases():
    def truncate_tail(p):
        p.write_bytes(p.read_bytes()[:-7])

    def edit_value(p):
        lines = p.read_text().splitlines()
        e = json.loads(lines[2])
        e["allowed_attempts"] = 1
        lines[2] = json.dumps(e, sort_keys=True)
        p.write_text("\n".join(lines) + "\n")

    def drop_middle(p):
        lines = p.read_text().splitlines()
        p.write_text("\n".join(lines[:2] + lines[3:]) + "\n")

    def drop_tail_entries(p):                    # clean line-boundary truncation: chain valid, history missing
        lines = p.read_text().splitlines()
        p.write_text("\n".join(lines[:2]) + "\n")

    def garbage(p):
        p.write_text("not json\n")

    def empty(p):
        p.write_text("")
    return [truncate_tail, edit_value, drop_middle, drop_tail_entries, garbage, empty]


@pytest.mark.parametrize("corrupt", _corrupt_cases(), ids=lambda f: f.__name__)
def test_corrupt_or_incomplete_ledger_fails_closed(cfg, monkeypatch, corrupt):
    t = ProviderError(ProviderErrorKind.TIMEOUT, "t")
    smoke_run(approve_smoke(cfg), real([t] * 4 + [ok()] * 2)[0], stamp="20000101T000000Z")
    corrupt(ledger_path(cfg))
    no_network(monkeypatch)
    with pytest.raises(pr.sl.SmokeLedgerError):
        real_execute(approve_smoke(cfg), stamp="20000101T000001Z")
    assert len(list((smoke_root(cfg) / "real").iterdir())) == 1
    assert not pr.sl.status(smoke_root(cfg), pr.SMOKE_HARD_CEILINGS, pr.SMOKE_HARD_CEILINGS)["ok"]


def test_missing_ledger_and_unreconcilable_folders_fail_closed(cfg, monkeypatch):
    no_network(monkeypatch)
    with pytest.raises(pr.sl.SmokeLedgerError, match="missing"):
        real_execute(approve_smoke(cfg))
    assert not Path(cfg["hybrid_experiment"]["runner"]["results_dir"]).exists()     # nothing created
    monkeypatch.undo()
    s = smoke_run(approve_smoke(cfg), real()[0], stamp="20000101T000000Z")
    folder = Path(s["folder"])
    no_network(monkeypatch)
    # an unknown real folder (e.g. copied in, or created outside the runner)
    shutil.copytree(folder, folder.with_name(folder.name + "_copy"))
    with pytest.raises(pr.sl.SmokeLedgerError, match="not in the cumulative ledger"):
        real_execute(approve_smoke(cfg))
    shutil.rmtree(folder.with_name(folder.name + "_copy"))
    # telemetry edited so it disagrees with the settlement
    tel = folder / "telemetry.jsonl"
    original = tel.read_text()
    rows = [json.loads(x) for x in original.splitlines()]
    rows[0]["telemetry"]["attempts"] = 2
    tel.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(pr.sl.SmokeLedgerError, match="differs from telemetry"):
        real_execute(approve_smoke(cfg))
    tel.write_text(original)
    # the evidence folder of a run with reservations is deleted
    shutil.rmtree(folder)
    with pytest.raises(pr.sl.SmokeLedgerError, match="evidence"):
        real_execute(approve_smoke(cfg))


def test_ledger_lock_blocks_concurrent_real_runs(cfg, monkeypatch):
    ensure_ledger(cfg)
    no_network(monkeypatch)
    with pr.sl._lock(smoke_root(cfg)):
        with pytest.raises(pr.sl.SmokeLedgerError, match="lock"):
            real_execute(approve_smoke(cfg))


def test_crash_keeps_unsettled_reservation_charged_in_full(cfg):
    prov, _ = real([ok(), KeyboardInterrupt()])
    with pytest.raises(KeyboardInterrupt):
        smoke_run(approve_smoke(cfg), prov)
    st = pr.sl.status(smoke_root(cfg), pr.SMOKE_HARD_CEILINGS, pr.SMOKE_HARD_CEILINGS)
    assert st["ok"] and st["attempts_used"] == 1 + 4             # in-flight round reserved at 4 attempts
    with pr.sl._lock(smoke_root(cfg)):                            # the lock was released by the crash
        pass


def test_mock_and_dry_run_never_touch_the_real_ledger(cfg):
    s = pr.execute(cfg, use_mock=True, sleep=lambda x: None, env={}, mode=SMOKE)   # no ledger needed
    assert s["audit_passed"] and not ledger_path(cfg).exists()
    d = pr.dry_run(cfg, env={}, mode=SMOKE, stamp="20000101T000001Z")
    assert d["all_checks_passed"] and not ledger_path(cfg).exists()
    assert d["preflight"]["cumulative_smoke_ledger"]["ok"] is False
    t = ProviderError(ProviderErrorKind.TIMEOUT, "t")
    smoke_run(approve_smoke(cfg), real([t] * 12)[0], stamp="20000101T000000Z")      # exhaust it
    before = ledger_path(cfg).read_bytes()
    assert pr.execute(cfg, use_mock=True, sleep=lambda x: None, env={}, mode=SMOKE, stamp="20000101T000009Z")[
        "audit_passed"]
    d = pr.dry_run(approve_smoke(cfg), env=ENV, mode=SMOKE, stamp="20000101T000002Z")
    assert d["all_checks_passed"] and d["preflight"]["cumulative_smoke_ledger"]["attempts_used"] == 12
    assert ledger_path(cfg).read_bytes() == before


def test_diagnostics_keep_legitimate_codes_containing_secret_like_substrings():
    for code in ("invalid_api_key", "task_failed", "risk_limit_exceeded"):
        assert error_diagnostics(sdk_error(body={"code": code}))["error_code"] == code


# =========================================================================== 7F: full-pilot cumulative ledger
def pilot_ledger(c):
    return pilot_root(c) / "real_budget_ledger.jsonl"


def pilot_status(c, limits=None):
    return pr.cl.status(pilot_root(c), pr.PILOT_HARD_CEILINGS, limits or pr.PILOT_HARD_CEILINGS, pr.cl.PILOT)


def pilot_bounds(c, stamp="19990101T000000Z"):
    """Per-attempt cost bounds in SENDING order (7I: the manifest's recorded execution order)."""
    d = pr.dry_run(c, env={}, stamp=stamp)
    rows = [json.loads(x) for x in Path(d["folder"], "requests.jsonl").read_text().splitlines()]
    order = json.loads(Path(d["folder"], "source_manifest.json").read_text())["execution_order"]
    rank = {tuple(k): i for i, k in enumerate(order["keys"])}
    rows.sort(key=lambda r: rank[(r["task_type"], r["source_id"], r["slot"])])
    return [r["preflight_attempt_cost_bound"] for r in rows]


def sent_inputs(client):
    return [kw["input"] for kw in client.calls]


def test_pilot_project_config_ceilings_and_closed_gate(project_config):
    ctx = pr.mode_context(project_config)
    g = ctx.gate
    assert (g.approved, g.max_requests, g.max_cost, g.currency, g.acknowledgement) == (False, None, None, None, None)
    assert pr.PILOT_HARD_CEILINGS == {"max_sources": 180, "max_attempts": 720, "max_cost": 40.0}
    assert ctx.limits() == {"max_attempts": 720, "max_cost": 40.0, "max_sources": 180}
    for key, val in (("max_requests", 721), ("max_cost", 40.01), ("currency", "EUR")):
        c = copy.deepcopy(project_config)
        c["hybrid_experiment"]["pilot"]["gate"][key] = val
        with pytest.raises(pr.PilotConfigError):
            pr.mode_context(c)
    c = copy.deepcopy(project_config)
    c["hybrid_experiment"]["pilot"]["sources_per_task"]["QA"] = 61                # 181 sources
    with pytest.raises(pr.PilotConfigError):
        pr.mode_context(c)


def test_pilot_attempts_and_retries_are_cumulative_across_runs(cfg):
    b = pilot_bounds(cfg)
    t = ProviderError(ProviderErrorKind.TIMEOUT, "t")
    cap = round(3 * b[0] + b[1] + 0.5 * b[2], 6)                # run A: 3 attempts (2 retries) + 1, then budget
    prov_a, client_a = real([t, t, ok(usage=False), ok(usage=False)])
    a = run(approve(cfg, max_requests=12, max_cost=cap), prov_a, stamp="20000101T000000Z")
    assert len(client_a.calls) == 4 and a["stop_reason"].startswith("budget")
    assert a["cumulative_pilot_ledger"]["attempts_used"] == 4      # retries count
    prov_b, client_b = real([ok()] * 20)                            # run B: a NEW folder, same allowance
    s = run(approve(cfg, max_requests=12, max_cost=5.0), prov_b, stamp="20000101T000001Z")
    assert len(client_b.calls) == 8 and s["stop_reason"].startswith("request limit")   # 12 - 4 left
    cum = s["cumulative_pilot_ledger"]
    assert cum["attempts_used"] == 12 and len(cum["runs"]) == 2 and cum["unique_sources_reserved"] == 10
    with pytest.raises(pr.cl.PilotLedgerError, match="attempt limit exhausted: 12/12"):
        run(approve(cfg, max_requests=12, max_cost=5.0), real()[0], stamp="20000101T000002Z")


def test_pilot_cost_reservations_and_reconciliation(cfg, tmp_path):
    prov, _ = real()                                                # usage reported: confirmed, nothing outstanding
    s = run(approve(cfg), prov)
    cum = s["cumulative_pilot_ledger"]
    assert cum["confirmed_usage_cost"] == pytest.approx(12 * 0.0004) and cum["outstanding_reservations"] == 0
    assert cum["settled_without_usage_bound"] == 0 and cum["worst_case_total"] == pytest.approx(12 * 0.0004)
    assert cum["billing_confirmed_cost"] is None
    c2 = copy.deepcopy(cfg)                                         # no usage: never assumed to be zero
    c2["hybrid_experiment"]["runner"]["results_dir"] = str(tmp_path / "r2")
    b = pilot_bounds(c2)
    s = run(approve(c2), real([ok(usage=False)] * 12)[0])
    cum = s["cumulative_pilot_ledger"]
    assert cum["confirmed_usage_cost"] == 0 and cum["settled_without_usage_bound"] == pytest.approx(sum(b))
    assert cum["worst_case_total"] == pytest.approx(sum(b))
    c3 = copy.deepcopy(cfg)                                         # interrupted: reservation stays outstanding
    c3["hybrid_experiment"]["runner"]["results_dir"] = str(tmp_path / "r3")
    b = pilot_bounds(c3)
    with pytest.raises(KeyboardInterrupt):
        run(approve(c3), real([ok(), KeyboardInterrupt()])[0])
    st = pilot_status(c3)
    assert st["ok"] and st["outstanding_reservations"] == pytest.approx(4 * b[1])
    assert st["worst_case_total"] == pytest.approx(0.0004 + 4 * b[1]) and st["attempts_used"] == 1 + 4


def test_pilot_sources_never_sent_by_two_runs(cfg):
    b = pilot_bounds(cfg)
    cap = round(sum(b[:5]) + 0.5 * b[5], 6)
    prov_a, client_a = real([ok(usage=False)] * 20)
    a = run(approve(cfg, max_requests=24, max_cost=cap), prov_a, stamp="20000101T000000Z")
    assert len(client_a.calls) == 5
    prov_b, client_b = real()
    s = run(approve(cfg, max_requests=24, max_cost=5.0), prov_b, stamp="20000101T000001Z")
    assert len(client_b.calls) == 7 and s["skipped_this_session"]["owned_by_other_run"] == 5
    assert not set(sent_inputs(client_a)) & set(sent_inputs(client_b))
    assert s["cumulative_pilot_ledger"]["unique_sources_reserved"] == 12
    with pytest.raises(pr.cl.PilotLedgerError, match="source limit reached|already sent"):   # nothing left
        run(approve(cfg, max_requests=24, max_cost=5.0), real()[0], stamp="20000101T000002Z")
    owners = pr.cl.source_owners(pr.cl.load_entries(pilot_root(cfg), pr.PILOT_HARD_CEILINGS, pr.cl.PILOT))
    assert len(owners) == 12 and set(owners.values()) == {Path(a["folder"]).name, Path(s["folder"]).name}


def test_pilot_uncertain_and_failed_recover_only_in_their_own_run(cfg):
    c = approve(cfg, max_requests=40)
    prov_a, client_a = real([ok(), KeyboardInterrupt()])              # source 2 in flight at the crash
    with pytest.raises(KeyboardInterrupt):
        run(c, prov_a, stamp="20000101T000000Z")
    folder_a = next((pilot_root(cfg) / "real").iterdir())
    prov_b, client_b = real()
    b = run(c, prov_b, stamp="20000101T000001Z")                      # new run: never touches A's two sources
    assert len(client_b.calls) == 10 and b["skipped_this_session"]["owned_by_other_run"] == 2
    prov_r, client_r = real()
    r = run(c, prov_r, resume_dir=folder_a)                          # resume without the flag: uncertain kept
    assert client_r.calls == [] and r["unresolved_in_flight"] == 1
    prov_u, client_u = real()
    r = run(c, prov_u, resume_dir=folder_a, retry_uncertain=True)    # documented recovery
    assert len(client_u.calls) == 1 and r["skipped_this_session"]["owned_by_other_run"] == 10
    assert client_u.calls[0]["input"] == client_a.calls[1]["input"]
    entries = pr.cl.load_entries(pilot_root(cfg), pr.PILOT_HARD_CEILINGS, pr.cl.PILOT)
    sessions = [(e["action"], e["retry_uncertain"]) for e in entries if e["type"] == "session"]
    assert sessions == [("new", False), ("new", False), ("resume", False), ("resume", True)]
    succ = {}
    for e in entries:
        if e["type"] == "settle" and e["success"]:
            src = next(x["source_key"] for x in entries if x["type"] == "reserve" and x["request_id"] == e["request_id"])
            succ.setdefault(src, []).append(e["run_id"])
    assert len(succ) == 12 and all(len(v) == 1 for v in succ.values())   # one successful response per source


def test_pilot_stale_or_foreign_acknowledgement_refused(cfg, monkeypatch):
    c = approve(cfg, max_requests=40)
    run(c, real([ok()] * 3 + [ProviderError(ProviderErrorKind.AUTHENTICATION, "a", status_code=401)])[0])
    no_network(monkeypatch)
    for bad in (c,                                                                  # stale: head moved
                approve(cfg, max_requests=40, ack=APPROVAL_PHRASE.format(n=40, cost=5.0, currency="USD")),
                approve(cfg, max_requests=40, ack=pr.pilot_approval_phrase(40, 5.0, "USD", "0" * 64))):
        with pytest.raises(GateRefused):
            pr.execute(bad, confirm_real_run=True, env=ENV)
    before = pilot_status(cfg)["attempts_used"]
    closed = copy.deepcopy(cfg)                                                     # close, then reopen
    with pytest.raises(GateRefused):
        pr.execute(closed, confirm_real_run=True, env=ENV)
    assert pilot_status(cfg)["attempts_used"] == before == 4                       # usage never reset
    with pytest.raises(GateRefused):                                               # smoke approval: wrong gate
        pr.execute(approve_smoke(cfg), confirm_real_run=True, env=ENV)


def test_pilot_refusals_never_create_a_network_client(cfg, monkeypatch):
    no_network(monkeypatch)
    with pytest.raises(GateRefused):
        pr.execute(cfg, confirm_real_run=True, env=ENV)                            # gate closed
    c = approve(cfg)
    pilot_ledger(cfg).unlink()                                                      # ledger missing
    with pytest.raises(GateRefused, match="acknowledgement"):                      # its phrase cannot match
        pr.execute(c, confirm_real_run=True, env=ENV)
    c["hybrid_experiment"]["pilot"]["gate"]["acknowledgement"] = pr.pilot_approval_phrase(12, 5.0, "USD", None)
    with pytest.raises(pr.cl.PilotLedgerError, match="missing"):                   # and the ledger check refuses
        pr.execute(c, confirm_real_run=True, env=ENV)
    assert not pilot_ledger(cfg).exists()
    ensure_pilot_ledger(cfg)
    with pr.cl._lock(pilot_root(cfg), pr.cl.PILOT):                                 # lock held elsewhere
        with pytest.raises(pr.cl.PilotLedgerError, match="lock"):
            pr.execute(approve(cfg), confirm_real_run=True, env=ENV)
    with pytest.raises(pr.cl.PilotLedgerError, match="budget exhausted"):          # allowance too small
        pr.execute(approve(cfg, max_cost=0.0001), confirm_real_run=True, env=ENV)
    assert not (pilot_root(cfg) / "real").exists()


@pytest.mark.parametrize("corrupt", _corrupt_cases(), ids=lambda f: f.__name__)
def test_pilot_corrupt_ledger_fails_closed(cfg, monkeypatch, corrupt):
    run(approve(cfg, max_requests=40), real()[0], stamp="20000101T000000Z")
    corrupt(pilot_ledger(cfg))
    no_network(monkeypatch)
    with pytest.raises(pr.cl.PilotLedgerError):
        pr.execute(approve(cfg, max_requests=40), confirm_real_run=True, env=ENV)
    assert not pilot_status(cfg)["ok"]


@pytest.mark.parametrize("tamper", ["response_text", "request_hash", "responses_deleted", "telemetry_deleted",
                                    "folder_deleted", "unknown_folder"])
def test_pilot_altered_or_missing_history_fails_closed_and_audit_detects_it(cfg, monkeypatch, tamper):
    s = run(approve(cfg, max_requests=40), real()[0], stamp="20000101T000000Z")
    f = Path(s["folder"])
    audit_ok = pr.audit_run(f, Path(cfg["hybrid_experiment"]["sources_file"]), env=ENV)
    assert next(x for x in audit_ok["checks"] if x["check"] == "cumulative_pilot_ledger_reconciles")["ok"]
    if tamper == "response_text":
        rows = [json.loads(x) for x in (f / "responses.jsonl").read_text().splitlines()]
        rows[0]["response_text"] = "edited"
        (f / "responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    elif tamper == "request_hash":
        rows = [json.loads(x) for x in (f / "requests.jsonl").read_text().splitlines()]
        rows[0]["request_sha256"] = "0" * 64
        (f / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    elif tamper == "responses_deleted":
        (f / "responses.jsonl").unlink()
    elif tamper == "telemetry_deleted":
        (f / "telemetry.jsonl").write_text("")
    elif tamper == "folder_deleted":
        shutil.rmtree(f)
    else:
        shutil.copytree(f, f.with_name(f.name + "_x"))
    no_network(monkeypatch)
    with pytest.raises(pr.cl.PilotLedgerError):
        pr.execute(approve(cfg, max_requests=40), confirm_real_run=True, env=ENV)
    assert not pilot_status(cfg)["ok"]
    if f.exists():
        audit = pr.audit_run(f, Path(cfg["hybrid_experiment"]["sources_file"]), env=ENV)
        assert not next(x for x in audit["checks"] if x["check"] == "cumulative_pilot_ledger_reconciles")["ok"]


def test_pilot_dry_run_and_mock_never_touch_the_ledger(cfg, monkeypatch):
    import src.llm.openai_provider as op
    monkeypatch.setattr(op, "_import_openai", lambda: (_ for _ in ()).throw(AssertionError("SDK imported")))
    d = pr.dry_run(cfg, env={}, stamp="20000101T000000Z")                          # no ledger: still usable
    assert d["all_checks_passed"] and d["preflight"]["cumulative_pilot_ledger"]["ok"] is False
    assert not pilot_ledger(cfg).exists()
    assert pr.execute(cfg, use_mock=True, sleep=lambda x: None, env={})["audit_passed"]
    assert not pilot_ledger(cfg).exists()
    monkeypatch.undo()
    run(approve(cfg, max_requests=40), real()[0], stamp="20000101T000001Z")
    before = pilot_ledger(cfg).read_bytes()
    d = pr.dry_run(approve(cfg, max_requests=40), env=ENV, stamp="20000101T000002Z")
    assert d["preflight"]["cumulative_pilot_ledger"]["unique_sources_reserved"] == 12
    assert any("already sent" in p or "source limit" in p for p in d["gate"]["problems"])
    assert pr.execute(cfg, use_mock=True, sleep=lambda x: None, env={}, stamp="20000101T000003Z")["audit_passed"]
    assert pilot_ledger(cfg).read_bytes() == before


def test_pilot_ledger_has_no_credentials_or_messages(cfg):
    leaky = map_openai_error(sdk_error(headers={"authorization": f"Bearer {KEY}", "x-request-id": KEY},
                                       body={"code": "rate_limit_exceeded", "message": KEY},
                                       message=f"key {KEY}"))
    run(approve(cfg, max_requests=40), real([leaky] * 4 + [ok()] * 20)[0])
    text = pilot_ledger(cfg).read_text() + folder_text(next((pilot_root(cfg) / "real").iterdir()))
    assert KEY not in text and "Bearer" not in text


def test_pilot_ledger_reinitialisation_reproduces_history(cfg):
    """Restore drill: a ledger rebuilt from intact run folders has the same accounting (never a reset)."""
    t = ProviderError(ProviderErrorKind.TIMEOUT, "t")
    run(approve(cfg, max_requests=40), real([t, ok(usage=False)] + [ok()] * 20)[0])
    before = pilot_status(cfg)
    with pytest.raises(pr.cl.PilotLedgerError, match="already exists"):
        pr.cl.init_ledger(pilot_root(cfg), pr.PILOT_HARD_CEILINGS, pr.cl.PILOT)
    pilot_ledger(cfg).rename(pilot_ledger(cfg).with_suffix(".lost"))
    pr.cl.init_ledger(pilot_root(cfg), pr.PILOT_HARD_CEILINGS, pr.cl.PILOT)
    after = pilot_status(cfg)
    for k in ("attempts_used", "confirmed_usage_cost", "settled_without_usage_bound", "worst_case_total",
              "unique_sources_reserved", "unique_sources_succeeded"):
        assert after[k] == before[k], k


def test_pilot_plan_still_180_sources(reference_pilot_config):
    spec, settings, sources_file = pr.load_settings(reference_pilot_config)
    assert spec.sources_per_task == {"QA": 60, "Summary": 60, "Data2txt": 60} and spec.n_requests == 180
    assert spec.seed == 42 and pr.spec_hash(spec, settings)[:6] == "099beb"
    if sources_file.exists():
        plan = pr.plan_pilot(spec, pr.load_sources(sources_file))
        assert plan["n_items"] == 180 and plan["official_test_sources_used"] == 0
        assert {t: sum(c.values()) for t, c in plan["partition_counts_sources"].items()} == \
            {"QA": 60, "Summary": 60, "Data2txt": 60}


# =========================================================================== 7G: credit exhaustion stops at once
from tests.test_openai_429_classification import CREDIT_MSG, RATE_MSG, err as sdk_body, sdk_exception  # noqa: E402


def test_dec15_credit_exhaustion_now_stops_after_one_attempt(cfg):
    """Replay of 2026-12-15: 12 credit-exhausted 429s are available, the runner now uses exactly one."""
    credit = sdk_exception(body=sdk_body(message=CREDIT_MSG))
    prov, client = real([credit] * 12)
    s = smoke_run(approve_smoke(cfg), prov)
    assert len(client.calls) == 1 and s["stop_reason"] == "fatal provider error: insufficient_quota"
    assert s["cumulative_smoke_ledger"]["attempts_used"] == 1                    # 11 attempts saved
    f = Path(s["folder"])
    fail = json.loads((f / "failures.jsonl").read_text().splitlines()[0])
    d = fail["attempt_error_diagnostics"][0]
    assert (fail["final_error_kind"], fail["attempts"]) == ("insufficient_quota", 1)
    assert (d["error_category"], d["classification_basis"], d["http_status"]) == \
        ("credit_balance_exhausted", "message_pattern", 429)
    assert "prepaid" not in folder_text(f) and s["audit_passed"]                # message never stored


def test_credit_exhaustion_stops_the_full_pilot_at_the_first_request(cfg):
    prov, client = real([sdk_exception(body=sdk_body(message=CREDIT_MSG))] * 40)
    s = run(approve(cfg, max_requests=40), prov)
    assert len(client.calls) == 1 and s["stop_reason"] == "fatal provider error: insufficient_quota"
    assert s["cumulative_pilot_ledger"]["attempts_used"] == 1


def test_unclassified_429_stops_after_one_attempt(cfg):
    prov, client = real([sdk_exception(body=sdk_body(message="Something unexpected."))] * 12)
    s = smoke_run(approve_smoke(cfg), prov)
    assert len(client.calls) == 1 and s["stop_reason"] == "fatal provider error: unclassified_429"


def test_genuine_rate_limit_is_retried_honouring_retry_after(cfg):
    rl = sdk_exception(body=sdk_body(message=RATE_MSG, type="requests", code="rate_limit_exceeded"),
                       headers={"retry-after": "7", "x-ratelimit-remaining-requests": "0"})
    prov, client = real([rl, ok(), ok(), ok()])
    waits = []
    ensure_ledger(cfg)
    s = pr.execute(approve_smoke(cfg), provider=prov, confirm_real_run=True, env=ENV, sleep=waits.append, mode=SMOKE)
    assert len(client.calls) == 4 and s["status"] == "complete" and waits and min(waits) >= 7.0 * 0.9
    tel = json.loads(Path(s["folder"], "telemetry.jsonl").read_text().splitlines()[0])["telemetry"]
    assert tel["attempt_log"][0]["error_diagnostics"]["error_category"] == "rate_limit" and tel["request_success"]
