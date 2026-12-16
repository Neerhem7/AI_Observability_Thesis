"""Milestone 7K: the separately gated one-request validation mode.

No network request is ever made. The "real" path uses the project's own ``OpenAIProvider`` on the fake in-memory
client of ``tests.test_hybrid_pilot_runner``; SDK errors are real ``openai`` exception objects produced by a local
mock transport (``tests.test_openai_429_classification``). Every ledger and run folder lives under ``tmp_path``.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import httpx
import openai
import pytest
import yaml

from src.experiments.hybrid import cumulative_ledger as cl
from src.experiments.hybrid import pilot_runner as pr
from src.experiments.hybrid.experiment_spec import GateRefused, load_sources, plan_pilot, spec_from_config
from tests.test_hybrid_pilot_runner import (ENV, KEY, _sources, approve, approve_smoke, cfg, ensure_pilot_ledger,  # noqa: F401
                                            folder_text, ok, real)
from tests.test_openai_429_classification import CREDIT_MSG, RATE_MSG, err, sdk_exception

PHRASE = "I approve exactly one paid validation request of at most 0.10 USD"
REAL_SOURCES = Path("data/processed/ragtruth/ragtruth_sources.jsonl")


# ------------------------------------------------------------------------------------------------ fixtures
@pytest.fixture
def vcfg(cfg):
    """The synthetic test config plus an official-train QA source '15384' with its own unique context."""
    src = Path(cfg["hybrid_experiment"]["sources_file"])
    extra = {"source_id": "15384", "task_type": "QA", "source": "MARCO", "split": "train",
             "prompt": "Briefly answer the following question:\nwhich item is unique?\npassage 999: a unique fact",
             "source_info": {"question": "which item is unique?", "passages": "passage 999: a unique fact"}}
    src.write_text(src.read_text(encoding="utf-8") + json.dumps(extra) + "\n", encoding="utf-8")
    plan = plan_pilot(spec_from_config(cfg), load_sources(src))
    assert "15384" not in {i["source_id"] for i in plan["items"]}           # the fixture itself is isolated
    return cfg


def vroot(c):
    return Path(c["hybrid_experiment"]["runner"]["results_dir"]) / "validation"


def init_validation_ledger(c):
    cl.init_ledger(vroot(c), pr.VALIDATION_HARD_CEILINGS, cl.VALIDATION)


def open_gate(c, max_cost=0.10, ack=PHRASE, approved=True, n=1):
    c = copy.deepcopy(c)
    c["hybrid_experiment"]["validation"]["gate"] = {"approved": approved, "max_requests": n, "max_cost": max_cost,
                                                    "currency": "USD", "acknowledgement": ack}
    return c


def vexec(c, provider, **kw):
    kw.setdefault("env", ENV)
    kw.setdefault("confirm_real_run", True)
    return pr.execute(c, provider=provider, mode="validation", sleep=lambda s: None, **kw)


def ledger_entries(c):
    return [json.loads(x) for x in (vroot(c) / cl.LEDGER_FILE).read_text().splitlines()]


def snapshot(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(root).rglob("*")) if p.is_file() and not p.name.endswith(".lock")}


def rate_limit(after="1"):
    return sdk_exception(body=err(message=RATE_MSG, type="requests", code="rate_limit_exceeded"),
                         headers={"retry-after": after})


def timeout():
    return openai.APITimeoutError(request=httpx.Request("POST", "http://localhost.invalid/v1/responses"))


# ------------------------------------------------------------------------------------------------ plan
def test_plan_is_exactly_one_isolated_official_train_qa_source(vcfg):
    ctx = pr.mode_context(vcfg, "validation")
    plan = ctx.plan(load_sources(ctx.sources_file))
    assert plan["n_items"] == 1 and plan["mode"] == "validation"
    (item,) = plan["items"]
    assert (item["task_type"], item["source_id"], item["slot"], item["official_split"]) == ("QA", "15384", 0, "train")
    assert item["pilot_partition"] == "outside_pilot" and plan["official_test_sources_used"] == 0
    full = plan_pilot(ctx.spec, load_sources(ctx.sources_file))
    assert item["source_id"] not in {i["source_id"] for i in full["items"]}
    assert item["context_group"] not in {i["context_group"] for i in full["items"]}
    assert plan == ctx.plan(load_sources(ctx.sources_file))                  # deterministic


@pytest.mark.skipif(not REAL_SOURCES.exists(), reason="processed RAGTruth sources not present")
def test_real_source_15384_is_isolated_from_the_real_180_source_plan(project_config):
    ctx = pr.mode_context(project_config, "validation")
    sources = load_sources(ctx.sources_file)
    src = {s["source_id"]: s for s in sources}["15384"]
    assert src["split"] == "train" and src["task_type"] == "QA"
    plan = ctx.plan(sources)
    full = plan_pilot(ctx.spec, sources)
    assert full["n_items"] == 180
    assert "15384" not in {i["source_id"] for i in full["items"]}
    assert plan["items"][0]["context_group"] not in {i["context_group"] for i in full["items"]}


@pytest.mark.parametrize("change, match", [
    ({"split": "test"}, "official 'test'"),
    ({"task_type": "Summary"}, "task 'Summary'"),
    ({"prompt": "  "}, "no prompt"),
])
def test_plan_refuses_a_non_train_non_qa_or_empty_source(vcfg, change, match):
    ctx = pr.mode_context(vcfg, "validation")
    sources = [dict(s, **change) if s["source_id"] == "15384" else s for s in load_sources(ctx.sources_file)]
    with pytest.raises(pr.ValidationPlanError, match=match):
        pr.validation_plan(ctx.spec, sources, ctx.validation)


def test_plan_refuses_a_source_or_context_group_inside_the_pilot(vcfg, monkeypatch):
    ctx = pr.mode_context(vcfg, "validation")
    sources = load_sources(ctx.sources_file)
    real_plan = pr.plan_pilot(ctx.spec, sources)
    group = pr._context_hash({s["source_id"]: s for s in sources}["15384"])[:16]
    with_source = {**real_plan, "items": real_plan["items"] + [{**real_plan["items"][0], "source_id": "15384"}]}
    monkeypatch.setattr(pr, "plan_pilot", lambda spec, src: with_source)
    with pytest.raises(pr.ValidationPlanError, match="in the full pilot plan"):
        pr.validation_plan(ctx.spec, sources, ctx.validation)
    with_group = {**real_plan, "items": real_plan["items"] + [{**real_plan["items"][0], "context_group": group}]}
    monkeypatch.setattr(pr, "plan_pilot", lambda spec, src: with_group)
    with pytest.raises(pr.ValidationPlanError, match="shares context group"):
        pr.validation_plan(ctx.spec, sources, ctx.validation)


def test_only_source_15384_can_be_configured(vcfg):
    c = copy.deepcopy(vcfg)
    c["hybrid_experiment"]["validation"]["source_id"] = "14469"            # a pilot QA source
    with pytest.raises(ValueError):
        pr.mode_context(c, "validation")


# ------------------------------------------------------------------------------------------------ config + gate
@pytest.mark.parametrize("gate, match", [
    ({"max_requests": 2}, "exactly 1"),
    ({"max_cost": 0.11}, "hard ceiling"),
    ({"currency": "EUR"}, "USD"),
])
def test_config_cannot_raise_the_hard_ceilings(vcfg, gate, match):
    c = copy.deepcopy(vcfg)
    c["hybrid_experiment"]["validation"]["gate"].update(gate)
    with pytest.raises(pr.ValidationConfigError, match=match):
        pr.mode_context(c, "validation")


def test_missing_section_never_falls_back_to_another_mode(vcfg):
    c = copy.deepcopy(vcfg)
    del c["hybrid_experiment"]["validation"]
    with pytest.raises(pr.ValidationConfigError):
        pr.mode_context(c, "validation")


def test_project_config_keeps_the_validation_gate_closed(project_config):
    g = project_config["hybrid_experiment"]["validation"]["gate"]
    assert g == {"approved": False, "max_requests": None, "max_cost": None, "currency": None,
                 "acknowledgement": None}
    assert project_config["hybrid_experiment"]["validation"]["source_id"] == "15384"


def test_phrase_and_required_acknowledgement(vcfg):
    ctx = pr.mode_context(open_gate(vcfg), "validation")
    assert ctx.required_acknowledgement() == PHRASE
    assert pr.mode_context(open_gate(vcfg, max_cost=0.05), "validation").required_acknowledgement() == \
        "I approve exactly one paid validation request of at most 0.05 USD"


@pytest.mark.parametrize("mutate, match", [
    (lambda c: open_gate(c, approved=False), "gate.approved is false"),
    (lambda c: open_gate(c, ack=None), "acknowledgement does not match"),
    (lambda c: open_gate(c, ack="I approve a paid pilot run of at most 1 requests and 0.1 USD from ledger state x"),
     "acknowledgement does not match"),
    (lambda c: open_gate(c, ack="I approve a paid smoke test of exactly 3 sources with at most 1 requests and 0.1 USD"),
     "acknowledgement does not match"),
])
def test_closed_or_wrongly_approved_gate_refuses_before_any_client(vcfg, monkeypatch, mutate, match):
    init_validation_ledger(vcfg)
    monkeypatch.setattr(pr, "make_real_provider", lambda spec: pytest.fail("network client created"))
    before = (vroot(vcfg) / cl.LEDGER_FILE).read_bytes()
    with pytest.raises(GateRefused, match=match):
        vexec(mutate(vcfg), None)
    assert (vroot(vcfg) / cl.LEDGER_FILE).read_bytes() == before


def test_missing_flag_key_or_ledger_refuses_before_any_client(vcfg, monkeypatch):
    monkeypatch.setattr(pr, "make_real_provider", lambda spec: pytest.fail("network client created"))
    c = open_gate(vcfg)
    with pytest.raises(cl.ValidationLedgerError, match="validation-ledger-init"):
        vexec(c, None)                                                        # no ledger: fail closed
    assert not (vroot(c) / cl.LEDGER_FILE).exists()                          # nothing created implicitly
    init_validation_ledger(c)
    with pytest.raises(GateRefused, match="--confirm-real-run"):
        vexec(c, None, confirm_real_run=False)
    with pytest.raises(GateRefused, match="OPENAI_API_KEY"):
        vexec(c, None, env={})


def test_validation_approval_never_opens_the_pilot_or_smoke_gates(vcfg):
    c = open_gate(vcfg)
    for mode in ("pilot", "smoke_test"):
        with pytest.raises(GateRefused):
            pr.mode_context(c, mode).check_gate(ENV)
    pilot_ok = approve(c)                                                     # an approved pilot gate ...
    with pytest.raises(GateRefused):                                          # ... does not open validation
        pr.mode_context(open_gate(pilot_ok, approved=False), "validation").check_gate(ENV)


# ------------------------------------------------------------------------------------------------ one attempt
def test_success_is_one_call_with_full_usage_and_cost_recorded(vcfg):
    c = open_gate(vcfg)
    init_validation_ledger(c)
    prov, client = real([ok(text="An answer.", inp=900, out=300)])
    s = vexec(c, prov)
    assert len(client.calls) == 1 and s["status"] == "complete" and s["audit_passed"], s
    folder = Path(s["folder"])
    assert folder.parent == vroot(c) / "real" and folder.name.startswith("hybrid_validation_real_")
    (tel,) = [json.loads(x)["telemetry"] for x in (folder / "telemetry.jsonl").read_text().splitlines()]
    assert (tel["input_tokens"], tel["output_tokens"], tel["attempts"], tel["retry_count"]) == (900, 300, 1, 0)
    assert tel["resolved_model"] == "gpt-6.2-sol-2026-06-01" and tel["provider_response_id"] == "resp_fake"
    assert tel["finish_reason"] and tel["end_to_end_latency_ms"] is not None and tel["request_success"]
    assert tel["cost"] == pytest.approx(900 * 2e-6 + 300 * 10e-6)
    (resp,) = [json.loads(x) for x in (folder / "responses.jsonl").read_text().splitlines()]
    assert resp["response_text"] == "An answer." and resp["usage_details_provider_reported"]
    # ledger: reserve (1 attempt, full worst case) BEFORE the call, then settle with the reported cost
    e = ledger_entries(c)
    assert [x["type"] for x in e] == ["genesis", "run_open", "session", "reserve", "settle"]
    assert e[3]["allowed_attempts"] == 1 and 0.04 < e[3]["attempt_bound"] <= 0.10
    assert e[4]["attempts"] == 1 and e[4]["reported_cost"] == pytest.approx(tel["cost"])
    st = cl.status(vroot(c), pr.VALIDATION_HARD_CEILINGS, pr.VALIDATION_HARD_CEILINGS, cl.VALIDATION)
    assert st["ok"] and st["attempts_used"] == 1 and st["remaining_attempts"] == 0


def test_missing_usage_stays_null_and_the_worst_case_stays_charged(vcfg):
    c = open_gate(vcfg)
    init_validation_ledger(c)
    prov, client = real([ok(usage=False)])
    s = vexec(c, prov)
    folder = Path(s["folder"])
    (tel,) = [json.loads(x)["telemetry"] for x in (folder / "telemetry.jsonl").read_text().splitlines()]
    assert tel["input_tokens"] is None and tel["output_tokens"] is None and tel["cost"] is None   # never invented
    st = cl.status(vroot(c), pr.VALIDATION_HARD_CEILINGS, pr.VALIDATION_HARD_CEILINGS, cl.VALIDATION)
    assert st["committed_upper_bound"] == pytest.approx(ledger_entries(c)[3]["attempt_bound"])


@pytest.mark.parametrize("failure, kind", [
    (lambda: rate_limit("1"), "rate_limit"),                 # retryable 429: still exactly one call
    (lambda: rate_limit("120"), "rate_limit"),               # long Retry-After: no wait, no retry
    (lambda: sdk_exception(status=503, body=err(message="overloaded")), "server_error"),
    (lambda: sdk_exception(body=err(message=CREDIT_MSG)), "insufficient_quota"),
    (lambda: sdk_exception(body=err(message="???")), "unclassified_429"),
    (timeout, "timeout"),
])
def test_every_failure_is_exactly_one_call_and_never_retried(vcfg, failure, kind):
    c = open_gate(vcfg)
    init_validation_ledger(c)
    waits = []
    prov, client = real([failure(), ok(), ok()])
    s = pr.execute(c, provider=prov, mode="validation", env=ENV, confirm_real_run=True, sleep=waits.append)
    assert len(client.calls) == 1 and waits == [] and s["status"] != "complete"
    (f,) = [json.loads(x) for x in (Path(s["folder"]) / "failures.jsonl").read_text().splitlines()]
    assert f["attempts"] == 1 and f["final_error_kind"] == kind
    assert ledger_entries(c)[3]["allowed_attempts"] == 1
    text = folder_text(s["folder"])
    assert KEY not in text and CREDIT_MSG not in text and RATE_MSG not in text and "overloaded" not in text
    prov2, client2 = real()
    with pytest.raises(GateRefused):        # never again: ledger exhausted (or, after a 429, Retry-After pending)
        vexec(c, prov2)
    assert client2.calls == []


def test_an_interrupted_request_is_consumed_and_never_resent(vcfg):
    c = open_gate(vcfg)
    init_validation_ledger(c)
    prov, client = real([KeyboardInterrupt()])               # process killed mid-request: outcome unknown
    with pytest.raises(KeyboardInterrupt):
        vexec(c, prov)
    assert len(client.calls) == 1
    e = ledger_entries(c)
    assert [x["type"] for x in e] == ["genesis", "run_open", "session", "reserve"]      # in flight: no settle
    st = cl.status(vroot(c), pr.VALIDATION_HARD_CEILINGS, pr.VALIDATION_HARD_CEILINGS, cl.VALIDATION)
    assert st["ok"] and st["attempts_used"] == 1                     # the in-flight attempt is consumed ...
    assert st["outstanding_reservations"] == pytest.approx(e[3]["attempt_bound"])   # ... at its full worst case
    prov2, client2 = real()
    with pytest.raises(cl.ValidationLedgerError, match="attempt limit exhausted"):
        vexec(c, prov2)
    assert client2.calls == []


@pytest.mark.parametrize("first", [lambda: ok(), lambda: sdk_exception(body=err(message=CREDIT_MSG))])
def test_second_execution_is_refused_before_any_client_and_writes_nothing(vcfg, monkeypatch, first):
    c = open_gate(vcfg)
    init_validation_ledger(c)
    vexec(c, real([first()])[0])
    before = (vroot(c) / cl.LEDGER_FILE).read_bytes()
    runs = sorted((vroot(c) / "real").iterdir())
    monkeypatch.setattr(pr, "make_real_provider", lambda spec: pytest.fail("network client created"))
    with pytest.raises(cl.ValidationLedgerError, match="attempt limit exhausted"):
        vexec(c, None)
    assert (vroot(c) / cl.LEDGER_FILE).read_bytes() == before and sorted((vroot(c) / "real").iterdir()) == runs


def test_ledger_cannot_be_reinitialised_after_use(vcfg):
    c = open_gate(vcfg)
    init_validation_ledger(c)
    vexec(c, real([sdk_exception(body=err(message=CREDIT_MSG))])[0])
    with pytest.raises(cl.ValidationLedgerError, match="never re-initialised"):
        init_validation_ledger(c)


@pytest.mark.parametrize("kw", [{"resume_dir": Path("x")}, {"retry_failed": True}, {"retry_uncertain": True}])
def test_resume_and_retry_options_are_refused(vcfg, monkeypatch, kw):
    c = open_gate(vcfg)
    init_validation_ledger(c)
    monkeypatch.setattr(pr, "make_real_provider", lambda spec: pytest.fail("network client created"))
    before = (vroot(c) / cl.LEDGER_FILE).read_bytes()
    with pytest.raises(pr.ValidationRefused):
        vexec(c, None, **kw)
    with pytest.raises(pr.ValidationRefused):                # mock runs refuse them too
        pr.execute(c, use_mock=True, mode="validation", **kw)
    assert (vroot(c) / cl.LEDGER_FILE).read_bytes() == before


@pytest.mark.parametrize("flag", ["--resume", "--retry-failed", "--retry-uncertain"])
def test_cli_offers_no_resume_or_retry_flags(flag):
    with pytest.raises(SystemExit):
        pr.main(["validation-execute", flag] + (["x"] if flag == "--resume" else []))


# ------------------------------------------------------------------------------------------------ isolation
def test_validation_never_touches_pilot_or_smoke_ledgers_or_runs(vcfg):
    root = Path(vcfg["hybrid_experiment"]["runner"]["results_dir"])
    ensure_pilot_ledger(vcfg)
    pr.execute(approve(vcfg), provider=real()[0], confirm_real_run=True, env=ENV, sleep=lambda s: None)  # a pilot run
    cl.init_ledger(root / "smoke_test", pr.SMOKE_HARD_CEILINGS, cl.SMOKE)
    pr.execute(approve_smoke(vcfg), provider=real()[0], confirm_real_run=True, env=ENV, sleep=lambda s: None,
               mode="smoke_test")
    before = snapshot(root)
    c = open_gate(vcfg)
    init_validation_ledger(c)
    vexec(c, real()[0])
    after = snapshot(root)
    assert {k: v for k, v in after.items() if not k.startswith("validation/")} == before
    for mode in ("pilot", "smoke_test"):                     # their ledgers still reconcile with their folders
        ctx = pr.mode_context(vcfg, mode)
        assert cl.status(ctx.results_root(), ctx.hard_ceilings, ctx.limits(), ctx.scope)["ok"]


def test_validation_folders_are_unknown_to_the_pilot_reconciliation(vcfg):
    c = open_gate(vcfg)
    init_validation_ledger(c)
    vexec(c, real()[0])
    ensure_pilot_ledger(vcfg)                                # created after a validation run: migrates nothing
    ctx = pr.mode_context(vcfg, "pilot")
    st = cl.status(ctx.results_root(), ctx.hard_ceilings, ctx.limits(), ctx.scope)
    assert st["ok"] and st["attempts_used"] == 0 and st["runs"] == {}


def test_pilot_and_smoke_specification_hashes_are_unchanged(reference_pilot_config, project_config):
    for mode, expected in (("pilot", "099beb"), ("smoke_test", "37df1e")):   # reference: 3 retries, closed gates
        ctx = pr.mode_context(reference_pilot_config, mode)
        assert pr.spec_hash(ctx.spec, ctx.settings, ctx.extra())[:6] == expected
    ctx = pr.mode_context(project_config, "pilot")                            # the real config: the run's 61163c
    assert pr.spec_hash(ctx.spec, ctx.settings, ctx.extra())[:6] == "61163c"
    c = copy.deepcopy(reference_pilot_config)
    del c["hybrid_experiment"]["validation"]                 # the section has no influence on the pilot
    ctx = pr.mode_context(c, "pilot")
    assert pr.spec_hash(ctx.spec, ctx.settings, ctx.extra())[:6] == "099beb"


def test_pilot_manifest_and_order_unchanged_and_validation_has_no_order(vcfg):
    s = pr.dry_run(vcfg)                                     # pilot dry run still records its execution order
    assert json.loads((Path(s["folder"]) / "source_manifest.json").read_text())["execution_order"]["n_items"] == 12
    v = pr.dry_run(vcfg, mode="validation")
    m = json.loads((Path(v["folder"]) / "source_manifest.json").read_text())
    assert "execution_order" not in m and m["n_items"] == 1


# ------------------------------------------------------------------------------------------------ dry run
def test_dry_run_reports_worst_case_and_never_creates_a_client_or_ledger(vcfg, monkeypatch):
    monkeypatch.setattr(pr, "make_real_provider", lambda spec: pytest.fail("network client created"))
    s = pr.dry_run(open_gate(vcfg), env=ENV, mode="validation", stamp="20990101T000001Z")
    pf = s["preflight"]
    assert s["api_calls_made"] == 0 and s["all_checks_passed"] and s["planned_requests"] == 1
    assert pf["max_attempts_ever"] == 1 and pf["retries"] == 0 and pf["max_attempts_total"] == 1
    assert pf["worst_case_reservation"] is not None and pf["worst_case_within_hard_ceiling"]
    assert s["gate"]["gate_section"] == "hybrid_experiment.validation.gate"
    assert s["gate"]["required_acknowledgement"] == PHRASE
    assert not s["gate"]["would_allow_real_run"]             # no ledger yet: refused
    assert any("validation-ledger-init" in p for p in s["gate"]["problems"])
    assert not (vroot(vcfg) / cl.LEDGER_FILE).exists()
    init_validation_ledger(vcfg)
    assert pr.dry_run(open_gate(vcfg), env=ENV, mode="validation",
                      stamp="20990101T000002Z")["gate"]["would_allow_real_run"]


@pytest.mark.skipif(not REAL_SOURCES.exists(), reason="processed RAGTruth sources not present")
def test_real_worst_case_is_within_the_ceiling(project_config, tmp_path):
    c = copy.deepcopy(project_config)
    c["hybrid_experiment"]["runner"]["results_dir"] = str(tmp_path / "results")
    s = pr.dry_run(c, env={}, mode="validation")
    wc = s["preflight"]["worst_case_reservation"]
    assert 0.04 < wc <= pr.VALIDATION_MAX_COST_CEILING, wc
    assert s["planned_sources"][0]["source_id"] == "15384"


def test_mock_validation_is_simulated_and_ledger_free(vcfg):
    s = pr.execute(vcfg, use_mock=True, mode="validation")
    folder = Path(s["folder"])
    assert folder.parent == vroot(vcfg) / "mock" and (folder / "SIMULATED_DATA.txt").exists()
    assert s["audit_passed"] and not (vroot(vcfg) / cl.LEDGER_FILE).exists()
