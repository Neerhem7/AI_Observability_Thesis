"""Gated real QASPER baseline: dry run, budget, single attempt, ledger/recovery, fatal billing errors, usage/cost,
split integrity and leakage, mock/real separation. Fully offline: a fake provider stands in for OpenAI; sockets are
blocked; OPENAI_API_KEY is unset. Uses the real processed pilot files (read only); outputs go to tmp_path."""

from __future__ import annotations

import copy
import json
import shutil
import socket
from pathlib import Path

import pytest

from src.config import load_config, resolve_path
from src.experiments import qasper_real_baseline as qb
from src.experiments import run_qa
from src.experiments.qa_signals import Pricing
from src.llm import LLMProvider, ProviderError
from src.llm.base import LLMResponse, ProviderErrorKind, TokenUsage
from src.schemas import TokenUsageSource

PILOT = resolve_path("data/processed/qasper/pilot")
needs_data = pytest.mark.skipif(not (PILOT / "qasper_validation_questions.jsonl").exists(),
                                reason="processed QASPER pilot files not present")


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(qb, "load_env_file", lambda *a, **k: False)          # never read the real .env in tests

    def refuse(*a, **k):
        raise AssertionError("network access attempted")
    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.fixture
def cfg(tmp_path):
    c = copy.deepcopy(load_config())
    c["outputs"] = {**c.get("outputs", {}), "experiment_results_dir": str(tmp_path / "results" / "experiments")}
    root = tmp_path / "results" / "experiments" / "qasper"
    (root / "mock" / "qasper_mock_X").mkdir(parents=True)
    (root / "mock" / "qasper_mock_X" / "qa_records.jsonl").write_text('{"is_mock": true}\n')
    return c


class FakeOpenAI(LLMProvider):
    """Stands in for OpenAIProvider: name 'openai', not mock. Behaviour per call from a script."""
    name = "openai"
    is_mock = False

    def __init__(self, script=None, usage=(5000, 300)):
        super().__init__(qb.MODEL)
        self.script = list(script or [])
        self.usage = usage
        self.calls = []

    def describe(self):
        return {"provider": "openai", "model": self.model, "api": "responses", "sdk": "fake"}

    def generate(self, request):
        self.calls.append(request)
        assert request.temperature is None and request.top_p is None
        assert request.max_output_tokens == qb.MAX_OUTPUT_TOKENS and request.timeout_seconds == qb.TIMEOUT_SECONDS
        action = self.script.pop(0) if self.script else "ok"
        if isinstance(action, ProviderError):
            raise action
        if action == "crash":
            raise KeyboardInterrupt("simulated crash during the request")
        fr = "max_output_tokens" if action == "truncated" else "completed"
        text = '{"answer": "BERT", "evidence": ["We use' if action == "truncated" else \
            json.dumps({"answer": "BERT", "evidence": ["We use BERT."], "answerable": True})
        if action == "truncated":
            self.usage_now = (self.usage[0], request.max_output_tokens)
        u = TokenUsage() if action == "no_usage" else TokenUsage(*self.usage, sum(self.usage), TokenUsageSource.PROVIDER)
        if action == "truncated":
            u = TokenUsage(self.usage[0], request.max_output_tokens, self.usage[0] + request.max_output_tokens,
                           TokenUsageSource.PROVIDER)
        return LLMResponse(text=text, usage=u, model=self.model, resolved_model=self.model + "-2026", response_id=f"resp_{len(self.calls)}",
                           finish_reason=fr)


def ready_dry_run(cfg):
    r = qb.dry_run(cfg)
    assert r["ready"], r["failures"]
    return r


def ledger(cfg, run_id):
    return qb.Ledger(run_qa.experiments_root(cfg) / "baseline" / run_id / qb.LEDGER_FILE)


# ------------------------------------------------------------------------------------------------ dry run
@needs_data
def test_dry_run_sends_nothing_and_reports_everything(cfg, monkeypatch):
    monkeypatch.setattr(run_qa, "create_provider", lambda *a, **k: (_ for _ in ()).throw(AssertionError("provider")))
    r = ready_dry_run(cfg)
    s = r["selection"]
    assert (s["n_questions"], s["n_unique_questions"], s["n_papers"]) == (78, 78, 20)
    assert sum(s["questions_per_paper"].values()) == 78 and len(s["question_ids"]) == 78
    assert r["dataset"]["revision"] == qb.EXPECTED_REVISION and r["dataset"]["split"] == "validation"
    assert all(v == {"question_overlap": 0, "paper_overlap": 0} for v in s["train_test_overlap"].values())
    m = r["model_and_request"]
    assert (m["model"], m["max_output_tokens"], m["timeout"], m["store"], m["temperature"], m["top_p"],
            m["max_attempts_per_question"], m["retries"]) == ("gpt-6.2-sol", 1664, 120.0, False, None, None, 1, 0)
    assert r["cost"]["worst_case_total_usd"] <= qb.BUDGET_USD and r["cost"]["worst_case_total_within_budget"]
    oc = r["output_ceiling"]
    assert oc["gold_output_tokens_est_max"] + qb.REASONING_ALLOWANCE_TOKENS <= qb.MAX_OUTPUT_TOKENS + 400
    assert (r["pricing"]["input_per_1m_tokens"], r["pricing"]["output_per_1m_tokens"]) == (2.0, 10.0)
    assert abs(r["cost"]["worst_case_total_usd"] - sum(q["worst_case_usd"] for q in r["requests"])) < 1e-3
    assert r["api_calls_made"] == 0 and r["network_used"] is False
    assert not (run_qa.experiments_root(cfg) / "baseline" / r["run_id"]).exists()     # no run folder yet
    md = Path(r["report_path"]).with_suffix(".md").read_text()
    assert "READY" in md and r["report_sha256"] in md and "| 78 |" in md


@needs_data
def test_dry_run_fails_closed_on_tampered_input_and_on_leakage(cfg, tmp_path):
    proc = tmp_path / "processed"
    shutil.copytree(PILOT, proc / "pilot")
    cfg["datasets"]["qasper"]["processed_dir"] = str(proc)
    f = proc / "pilot" / "qasper_validation_questions.jsonl"
    lines = f.read_text().splitlines()
    f.write_text("\n".join(lines[1:]) + "\n")                                         # 77 questions, hash differs
    r = qb.dry_run(cfg)
    assert not r["ready"] and any("manifest" in x for x in r["failures"]) and any("expected exactly 78" in x for x in r["failures"])
    shutil.copy2(PILOT / "qasper_validation_questions.jsonl", f)
    first = json.loads(lines[0])
    t = proc / "pilot" / "qasper_test_questions.jsonl"
    t.write_text(t.read_text() + json.dumps({**first, "split": "test"}) + "\n")      # a validation item also in test
    r2 = qb.dry_run(cfg)
    assert not r2["ready"] and any("overlap with pilot/test" in x for x in r2["failures"])


# ------------------------------------------------------------------------------------------------ execution gates
@needs_data
def test_execute_refuses_without_exact_approval_confirmation_or_with_changes(cfg):
    r = ready_dry_run(cfg)
    fake = lambda: FakeOpenAI()                                                     # noqa: E731
    with pytest.raises(qb.BaselineError, match="does not match"):
        qb.execute(cfg, r["run_id"], "0" * 64, True, fake)
    with pytest.raises(qb.BaselineError, match="confirm-real-run"):
        qb.execute(cfg, r["run_id"], r["report_sha256"], False, fake)
    (run_qa.experiments_root(cfg) / "mock" / "qasper_mock_X" / "extra.txt").write_text("changed")
    with pytest.raises(qb.BaselineError, match="mock results or a historical ledger changed"):
        qb.execute(cfg, r["run_id"], r["report_sha256"], True, fake)
    assert not (run_qa.experiments_root(cfg) / "baseline" / r["run_id"]).exists()


@needs_data
def test_execute_refuses_a_mock_provider_and_missing_key(cfg):
    r = ready_dry_run(cfg)
    from src.llm.mock_provider import MockProvider
    with pytest.raises(qb.BaselineError, match="real OpenAI provider"):
        qb.execute(cfg, r["run_id"], r["report_sha256"], True, lambda: MockProvider("mock-qa-v1"))
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):                       # real provider, no key
        qb.execute(cfg, r["run_id"], r["report_sha256"], True)


# ------------------------------------------------------------------------------------------------ full offline run
@needs_data
def test_offline_run_one_attempt_each_records_usage_cost_and_keeps_mock_separate(cfg):
    r = ready_dry_run(cfg)
    mock_fp = qb.tree_fingerprint(run_qa.experiments_root(cfg) / "mock")
    fake = FakeOpenAI(usage=(6000, 250))
    b = qb.execute(cfg, r["run_id"], r["report_sha256"], True, lambda: fake)
    assert len(fake.calls) == 78 and b["provider_calls_this_session"] == 78 and b["stop_reason"] is None
    run_dir = run_qa.experiments_root(cfg) / "baseline" / r["run_id"]
    rows = run_qa.load_records_safely(run_dir)
    assert len(rows) == 78 and len({x["question_id"] for x in rows}) == 78
    assert all(x["is_mock"] is False and x["model_name"] == "gpt-6.2-sol" for x in rows)
    per = qb.actual_usd(6000, 250)
    assert all(abs(x["operational_signals"]["estimated_cost"] - per) < 1e-9 for x in rows)
    assert abs(b["usage_cost_usd"] - 78 * per) < 1e-6 and b["committed_usd"] <= qb.BUDGET_USD
    meta = json.loads((run_dir / "run_metadata.json").read_text())
    assert meta["config_snapshot"]["selected_question_ids"] == r["selection"]["question_ids"]
    assert meta["model"]["temperature"] is None and meta["model"]["max_output_tokens"] == 1664
    assert qb.tree_fingerprint(run_qa.experiments_root(cfg) / "mock") == mock_fp
    assert json.loads((run_dir / "approval.json").read_text())["approved_report_sha256"] == r["report_sha256"]
    # a second execute sends nothing (every question has an intent)
    fake2 = FakeOpenAI()
    qb.execute(cfg, r["run_id"], r["report_sha256"], True, lambda: fake2)
    assert fake2.calls == []


@needs_data
def test_budget_is_never_exceeded_and_stop_is_recorded(cfg, monkeypatch):
    """In-run guard on its own: the approved report is tampered to understate the worst case and the budget is
    lowered, so only the per-request reservation stands between the run and overspending."""
    r = ready_dry_run(cfg)
    rp = Path(r["report_path"]); rep = json.loads(rp.read_text()); rep["cost"]["worst_case_total_usd"] = 0.1
    rp.write_text(json.dumps(rep)); approve = qb._sha(rp.read_bytes())
    monkeypatch.setattr(qb, "BUDGET_USD", 0.5)
    fake = FakeOpenAI(usage=(30000, 1664))                                          # expensive responses
    b = qb.execute(cfg, r["run_id"], approve, True, lambda: fake)
    assert b["committed_usd"] <= 0.5 and "budget" in b["stop_reason"]
    assert len(fake.calls) < 78
    ev = ledger(cfg, r["run_id"]).entries()
    assert ev[-1]["event"] == "stop"
    for e in ev:
        if e["event"] == "intent":
            assert e["committed_before_usd"] + e["reserved_usd"] <= 0.5 + 1e-12


@needs_data
def test_no_retries_and_abort_after_consecutive_failures(cfg):
    r = ready_dry_run(cfg)
    rl = lambda: ProviderError(ProviderErrorKind.RATE_LIMIT, "rate limited", status_code=429, retry_after_seconds=1.0)  # noqa: E731
    fake = FakeOpenAI(script=[rl(), rl(), rl()])
    b = qb.execute(cfg, r["run_id"], r["report_sha256"], True, lambda: fake)
    assert len(fake.calls) == 3 and "3 consecutive" in b["stop_reason"]               # 1 attempt each, no retry
    st = ledger(cfg, r["run_id"]).state()
    assert [s["outcome"]["status"] for s in st.values()] == ["failed_http_error"] * 3
    assert all(s["outcome"]["charge_usd"] == 0.0 for s in st.values())
    fake2 = FakeOpenAI()
    qb.execute(cfg, r["run_id"], r["report_sha256"], True, lambda: fake2)
    assert len(fake2.calls) == 75                                                    # failed ones are never resent


@pytest.mark.parametrize("kind", [ProviderErrorKind.QUOTA, ProviderErrorKind.UNCLASSIFIED_429,
                                  ProviderErrorKind.AUTHENTICATION])
@needs_data
def test_fatal_billing_and_auth_errors_stop_immediately(cfg, kind):
    r = ready_dry_run(cfg)
    fake = FakeOpenAI(script=["ok", ProviderError(kind, "credit balance exhausted", status_code=429 if kind != ProviderErrorKind.AUTHENTICATION else 401)])
    b = qb.execute(cfg, r["run_id"], r["report_sha256"], True, lambda: fake)
    assert len(fake.calls) == 2 and b["stop_reason"].startswith("fatal provider error")
    st = ledger(cfg, r["run_id"]).state()
    assert sorted(s["outcome"]["status"] for s in st.values()) == ["fatal_error", "success"]


@needs_data
def test_missing_usage_keeps_cost_null_and_worst_case_charged(cfg):
    r = ready_dry_run(cfg)
    fake = FakeOpenAI(script=["no_usage"])
    b = qb.execute(cfg, r["run_id"], r["report_sha256"], True, lambda: fake)
    run_dir = run_qa.experiments_root(cfg) / "baseline" / r["run_id"]
    first = run_qa.load_records_safely(run_dir)[0]
    assert first["operational_signals"]["input_tokens"] is None and first["operational_signals"]["estimated_cost"] is None
    st = ledger(cfg, r["run_id"]).state()
    qid = first["question_id"]
    assert st[qid]["outcome"]["charge_usd"] is None
    others = sum(s["outcome"]["charge_usd"] for q, s in st.items() if q != qid)
    assert abs(b["committed_usd"] - (others + st[qid]["intent"]["reserved_usd"])) < 1e-6


@needs_data
def test_interrupted_request_is_uncertain_never_resent_and_charged(cfg):
    r = ready_dry_run(cfg)
    fake = FakeOpenAI(script=["ok", "crash"])
    with pytest.raises(KeyboardInterrupt):
        qb.execute(cfg, r["run_id"], r["report_sha256"], True, lambda: fake)
    st = ledger(cfg, r["run_id"]).state()
    crashed = [q for q, s in st.items() if "outcome" not in s]
    assert len(crashed) == 1
    fake2 = FakeOpenAI()
    b = qb.execute(cfg, r["run_id"], r["report_sha256"], True, lambda: fake2)
    sent = {c.user_prompt for c in fake2.calls}
    assert len(fake2.calls) == 76 and crashed[0] in b["uncertain"]                  # 78 - 1 done - 1 uncertain
    assert b["committed_usd"] >= ledger(cfg, r["run_id"]).state()[crashed[0]]["intent"]["reserved_usd"]


@needs_data
def test_record_written_before_crash_is_recovered_not_resent(cfg, monkeypatch):
    r = ready_dry_run(cfg)
    real_append = qb.Ledger.append
    calls = {"n": 0}

    def crash_on_first_settle(self, entry):
        if entry["event"] == "settled" and calls["n"] == 0:
            calls["n"] += 1
            raise KeyboardInterrupt("crash after the record, before the settlement")
        return real_append(self, entry)
    monkeypatch.setattr(qb.Ledger, "append", crash_on_first_settle)
    with pytest.raises(KeyboardInterrupt):
        qb.execute(cfg, r["run_id"], r["report_sha256"], True, lambda: FakeOpenAI())
    monkeypatch.setattr(qb.Ledger, "append", real_append)
    fake2 = FakeOpenAI()
    qb.execute(cfg, r["run_id"], r["report_sha256"], True, lambda: fake2)
    st = ledger(cfg, r["run_id"]).state()
    rec = [s for s in st.values() if s["outcome"].get("status") == "recovered_from_record"]
    assert len(rec) == 1 and rec[0]["outcome"]["charge_usd"] is not None and len(fake2.calls) == 77


# ------------------------------------------------------------------------------------------------ pricing
def test_pricing_calculations():
    assert qb.actual_usd(1_000_000, 0) == 2.0 and qb.actual_usd(0, 1_000_000) == 10.0
    assert qb.actual_usd(None, 10) is None and qb.actual_usd(10, None) is None
    p = qb.pricing()
    cost, src = p.cost(qb.MODEL, 12345, 678)
    assert abs(cost - qb.actual_usd(12345, 678)) < 1e-12 and "developers.openai.com" in src
    assert p.cost("other-model", 1, 1) == (None, None)
    wc = qb.worst_case_usd("abc", "défg")                                             # bytes, not characters
    assert abs(wc - ((3 + 5 + qb.FRAMING_TOKENS) * 2.0 + qb.MAX_OUTPUT_TOKENS * 10.0) / 1e6) < 1e-12
    assert qb.worst_case_usd("a", "b", 4096) > qb.worst_case_usd("a", "b")


@needs_data
def test_evaluator_reads_the_real_run_format(cfg):
    from src.evaluation.run_evaluation import run_evaluation
    r = ready_dry_run(cfg)
    qb.execute(cfg, r["run_id"], r["report_sha256"], True, lambda: FakeOpenAI())
    cfg2 = copy.deepcopy(cfg)
    out_dir, summary = run_evaluation(cfg2, "baseline", run_id=r["run_id"])
    assert out_dir.exists() and "baseline" in str(out_dir)


def test_module_imports_no_sdk_directly_and_never_prints_keys():
    src = Path(qb.__file__).read_text()
    assert "import openai" not in src and "OPENAI_API_KEY" not in src.replace('"OPENAI_API_KEY"', "")


# ------------------------------------------------------------------------------------------------ v2: output ceiling
@needs_data
def test_dry_run_fails_closed_when_worst_case_exceeds_budget(cfg, monkeypatch):
    monkeypatch.setattr(qb, "MAX_OUTPUT_TOKENS", 4096)                              # the v1 ceiling
    r = qb.dry_run(cfg)
    assert not r["ready"] and r["cost"]["worst_case_total_usd"] > 5 and any("exceeds the $5.0 budget" in f for f in r["failures"])


@needs_data
def test_report_made_with_another_ceiling_is_refused(cfg, monkeypatch):
    monkeypatch.setattr(qb, "BUDGET_USD", 10.0)
    monkeypatch.setattr(qb, "MAX_OUTPUT_TOKENS", 4096)
    r = ready_dry_run(cfg)                                                           # a READY v1-like report
    monkeypatch.setattr(qb, "MAX_OUTPUT_TOKENS", 1664)
    monkeypatch.setattr(qb, "BUDGET_USD", 5.0)
    with pytest.raises(qb.BaselineError, match="another spec/output ceiling"):
        qb.execute(cfg, r["run_id"], r["report_sha256"], True, lambda: FakeOpenAI())


@needs_data
def test_truncated_response_is_costed_recorded_and_never_resent(cfg):
    r = ready_dry_run(cfg)
    fake = FakeOpenAI(script=["truncated"], usage=(6000, 250))
    b = qb.execute(cfg, r["run_id"], r["report_sha256"], True, lambda: fake)
    run_dir = run_qa.experiments_root(cfg) / "baseline" / r["run_id"]
    first = run_qa.load_records_safely(run_dir)[0]
    assert first["operational_signals"]["output_tokens"] == qb.MAX_OUTPUT_TOKENS
    assert abs(first["operational_signals"]["estimated_cost"] - qb.actual_usd(6000, qb.MAX_OUTPUT_TOKENS)) < 1e-9
    assert len(fake.calls) == 78 and b["committed_usd"] <= qb.BUDGET_USD
    fake2 = FakeOpenAI()
    qb.execute(cfg, r["run_id"], r["report_sha256"], True, lambda: fake2)
    assert fake2.calls == []


@needs_data
def test_full_worst_case_run_cannot_exceed_budget(cfg):
    """Every response uses its full output ceiling and >= the byte-bound input: the run still completes <= $5."""
    r = ready_dry_run(cfg)

    class Worst(FakeOpenAI):
        def generate(self, request):
            n_in = len(request.system_prompt.encode()) + len(request.user_prompt.encode()) + qb.FRAMING_TOKENS
            self.usage = (n_in, request.max_output_tokens)
            return super().generate(request)
    fake = Worst()
    b = qb.execute(cfg, r["run_id"], r["report_sha256"], True, lambda: fake)
    assert len(fake.calls) == 78 and b["stop_reason"] is None
    assert abs(b["committed_usd"] - r["cost"]["worst_case_total_usd"]) < 1e-3 and b["committed_usd"] <= qb.BUDGET_USD
