"""Milestone 7D: hybrid telemetry, instrumentation, pilot spec, annotation schema, features, integrity.

Mock / synthetic only. No test creates a record that claims to be real telemetry
(mixed-origin checks use an in-memory dict), and no provider other than
MockProvider is ever called.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from src.llm.base import LLMProvider, LLMRequest, ProviderErrorKind, TokenUsage
from src.llm.retry import RetryPolicy
from src.observability.ragtruth.extract import extract_signals
from src.observability.ragtruth.features import features_for_task
from src.observability.ragtruth.inputs import build_runtime_input
from src.schemas import TokenUsageSource
from src.experiments.hybrid import annotation_schema as an
from src.experiments.hybrid import integrity as ig
from src.experiments.hybrid import run_mock as rm
from src.experiments.hybrid.design_docs import GENERATED, write as write_design
from src.experiments.hybrid.experiment_spec import (
    APPROVAL_PHRASE, ExecutionGate, GateRefused, PilotSpec, build_request, check_execution_gate, plan_pilot,
    spec_from_config,
)
from src.experiments.hybrid.features import (
    FAMILIES, HybridLeakageError, OPERATIONAL_ALLOWLIST, audit_family, build_matrix, family_allowlist,
    hybrid_forbidden_reason, operational_features,
)
from src.experiments.hybrid.instrumentation import request_id
from src.experiments.hybrid.telemetry import DataOrigin, MixedOriginError, OperationalTelemetry, assert_single_origin, derive_cost

RUN = "hybrid_mock_test_000000"


def call(script, delay=10.0, **kw):
    clock = rm.FakeClock()
    return rm._call(rm.DelayingMock(delay, clock, script), RUN, clock=clock, **kw)


def usage(i=100, o=20):
    return TokenUsage(i, o, i + o, TokenUsageSource.PROVIDER)


# --------------------------------------------------------------------------- telemetry / instrumentation
def test_success_mock_has_null_tokens_and_cost_with_reasons():
    t = call([rm.MOCK_TEXT], delay=120).telemetry
    assert t.data_origin == DataOrigin.SIMULATED and t.provider_is_mock
    assert (t.input_tokens, t.output_tokens, t.total_tokens, t.cost) == (None, None, None, None)
    assert "mock provider" in t.unavailable_reasons["input_tokens"]
    assert t.unavailable_reasons["cost"] == "simulated telemetry: no cost"
    assert t.end_to_end_latency_ms == pytest.approx(120) and t.final_attempt_latency_ms == pytest.approx(120)
    assert t.time_to_first_token_ms is None and "non-streaming" in t.unavailable_reasons["time_to_first_token_ms"]


def test_timeout_then_success_counts_and_backoff():
    t = call([rm._err(ProviderErrorKind.TIMEOUT), rm.MOCK_TEXT], delay=50).telemetry
    assert (t.attempts, t.retry_count, t.failed_attempts, t.request_success, t.timed_out) == (2, 1, 1, True, False)
    assert t.attempt_log[0].error_kind == "timeout" and t.attempt_log[1].success
    assert t.backoff_wait_ms > 0
    assert t.end_to_end_latency_ms == pytest.approx(100 + t.backoff_wait_ms)


def test_error_kinds_and_status_preserved():
    t = call([rm._err(ProviderErrorKind.SERVER, 503), rm._err(ProviderErrorKind.RATE_LIMIT, 429, 5.0),
              rm.MOCK_TEXT]).telemetry
    assert [a.error_kind for a in t.attempt_log] == ["server_error", "rate_limit", None]
    assert [a.http_status for a in t.attempt_log] == [503, 429, None]
    assert t.backoff_wait_ms >= 4500


def test_fatal_error_not_retried():
    r = call([rm._err(ProviderErrorKind.AUTHENTICATION, 401), rm.MOCK_TEXT])
    t = r.telemetry
    assert r.response is None and t.attempts == 1 and not t.request_success
    assert t.final_error_kind == "authentication" and t.http_status == 401


def test_retry_exhaustion_timeout():
    t = call([rm._err(ProviderErrorKind.TIMEOUT)] * 3, policy=RetryPolicy(max_retries=2)).telemetry
    assert (t.attempts, t.failed_attempts, t.timed_out, t.request_success) == (3, 3, True, False)
    assert t.http_status is None and t.unavailable_reasons["http_status"]


def test_scripted_usage_kept_but_simulated_never_costed():
    t = call([rm._resp(usage=usage(), finish="max_output_tokens")], pricing=rm.PLACEHOLDER_PRICING).telemetry
    assert (t.input_tokens, t.output_tokens, t.total_tokens) == (100, 20, 120)
    assert t.provenance["input_tokens"].value == "provider_reported"
    assert t.cost is None and t.data_origin == DataOrigin.SIMULATED


def test_missing_usage_and_finish_reason():
    t = call([rm._resp(finish=None, rid=None)]).telemetry
    assert t.input_tokens is None and t.provenance["input_tokens"].value == "unavailable"
    assert t.finish_reason is None and "finish_reason" in t.unavailable_reasons


def test_response_passthrough_unchanged():
    original = rm._resp(text="[MOCK]  odd\tspacing é ", usage=usage())
    r = call([original])
    assert r.response is original


def test_derive_cost_rules():
    p = {**rm.PLACEHOLDER_PRICING, "applies_to_model": "m"}
    assert derive_cost(100, 20, None, "m", None, True, DataOrigin.REAL)[0] is None
    assert derive_cost(100, 20, {"input_per_1k_tokens": 1}, "m", None, True, DataOrigin.REAL)[0] is None
    assert derive_cost(100, 20, p, "other", None, True, DataOrigin.REAL)[0] is None
    assert derive_cost(100, 20, p, "m", None, False, DataOrigin.REAL)[0] is None
    assert derive_cost(100, 20, p, "m", None, True, DataOrigin.SIMULATED)[0] is None
    cost, cur, src, why = derive_cost(1000, 2000, p, "m", None, True, DataOrigin.REAL)
    assert cost == pytest.approx(3.0) and cur == "XXX" and src and why is None


def test_telemetry_validators_reject_inconsistency():
    base = json.loads(call([rm.MOCK_TEXT]).telemetry.model_dump_json())
    for change in ({"data_origin": "real"}, {"cost": 1.0}, {"input_tokens": 5}, {"retry_count": 3},
                   {"attempts": 2}, {"request_success": False}):
        with pytest.raises(ValueError):
            OperationalTelemetry(**{**base, **change})
    bad = copy.deepcopy(base)
    del bad["unavailable_reasons"]["input_tokens"]
    with pytest.raises(ValueError):
        OperationalTelemetry(**bad)


def test_mixed_origin_refused():
    t = call([rm.MOCK_TEXT]).telemetry
    assert assert_single_origin([t, t]) == DataOrigin.SIMULATED
    with pytest.raises(MixedOriginError):
        assert_single_origin([t, {"data_origin": "real"}])


def test_request_id_stable():
    req = rm._req()
    assert request_id("r", "QA", "s", 0, req) == request_id("r", "QA", "s", 0, req)
    assert request_id("r", "QA", "s", 0, req) != request_id("r", "QA", "s", 1, req)
    assert request_id("r", "QA", "s", 0, req) != request_id("r2", "QA", "s", 0, req)


def test_real_clock_elapsed_time():
    from src.experiments.hybrid.instrumentation import Clock, instrumented_call
    r = instrumented_call(rm.DelayingMock(20, None, [rm.MOCK_TEXT]), rm._req(), RetryPolicy(0), run_id=RUN,
                          task="QA", source_id="s", clock=Clock())
    assert r.telemetry.end_to_end_latency_ms >= 20


# --------------------------------------------------------------------------- mock runner
def test_all_mock_scenarios_pass():
    results, records = rm.run_scenarios(RUN.replace("test", "t"))
    failed = [r for r in results if not r["passed"]]
    assert not failed, failed
    assert all(t.data_origin == DataOrigin.SIMULATED for t in records)


def test_run_mock_outputs_marked_reproducible_and_not_overwritten(tmp_path):
    a = rm.run(tmp_path, stamp="20000101T000000Z")
    b = rm.run(tmp_path / "second", stamp="20000101T000001Z")
    assert a["all_passed"] and b["all_passed"]
    assert a["reproducibility_digest"] == b["reproducibility_digest"]
    folder = Path(a["folder"])
    assert "_mock_" in folder.name and (folder / "SIMULATED_DATA.txt").exists()
    recs = [json.loads(x) for x in (folder / "simulated_telemetry.jsonl").read_text().splitlines()]
    assert all(r["data_origin"] == "simulated" and r["provider_is_mock"] and r["cost"] is None for r in recs)
    with pytest.raises(FileExistsError):
        rm.run(tmp_path, stamp="20000101T000000Z")


def test_runner_refuses_non_mock():
    class NotMock(LLMProvider):
        name, is_mock = "x", False

        def generate(self, request):
            raise AssertionError("never called")
    with pytest.raises(GateRefused):
        rm.require_mock(NotMock("m"))


# --------------------------------------------------------------------------- pilot spec / gate
def _sources():
    out = []
    for i in range(40):
        for task, corpus in (("QA", "MARCO"), ("Summary", "CNN/DM"), ("Data2txt", "Yelp")):
            split = "test" if i >= 30 else "train"
            if task == "QA":
                info = {"question": f"q{i}?", "passages": f"passage {i % 28}"}   # two duplicated contexts
            elif task == "Summary":
                info = f"article {i}"
            else:
                info = {"name": f"b{i}"}
            out.append({"source_id": f"{task}{i}", "task_type": task, "source": corpus, "split": split,
                        "prompt": f"prompt {task} {i}", "source_info": info})
    return out


def test_plan_pilot_train_only_deterministic_grouped():
    spec = PilotSpec(seed=3, sources_per_task={"QA": 10, "Summary": 10, "Data2txt": 10})
    p1, p2 = plan_pilot(spec, _sources()), plan_pilot(spec, _sources())
    assert p1 == p2 and p1["n_items"] == 30 and p1["official_test_sources_used"] == 0
    assert all(int(i["source_id"][len(i["task_type"]):]) < 30 for i in p1["items"])
    groups = {}
    for i in p1["items"]:
        groups.setdefault(i["context_group"], set()).add(i["pilot_partition"])
    assert all(len(v) == 1 for v in groups.values())
    assert plan_pilot(PilotSpec(seed=4, sources_per_task={"QA": 10}), _sources()) != plan_pilot(
        PilotSpec(seed=3, sources_per_task={"QA": 10}), _sources())


def test_plan_pilot_needs_seed_and_enough_sources():
    with pytest.raises(ValueError):
        plan_pilot(PilotSpec(), _sources())
    with pytest.raises(ValueError):
        plan_pilot(PilotSpec(seed=1, sources_per_task={"QA": 29}), _sources())   # only 28 QA context groups


def test_build_request_uses_prompt_verbatim():
    src = _sources()[0]
    req = build_request(PilotSpec(model="some-model"), src)
    assert req.user_prompt == src["prompt"] and req.system_prompt == "" and req.model == "some-model"
    with pytest.raises(ValueError):
        build_request(PilotSpec(), src)


def test_gate_refuses_defaults_and_accepts_only_full_approval():
    with pytest.raises(GateRefused):
        check_execution_gate(PilotSpec(), provider_is_mock=False, env={})
    check_execution_gate(PilotSpec(), provider_is_mock=True)
    spec = PilotSpec(provider="p", model="m", api_key_env="SOME_KEY_VAR", seed=1,
                     gate=ExecutionGate(approved=True, max_requests=180, max_cost=5.0, currency="USD",
                                        acknowledgement=APPROVAL_PHRASE.format(n=180, cost=5.0, currency="USD")))
    check_execution_gate(spec, provider_is_mock=False, env={"SOME_KEY_VAR": "x"})
    for change in ({"approved": False}, {"acknowledgement": "yes"}, {"max_requests": 10}):
        bad = spec.model_copy(update={"gate": spec.gate.model_copy(update=change)})
        with pytest.raises(GateRefused):
            check_execution_gate(bad, provider_is_mock=False, env={"SOME_KEY_VAR": "x"})
    with pytest.raises(GateRefused):
        check_execution_gate(spec, provider_is_mock=False, env={})


def test_project_config_has_no_paid_path(project_config):
    spec = spec_from_config(project_config)
    # 7E fixes provider/model/pricing; the no-paid-path guarantee is the closed gate with no limits
    assert spec.gate == ExecutionGate()
    assert spec.gate.approved is False and spec.gate.max_cost is None and spec.gate.max_requests is None
    with pytest.raises(GateRefused):
        check_execution_gate(spec, provider_is_mock=False, env={"OPENAI_API_KEY": "x"})


# --------------------------------------------------------------------------- annotation schema
def _ann(decision="hallucinated", spans=None, annotator="a1", synthetic=True, **kw):
    if spans is None and decision == "hallucinated":
        spans = [{"start": 0, "end": 5, "text": "Paris", "category": "unsupported"}]
    return an.Annotation(request_id="req_000000000000", response_sha256="0" * 64, annotator_id=annotator,
                         annotator_type="human", guidelines_version="v1",
                         annotated_at=datetime(2026, 1, 1, tzinfo=timezone.utc), decision=decision,
                         spans=spans or [], is_synthetic=synthetic, **kw)


def test_annotation_validation():
    with pytest.raises(ValueError):
        _ann(spans=[])
    with pytest.raises(ValueError):
        _ann(decision="not_hallucinated", spans=[{"start": 0, "end": 1, "text": "x", "category": "unsupported"}])
    with pytest.raises(ValueError):
        _ann(spans=[{"start": 0, "end": 5, "text": "Paris", "category": "contradicts_context"}])
    with pytest.raises(ValueError):
        an.Annotation(**{**_ann().model_dump(), "annotator_type": "llm"})
    with pytest.raises(ValueError):
        an.reject_model_annotations({"annotator_type": "LLM"})
    a = _ann()
    assert an.check_span_offsets(a, "Paris is big") == []
    assert an.check_span_offsets(a, "Lyon is big")


def test_adjudication_and_targets():
    h, n = _ann(annotator="a1"), _ann("not_hallucinated", annotator="a2")
    assert an.adjudicate([h]).status == an.AdjudicationStatus.SINGLE
    assert an.adjudicate([h, _ann(annotator="a3")]).status == an.AdjudicationStatus.AGREED
    unres = an.adjudicate([h, n])
    assert unres.status == an.AdjudicationStatus.UNRESOLVED and unres.decision is None and unres.disagreement_notes
    assert an.derive_targets(unres)["eligible"] is False
    adj = an.adjudicate([h, n], adjudication=_ann(annotator="adj"))
    assert adj.status == an.AdjudicationStatus.ADJUDICATED and adj.adjudicator_id == "adj"
    with pytest.raises(ValueError):
        an.adjudicate([h, _ann(annotator="a1")])
    pt = _ann(spans=[{"start": 0, "end": 5, "text": "Paris", "category": "potentially_true_unsupported"}])
    tg = an.derive_targets(an.adjudicate([pt]))
    assert tg["strict"] == 1.0 and tg["excluding_potentially_true"] == 0.0
    na = an.derive_targets(an.adjudicate([_ann("not_assessable")]))
    assert na["eligible"] is False and na["strict"] is None
    with pytest.raises(ValueError):
        an.assert_no_synthetic([adj])


def test_cohen_kappa():
    assert an.cohen_kappa(["h", "n", "h", "n"], ["h", "n", "h", "n"]) == pytest.approx(1.0)
    assert an.cohen_kappa(["h", "h", "n", "n"], ["h", "n", "h", "n"]) == pytest.approx(0.0)
    assert an.cohen_kappa([], []) is None


# --------------------------------------------------------------------------- features
def test_family_allowlists_pass_audit_and_hybrid_is_union():
    for task in ("QA", "Summary", "Data2txt"):
        for fam in FAMILIES:
            assert audit_family(family_allowlist(fam, task), fam, task)["passed"]
        assert family_allowlist("hybrid", task) == features_for_task(task) + OPERATIONAL_ALLOWLIST
        assert not set(family_allowlist("quality_only", task)) & set(OPERATIONAL_ALLOWLIST)


@pytest.mark.parametrize("col", ["op_cost", "cost", "op_estimated_cost", "resolved_model", "model", "data_origin",
                                 "request_id", "source_id", "label", "decision", "annotator_id", "truncated",
                                 "http_status", "request_start_utc", "provider", "op_request_success"])
def test_forbidden_columns(col):
    assert hybrid_forbidden_reason(col)
    with pytest.raises(HybridLeakageError):
        audit_family(family_allowlist("hybrid", "QA") + [col], "hybrid", "QA")


def test_operational_features_never_estimate():
    t = call([rm._resp(finish="max_output_tokens")], delay=200).telemetry
    f = operational_features(t, 256)
    assert f["op_input_tokens"] is None and f["op_output_tokens_per_second"] is None
    assert f["op_finish_reason_length"] == 1.0 and f["op_attempts"] == 1
    t2 = call([rm._resp(usage=usage(100, 20))], delay=200).telemetry
    f2 = operational_features(t2, 200)
    assert f2["op_output_input_token_ratio"] == pytest.approx(0.2)
    assert f2["op_output_tokens_to_max_ratio"] == pytest.approx(0.1)
    assert f2["op_output_tokens_per_second"] == pytest.approx(100.0)


def test_build_matrix_rules():
    src = rm.SYNTHETIC_SOURCES["Summary"]
    r = call([rm._resp(usage=usage())], task="Summary")
    row = {"source": src, "response_text": r.response.text, "telemetry": r.telemetry, "max_output_tokens": 256,
           "partition": "train"}
    with pytest.raises(HybridLeakageError):
        build_matrix([row], "Summary", "hybrid")                              # simulated refused by default
    for extra in ({"label": 1}, {"spans": []}, {"quality": "good"}, {"reference": "x"}):
        with pytest.raises(HybridLeakageError):
            build_matrix([{**row, **extra}], "Summary", "hybrid", allow_simulated=True)
    X, meta = build_matrix([row], "Summary", "hybrid", allow_simulated=True)
    assert list(X.columns) == family_allowlist("hybrid", "Summary")
    assert "request_id" in meta.columns and not set(meta.columns) & set(X.columns)
    sig = extract_signals(build_runtime_input(src, r.response.text))
    for k in features_for_task("Summary"):
        assert X.loc[0, k] == pytest.approx(sig[k], nan_ok=True) if sig[k] is not None else X.loc[0, k] is None
    failed = call([rm._err(ProviderErrorKind.AUTHENTICATION, 401)])
    with pytest.raises(HybridLeakageError):
        build_matrix([{**row, "telemetry": failed.telemetry, "response_text": None}], "Summary", "hybrid",
                     allow_simulated=True)


# --------------------------------------------------------------------------- integrity
def test_credential_scan(tmp_path):
    (tmp_path / "ok.json").write_text('{"model": "m"}')
    assert ig.scan_for_credentials([tmp_path], env={})["ok"]
    (tmp_path / "bad.txt").write_text("key sk-abcdefghijklmnopqrstuvwx")
    assert not ig.scan_for_credentials([tmp_path], env={})["ok"]
    (tmp_path / "bad.txt").unlink()
    (tmp_path / "env.txt").write_text("value=Zq9-secret-value-77")
    res = ig.scan_for_credentials([tmp_path], env={"MY_API_KEY": "Zq9-secret-value-77"})
    assert not res["ok"] and "MY_API_KEY" in res["detail"][0] and "Zq9" not in json.dumps(res)


def test_feature_code_ast_check(tmp_path):
    assert ig.check_feature_code_ignores_annotations()["ok"]
    (tmp_path / "leaky.py").write_text("from src.experiments.hybrid.annotation_schema import derive_targets\n")
    assert not ig.check_feature_code_ignores_annotations(["leaky.py"], base=tmp_path)["ok"]


def test_no_invented_usage_check():
    recs = [call([rm.MOCK_TEXT]).telemetry, call([rm._resp(usage=usage())]).telemetry]
    assert ig.check_no_invented_usage(recs)["ok"]
    forged = recs[0].model_copy(update={"input_tokens": 50})          # bypasses validation on purpose
    assert not ig.check_no_invented_usage([forged])["ok"]


def test_check_unchanged_and_tree_hashes(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "f.txt").write_text("x")
    before = ig.tree_hashes(tmp_path)
    assert ig.check_unchanged(before, ig.tree_hashes(tmp_path), "t")["ok"]
    (tmp_path / "a" / "f.txt").write_text("y")
    assert not ig.check_unchanged(before, ig.tree_hashes(tmp_path), "t")["ok"]


def test_design_docs_written(tmp_path, project_config):
    cfg = copy.deepcopy(project_config)
    src = tmp_path / "sources.jsonl"
    src.write_text("\n".join(json.dumps(s) for s in _sources()))
    cfg["hybrid_experiment"]["sources_file"] = str(src)
    paths = write_design(cfg, tmp_path / "design")
    assert [p.name for p in paths] == GENERATED and all(p.exists() for p in paths)
    tmpl = yaml.safe_load((tmp_path / "design" / "pilot_config_template.yaml").read_text())
    assert tmpl["pilot"]["gate"]["approved"] is False and tmpl["pilot"]["gate"]["max_cost"] is None
    avail = json.loads((tmp_path / "design" / "source_availability.json").read_text())
    assert avail["groups"]["QA|MARCO"] == 28 and avail["official_test_sources_excluded"] == 30
