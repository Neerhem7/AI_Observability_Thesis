"""Mock-only validation of the hybrid telemetry layer (Milestone 7D).

SIMULATED DATA ONLY. Every provider here is ``MockProvider`` (``is_mock=True``);
the runner refuses anything else. Outputs go to
``results/experiment_design/hybrid/mock_validation/<run_id>/`` where the run id
contains ``_mock_``, every record has ``data_origin = "simulated"`` and the
folder carries a SIMULATED_DATA notice. These outputs validate the software;
they are not observations and never enter an empirical comparison.

Scenarios: success, timeout -> success, transient errors -> success, fatal
error, retry exhaustion, missing usage, scripted provider-style usage,
null cost without pricing, request-id stability, elapsed time (fake and real
clock), response passthrough, mixed-origin refusal, simulated-in-matrix
refusal, execution gate refusal, hybrid feature extraction on synthetic sources.

    python -m src.experiments.hybrid.run_mock [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from src.llm.base import LLMProvider, LLMRequest, LLMResponse, ProviderError, ProviderErrorKind, TokenUsage
from src.llm.mock_provider import MockProvider
from src.llm.retry import RetryPolicy
from src.schemas import TokenUsageSource

from . import integrity as ig
from .experiment_spec import GateRefused, PilotSpec, check_execution_gate, make_run_id
from .features import FAMILIES, HybridLeakageError, build_matrix
from .instrumentation import Clock, InstrumentedResult, instrumented_call, request_id
from .telemetry import DataOrigin, OperationalTelemetry, assert_single_origin, derive_cost

DEFAULT_OUT = Path("results/experiment_design/hybrid/mock_validation")
MOCK_MODEL = "mock-hybrid-v1"
MOCK_TEXT = "[MOCK] Simulated response; no language model was called."
NOTICE = ("SIMULATED DATA. Produced by src.experiments.hybrid.run_mock with MockProvider only. No language "
          "model was called, no tokens or costs are real, and nothing here may be used as an observation "
          "or mixed with real telemetry. Timestamps come from a fake clock that starts at 2000-01-01T00:00:00Z.\n")
# Pricing used only to show that simulated records never get a cost. Values are placeholders, not prices.
PLACEHOLDER_PRICING = {"currency": "XXX", "applies_to_model": MOCK_MODEL, "input_per_1k_tokens": 1.0,
                       "output_per_1k_tokens": 1.0, "source": "placeholder for mock validation (not a real price)"}

# Synthetic sources (not from RAGTruth) to exercise the feature builders end to end.
SYNTHETIC_SOURCES = {
    "QA": {"source_id": "synthetic-qa-1", "task_type": "QA", "source": "synthetic",
           "prompt": "Briefly answer the following question:\nWhen was the bridge opened?\n\nPassage 1: The bridge "
                     "opened in 1932 and carries six lanes.\n",
           "source_info": {"question": "When was the bridge opened?",
                           "passages": "passage 1:The bridge opened in 1932 and carries six lanes.\n"}},
    "Summary": {"source_id": "synthetic-sum-1", "task_type": "Summary", "source": "synthetic",
                "prompt": "Summarize the following news within 40 words:\nThe council approved a new park on "
                          "Monday. Construction starts in May and costs 2 million.",
                "source_info": "The council approved a new park on Monday. Construction starts in May and costs 2 million."},
    "Data2txt": {"source_id": "synthetic-d2t-1", "task_type": "Data2txt", "source": "synthetic",
                 "prompt": "Write an objective overview about the following local business: {...}",
                 "source_info": {"name": "Example Cafe", "city": "Springfield", "categories": "Cafes, Bakeries",
                                 "business_stars": 4.0, "review_info": [{"review_stars": 5.0,
                                                                         "review_text": "Great bread."}]}},
}


class FakeClock(Clock):
    """Deterministic clock: time moves only when ``advance_ms`` is called."""

    def __init__(self, base: datetime | None = None) -> None:
        self.ns = 0
        self.base = base or datetime(2000, 1, 1, tzinfo=timezone.utc)

    def advance_ms(self, ms: float) -> None:
        self.ns += int(round(ms * 1e6))

    def monotonic_ns(self) -> int:
        return self.ns

    def utc_now(self) -> datetime:
        return self.base + timedelta(microseconds=self.ns / 1000)


class DelayingMock(MockProvider):
    """MockProvider whose every attempt takes ``delay_ms`` on the given clock (fake: advance; real: sleep)."""

    def __init__(self, delay_ms: float, clock: Clock | None = None, script=None, model: str = MOCK_MODEL) -> None:
        super().__init__(model=model, script=script)
        self.delay_ms, self.clock = delay_ms, clock

    def generate(self, request: LLMRequest) -> LLMResponse:
        if isinstance(self.clock, FakeClock):
            self.clock.advance_ms(self.delay_ms)
        else:
            time.sleep(self.delay_ms / 1000)
        return super().generate(request)


def _req(task: str = "QA", max_out: int = 256) -> LLMRequest:
    return LLMRequest(system_prompt="", user_prompt=SYNTHETIC_SOURCES[task]["prompt"], model=MOCK_MODEL,
                      temperature=0.0, max_output_tokens=max_out, timeout_seconds=30)


def _resp(text: str = MOCK_TEXT, usage: TokenUsage | None = None, finish: str | None = "completed",
          rid: str | None = "mock_resp_1") -> LLMResponse:
    return LLMResponse(text=text, usage=usage or TokenUsage.unknown(), model=MOCK_MODEL, resolved_model=MOCK_MODEL,
                       response_id=rid, finish_reason=finish)


def _err(kind: ProviderErrorKind, status: int | None = None, retry_after: float | None = None) -> ProviderError:
    return ProviderError(kind, f"simulated {kind.value}", status_code=status, retry_after_seconds=retry_after)


def require_mock(provider: LLMProvider) -> None:
    if not getattr(provider, "is_mock", False) or not isinstance(provider, MockProvider):
        raise GateRefused("run_mock only runs MockProvider instances; real providers are refused")


def _call(provider: MockProvider, run_id: str, task: str = "QA", slot: int = 0, policy: RetryPolicy | None = None,
          pricing: dict[str, Any] | None = None, clock: Clock | None = None, request: LLMRequest | None = None
          ) -> InstrumentedResult:
    require_mock(provider)
    clock = clock or FakeClock()
    sleep: Callable[[float], None] = ((lambda s: clock.advance_ms(s * 1000)) if isinstance(clock, FakeClock)
                                      else (lambda s: None))
    return instrumented_call(provider, request or _req(task), policy or RetryPolicy(max_retries=3), run_id=run_id,
                             task=task, source_id=SYNTHETIC_SOURCES[task]["source_id"], slot=slot, pricing=pricing,
                             clock=clock, sleep=sleep, rng=random.Random(0))


def run_scenarios(run_id: str) -> tuple[list[dict[str, Any]], list[OperationalTelemetry]]:
    """Returns (scenario results, telemetry records). Each result: scenario, passed, checks{name: bool}, observed."""
    results: list[dict[str, Any]] = []
    records: list[OperationalTelemetry] = []

    def add(name: str, checks: dict[str, bool], observed: dict[str, Any], res: InstrumentedResult | None = None):
        if res is not None:
            records.append(res.telemetry)
        results.append({"scenario": name, "passed": all(checks.values()), "checks": checks, "observed": observed})

    def obs(t: OperationalTelemetry) -> dict[str, Any]:
        return {k: getattr(t, k) for k in ("attempts", "retry_count", "failed_attempts", "request_success",
                                           "timed_out", "final_error_kind", "http_status", "input_tokens",
                                           "output_tokens", "total_tokens", "cost", "end_to_end_latency_ms",
                                           "final_attempt_latency_ms", "backoff_wait_ms", "finish_reason")}

    # 1 success, mock without usage
    clock = FakeClock()
    r = _call(DelayingMock(120, clock, [MOCK_TEXT]), run_id, clock=clock)
    t = r.telemetry
    add("success", {"success": t.request_success, "one_attempt": t.attempts == 1 and t.retry_count == 0,
                    "simulated": t.data_origin == DataOrigin.SIMULATED and t.provider_is_mock,
                    "tokens_null": t.input_tokens is None and t.output_tokens is None and t.total_tokens is None,
                    "reason_documented": "mock provider" in t.unavailable_reasons.get("input_tokens", ""),
                    "cost_null": t.cost is None, "latency_120ms": abs(t.end_to_end_latency_ms - 120) < 1e-6},
        obs(t), r)

    # 2 timeout -> success
    clock = FakeClock()
    r = _call(DelayingMock(50, clock, [_err(ProviderErrorKind.TIMEOUT), MOCK_TEXT]), run_id, slot=1, clock=clock)
    t = r.telemetry
    add("timeout_then_success", {"success": t.request_success, "attempts_2": t.attempts == 2,
                                 "retry_1": t.retry_count == 1, "failed_1": t.failed_attempts == 1,
                                 "not_timed_out_overall": not t.timed_out,
                                 "first_attempt_timeout": t.attempt_log[0].error_kind == "timeout",
                                 "backoff_measured": t.backoff_wait_ms > 0,
                                 "e2e_is_attempts_plus_backoff": abs(t.end_to_end_latency_ms - (100 + t.backoff_wait_ms)) < 1e-6},
        obs(t), r)

    # 3 transient server errors -> success (rate limit with retry-after)
    clock = FakeClock()
    r = _call(DelayingMock(10, clock, [_err(ProviderErrorKind.SERVER, 503),
                                       _err(ProviderErrorKind.RATE_LIMIT, 429, 5.0), MOCK_TEXT]),
              run_id, slot=2, clock=clock)
    t = r.telemetry
    add("transient_errors_then_success",
        {"success": t.request_success, "attempts_3": t.attempts == 3, "failed_2": t.failed_attempts == 2,
         "original_kinds_kept": [a.error_kind for a in t.attempt_log] == ["server_error", "rate_limit", None],
         "statuses_kept": [a.http_status for a in t.attempt_log] == [503, 429, None],
         "retry_after_respected": t.backoff_wait_ms >= 5000 * 0.9},
        obs(t), r)

    # 4 fatal error: no retry
    clock = FakeClock()
    r = _call(DelayingMock(5, clock, [_err(ProviderErrorKind.AUTHENTICATION, 401), MOCK_TEXT]), run_id, slot=3,
              clock=clock)
    t = r.telemetry
    add("fatal_error", {"failed": not t.request_success and r.response is None, "no_retry": t.attempts == 1,
                        "kind_kept": t.final_error_kind == "authentication", "status_kept": t.http_status == 401,
                        "tokens_null": t.input_tokens is None, "cost_null": t.cost is None}, obs(t), r)

    # 5 retry exhaustion (timeouts)
    clock = FakeClock()
    r = _call(DelayingMock(30, clock, [_err(ProviderErrorKind.TIMEOUT)] * 3), run_id, slot=4,
              policy=RetryPolicy(max_retries=2), clock=clock)
    t = r.telemetry
    add("retry_exhaustion", {"failed": not t.request_success, "attempts_3": t.attempts == 3,
                             "retries_2": t.retry_count == 2, "failed_3": t.failed_attempts == 3,
                             "timed_out": t.timed_out, "kind_timeout": t.final_error_kind == "timeout",
                             "http_status_null_with_reason": t.http_status is None and "http_status" in t.unavailable_reasons},
        obs(t), r)

    # 6 missing usage and missing finish reason
    clock = FakeClock()
    r = _call(DelayingMock(10, clock, [_resp(finish=None, rid=None)]), run_id, slot=5, clock=clock)
    t = r.telemetry
    add("missing_usage", {"tokens_null": t.input_tokens is None and t.total_tokens is None,
                          "provenance_unavailable": t.provenance["input_tokens"].value == "unavailable",
                          "finish_reason_unavailable": t.finish_reason is None and "finish_reason" in t.unavailable_reasons,
                          "response_id_unavailable": t.provider_response_id is None}, obs(t), r)

    # 7 provider-style usage (scripted, simulated) + placeholder pricing -> still no cost
    clock = FakeClock()
    usage = TokenUsage(120, 30, 150, TokenUsageSource.PROVIDER)
    r = _call(DelayingMock(10, clock, [_resp(usage=usage, finish="max_output_tokens")]), run_id, slot=6,
              pricing=PLACEHOLDER_PRICING, clock=clock)
    t = r.telemetry
    add("scripted_provider_usage", {"tokens_kept": (t.input_tokens, t.output_tokens, t.total_tokens) == (120, 30, 150),
                                    "provenance_provider_reported": t.provenance["input_tokens"].value == "provider_reported",
                                    "still_simulated": t.data_origin == DataOrigin.SIMULATED,
                                    "no_cost_for_simulated": t.cost is None
                                    and t.unavailable_reasons.get("cost") == "simulated telemetry: no cost",
                                    "finish_reason_kept": t.finish_reason == "max_output_tokens"}, obs(t), r)

    # 8 null cost without pricing (pure function; no telemetry record is created as real)
    c_none = derive_cost(120, 30, None, "m", None, True, DataOrigin.REAL)
    c_partial = derive_cost(120, 30, {"input_per_1k_tokens": 1.0}, "m", None, True, DataOrigin.REAL)
    c_wrong_model = derive_cost(120, 30, {**PLACEHOLDER_PRICING, "applies_to_model": "other"}, "m", None, True,
                                DataOrigin.REAL)
    c_no_usage = derive_cost(None, None, PLACEHOLDER_PRICING, MOCK_MODEL, None, False, DataOrigin.REAL)
    add("null_cost_without_pricing", {"no_pricing": c_none[0] is None and "pricing not configured" in c_none[3],
                                      "partial_pricing": c_partial[0] is None,
                                      "pricing_for_other_model": c_wrong_model[0] is None,
                                      "no_reported_usage": c_no_usage[0] is None},
        {"reasons": [c_none[3], c_partial[3], c_wrong_model[3], c_no_usage[3]]})

    # 9 request-id stability
    a = request_id(run_id, "QA", "s1", 0, _req())
    b = request_id(run_id, "QA", "s1", 0, _req())
    c = request_id(run_id, "QA", "s1", 1, _req())
    d = request_id(run_id, "QA", "s1", 0, _req(max_out=999))
    e = request_id(run_id, "Summary", "s1", 0, _req())
    add("request_id_stability", {"same_inputs_same_id": a == b, "slot_changes_id": a != c,
                                 "task_changes_id": a != e, "generation_params_not_in_id": a == d,
                                 "format": a.startswith("req_") and len(a) == 28}, {"example": a})

    # 10 elapsed time with the real monotonic clock (value not stored: non-deterministic)
    r = instrumented_call(DelayingMock(25, None, [MOCK_TEXT]), _req(), RetryPolicy(0), run_id=run_id, task="QA",
                          source_id="timing", slot=99, clock=Clock())
    t = r.telemetry
    add("elapsed_time_real_clock", {"latency_at_least_sleep": t.end_to_end_latency_ms >= 25.0,
                                    "final_attempt_le_e2e": t.final_attempt_latency_ms <= t.end_to_end_latency_ms,
                                    "below_sanity_bound": t.end_to_end_latency_ms < 5000},
        {"sleep_ms": 25, "note": "latency value not stored (real clock, non-deterministic)"})

    # 11 response passthrough
    clock = FakeClock()
    original = _resp(text="[MOCK] exact text é\n with odd   spacing ", usage=usage, rid="mock_resp_x")
    r = _call(DelayingMock(1, clock, [original]), run_id, slot=7, clock=clock)
    add("response_unchanged", {"same_object": r.response is original, "same_text": r.response.text == original.text,
                               "same_usage": r.response.usage == original.usage}, {}, r)

    # 12 mixed origin refused (in-memory dict only; no real record is created)
    try:
        assert_single_origin([records[0], {"data_origin": "real"}])
        mixed = False
    except ValueError:
        mixed = True
    add("mixed_origin_refused", {"refused": mixed}, {})

    # 13 simulated telemetry refused from an evaluation matrix; allowed only for this software check
    row = {"source": SYNTHETIC_SOURCES["QA"], "response_text": MOCK_TEXT, "telemetry": records[0],
           "max_output_tokens": 256, "partition": "train"}
    try:
        build_matrix([row], "QA", "hybrid")
        refused = False
    except HybridLeakageError:
        refused = True
    try:
        build_matrix([{**row, "label": 1}], "QA", "hybrid", allow_simulated=True)
        label_refused = False
    except HybridLeakageError:
        label_refused = True
    add("simulated_and_labels_refused_from_matrix", {"simulated_refused": refused, "label_key_refused": label_refused}, {})

    # 14 execution gate refuses non-mock execution with the shipped defaults
    try:
        check_execution_gate(PilotSpec(), provider_is_mock=False, env={})
        gate = False
    except GateRefused:
        gate = True

    class _NotMock(LLMProvider):
        name, is_mock = "not_mock", False

        def generate(self, request):  # pragma: no cover - never reached
            raise AssertionError("must not be called")
    try:
        require_mock(_NotMock("x"))
        runner = False
    except GateRefused:
        runner = True
    add("real_execution_refused", {"gate_refuses_default_spec": gate, "runner_refuses_non_mock": runner}, {})

    # 15 hybrid features on synthetic sources (software check of the builders)
    shapes = {}
    ok = True
    for task, src in SYNTHETIC_SOURCES.items():
        clock = FakeClock()
        res = _call(DelayingMock(40, clock, [_resp(usage=usage)]), run_id, task=task, slot=8, clock=clock)
        records.append(res.telemetry)
        for fam in FAMILIES:
            X, meta = build_matrix([{"source": src, "response_text": res.response.text, "telemetry": res.telemetry,
                                     "max_output_tokens": 256, "partition": "train"}], task, fam, allow_simulated=True)
            shapes[f"{task}/{fam}"] = X.shape[1]
            ok &= ig.check_matrix_columns(list(X.columns))["ok"] and "request_id" not in X.columns
    add("feature_families_on_synthetic_sources", {"families_built_and_audited": bool(ok)}, {"n_columns": shapes})
    return results, records


def run(out_dir: Path = DEFAULT_OUT, stamp: str | None = None) -> dict[str, Any]:
    stamp = stamp or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = make_run_id(PilotSpec(), "mock", stamp)
    folder = Path(out_dir) / run_id
    if folder.exists():
        raise FileExistsError(f"{folder} exists; runs are never overwritten")
    results, records = run_scenarios(run_id)
    dumped = [json.loads(t.model_dump_json()) for t in records]
    checks = [ig.check_single_origin(records), ig.check_simulated_marked(dumped, run_id),
              ig.check_no_invented_usage(records), ig.check_feature_code_ignores_annotations()]
    folder.mkdir(parents=True)
    (folder / "SIMULATED_DATA.txt").write_text(NOTICE, encoding="utf-8")
    with (folder / "simulated_telemetry.jsonl").open("w", encoding="utf-8") as f:
        for d in dumped:
            f.write(json.dumps(d, sort_keys=True) + "\n")
    (folder / "scenario_results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    checks.append(ig.scan_for_credentials([folder]))
    summary = {"run_id": run_id, "data_origin": "simulated", "provider": "mock", "is_mock": True,
               "scenarios": len(results), "scenarios_passed": sum(r["passed"] for r in results),
               "telemetry_records": len(records), "integrity_checks": checks,
               "all_passed": all(r["passed"] for r in results) and all(c["ok"] for c in checks),
               "reproducibility_digest": ig.normalised(dumped, ("run_id", "request_id")),
               "notice": NOTICE.strip()}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    manifest = {p.name: ig.sha256_file(p) for p in sorted(folder.iterdir()) if p.is_file()}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    summary["folder"] = str(folder)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    s = run(args.out)
    print(json.dumps({k: s[k] for k in ("run_id", "folder", "scenarios", "scenarios_passed", "all_passed")}, indent=2))
    for c in s["integrity_checks"]:
        print(f"  {'OK ' if c['ok'] else 'FAIL'} {c['check']}")
    return 0 if s["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
