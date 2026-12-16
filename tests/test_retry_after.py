"""Milestone 7I: Retry-After is honoured, never shortened, never unbounded.

Fake headers, fake clocks and scripted providers only: no network request, no key. SDK exceptions come from
the real ``openai`` SDK served by a local mock transport (``tests.test_openai_429_classification``); the
runner tests use the fake in-memory client of ``tests.test_hybrid_pilot_runner`` under ``tmp_path``.
"""

from __future__ import annotations

import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.llm import openai_provider as op
from src.llm.base import LLMRequest, ProviderError, ProviderErrorKind
from src.llm.mock_provider import MockProvider
from src.llm.retry import RetryPolicy, call_with_retries, valid_wait
from src.experiments.hybrid import pilot_runner as pr
from tests.test_hybrid_pilot_runner import (ENV, KEY, approve, cfg, folder_text, ok, real, run,  # noqa: F401
                                            pilot_status)
from tests.test_openai_429_classification import CREDIT_MSG, RATE_MSG, err, sdk_exception

NOW = datetime(2026, 12, 15, 12, 0, 0, tzinfo=timezone.utc)
REQ = LLMRequest("s", "u", "m")
GOOD = "a fine answer"


def http_date(dt):
    return dt.strftime("%a, %d %b %Y %H:%M:%S GMT")


def rl(after):
    return ProviderError(ProviderErrorKind.RATE_LIMIT, "slow down", status_code=429, retry_after_seconds=after)


def rate_limit_429(headers):
    return sdk_exception(body=err(message=RATE_MSG, type="requests", code="rate_limit_exceeded"), headers=headers)


@pytest.fixture
def fake_now(monkeypatch):
    monkeypatch.setattr(op, "_utc_now", lambda: NOW)
    return NOW


# ------------------------------------------------------------------ parsing: both formats + retry-after-ms
@pytest.mark.parametrize("headers, expected", [
    ({"retry-after": "7"}, 7.0),
    ({"retry-after": "0"}, 0.0),
    ({"retry-after": "1.25"}, 1.25),
    ({"retry-after": "3600"}, 3600.0),                                           # long but valid: kept as is
    ({"retry-after-ms": "1500"}, 1.5),
    ({"retry-after-ms": "250", "retry-after": "9"}, 0.25),                        # ms wins (SDK precedence)
    ({"retry-after": http_date(NOW + timedelta(seconds=45))}, 45.0),             # HTTP-date in the future
    ({"retry-after": http_date(NOW - timedelta(seconds=45))}, 0.0),              # past date = retry now
])
def test_valid_retry_after_forms(headers, expected, fake_now):
    assert op.parse_retry_after(headers) == (pytest.approx(expected), False)


@pytest.mark.parametrize("value", ["-5", "+5", "-0.5", "1e3", "nan", "inf", "Infinity", "soon", "", " 5 s",
                                   "0x10", "Wed, 99 Foo 2026 07:28:00 GMT", "Sunday, 06-Nov-94 08:49:37 GMT",
                                   "Sun Nov  6 08:49:37 1994", "Wed, 21 Oct 2026 07:28:00 +0000",
                                   "1" * 13])
def test_malformed_retry_after_is_ignored_and_reported(value, fake_now):
    assert op.parse_retry_after({"retry-after": value}) == (None, True)


def test_malformed_ms_falls_back_to_valid_seconds_but_is_reported(fake_now):
    assert op.parse_retry_after({"retry-after-ms": "-1", "retry-after": "4"}) == (4.0, True)
    assert op.parse_retry_after({}) == (None, False)


def test_sdk_429_with_http_date_is_a_retryable_rate_limit_with_the_right_wait(fake_now):
    e = op.map_openai_error(rate_limit_429({"retry-after": http_date(NOW + timedelta(seconds=20))}))
    assert e.kind is ProviderErrorKind.RATE_LIMIT and e.retryable
    assert e.retry_after_seconds == pytest.approx(20.0) and e.diagnostics["retry_after_seconds"] == pytest.approx(20)
    assert "retry_after_seconds" not in e.diagnostics["malformed"]


def test_sdk_429_with_retry_after_ms_is_honoured(fake_now):
    e = op.map_openai_error(rate_limit_429({"retry-after-ms": "2500"}))
    assert e.retryable and e.retry_after_seconds == pytest.approx(2.5)


def test_sdk_429_with_malformed_retry_after_has_no_wait(fake_now):
    e = op.map_openai_error(rate_limit_429({"retry-after": "-30"}))
    assert e.kind is ProviderErrorKind.RATE_LIMIT and e.retry_after_seconds is None      # backoff decides
    assert "retry_after_seconds" in e.diagnostics["malformed"]


@pytest.mark.parametrize("headers", [{"retry-after": "120"}, {"retry-after-ms": "500"},
                                     {"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}])
def test_billing_and_credit_429s_stay_fatal_whatever_the_retry_after(headers, fake_now):
    for body in (err(message=CREDIT_MSG), err(message="x", code="insufficient_quota", type="insufficient_quota")):
        e = op.map_openai_error(sdk_exception(body=body, headers=headers))
        assert e.kind is ProviderErrorKind.QUOTA and e.fatal and not e.retryable


def test_unclassified_429_stays_fatal_without_retry_after():
    e = op.map_openai_error(sdk_exception(body=err(message="Something unexpected.")))
    assert e.kind is ProviderErrorKind.UNCLASSIFIED_429 and e.fatal


# ------------------------------------------------------------------ the wait: never shorter, always bounded
@pytest.mark.parametrize("value", [None, -1, -0.001, float("nan"), float("inf"), float("-inf"), "7", True, object()])
def test_valid_wait_rejects_unusable_values(value):
    assert valid_wait(value) is None


def test_backoff_never_shorter_than_retry_after_and_always_bounded():
    pol = RetryPolicy(max_retries=3, initial_backoff_seconds=2.0, max_backoff_seconds=60.0, jitter_fraction=0.5)
    rng = random.Random(0)
    for _ in range(2000):
        ra = rng.uniform(0, 60)
        n = rng.randint(1, 3)
        w = pol.backoff(n, ra, rng)
        assert ra <= w <= 60.0 * 1.5                                          # never early, never unbounded
    for bad in (None, -5.0, float("nan"), float("inf")):                         # invalid: exponential back-off
        w = pol.backoff(2, bad, random.Random(1))
        assert 0 <= w <= 4.0 * 1.5


def test_retry_after_within_the_limit_is_waited_in_full():
    waits = []
    out = call_with_retries(MockProvider(script=[rl(30.0), GOOD]), REQ,
                            RetryPolicy(max_retries=3, initial_backoff_seconds=1, jitter_fraction=0.1,
                                        max_backoff_seconds=60), sleep=waits.append, rng=random.Random(3))
    assert out.error is None and out.attempts == 2 and len(waits) == 1 and waits[0] >= 30.0
    assert out.retry_after_exceeded_seconds is None


@pytest.mark.parametrize("after", [60.001, 61.0, 3600.0, 1e12])
def test_retry_after_beyond_the_permitted_wait_stops_without_an_early_retry(after):
    waits = []
    out = call_with_retries(MockProvider(script=[rl(after), GOOD]), REQ, RetryPolicy(max_retries=3), sleep=waits.append)
    assert out.response is None and out.error.kind is ProviderErrorKind.RATE_LIMIT
    assert out.attempts == 1 and waits == [] and out.retry_after_exceeded_seconds == after


def test_retry_after_exactly_at_the_limit_is_still_waited():
    waits = []
    out = call_with_retries(MockProvider(script=[rl(60.0), GOOD]), REQ, RetryPolicy(max_retries=1, jitter_fraction=0),
                            sleep=waits.append)
    assert out.error is None and waits == [60.0]


@pytest.mark.parametrize("bad", [-5.0, float("nan"), float("inf")])
def test_invalid_retry_after_uses_bounded_exponential_backoff(bad):
    waits = []
    out = call_with_retries(MockProvider(script=[rl(bad), rl(bad), GOOD]), REQ,
                            RetryPolicy(max_retries=3, initial_backoff_seconds=1.0, jitter_fraction=0),
                            sleep=waits.append)
    assert out.error is None and waits == [1.0, 2.0] and out.retry_after_exceeded_seconds is None


def test_retry_count_is_unchanged_and_no_loop_is_unbounded():
    waits = []
    out = call_with_retries(MockProvider(script=[rl(0.5)] * 50), REQ, RetryPolicy(max_retries=3, jitter_fraction=0),
                            sleep=waits.append)
    assert out.attempts == 4 and len(waits) == 3 and all(w >= 0.5 for w in waits)
    assert out.attempt_errors == ["rate_limit"] * 4 and out.retry_after_exceeded_seconds is None


def test_last_attempt_with_long_retry_after_is_reported_not_dropped():
    waits = []
    out = call_with_retries(MockProvider(script=[rl(1.0), rl(500.0)]), REQ, RetryPolicy(max_retries=1),
                            sleep=waits.append)
    assert out.attempts == 2 and len(waits) == 1                              # attempt limit unchanged
    assert out.retry_after_exceeded_seconds == 500.0 and out.retry_after_pending_seconds is None


def test_last_attempt_with_permitted_retry_after_is_owed_to_the_caller():
    waits = []
    out = call_with_retries(MockProvider(script=[rl(2.0), rl(9.0)]), REQ, RetryPolicy(max_retries=1, jitter_fraction=0),
                            sleep=waits.append)
    assert out.attempts == 2 and waits == [2.0]                               # the loop itself does not wait it
    assert out.retry_after_pending_seconds == 9.0 and out.retry_after_exceeded_seconds is None


@pytest.mark.parametrize("last", [None, 0.0, -1.0, float("nan"), float("inf")])
def test_last_attempt_without_a_usable_wait_owes_nothing(last):
    out = call_with_retries(MockProvider(script=[rl(last)]), REQ, RetryPolicy(max_retries=0), sleep=lambda s: None)
    assert out.attempts == 1
    assert out.retry_after_pending_seconds is None and out.retry_after_exceeded_seconds is None


def test_single_attempt_policy_still_reports_a_long_retry_after():
    out = call_with_retries(MockProvider(script=[rl(90.0)]), REQ, RetryPolicy(max_retries=0), sleep=lambda s: None)
    assert out.attempts == 1 and out.retry_after_exceeded_seconds == 90.0


def test_fatal_errors_are_never_retried_even_with_a_retry_after():
    for kind in (ProviderErrorKind.QUOTA, ProviderErrorKind.UNCLASSIFIED_429, ProviderErrorKind.AUTHENTICATION):
        for after in (5.0, 500.0):
            waits = []
            e = ProviderError(kind, "x", status_code=429, retry_after_seconds=after)
            out = call_with_retries(MockProvider(script=[e, GOOD]), REQ, RetryPolicy(max_retries=3), sleep=waits.append)
            assert out.attempts == 1 and waits == [] and out.error.kind is kind
            assert out.retry_after_exceeded_seconds is None and out.retry_after_pending_seconds is None


def test_server_error_retry_after_follows_the_same_rule():
    e = ProviderError(ProviderErrorKind.SERVER, "busy", status_code=503, retry_after_seconds=90.0)
    out = call_with_retries(MockProvider(script=[e, GOOD]), REQ, RetryPolicy(max_retries=3), sleep=lambda s: None)
    assert out.attempts == 1 and out.retry_after_exceeded_seconds == 90.0


# ------------------------------------------------------------------ the runner: stop, record, resume
def test_runner_stops_records_a_resumable_failure_and_resumes_without_duplicates(cfg):
    waits = []
    c = approve(cfg, max_requests=40)
    prov, client = real([ok(), rate_limit_429({"retry-after": "120"}), ok(), ok()])
    s = pr.execute(c, provider=prov, confirm_real_run=True, env=ENV, sleep=waits.append)
    assert len(client.calls) == 2 and waits == []                            # no early retry, no wait at all
    assert "Retry-After" in s["stop_reason"] and "--retry-failed" in s["stop_reason"], s["stop_reason"]
    folder = Path(s["folder"])
    fail = [json.loads(x) for x in (folder / "failures.jsonl").read_text().splitlines()]
    assert len(fail) == 1 and fail[0]["retry_after_wait_exceeded_seconds"] == 120.0
    assert fail[0]["final_error_kind"] == "rate_limit" and fail[0]["attempts"] == 1
    assert fail[0]["attempt_error_diagnostics"][0]["retry_after_seconds"] == 120.0
    assert pilot_status(c)["attempts_used"] == 2                              # exactly the attempts made
    assert KEY not in folder_text(folder) and RATE_MSG not in folder_text(folder)

    not_before = datetime.fromisoformat(fail[0]["retry_not_before_utc"])
    assert not_before - datetime.now(timezone.utc) > timedelta(seconds=100)   # ~120 s from the failure
    ledger, before = ledger_bytes(c)
    prov2, client2 = real()
    with pytest.raises(pr.RetryAfterPending, match="Nothing was sent"):      # an immediate resume is refused
        run(c, prov2, resume_dir=folder, retry_failed=True)
    assert client2.calls == [] and ledger.read_bytes() == before              # nothing sent, nothing recorded
    late = LaterClock(not_before + timedelta(seconds=1))
    r = run(c, real()[0], resume_dir=folder, clock=late)                     # without the flag: failure kept
    assert r["status"] != "complete" and r["skipped_this_session"]["failed_kept"] == 1, r["status"]
    tel = [json.loads(x) for x in (folder / "telemetry.jsonl").read_text().splitlines()]
    assert sum(e["telemetry"]["request_success"] for e in tel) == 11
    r = run(c, real()[0], resume_dir=folder, retry_failed=True, clock=late)  # documented recovery
    assert r["status"] == "complete"
    tel = [json.loads(x) for x in (folder / "telemetry.jsonl").read_text().splitlines()]
    done = [e["request_id"] for e in tel if e["telemetry"]["request_success"]]
    assert len(done) == len(set(done)) == 12                                 # the failed one re-sent once, as round 1
    rounds = [(e["request_id"], e["round"]) for e in tel]
    assert len(rounds) == len(set(rounds)) == 13
    assert pilot_status(c)["attempts_used"] == 13
    a = pr.audit_run(folder, Path(cfg["hybrid_experiment"]["sources_file"]), env=ENV)
    assert a["all_passed"], [x for x in a["checks"] if not x["ok"]]


def ledger_bytes(c):
    path = pr.mode_context(c).results_root() / "real_budget_ledger.jsonl"
    return path, path.read_bytes()


class LaterClock(pr.Clock):
    """Real monotonic durations; UTC wall clock fixed at a chosen time (fake clock: nobody actually waits)."""

    def __init__(self, at):
        self.at = at

    def utc_now(self):
        return self.at


def test_runner_waits_a_final_attempt_retry_after_before_the_next_request(cfg):
    c = approve(cfg, max_requests=40)
    seen = []
    prov, client = real([rate_limit_429({"retry-after": "7"})] * 4)          # first request: all 4 attempts fail
    s = pr.execute(c, provider=prov, confirm_real_run=True, env=ENV,
                   sleep=lambda w: seen.append((round(w, 3), len(client.calls))))
    assert len(client.calls) == 4 + 11 and s["status"] != "complete"
    assert [n for _, n in seen] == [1, 2, 3, 4] and all(w >= 7.0 for w, _ in seen)
    assert seen[-1][0] == 7.0                                                 # owed wait, before call 5, in full
    fail = [json.loads(x) for x in (Path(s["folder"]) / "failures.jsonl").read_text().splitlines()]
    assert len(fail) == 1 and fail[0]["attempts"] == 4 and fail[0]["retry_after_pending_seconds"] == 7.0
    assert fail[0]["retry_after_wait_exceeded_seconds"] is None and fail[0]["retry_not_before_utc"]
    assert pilot_status(c)["attempts_used"] == 15                             # exactly the attempts made


def test_runner_stops_when_the_final_attempt_asks_for_a_long_wait(cfg):
    c = approve(cfg, max_requests=40)
    waits = []
    prov, client = real([rate_limit_429({"retry-after": "1"})] * 3 + [rate_limit_429({"retry-after": "300"})])
    s = pr.execute(c, provider=prov, confirm_real_run=True, env=ENV, sleep=waits.append)
    assert len(client.calls) == 4 and len(waits) == 3                         # no 5th call, no early send
    assert "300s wait (Retry-After)" in s["stop_reason"]
    fail = [json.loads(x) for x in (Path(s["folder"]) / "failures.jsonl").read_text().splitlines()]
    assert fail[0]["retry_after_wait_exceeded_seconds"] == 300.0 and fail[0]["attempts"] == 4


def test_a_pending_retry_after_also_blocks_a_new_run_without_touching_the_ledger(cfg):
    c = approve(cfg, max_requests=40)
    prov, _ = real([rate_limit_429({"retry-after": "3600"})])
    s = pr.execute(c, provider=prov, confirm_real_run=True, env=ENV, sleep=lambda w: None)
    assert "Retry-After" in s["stop_reason"]
    ledger, before = ledger_bytes(c)
    prov2, client2 = real()
    with pytest.raises(pr.RetryAfterPending):                                 # the limit is account-wide
        run(c, prov2)
    assert client2.calls == [] and ledger.read_bytes() == before
    assert len(list((pr.mode_context(c).results_root() / "real").iterdir())) == 1   # no new run folder


def test_an_unreadable_not_before_fails_closed(cfg, tmp_path):
    run_dir = tmp_path / "real" / "r1"
    run_dir.mkdir(parents=True)
    (run_dir / "failures.jsonl").write_text(json.dumps({"request_id": "x", "retry_not_before_utc": "soon"}) + "\n")
    with pytest.raises(pr.RetryAfterPending, match="unreadable"):
        pr.check_retry_not_before(tmp_path, "real", None, NOW)
    (run_dir / "failures.jsonl").write_text(json.dumps({"request_id": "x", "retry_not_before_utc": None}) + "\n")
    pr.check_retry_not_before(tmp_path, "real", None, NOW)                    # no recorded wait: allowed
    pr.check_retry_not_before(tmp_path / "absent", "real", None, NOW)         # no runs yet: allowed


def test_not_before_is_exact_and_elapsed_waits_no_longer_block(tmp_path):
    run_dir = tmp_path / "real" / "r1"
    run_dir.mkdir(parents=True)
    when = NOW + timedelta(seconds=30)
    (run_dir / "failures.jsonl").write_text(json.dumps({"retry_not_before_utc": when.isoformat()}) + "\n")
    with pytest.raises(pr.RetryAfterPending, match="30s remain"):
        pr.check_retry_not_before(tmp_path, "real", None, NOW)
    pr.check_retry_not_before(tmp_path, "real", None, when)                   # at the requested time: allowed
    pr.check_retry_not_before(tmp_path, "mock", None, NOW)                    # mock runs never see real waits


def test_runner_waits_for_a_permitted_retry_after_then_continues(cfg):
    waits = []
    c = approve(cfg, max_requests=40)
    prov, client = real([rate_limit_429({"retry-after": "7"})])
    s = pr.execute(c, provider=prov, confirm_real_run=True, env=ENV, sleep=waits.append)
    assert s["status"] == "complete" and len(client.calls) == 13 and waits and min(waits) >= 7.0


def test_runner_credit_exhaustion_with_retry_after_is_fatal_after_one_attempt(cfg):
    c = approve(cfg, max_requests=40)
    prov, client = real([sdk_exception(body=err(message=CREDIT_MSG), headers={"retry-after": "5"})] * 5)
    s = pr.execute(c, provider=prov, confirm_real_run=True, env=ENV, sleep=lambda x: None)
    assert len(client.calls) == 1 and s["stop_reason"] == "fatal provider error: insufficient_quota"
