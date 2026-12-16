"""Milestone 7G: HTTP 429 classification (credit exhaustion, quota, billing limit, rate limit, unknown).

Every exception here is produced by the real ``openai`` SDK from a fake HTTP response served by a local
mock transport (no network, no key), so the tests exercise exactly the fields the SDK exposes.
"""

from __future__ import annotations

import pytest

openai = pytest.importorskip("openai")
try:
    import httpx2 as hx
except ImportError:                     # older SDKs
    hx = pytest.importorskip("httpx")

from src.llm.base import FATAL_KINDS, RETRYABLE_KINDS, ProviderErrorKind
from src.llm.openai_provider import map_openai_error

CREDIT_MSG = "The organization has no prepaid API credits remaining."
RATE_MSG = ("Rate limit reached for gpt-6.2-sol in organization org-test on requests per min (RPM): Limit 5000, "
            "Used 5000, Requested 1. Please try again in 1.2s. Visit https://platform.openai.com/account/rate-limits "
            "to learn more. You can increase your rate limit by adding a payment method to your account at "
            "https://platform.openai.com/account/billing.")


def sdk_exception(status=429, body=None, headers=None, raw=None):
    """Make one request through a real SDK client whose transport returns the given response."""
    def handler(request):
        if raw is not None:
            return hx.Response(status, content=raw, headers=headers or {})
        return hx.Response(status, json=body, headers=headers or {})
    client = openai.OpenAI(api_key="local-test-not-a-key", base_url="http://localhost.invalid/v1",
                           http_client=hx.Client(transport=hx.MockTransport(handler)), max_retries=0)
    with pytest.raises(openai.APIStatusError) as e:
        client.responses.create(model="gpt-6.2-sol", input="x", store=False)
    return e.value


def err(**kw):
    return {"error": {"message": kw.get("message"), "type": kw.get("type"), "param": None, "code": kw.get("code")}}


# ----------------------------------------------------------------------------- billing / quota: fatal
@pytest.mark.parametrize("body, category, basis", [
    (err(message=CREDIT_MSG), "credit_balance_exhausted", "message_pattern"),                 # no code, no type
    (err(message=CREDIT_MSG, type="invalid_request_error"), "credit_balance_exhausted", "message_pattern"),
    (err(message=CREDIT_MSG, type="insufficient_quota", code="insufficient_quota"), "insufficient_quota", "error_code"),
    (err(message=CREDIT_MSG, code="credit_balance_exhausted"), "credit_balance_exhausted", "error_code"),
    (err(message="x", code="billing_credits_depleted"), "billing_or_account", "error_code"),   # unknown billing code
    (err(message="You exceeded your current quota, please check your plan and billing details.",
         type="insufficient_quota", code="insufficient_quota"), "insufficient_quota", "error_code"),
    (err(message="You exceeded your current quota."), "insufficient_quota", "message_pattern"),
    (err(message="Billing hard limit has been reached", type="invalid_request_error",
         code="billing_hard_limit_reached"), "billing_hard_limit_reached", "error_code"),
    (err(message="Billing hard limit has been reached."), "billing_hard_limit_reached", "message_pattern"),
])
def test_billing_and_quota_429s_are_fatal_and_not_retried(body, category, basis):
    e = map_openai_error(sdk_exception(body=body))
    assert e.kind is ProviderErrorKind.QUOTA and e.kind in FATAL_KINDS and not e.retryable
    assert e.diagnostics["error_category"] == category and e.diagnostics["classification_basis"] == basis
    assert e.retry_after_seconds is None


def test_billing_wins_over_retry_after_and_rate_limit_headers():
    e = map_openai_error(sdk_exception(body=err(message=CREDIT_MSG),
                                       headers={"retry-after": "20", "x-ratelimit-remaining-requests": "0"}))
    assert e.kind is ProviderErrorKind.QUOTA and not e.retryable


# ----------------------------------------------------------------------------- genuine rate limits: retryable
@pytest.mark.parametrize("body, headers, basis", [
    (err(message=RATE_MSG, type="requests", code="rate_limit_exceeded"), {"retry-after": "7"}, "error_code"),
    (err(message=RATE_MSG, type="tokens"), {}, "error_type"),                                  # missing code
    (err(message="Rate limit reached for gpt-6.2-sol on tokens per day (TPD): Limit 1350000."), {}, "message_pattern"),
    (err(message="Too many requests"), {"x-ratelimit-remaining-requests": "0"}, "rate_limit_headers"),
    (None, {"retry-after": "3"}, "rate_limit_headers"),                                        # no body at all
])
def test_genuine_rate_limits_stay_retryable(body, headers, basis):
    e = map_openai_error(sdk_exception(body=body, headers=headers))
    assert e.kind is ProviderErrorKind.RATE_LIMIT and e.kind in RETRYABLE_KINDS and not e.fatal
    assert e.diagnostics["classification_basis"] == basis and e.diagnostics["error_category"] == "rate_limit"
    if "retry-after" in headers:
        assert e.retry_after_seconds == float(headers["retry-after"])


def test_rate_limit_message_mentioning_billing_page_is_not_a_billing_stop():
    """OpenAI's rate-limit message links the billing page; with code rate_limit_exceeded it stays retryable,
    and even without a code its specific rate-limit phrase is not mistaken for a billing phrase."""
    assert map_openai_error(sdk_exception(body=err(message=RATE_MSG, code="rate_limit_exceeded"))).retryable
    assert map_openai_error(sdk_exception(body=err(message=RATE_MSG))).retryable


# ----------------------------------------------------------------------------- unknown / malformed: conservative stop
@pytest.mark.parametrize("kw", [
    dict(body=err(message="Something unexpected happened.")),                # no code, unrecognised message
    dict(body=err(message="nope", code="some_new_code", type="weird_type")),  # unknown code and type
    dict(body={}),                                                            # empty JSON object
    dict(body=["not", "an", "object"]),                                       # wrong JSON shape
    dict(body={"error": "a plain string"}),                                   # error is not an object
    dict(body={"error": {"code": 12345, "message": None}}),                   # non-string code
    dict(raw=b"<html><body>Too Many Requests</body></html>", headers={"content-type": "text/html"}),
    dict(raw=b"", headers={}),                                                # empty body
    dict(body=err(message="nope"), headers={"retry-after": "soon", "x-ratelimit-remaining-requests": "n/a"}),
])
def test_unknown_or_malformed_429s_are_unclassified_and_fatal(kw):
    e = map_openai_error(sdk_exception(**kw))
    assert e.kind is ProviderErrorKind.UNCLASSIFIED_429 and e.fatal and not e.retryable
    assert e.diagnostics["error_category"] == "unclassified_429"
    assert e.diagnostics["classification_basis"] == "no_evidence" and e.diagnostics["http_status"] == 429


def test_malformed_headers_are_reported_not_trusted():
    e = map_openai_error(sdk_exception(body=err(message="nope"), headers={"retry-after": "soon"}))
    assert "retry_after_seconds" in e.diagnostics["malformed"] and e.diagnostics["retry_after_seconds"] is None


def test_diagnostics_never_contain_the_provider_message_or_secrets():
    key = "sk-test-0123456789abcdefghijKLMN"
    e = map_openai_error(sdk_exception(body=err(message=f"{CREDIT_MSG} key={key}"),
                                       headers={"authorization": f"Bearer {key}", "x-request-id": "req_ok123"}))
    text = str(e.diagnostics)
    assert key not in text and "prepaid" not in text and "Bearer" not in text
    assert e.diagnostics["provider_request_id"] == "req_ok123" and e.kind is ProviderErrorKind.QUOTA


def test_non_429_statuses_unchanged():
    assert map_openai_error(sdk_exception(status=401, body=err(code="invalid_api_key"))).kind is ProviderErrorKind.AUTHENTICATION
    assert map_openai_error(sdk_exception(status=403, body=err(code="x"))).kind is ProviderErrorKind.PERMISSION
    assert map_openai_error(sdk_exception(status=404, body=err(code="model_not_found"))).kind is ProviderErrorKind.NOT_FOUND
    assert map_openai_error(sdk_exception(status=503, body=err(message="overloaded"))).kind is ProviderErrorKind.SERVER
    assert map_openai_error(sdk_exception(status=400, body=err(code="context_length_exceeded"))).kind is \
        ProviderErrorKind.CONTEXT_LENGTH
