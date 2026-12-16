"""OpenAI provider (official ``openai`` Python SDK, Responses API).

* The API key is read from an environment variable (default ``OPENAI_API_KEY``,
  e.g. loaded from the git-ignored ``.env``). It is never hardcoded or logged.
* Without a key, construction fails with a configuration error. There is
  **no fallback to the mock provider**.
* The SDK's built-in retries are disabled (``max_retries=0``) so that every
  retry is done and recorded by ``src.llm.retry``.
* Token counts come from ``response.usage`` (provider-reported). If the
  response carries no usage, the counts stay None.
* ``store=False``: responses are not stored on the provider side.
"""

from __future__ import annotations

import logging
import math
import os
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

from src.llm.base import (
    LLMProvider,
    LLMRequest,
    LLMResponse,
    ProviderError,
    ProviderErrorKind,
    TokenUsage,
)
from src.schemas import TokenUsageSource

logger = logging.getLogger(__name__)

DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"


def _import_openai() -> Any:
    try:
        import openai
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ProviderError(
            ProviderErrorKind.CONFIGURATION,
            "The `openai` package is not installed. Install it with: pip install -e '.[llm]'",
        ) from exc
    return openai


# ---- Retry-After (Milestone 7I) ---------------------------------------------------------------------------
# Accepted forms, in the SDK's own precedence: ``retry-after-ms`` (OpenAI: milliseconds), then ``retry-after`` as
# delta-seconds, then ``retry-after`` as an HTTP-date (RFC 9110 sec. 10.2.3; a date in the past means "now").
# Anything else (negative, signed, NaN / inf, exponent notation, text, an unparseable date) is MALFORMED: it
# is reported in the diagnostics and ignored, so the retry loop falls back to its bounded exponential back-off.
# A valid but long value is kept as is; the retry loop refuses to retry before it has elapsed (src.llm.retry).
_RETRY_NUMBER_RE = re.compile(r"^[0-9]{1,12}(?:\.[0-9]{1,6})?$")
_RETRY_DATE_RE = re.compile(r"^[A-Za-z]{3}, [0-9]{2} [A-Za-z]{3} [0-9]{4} [0-9]{2}:[0-9]{2}:[0-9]{2} GMT$")


def _utc_now() -> datetime:
    """Wall clock for HTTP-date Retry-After values (replaced by a fake clock in tests)."""
    return datetime.now(timezone.utc)


def parse_retry_after(headers: dict[str, str], now: datetime | None = None) -> tuple[float | None, bool]:
    """(seconds to wait or None, malformed) from lower-cased allowlisted headers (see ``_safe_headers``)."""
    malformed = False
    ms = headers.get("retry-after-ms")
    if ms is not None:
        if _RETRY_NUMBER_RE.match(ms):
            value = float(ms) / 1000.0
            if math.isfinite(value):
                return value, False
        malformed = True
    ra = headers.get("retry-after")
    if ra is None:
        return None, malformed
    if _RETRY_NUMBER_RE.match(ra):
        value = float(ra)
        return (value, malformed) if math.isfinite(value) else (None, True)
    if _RETRY_DATE_RE.match(ra):
        try:
            when = parsedate_to_datetime(ra)
        except (TypeError, ValueError, IndexError):
            return None, True
        if when is not None and when.tzinfo is not None:
            return max(0.0, (when - (now or _utc_now())).total_seconds()), malformed
    return None, True


def _retry_after_seconds(exc: Any) -> float | None:
    """The provider's requested wait in seconds (any accepted form), or None when absent or malformed."""
    return parse_retry_after(_safe_headers(exc))[0]


# ---- sanitised error diagnostics ---------------------------------------------------------------------
# Only these response headers are ever read; every value must match a strict pattern or it is dropped
# (reported in ``malformed``). Raw messages, authorization headers and other headers are never kept.
RATE_LIMIT_HEADERS = {
    "ratelimit_limit_requests": "x-ratelimit-limit-requests",
    "ratelimit_remaining_requests": "x-ratelimit-remaining-requests",
    "ratelimit_reset_requests": "x-ratelimit-reset-requests",
    "ratelimit_limit_tokens": "x-ratelimit-limit-tokens",
    "ratelimit_remaining_tokens": "x-ratelimit-remaining-tokens",
    "ratelimit_reset_tokens": "x-ratelimit-reset-tokens",
}
DIAGNOSTIC_KEYS = ("http_status", "error_code", "error_type", "retry_after_seconds", *RATE_LIMIT_HEADERS,
                   "provider_request_id", "error_category", "classification_basis", "malformed")
_CODE_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_INT_RE = re.compile(r"^[0-9]{1,12}$")
_DURATION_RE = re.compile(r"^(?:[0-9]{1,6}(?:\.[0-9]{1,6})?(?:ms|s|m|h)){1,4}$|^[0-9]{1,9}(?:\.[0-9]{1,6})?$")
_REQUEST_ID_RE = re.compile(r"^req_[A-Za-z0-9]{1,64}$")
# defence in depth on top of the strict per-field patterns (which already exclude '-' and spaces)
_SECRET_HINT_RE = re.compile(r"(\bsk[-_]|bearer\s)", re.IGNORECASE)
# ---- HTTP 429 policy (7G). OpenAI uses 429 both for temporary rate limits and for billing / quota stops
# (e.g. "Credit balance exhausted: The organization has no prepaid API credits remaining", 2026-12-15).
# Decision order, first match wins; the message is read in memory only and never stored:
#   1. error.code in BILLING_CODES                                  -> QUOTA (fatal), category by code
#   2. error.code == "rate_limit_exceeded" or error.type in {requests, tokens} -> RATE_LIMIT (retryable)
#   3. error.code / error.type contains a billing word (quota, billing, credit, prepaid, balance, payment)
#                                                                   -> QUOTA (fatal)
#   4. message contains a specific billing / quota phrase           -> QUOTA (fatal), category by phrase
#   5. message contains a rate-limit phrase ("rate limit reached", "requests/tokens per min|day")
#                                                                   -> RATE_LIMIT (retryable)
#   6. rate-limit headers show remaining 0, or Retry-After is given -> RATE_LIMIT (retryable)
#   7. anything else (no / unknown code, malformed or empty body, no headers) -> UNCLASSIFIED_429 (fatal:
#      one attempt, the run stops; resume with --retry-failed after reading the diagnostics).
# Rule 2 precedes the message rules on purpose: genuine rate-limit messages mention "payment method" and
# the billing page, so loose message matching would turn real rate limits into stops.
BILLING_CODES = {
    "insufficient_quota": "insufficient_quota",
    "billing_hard_limit_reached": "billing_hard_limit_reached",
    "billing_not_active": "billing_or_account",
    "access_terminated": "billing_or_account",
    "account_deactivated": "billing_or_account",
    # defensive: plausible names for the credit-exhaustion code (the 2026-12-15 code was not recorded)
    "credit_balance_exhausted": "credit_balance_exhausted",
    "credits_exhausted": "credit_balance_exhausted",
    "insufficient_credits": "credit_balance_exhausted",
}
QUOTA_CODES = frozenset(BILLING_CODES)          # kept for 7E callers
RATE_LIMIT_TYPES = frozenset({"requests", "tokens"})
_BILLING_WORD_RE = re.compile(r"quota|billing|credit|prepaid|balance|payment")
_BILLING_PHRASES = (   # (regex on the lower-cased message, category)
    (re.compile(r"no prepaid (?:api )?credits|prepaid (?:api )?credits? (?:remaining|exhausted)|"
                r"credit balance (?:is )?(?:exhausted|depleted|too low|insufficient)|"
                r"(?:run out of|ran out of|no remaining|insufficient) (?:api )?credits?"), "credit_balance_exhausted"),
    (re.compile(r"insufficient_quota|exceeded your current quota"), "insufficient_quota"),
    (re.compile(r"billing hard limit|hard limit has been reached|billing_hard_limit"), "billing_hard_limit_reached"),
    (re.compile(r"billing (?:is )?not active|account (?:is )?(?:deactivated|suspended)|access (?:was )?terminated"),
     "billing_or_account"),
)
_RATE_PHRASE_RE = re.compile(r"rate limit reached|(?:requests|tokens) per (?:min|minute|day)|\b(?:rpm|tpm|rpd|tpd)\b")


def _safe_headers(exc: Any) -> dict[str, str]:
    """Lower-cased copies of the allowlisted headers only; {} when headers are missing or unreadable."""
    wanted = set(RATE_LIMIT_HEADERS.values()) | {"retry-after", "retry-after-ms", "x-request-id"}
    try:
        headers = getattr(getattr(exc, "response", None), "headers", None)
        if not headers:
            return {}
        out = {}
        for k, v in headers.items():
            key = str(k).lower()
            if key in wanted and isinstance(v, str):
                out[key] = v.strip()
        return out
    except Exception:   # noqa: BLE001 - a broken header object must never break error handling
        return {}


def _error_fields(exc: Any) -> tuple[Any, Any]:
    """(code, type) from the SDK exception, or from its body (inner error object or {"error": {...}})."""
    code, typ = getattr(exc, "code", None), getattr(exc, "type", None)
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        inner = body.get("error") if isinstance(body.get("error"), dict) else body
        code = code if code is not None else inner.get("code")
        typ = typ if typ is not None else inner.get("type")
    return code, typ


def error_diagnostics(exc: Any) -> dict[str, Any]:
    """Allowlisted, pattern-validated diagnostics for one failed attempt. Safe to persist.

    Values that do not match their pattern (or look like a credential) are dropped and their field
    name is listed in ``malformed``; absent fields are null.
    """
    d: dict[str, Any] = {k: None for k in DIAGNOSTIC_KEYS}
    malformed: list[str] = []

    def keep(field: str, value: Any, pattern: re.Pattern[str], convert: Any = str) -> None:
        if value is None:
            return
        text = str(value).strip()
        if not isinstance(value, (str, int)) or isinstance(value, bool) or _SECRET_HINT_RE.search(text) \
                or not pattern.match(text):
            malformed.append(field)
            return
        try:
            d[field] = convert(text)
        except (TypeError, ValueError):
            malformed.append(field)

    status = getattr(exc, "status_code", None)
    d["http_status"] = status if isinstance(status, int) and not isinstance(status, bool) and 100 <= status <= 599 \
        else None
    code, typ = _error_fields(exc)
    keep("error_code", code, _CODE_RE)
    keep("error_type", typ, _CODE_RE)
    h = _safe_headers(exc)
    wait, bad_wait = parse_retry_after(h)          # the same parser the retry loop relies on (7I)
    d["retry_after_seconds"] = wait
    if bad_wait:
        malformed.append("retry_after_seconds")
    for field, header in RATE_LIMIT_HEADERS.items():
        keep(field, h.get(header), _INT_RE if "_reset_" not in field else _DURATION_RE,
             int if "_reset_" not in field else str)
    rid = getattr(exc, "request_id", None)
    keep("provider_request_id", rid if isinstance(rid, str) and rid else h.get("x-request-id"), _REQUEST_ID_RE)
    d["malformed"] = sorted(set(malformed))
    return d


def _error_message(exc: Any) -> str:
    """Lower-cased provider message + exception text, for classification ONLY (never stored or logged)."""
    parts = [str(exc)]
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        inner = body.get("error") if isinstance(body.get("error"), dict) else body
        msg = inner.get("message")
        if isinstance(msg, str):
            parts.append(msg)
    elif isinstance(body, str):
        parts.append(body)
    return " ".join(parts).lower()


def classify_429(exc: Any, diag: dict[str, Any]) -> tuple[ProviderErrorKind, str, str]:
    """(kind, error_category, classification_basis) for an HTTP 429; see the policy above."""
    raw_code, raw_type = _error_fields(exc)
    code = raw_code.strip().lower() if isinstance(raw_code, str) else ""
    typ = raw_type.strip().lower() if isinstance(raw_type, str) else ""
    if code in BILLING_CODES:
        return ProviderErrorKind.QUOTA, BILLING_CODES[code], "error_code"
    if typ in BILLING_CODES:
        return ProviderErrorKind.QUOTA, BILLING_CODES[typ], "error_type"
    if code == "rate_limit_exceeded" or typ in RATE_LIMIT_TYPES:
        return ProviderErrorKind.RATE_LIMIT, "rate_limit", "error_code" if code == "rate_limit_exceeded" else "error_type"
    if _BILLING_WORD_RE.search(code) or _BILLING_WORD_RE.search(typ):
        return ProviderErrorKind.QUOTA, "billing_or_account", "error_code" if _BILLING_WORD_RE.search(code) else "error_type"
    message = _error_message(exc)
    for pattern, category in _BILLING_PHRASES:
        if pattern.search(message):
            return ProviderErrorKind.QUOTA, category, "message_pattern"
    if _RATE_PHRASE_RE.search(message):
        return ProviderErrorKind.RATE_LIMIT, "rate_limit", "message_pattern"
    if diag.get("ratelimit_remaining_requests") == 0 or diag.get("ratelimit_remaining_tokens") == 0 \
            or diag.get("retry_after_seconds") is not None:
        return ProviderErrorKind.RATE_LIMIT, "rate_limit", "rate_limit_headers"
    return ProviderErrorKind.UNCLASSIFIED_429, "unclassified_429", "no_evidence"


def _error_code(exc: Any) -> str:
    """Best-effort error code / type from the SDK error body."""
    code = getattr(exc, "code", None)
    if code:
        return str(code)
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            return str(err.get("code") or err.get("type") or "")
    return ""


def map_openai_error(exc: Exception) -> ProviderError:
    """Translate an ``openai`` SDK exception into a classified ``ProviderError``."""
    openai = _import_openai()
    status = getattr(exc, "status_code", None)
    code = _error_code(exc).lower()
    message = f"{type(exc).__name__}: {exc}"

    diag = error_diagnostics(exc)

    def err(kind: ProviderErrorKind, **kw: Any) -> ProviderError:
        return ProviderError(kind, message, status_code=status, diagnostics=diag, **kw)

    # Order matters: APITimeoutError is a subclass of APIConnectionError.
    if isinstance(exc, openai.APITimeoutError):
        return err(ProviderErrorKind.TIMEOUT)
    if isinstance(exc, openai.APIConnectionError):
        return err(ProviderErrorKind.CONNECTION)
    if isinstance(exc, openai.RateLimitError) or status == 429:
        kind, category, basis = classify_429(exc, diag)
        diag["error_category"], diag["classification_basis"] = category, basis    # fixed vocabulary only
        if kind == ProviderErrorKind.RATE_LIMIT:
            return err(kind, retry_after_seconds=_retry_after_seconds(exc))      # retryable, honours Retry-After
        return err(kind)                                                          # QUOTA / UNCLASSIFIED_429: fatal
    if isinstance(exc, openai.AuthenticationError):
        return err(ProviderErrorKind.AUTHENTICATION)
    if isinstance(exc, openai.PermissionDeniedError):
        return err(ProviderErrorKind.PERMISSION)
    if isinstance(exc, openai.NotFoundError):
        return err(ProviderErrorKind.NOT_FOUND)
    if isinstance(exc, openai.BadRequestError):
        if "context_length" in code or "context_length" in message.lower():
            return err(ProviderErrorKind.CONTEXT_LENGTH)
        return err(ProviderErrorKind.BAD_REQUEST)
    if isinstance(exc, openai.InternalServerError) or (status is not None and status >= 500):
        return err(ProviderErrorKind.SERVER, retry_after_seconds=_retry_after_seconds(exc))
    if isinstance(exc, openai.APIStatusError):
        return err(ProviderErrorKind.UNKNOWN)
    return err(ProviderErrorKind.UNKNOWN)


def _usage_details(usage_obj: Any) -> dict[str, Any]:
    """Provider-reported token breakdown (cached input, reasoning output); None when absent."""
    inp = getattr(usage_obj, "input_tokens_details", None) if usage_obj is not None else None
    out = getattr(usage_obj, "output_tokens_details", None) if usage_obj is not None else None
    cached = getattr(inp, "cached_tokens", None) if inp is not None else None
    reasoning = getattr(out, "reasoning_tokens", None) if out is not None else None
    return {"cached_input_tokens": cached if isinstance(cached, int) else None,
            "reasoning_tokens": reasoning if isinstance(reasoning, int) else None}


class OpenAIProvider(LLMProvider):
    name = "openai"
    is_mock = False

    def __init__(
        self,
        model: str,
        api_key_env: str = DEFAULT_API_KEY_ENV,
        client: Any | None = None,
    ) -> None:
        super().__init__(model)
        self.api_key_env = api_key_env
        if client is None:
            api_key = os.environ.get(api_key_env)
            if not api_key:
                raise ProviderError(
                    ProviderErrorKind.CONFIGURATION,
                    f"Environment variable {api_key_env} is not set. Add it to .env "
                    "(see .env.example). The mock provider is never used as a fallback.",
                )
            openai = _import_openai()
            # Base URL / organisation are taken from the SDK's standard env vars if set.
            client = openai.OpenAI(api_key=api_key, max_retries=0)
        self._client = client

    def describe(self) -> dict[str, Any]:
        info = super().describe()
        try:
            info["sdk"] = f"openai=={_import_openai().__version__}"
        except ProviderError:
            info["sdk"] = None
        info["api"] = "responses"
        info["api_key_env"] = self.api_key_env  # the variable name only, never the key
        return info

    def build_kwargs(self, request: LLMRequest) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": request.model,
            "input": request.user_prompt,
            "store": False,
        }
        # No system prompt -> no ``instructions`` field at all (an empty string is not sent).
        if request.system_prompt:
            kwargs["instructions"] = request.system_prompt
        # Only send optional parameters that are configured (some models reject them).
        if request.max_output_tokens is not None:
            kwargs["max_output_tokens"] = request.max_output_tokens
        if request.temperature is not None:
            kwargs["temperature"] = request.temperature
        if request.top_p is not None:
            kwargs["top_p"] = request.top_p
        if request.json_mode:
            kwargs["text"] = {"format": {"type": "json_object"}}
        if request.timeout_seconds is not None:
            kwargs["timeout"] = request.timeout_seconds
        return kwargs

    def generate(self, request: LLMRequest) -> LLMResponse:
        try:
            response = self._client.responses.create(**self.build_kwargs(request))
        except ProviderError:
            raise
        except Exception as exc:  # SDK errors are mapped; anything else becomes UNKNOWN
            raise map_openai_error(exc) from exc

        text = getattr(response, "output_text", None) or ""
        usage_obj = getattr(response, "usage", None)
        if usage_obj is not None:
            usage = TokenUsage(
                input_tokens=getattr(usage_obj, "input_tokens", None),
                output_tokens=getattr(usage_obj, "output_tokens", None),
                total_tokens=getattr(usage_obj, "total_tokens", None),
                source=TokenUsageSource.PROVIDER,
            )
        else:
            logger.warning("OpenAI response %s has no usage metadata", getattr(response, "id", None))
            usage = TokenUsage.unknown()

        status = getattr(response, "status", None)
        incomplete = getattr(response, "incomplete_details", None)
        finish_reason = getattr(incomplete, "reason", None) if incomplete else status
        # An empty output is returned (not raised) so that its token usage is still
        # recorded; the runner classifies it as invalid output.
        return LLMResponse(
            text=text,
            usage=usage,
            model=request.model,
            resolved_model=getattr(response, "model", None),
            response_id=getattr(response, "id", None),
            finish_reason=finish_reason,
            metadata={"status": status, "usage_details": _usage_details(usage_obj)},
        )
