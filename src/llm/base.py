"""Provider-independent LLM interface.

The research pipeline only talks to ``LLMProvider``; adding a provider means
writing one subclass that maps its SDK's responses/usage/errors onto
``LLMResponse`` / ``TokenUsage`` / ``ProviderError``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.schemas import TokenUsageSource


@dataclass(frozen=True)
class LLMRequest:
    """Everything a provider needs for one call. ``None`` parameters are not sent."""

    system_prompt: str
    user_prompt: str
    model: str
    temperature: float | None = None
    top_p: float | None = None
    max_output_tokens: int | None = None
    timeout_seconds: float | None = None
    json_mode: bool = False


@dataclass(frozen=True)
class TokenUsage:
    """Token counts. All None (and ``source`` None) when the provider reports nothing."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    source: TokenUsageSource | None = None

    @classmethod
    def unknown(cls) -> "TokenUsage":
        return cls()


@dataclass(frozen=True)
class LLMResponse:
    text: str
    usage: TokenUsage
    model: str                          # model requested
    resolved_model: str | None = None   # model/snapshot the provider reports having used
    response_id: str | None = None
    finish_reason: str | None = None    # e.g. "completed", "max_output_tokens"
    metadata: dict[str, Any] = field(default_factory=dict)


class ProviderErrorKind(str, Enum):
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    CONNECTION = "connection"
    SERVER = "server_error"
    BAD_REQUEST = "bad_request"
    CONTEXT_LENGTH = "context_length_exceeded"
    AUTHENTICATION = "authentication"
    PERMISSION = "permission_denied"
    QUOTA = "insufficient_quota"
    NOT_FOUND = "not_found"
    CONFIGURATION = "configuration"
    EMPTY_RESPONSE = "empty_response"
    UNCLASSIFIED_429 = "unclassified_429"   # HTTP 429 with no billing/quota and no rate-limit evidence
    UNKNOWN = "unknown"


# Transient problems: worth retrying with back-off.
RETRYABLE_KINDS = frozenset(
    {ProviderErrorKind.RATE_LIMIT, ProviderErrorKind.TIMEOUT,
     ProviderErrorKind.CONNECTION, ProviderErrorKind.SERVER}
)
# Set-up problems: every further request would fail the same way, so the run stops.
FATAL_KINDS = frozenset(
    {ProviderErrorKind.AUTHENTICATION, ProviderErrorKind.PERMISSION,
     ProviderErrorKind.QUOTA, ProviderErrorKind.NOT_FOUND, ProviderErrorKind.CONFIGURATION,
     ProviderErrorKind.UNCLASSIFIED_429}   # conservative: an unexplained 429 stops the run (see openai_provider)
)


class ProviderError(Exception):
    """A provider failure, classified so the runner can decide to retry, record or stop."""

    def __init__(
        self,
        kind: ProviderErrorKind,
        message: str,
        *,
        status_code: int | None = None,
        retry_after_seconds: float | None = None,
        diagnostics: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.status_code = status_code
        self.retry_after_seconds = retry_after_seconds
        # Sanitised, allowlisted fields only (status, error code/type, rate-limit headers, request id).
        # Never the raw message, never unrestricted headers. Safe to persist.
        self.diagnostics = diagnostics

    @property
    def retryable(self) -> bool:
        return self.kind in RETRYABLE_KINDS

    @property
    def fatal(self) -> bool:
        return self.kind in FATAL_KINDS

    def __repr__(self) -> str:
        return f"ProviderError({self.kind.value}, {self.message!r}, status={self.status_code})"


class LLMProvider(ABC):
    """Base class for LLM providers."""

    name: str = "base"
    is_mock: bool = False

    def __init__(self, model: str) -> None:
        if not model:
            raise ProviderError(ProviderErrorKind.CONFIGURATION, "A model identifier is required.")
        self.model = model

    @abstractmethod
    def generate(self, request: LLMRequest) -> LLMResponse:
        """Send one request. Must raise ``ProviderError`` (never return fake output) on failure."""

    def describe(self) -> dict[str, Any]:
        """Provider details recorded in the run metadata (SDK version etc.)."""
        return {"provider": self.name, "model": self.model, "is_mock": self.is_mock}
