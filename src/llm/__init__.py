"""LLM provider abstraction.

To add a provider: subclass ``LLMProvider`` (see ``openai_provider.py``) and
register it in ``PROVIDERS``.
"""

from __future__ import annotations

from typing import Any

from src.llm.base import (
    LLMProvider,
    LLMRequest,
    LLMResponse,
    ProviderError,
    ProviderErrorKind,
    TokenUsage,
)
from src.llm.mock_provider import MOCK_MODEL_NAME, MockProvider
from src.llm.openai_provider import OpenAIProvider

PROVIDERS: dict[str, type[LLMProvider]] = {
    "mock": MockProvider,
    "openai": OpenAIProvider,
}


def create_provider(name: str, model: str | None, **kwargs: Any) -> LLMProvider:
    """Instantiate a provider by name. A model is required except for the mock."""
    if name not in PROVIDERS:
        raise ProviderError(
            ProviderErrorKind.CONFIGURATION,
            f"Unknown provider '{name}'. Available: {sorted(PROVIDERS)}",
        )
    if name == "mock":
        return MockProvider(model or MOCK_MODEL_NAME, **kwargs)
    if not model:
        raise ProviderError(
            ProviderErrorKind.CONFIGURATION,
            f"No model configured for provider '{name}'. Set model.model_name in the "
            "config or pass --model.",
        )
    return PROVIDERS[name](model, **kwargs)


__all__ = [
    "LLMProvider", "LLMRequest", "LLMResponse", "ProviderError", "ProviderErrorKind",
    "TokenUsage", "MockProvider", "OpenAIProvider", "PROVIDERS", "create_provider",
]
