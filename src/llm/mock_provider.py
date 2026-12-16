"""Deterministic mock provider for tests and pipeline dry runs.

* Never used implicitly: it must be selected explicitly (``--provider mock``),
  and its runs are written to a separate ``mock`` results folder with
  ``is_mock: true`` on every record.
* Its output is a fixed, clearly labelled placeholder ("[MOCK] ..."), not an
  answer to the question. It exists to exercise parsing, signals and I/O.
* It reports **no token usage** (a mock has no real tokens), so token counts
  and cost stay null, which also exercises missing-usage handling.
* Behaviour is chosen deterministically from a hash of the prompt, so the
  same input always gives the same output: mostly well-formed answers, some
  "not available" claims, and some malformed (non-JSON) responses.
* For tests, ``script`` can supply an exact sequence of responses/errors.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from typing import Iterable

from src.llm.base import LLMProvider, LLMRequest, LLMResponse, ProviderError, TokenUsage

MOCK_MODEL_NAME = "mock-qa-v1"
MOCK_ANSWER = "[MOCK] Placeholder answer; no language model was called."
MOCK_EVIDENCE = "[MOCK] Placeholder evidence; not taken from the paper."
MOCK_NOT_AVAILABLE = "[MOCK] The information is not available in the paper."


class MockProvider(LLMProvider):
    name = "mock"
    is_mock = True

    def __init__(
        self,
        model: str = MOCK_MODEL_NAME,
        script: Iterable[str | LLMResponse | ProviderError] | None = None,
    ) -> None:
        super().__init__(model)
        self._script = deque(script) if script is not None else None
        self.calls: list[LLMRequest] = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        if self._script is not None:
            if not self._script:
                raise RuntimeError("MockProvider script exhausted")
            item = self._script.popleft()
            if isinstance(item, ProviderError):
                raise item
            if isinstance(item, LLMResponse):
                return item
            return self._response(item)
        return self._response(self.default_output(request))

    def default_output(self, request: LLMRequest) -> str:
        bucket = int(hashlib.sha256(request.user_prompt.encode("utf-8")).hexdigest(), 16) % 20
        if bucket < 13:   # 65%: well-formed answer with (placeholder) evidence
            return json.dumps({"answer": MOCK_ANSWER, "evidence": [MOCK_EVIDENCE], "answerable": True})
        if bucket < 17:   # 20%: explicit "not available" claim
            return json.dumps({"answer": MOCK_NOT_AVAILABLE, "evidence": [], "answerable": False})
        return "[MOCK] malformed response that is not JSON"  # 15%: invalid format

    def _response(self, text: str) -> LLMResponse:
        return LLMResponse(
            text=text,
            usage=TokenUsage.unknown(),  # no real tokens; counts stay null
            model=self.model,
            resolved_model=self.model,
            finish_reason="completed",
        )
