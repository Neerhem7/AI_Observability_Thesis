"""The clean runtime input object: the ONLY thing the signal extractor receives.

``RuntimeInput`` holds what a RAG application observes when it answers a request:
the task type, the prompt it sent, the question (QA), the retrieved context or
source text, the structured source data (Data2txt) and the generated response.
It is built from a 7A *source* record (prompt + source_info) and the response
*text*. The annotated response record (labels, spans, quality, derived labels)
is never passed in, so annotations cannot influence any signal.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass
from typing import Any

TASKS = ("QA", "Summary", "Data2txt")
RUNTIME_INPUT_FIELDS = ("task_type", "prompt", "question", "context_text", "structured_data", "response")

_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")


class RuntimeInputError(ValueError):
    """A source record cannot be turned into a runtime input."""


@dataclass(frozen=True)
class RuntimeInput:
    task_type: str
    prompt: str | None
    question: str | None            # QA only
    context_text: str | None        # QA passages, Summary article, Data2txt flattened structured data
    structured_data: Any            # Data2txt only (a deep copy; the extractor cannot mutate the source)
    response: str


def split_key(key: str) -> str:
    """'RestaurantsTakeOut' -> 'Restaurants Take Out'; 'review_text' -> 'review text'."""
    return _CAMEL.sub(" ", key).replace("_", " ")


def flatten_structured(data: Any) -> str:
    """Deterministic text rendering of a structured source for lexical comparison.

    Contains every key (camel case split, so 'OutdoorSeating' -> 'Outdoor Seating')
    and every string/number value, in source order, one item per line. JSON
    true/false/null carry no words and are skipped; nothing is inferred from them.
    """
    out: list[str] = []

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                out.append(split_key(str(k)))
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, bool) or x is None:
            return
        elif isinstance(x, (int, float)):
            out.append(json.dumps(x))
        else:
            out.append(str(x))

    walk(data)
    return "\n".join(out)


def build_runtime_input(source: dict[str, Any], response_text: str | None) -> RuntimeInput:
    """Runtime input from a 7A source record (dict) and the response text.

    Raises ``RuntimeInputError`` for an unknown task or a source_info shape that
    does not match its task (7A already validated shapes; this is defensive).
    """
    task = source.get("task_type")
    info = source.get("source_info")
    prompt = source.get("prompt") if isinstance(source.get("prompt"), str) else None
    resp = response_text if isinstance(response_text, str) else ""
    if task == "QA":
        if not isinstance(info, dict):
            raise RuntimeInputError("QA source_info must be an object")
        q, p = info.get("question"), info.get("passages")
        return RuntimeInput("QA", prompt, q if isinstance(q, str) else None,
                            p if isinstance(p, str) else None, None, resp)
    if task == "Summary":
        return RuntimeInput("Summary", prompt, None, info if isinstance(info, str) else None, None, resp)
    if task == "Data2txt":
        if info is not None and not isinstance(info, dict):
            raise RuntimeInputError("Data2txt source_info must be an object")
        data = copy.deepcopy(info) if info is not None else None
        return RuntimeInput("Data2txt", prompt, None, flatten_structured(data) if data is not None else None,
                            data, resp)
    raise RuntimeInputError(f"unknown task_type {task!r}")
