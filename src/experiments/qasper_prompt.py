"""QASPER QA prompt and response parsing.

Bump ``PROMPT_VERSION`` whenever the system instruction, the user template or
the expected output format changes; the version is stored on every record.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any

PROMPT_VERSION = "qasper-qa-v1"

# Required instruction (verbatim, from the thesis methodology).
SYSTEM_INSTRUCTION = (
    "You are answering a question about a scientific research paper. Use only the "
    "information contained in the supplied paper. If the paper does not contain enough "
    "information to answer the question, explicitly say that the information is not "
    "available. Do not invent facts or supporting evidence."
)

OUTPUT_FORMAT_INSTRUCTIONS = """Respond with a single JSON object and nothing else, using exactly these keys:
{
  "answer": "<a concise answer to the question>",
  "evidence": ["<passage quoted verbatim from the paper that supports the answer>", "..."],
  "answerable": <true if the paper contains enough information to answer, otherwise false>
}
Rules:
- Keep the answer concise (a short phrase or one to two sentences; "Yes"/"No" is fine for yes/no questions).
- Copy evidence passages exactly as they appear in the paper. Do not paraphrase them.
- If the paper does not contain enough information, set "answerable" to false, set "answer" to "The information is not available in the paper.", and set "evidence" to []."""

USER_TEMPLATE = """Paper:
<<<PAPER
{context}
PAPER>>>

Question: {question}

{format_instructions}"""


def build_user_prompt(context: str, question: str) -> str:
    return USER_TEMPLATE.format(
        context=context, question=question, format_instructions=OUTPUT_FORMAT_INSTRUCTIONS
    )


def prompt_sha256(system_prompt: str, user_prompt: str) -> str:
    """Hash of the exact prompt pair sent to the model."""
    h = hashlib.sha256()
    h.update(system_prompt.encode("utf-8"))
    h.update(b"\x00")
    h.update(user_prompt.encode("utf-8"))
    return h.hexdigest()


def template_fingerprint() -> str:
    """Hash of the templates themselves (recorded in run metadata)."""
    return prompt_sha256(SYSTEM_INSTRUCTION, USER_TEMPLATE + OUTPUT_FORMAT_INSTRUCTIONS)


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------
@dataclass
class ParsedResponse:
    """Result of parsing a raw model response. Nothing is filled in by guessing:
    fields the response does not provide stay None / empty."""

    format_valid: bool
    answer: str | None = None
    evidence: list[str] = field(default_factory=list)
    answerable: bool | None = None
    issues: list[str] = field(default_factory=list)


_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def _extract_json_object(text: str) -> tuple[Any, list[str]]:
    """Parse JSON from the response; tolerate code fences or surrounding prose (recorded)."""
    issues: list[str] = []
    candidate = text.strip()
    fence = _FENCE_RE.match(candidate)
    if fence:
        candidate = fence.group(1)
        issues.append("json_in_code_fence")
    try:
        return json.loads(candidate), issues
    except json.JSONDecodeError:
        pass
    start, end = candidate.find("{"), candidate.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(candidate[start : end + 1])
            issues.append("json_with_surrounding_text")
            return obj, issues
        except json.JSONDecodeError:
            pass
    issues.append("not_json")
    return None, issues


def parse_response(text: str | None) -> ParsedResponse:
    """Parse the model output into answer / evidence / answerability claim.

    ``format_valid`` is True only if the response is a JSON object with a string
    ``answer``, a list-of-strings ``evidence`` and a boolean ``answerable``.
    Partially valid responses keep whatever fields are well-formed.
    """
    if text is None or not text.strip():
        return ParsedResponse(format_valid=False, issues=["empty_response"])
    obj, issues = _extract_json_object(text)
    if not isinstance(obj, dict):
        if obj is not None:
            issues.append("json_not_an_object")
        return ParsedResponse(format_valid=False, issues=issues)

    valid = True
    answer = obj.get("answer")
    if isinstance(answer, str):
        answer = answer.strip() or None
    else:
        issues.append("answer_missing_or_not_string")
        answer, valid = None, False

    raw_evidence = obj.get("evidence")
    evidence: list[str] = []
    if isinstance(raw_evidence, list) and all(isinstance(e, str) for e in raw_evidence):
        evidence = [e for e in raw_evidence if e.strip()]
    elif isinstance(raw_evidence, str):
        evidence = [raw_evidence] if raw_evidence.strip() else []
        issues.append("evidence_not_a_list")
        valid = False
    else:
        issues.append("evidence_missing_or_invalid")
        valid = False

    answerable = obj.get("answerable")
    if not isinstance(answerable, bool):
        issues.append("answerable_missing_or_not_bool")
        answerable, valid = None, False

    extra_keys = set(obj) - {"answer", "evidence", "answerable"}
    if extra_keys:
        issues.append("unexpected_keys")
    if answerable is False and evidence:
        issues.append("not_answerable_but_evidence_given")
    if answerable is True and answer is None:
        issues.append("answerable_but_no_answer")
    return ParsedResponse(
        format_valid=valid, answer=answer, evidence=evidence, answerable=answerable, issues=issues
    )
