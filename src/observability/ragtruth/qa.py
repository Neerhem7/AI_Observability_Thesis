"""QA-specific runtime-quality signals (question + passages + answer).

Lexical overlap between question, passages and answer cannot establish that the
answer is correct or supported. The refusal heuristics are transparent string
rules over the response text; they never read RAGTruth's ``quality`` annotation.
"""

from __future__ import annotations

import re
from typing import Any

from src.observability.ragtruth.common import content_words, lower_words, ratio

# The exact fallback string the RAGTruth QA prompt asks for (also checked against the prompt at runtime).
PROMPT_REFUSAL = "unable to answer based on given passages"
# Transparent, fixed refusal / "information not available" phrases (lower-case regex).
REFUSAL_PATTERNS = (
    r"\bunable to answer\b", r"\bcannot answer\b", r"\bcan ?not be answered\b", r"\bcan't answer\b",
    r"\bnot able to answer\b",
    r"\b(?:passages?|context|information|text)\b[^.]{0,60}\b(?:do(?:es)? not|don't|doesn't) "
    r"(?:contain|provide|mention|include|specify|say|answer)",
    r"\bno (?:relevant |specific )?information\b", r"\bnot (?:mentioned|provided|specified) in the passages?\b",
    r"\bi (?:do not|don't) (?:know|have enough information)\b",
)
_REFUSAL_RE = [re.compile(p) for p in REFUSAL_PATTERNS]
_PASSAGE_REF = re.compile(r"\bpassages?\s*\d+\b", re.I)
_PASSAGE_SPLIT = re.compile(r"passage\s*\d+\s*:", re.I)

QA_KEYS = ("qa_question_word_count", "qa_response_question_length_ratio", "qa_question_content_overlap",
           "qa_question_terms_in_context", "qa_refusal_exact", "qa_refusal_phrase",
           "qa_passage_citation_count", "qa_best_passage_content_overlap")


def _norm(s: str) -> str:
    return re.sub(r"[\s.!\"']+$", "", re.sub(r"\s+", " ", s.strip().lower()))


def split_passages(passages: str) -> list[str]:
    parts = [p.strip() for p in _PASSAGE_SPLIT.split(passages)]
    return [p for p in parts if p]


def qa_signals(question: str | None, passages: str | None, prompt: str | None, response: str) -> dict[str, Any]:
    low = lower_words(response)
    content = content_words(low)
    out: dict[str, Any] = dict.fromkeys(QA_KEYS)
    text = _norm(response)
    refusal_target = PROMPT_REFUSAL if (prompt is None or PROMPT_REFUSAL in prompt.lower()) else None
    out["qa_refusal_exact"] = int(refusal_target is not None and text == refusal_target)
    out["qa_refusal_phrase"] = int(any(r.search(response.lower()) for r in _REFUSAL_RE))
    out["qa_passage_citation_count"] = len(_PASSAGE_REF.findall(response))
    if question is not None and question.strip():
        q_low = lower_words(question)
        q_content = set(content_words(q_low))
        out["qa_question_word_count"] = len(q_low)
        out["qa_response_question_length_ratio"] = ratio(len(low), len(q_low))
        out["qa_question_content_overlap"] = ratio(len(q_content & set(content)), len(q_content))
        if passages is not None and passages.strip():
            ctx = set(lower_words(passages))
            out["qa_question_terms_in_context"] = ratio(len([w for w in q_content if w in ctx]), len(q_content))
    if passages is not None and passages.strip() and content:
        best = None
        for p in split_passages(passages):
            pw = set(lower_words(p))
            share = sum(w in pw for w in content) / len(content)
            best = share if best is None else max(best, share)
        out["qa_best_passage_content_overlap"] = best
    return out
