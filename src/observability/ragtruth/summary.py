"""Summary-specific runtime-quality signals (article + prompt + summary).

The requested word limit is read from the prompt the application sent
("Summarize the following news within N words"). The paper states that the
limit only controls length and was not a basis for hallucination annotation.
No reference summary and no ROUGE are used.
"""

from __future__ import annotations

import re
from typing import Any

from src.observability.ragtruth.common import content_words, lower_words, ratio, sentences

_LIMIT = re.compile(r"within\s+(\d+)\s+words", re.I)
LEAD_SENTENCES = 3

SUMMARY_KEYS = ("sum_requested_word_limit", "sum_length_to_limit_ratio", "sum_exceeds_word_limit",
                "sum_lead_content_overlap")


def requested_word_limit(prompt: str | None) -> int | None:
    m = _LIMIT.search(prompt or "")
    return int(m.group(1)) if m else None


def summary_signals(article: str | None, prompt: str | None, response: str) -> dict[str, Any]:
    out: dict[str, Any] = dict.fromkeys(SUMMARY_KEYS)
    n = len(lower_words(response))
    limit = requested_word_limit(prompt)
    if limit:
        out["sum_requested_word_limit"] = limit
        out["sum_length_to_limit_ratio"] = n / limit
        out["sum_exceeds_word_limit"] = int(n > limit)
    content = content_words(lower_words(response))
    if article is not None and article.strip() and content:
        lead = set(lower_words(" ".join(sentences(article)[:LEAD_SENTENCES])))
        out["sum_lead_content_overlap"] = ratio(sum(w in lead for w in content), len(content))
    return out
