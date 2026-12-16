"""Task-independent runtime-quality signals (response text + context text only).

Tokenisation reuses the documented SummEval tokeniser (``src.observability.summeval.signals``:
word tokens, sentence splitter, n-grams, syllables, stopwords), imported read-only.
RAGTruth responses contain line breaks and bullet lists, so text is first split
into non-empty lines and sentences are split within each line.

All signals are lexical/structural PROXIES. Overlap with the context does not
establish that a statement is supported, and novelty does not establish that it
is unsupported (paraphrase is novel; copied text can still mislead).
"""

from __future__ import annotations

import math
import re
from functools import lru_cache
from typing import Any

from src.observability.summeval.signals import (
    STOPWORDS,
    longest_repeated_phrase,
    ngrams,
    sentences as _sentences_in_line,
    syllables,
    words,
)

NEAR_EMPTY_MAX_WORDS = 3
READABILITY_MIN_WORDS = 5
DUPLICATE_NGRAM_N = 3

_NUMERIC_TOKEN = re.compile(r"^\d+(?:[.,]\d+)*$")
_NUMBER = re.compile(r"(?<![A-Za-z0-9])\d+(?:[.,]\d+)*")
_PUNCT_CHARS = set("""!"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~""")
_PUNCT_RUN = re.compile(r"[.,;:!?](?:\s*[.,;:!?])+")
_TERMINAL = re.compile(r"[.!?][\"'`)\]\s]*$")
_LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_PARA_SPLIT = re.compile(r"\n\s*\n")


def ratio(num: float, den: float) -> float | None:
    return None if not den else num / den


def finite(d: dict[str, Any]) -> dict[str, Any]:
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in d.items()}


def lower_words(text: str) -> list[str]:
    return [w.lower() for w in words(text)]


def is_number(tok: str) -> bool:
    return bool(_NUMERIC_TOKEN.match(tok))


def content_words(low: list[str]) -> list[str]:
    return [w for w in low if w not in STOPWORDS and not is_number(w)]


def canonical_number(s: str) -> str:
    """'1,200' -> '1200'; '3.0' -> '3'; '07' -> '7'; '2.50' -> '2.5'."""
    s = s.replace(",", "")
    if re.fullmatch(r"\d+", s):
        return str(int(s))
    if re.fullmatch(r"\d+\.\d+", s):
        a, b = s.split(".")
        b = b.rstrip("0")
        return str(int(a)) + ("." + b if b else "")
    return s


def numbers(text: str) -> list[str]:
    """Canonical numbers appearing in ``text`` (digit runs with . or , separators)."""
    return [canonical_number(m.group()) for m in _NUMBER.finditer(text)]


def sentences(text: str) -> list[str]:
    """Sentences, after splitting the text into non-empty lines (lists, paragraphs)."""
    out: list[str] = []
    for line in text.splitlines():
        if line.strip():
            out.extend(_sentences_in_line(line))
    return out


def _norm_sentence(s: str) -> str:
    return " ".join(lower_words(s))


# ---------------------------------------------------------------------------
def structure(text: str, toks: list[str], sents: list[str]) -> dict[str, Any]:
    lens = [len(words(s)) for s in sents if words(s)]
    alpha = [w for w in toks if any(c.isalpha() for c in w)]
    mean = (sum(lens) / len(lens)) if lens else None
    return {
        "char_count": len(text),
        "word_count": len(toks),
        "sentence_count": len(lens),
        "paragraph_count": sum(1 for p in _PARA_SPLIT.split(text) if p.strip()),
        "list_item_count": sum(1 for line in text.splitlines() if _LIST_ITEM.match(line)),
        "mean_sentence_words": mean,
        "max_sentence_words": max(lens) if lens else None,
        "sentence_words_std": (math.sqrt(sum((x - mean) ** 2 for x in lens) / len(lens)) if len(lens) >= 2 else None),
        "mean_word_chars": (sum(len(re.sub(r"[^A-Za-z]", "", w)) for w in alpha) / len(alpha)) if alpha else None,
        "is_empty": int(not text.strip()),
        "is_near_empty": int(len(toks) <= NEAR_EMPTY_MAX_WORDS),
    }


def repetition(low: list[str], sents: list[str]) -> dict[str, Any]:
    norm = [s for s in (_norm_sentence(x) for x in sents) if s]
    seen, rep = set(), 0
    for s in norm:
        rep += s in seen
        seen.add(s)
    grams = ngrams(low, DUPLICATE_NGRAM_N)
    content = content_words(low)
    return {
        "repeated_sentence_count": rep,
        "repeated_sentence_ratio": ratio(rep, len(norm)),
        "duplicate_trigram_ratio": ratio(len(grams) - len(set(grams)), len(grams)),
        "repeated_content_word_ratio": ratio(len(content) - len(set(content)), len(content)),
        "longest_repeated_phrase_words": longest_repeated_phrase(low),
    }


def linguistic(text: str, toks: list[str], n_sent: int) -> dict[str, Any]:
    non_space = [c for c in text if not c.isspace()]
    letters = [c for c in text if c.isalpha()]
    stripped = text.strip()
    opens, closes = text.count("(") + text.count("["), text.count(")") + text.count("]")
    out = {
        "punctuation_density": ratio(sum(c in _PUNCT_CHARS for c in non_space), len(non_space)),
        "uppercase_ratio": ratio(sum(c.isupper() for c in letters), len(letters)),
        "numeric_token_count": sum(is_number(w) for w in toks),
        "numeric_token_ratio": ratio(sum(is_number(w) for w in toks), len(toks)),
        "unusual_punctuation_runs": sum(1 for m in _PUNCT_RUN.finditer(text)
                                        if not re.fullmatch(r"\.{3}", re.sub(r"\s", "", m.group()))),
        "unbalanced_brackets": abs(opens - closes),
        "ends_with_terminal_punctuation": int(bool(_TERMINAL.search(stripped))) if stripped else None,
    }
    n = len(toks)
    if n < READABILITY_MIN_WORDS or n_sent == 0:
        out.update(flesch_reading_ease=None, flesch_kincaid_grade=None, automated_readability_index=None)
    else:
        syl = sum(syllables(w) for w in toks)
        chars = sum(len(re.sub(r"[^A-Za-z0-9]", "", w)) for w in toks)
        wps, spw = n / n_sent, syl / n
        out.update(flesch_reading_ease=206.835 - 1.015 * wps - 84.6 * spw,
                   flesch_kincaid_grade=0.39 * wps + 11.8 * spw - 15.59,
                   automated_readability_index=4.71 * (chars / n) + 0.5 * wps - 21.43)
    return out


CONTEXT_KEYS = ("context_word_count", "context_unigram_overlap", "context_bigram_overlap",
                "novel_content_word_ratio", "novel_bigram_ratio", "novel_number_ratio",
                "context_content_coverage", "response_context_length_ratio")


@lru_cache(maxsize=8192)
def context_profile(context: str) -> tuple[int, frozenset, frozenset, frozenset, frozenset]:
    """Tokenised view of a context (pure; cached because each source has 6 responses)."""
    ctx = lower_words(context)
    return (len(ctx), frozenset(ctx), frozenset(ngrams(ctx, 2)), frozenset(content_words(ctx)),
            frozenset(numbers(context)))


def context_relation(text: str, low: list[str], context: str | None) -> dict[str, Any]:
    """Lexical relation between response and context. All null when the context is missing/empty."""
    if context is None or not context.strip():
        return dict.fromkeys(CONTEXT_KEYS)
    n_ctx, uni, bi_set, ctx_content, ctx_nums = context_profile(context)
    if not n_ctx:
        return dict.fromkeys(CONTEXT_KEYS)
    bi = ngrams(low, 2)
    content = content_words(low)
    nums = numbers(text)
    return {
        "context_word_count": n_ctx,
        "context_unigram_overlap": ratio(sum(w in uni for w in low), len(low)),
        "context_bigram_overlap": ratio(sum(g in bi_set for g in bi), len(bi)),
        "novel_content_word_ratio": ratio(sum(w not in uni for w in content), len(content)),
        "novel_bigram_ratio": ratio(sum(g not in bi_set for g in bi), len(bi)),
        "novel_number_ratio": ratio(sum(n not in ctx_nums for n in nums), len(nums)),
        "context_content_coverage": ratio(len(set(content) & ctx_content), len(ctx_content)),
        "response_context_length_ratio": len(low) / n_ctx,
    }


def common_signals(response: str, context: str | None) -> dict[str, Any]:
    text = response or ""
    toks = words(text)
    low = [w.lower() for w in toks]
    sents = sentences(text)
    out: dict[str, Any] = {}
    out.update(structure(text, toks, sents))
    out.update(repetition(low, sents))
    out.update(linguistic(text, toks, out["sentence_count"]))
    out.update(context_relation(text, low, context))
    return finite(out)
