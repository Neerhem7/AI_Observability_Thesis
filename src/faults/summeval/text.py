"""Text helpers for SummEval degradations: sentence spans, normalised tokens, surface form.

Sentence splitting is rule-based and keeps character spans, so every edit
works on exact substrings of the original text, and untouched text stays
byte-identical. A sentence ends at ``.``, ``!`` or ``?`` followed by
whitespace. A full stop after a single letter or a common abbreviation (``mr.``,
``u.s.``, ...) does not end a sentence. This is enough for SummEval's mostly
tokenised, lower-cased summaries and the CNN/DailyMail articles. It is not a
full sentence segmenter.
"""

from __future__ import annotations

import hashlib
import re

_END = re.compile(r"[.!?]+[\"')\]]*(?=\s+\S)")
_ABBREV = {"mr", "mrs", "ms", "dr", "st", "jr", "sr", "u.s", "u.k", "u.n", "no", "vs", "prof", "gen",
           "sen", "rep", "gov", "lt", "col", "sgt", "capt", "inc", "co", "jan", "feb", "aug", "sept",
           "oct", "nov", "dec"}
_TOKEN = re.compile(r"[a-z]+|\d+(?:[.,]\d+)*")
STOPWORDS = frozenset("""a an the and or but of in on at to for from by with as is was are were be been being
has have had do does did will would can could should may might must it its this that these those he she they
we you i his her their our your him them us me who whom which what when where why how not no than then there
here also just only very so too s t into over after before about up down out off again said says""".split())


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) character spans of sentences; ``text[start:end]`` has no outer whitespace."""
    spans, start = [], 0
    for m in _END.finditer(text):
        before = text[start:m.start()].split()
        last = before[-1].lower().rstrip(".") if before else ""
        standalone = m.start() > 0 and text[m.start() - 1].isspace()  # tokenised " ." always ends
        if not standalone and ((len(last) == 1 and last.isalpha()) or last in _ABBREV):
            continue
        end = m.end()
        if text[start:end].strip():
            s = start + (len(text[start:end]) - len(text[start:end].lstrip()))
            spans.append((s, end))
        start = end
    if text[start:].strip():
        s = start + (len(text[start:]) - len(text[start:].lstrip()))
        spans.append((s, len(text.rstrip())))
    return spans


def sentences(text: str) -> list[str]:
    return [text[s:e] for s, e in sentence_spans(text)]


def norm_tokens(text: str) -> list[str]:
    """Lower-cased word and number tokens (punctuation and clitic markers dropped)."""
    return _TOKEN.findall(text.lower())


def word_count(text: str) -> int:
    return len(text.split())


def content_tokens(text: str) -> set[str]:
    return {t for t in norm_tokens(text) if t not in STOPWORDS and not t.isdigit() and len(t) > 2}


def contains_seq(haystack: list[str], needle: list[str]) -> bool:
    n = len(needle)
    if n == 0 or n > len(haystack):
        return False
    first = needle[0]
    return any(haystack[i] == first and haystack[i:i + n] == needle for i in range(len(haystack) - n + 1))


def surface_style(text: str) -> dict[str, bool]:
    letters = [c for c in text if c.isalpha()]
    return {
        "lowercased": bool(letters) and not any(c.isupper() for c in letters),
        "tokenised": bool(re.search(r"\s[.,!?;:](?=\s|$)|\s'(?:s|re|ve|ll|d|m)\b|\sn't\b", text.lower())),
    }


def match_surface(sentence: str, style: dict[str, bool]) -> str:
    """Render ``sentence`` in the target summary's surface style (case, PTB-like spacing),
    so the inserted text is not detectable from its formatting alone."""
    out = sentence.strip()
    if style.get("tokenised"):
        out = re.sub(r"(\w)'(s|re|ve|ll|d|m)\b", r"\1 '\2", out, flags=re.I)
        out = re.sub(r"(\w)n't\b", r"\1 n't", out, flags=re.I)
        out = re.sub(r"\s*([.,!?;:])(?=\s|$)", r" \1", out)
        out = re.sub(r"\s+", " ", out).strip()
    if style.get("lowercased"):
        out = out.lower()
    return out


def join_at(text: str, pos: int, insert: str) -> str:
    """Insert ``insert`` as its own sentence at character ``pos`` (a sentence boundary),
    with single spaces at the joins and no other change to ``text``."""
    left, right = text[:pos].rstrip(), text[pos:].lstrip()
    parts = [p for p in (left, insert, right) if p]
    return " ".join(parts)


def remove_span(text: str, start: int, end: int) -> str:
    left, right = text[:start].rstrip(), text[end:].lstrip()
    return (left + " " + right).strip() if left and right else (left or right).strip()
