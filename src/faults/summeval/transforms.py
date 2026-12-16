"""SummEval controlled degradations A-E. Each function takes the original summary
STRING (immutable) plus context and returns ``Injected`` or ``Excluded``.

A. information_omission  - remove one sentence (seeded choice among content sentences)
B. contradiction         - change a source-supported fact so that it disagrees with the
                           article, then verify this lexically against the article
C. irrelevant_insertion  - insert a sentence from another article of the same split
D. repetition            - duplicate one sentence right after itself
E. truncation            - keep the first ``keep_fraction`` of the whitespace tokens

All randomness comes from the per-case ``random.Random`` passed in. Truncation
uses no randomness.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Any

from src.faults.common import Excluded, Injected
from src.faults.summeval.text import (
    STOPWORDS,
    contains_seq,
    content_tokens,
    join_at,
    match_surface,
    norm_tokens,
    remove_span,
    sentence_spans,
    sentences,
    surface_style,
    word_count,
)

MIN_WORDS_OUT = 5          # every modified summary keeps at least this many words
MIN_SENTENCE_WORDS = 3     # a "meaningful" sentence / information unit


@dataclass(frozen=True)
class DegradationSettings:
    min_words_out: int = MIN_WORDS_OUT
    min_sentence_words: int = MIN_SENTENCE_WORDS
    truncation_keep_fraction: float = 0.5
    truncation_min_removed_words: int = 3
    irrelevant_max_overlap: float = 0.05     # max Jaccard of content words, donor sentence vs target article
    irrelevant_min_words: int = 8
    irrelevant_max_words: int = 40
    irrelevant_position: str = "random_boundary"   # random_boundary | end
    contradiction_methods: tuple[str, ...] = ("number_substitution", "negation_insertion")
    negation_support_window: int = 2         # tokens each side of the auxiliary that must match the article

    def __post_init__(self) -> None:
        if not 0 < self.truncation_keep_fraction < 1:
            raise ValueError("truncation_keep_fraction must be in (0, 1)")
        if self.irrelevant_position not in ("random_boundary", "end"):
            raise ValueError("irrelevant_position must be random_boundary or end")


def _closed(sentence: str) -> bool:
    return bool(re.search(r"[.!?][\"')\]]*$", sentence.strip()))


def _too_short(text: str, s: DegradationSettings) -> bool:
    return word_count(text) < s.min_words_out


# ---------------------------------------------------------------------------
# A. Information omission
# ---------------------------------------------------------------------------
def information_omission(summary: str, rng: random.Random, s: DegradationSettings) -> Injected | Excluded:
    spans = sentence_spans(summary)
    if len(spans) < 2:
        return Excluded("single_sentence_summary", {"n_sentences": len(spans)})
    candidates = [i for i, (a, b) in enumerate(spans) if word_count(summary[a:b]) >= s.min_sentence_words]
    if not candidates:
        return Excluded("no_meaningful_sentence_to_remove")
    i = rng.choice(candidates)
    a, b = spans[i]
    modified = remove_span(summary, a, b)
    if _too_short(modified, s) or not any(word_count(x) >= s.min_sentence_words for x in sentences(modified)):
        return Excluded("remaining_summary_too_short", {"candidate_index": i})
    removed = summary[a:b]
    return Injected(modified, [], {
        "method": "sentence_removal", "removed_text": removed, "removed_sentence_index": i,
        "n_sentences_original": len(spans), "removed_char_span": [a, b],
        "removed_words": word_count(removed),
    })


# ---------------------------------------------------------------------------
# B. Contradiction (source-anchored, lexically verified)
# ---------------------------------------------------------------------------
_NUM = re.compile(r"(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(?![\w])")
_NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
_AUX = re.compile(r"(?<!\S)(is|was|are|were|has|have|had|will|can|could|would|did|does)(?=\s)", re.I)
_NEG = {"not", "n't", "never", "no", "nothing", "none", "nobody", "neither", "nor", "cannot"}


def _canon_number(tok: str) -> str | None:
    t = tok.replace(",", "")
    if t in _NUMBER_WORDS:
        return _NUMBER_WORDS[t]
    try:
        v = float(t)
    except ValueError:
        return None
    return str(int(v)) if v.is_integer() else repr(v)


def _source_numbers(source_tokens: list[str]) -> set[str]:
    return {c for c in (_canon_number(t) for t in source_tokens) if c is not None}


def _canon_seq(tokens: list[str]) -> list[str]:
    return [_canon_number(t) or t if (t[0].isdigit() or t in _NUMBER_WORDS) else t for t in tokens]


def _replacement_values(raw: str, frac: str | None, rng: random.Random, forbidden: set[str]) -> list[tuple[str, str]]:
    """Formatted candidate values (and canonical forms) different from the original and
    absent from the article."""
    n = int(raw.replace(",", ""))
    if frac:
        d = len(frac) - 1
        step = 10 ** -d
        base = float(raw.replace(",", "") + frac)
        vals = [round(base + k * step, d) for k in (1, 2, 3, -1, -2, 5, 10)]
        vals = [v for v in vals if v > 0]
        # Canonical form via the same function used for the article (so "2.0" -> "2").
        fmt = [(f"{v:.{d}f}", _canon_number(f"{v:.{d}f}")) for v in vals]
    else:
        ints = {n + 1, n + 2, n + 3, n - 1, n - 2, n * 2, n + 10}
        if 1900 <= n <= 2100:  # a year: move by a few years
            ints = {n + 1, n - 1, n + 2, n - 2, n + 3}
        ints = sorted(i for i in ints if i >= 0 and i != n)
        comma = "," in raw
        fmt = [(f"{i:,}" if comma else str(i), str(i)) for i in ints]
    rng.shuffle(fmt)
    orig = _canon_number(raw + (frac or ""))
    return [(f, c) for f, c in fmt if c is not None and c != orig and c not in forbidden]


def _number_candidates(summary: str, src_tokens: list[str], src_numbers: set[str]) -> list[dict[str, Any]]:
    """Numbers in the summary that the article supports in the same local context."""
    canon_src = _canon_seq(src_tokens)
    out = []
    for m in _NUM.finditer(summary):
        raw, frac = m.group(1), m.group(2)
        canon = _canon_number(raw + (frac or ""))
        if canon is None or canon not in src_numbers:
            continue
        # Anchor words must be directly adjacent (only spaces/hyphen in between), never
        # across punctuation or a sentence boundary.
        lm = re.search(r"([A-Za-z]+)[ \t-]*$", summary[:m.start()])
        rm = re.match(r"[ \t-]*([A-Za-z]+)", summary[m.end():])
        left = [lm.group(1).lower()] if lm else []
        right = [rm.group(1).lower()] if rm else []
        anchors = []
        if left and left[0] not in STOPWORDS and not left[0][0].isdigit():
            anchors.append(("left", [left[0], canon]))
        if right and right[0] not in STOPWORDS and not right[0][0].isdigit():
            anchors.append(("right", [canon, right[0]]))
        supported = [(side, seq) for side, seq in anchors if contains_seq(canon_src, seq)]
        if supported:
            out.append({"start": m.start(), "end": m.end(), "raw": m.group(0), "int_part": raw, "frac": frac,
                        "canon": canon, "anchors": supported})
    return out


def _negation_candidates(summary: str, src_tokens: list[str], w: int) -> list[dict[str, Any]]:
    out = []
    for m in _AUX.finditer(summary):
        left = norm_tokens(summary[:m.start()])[-w:]
        right = norm_tokens(summary[m.end():])[:w]
        if len(left) < w or len(right) < w or right[0] in _NEG or left[-1] in _NEG:
            continue
        aux = m.group(1).lower()
        support = left + [aux] + right
        negated = left + [aux, "not"] + right
        if contains_seq(src_tokens, support) and not contains_seq(src_tokens, negated) \
                and not contains_seq(src_tokens, [aux, "not", right[0]]) \
                and not contains_seq(src_tokens, [aux + "n", "t", right[0]]) \
                and not contains_seq(src_tokens, [aux, "t", right[0]]):
            out.append({"start": m.start(), "end": m.end(), "aux": m.group(1), "support_ngram": support,
                        "negated_ngram": negated})
    return out


def contradiction(summary: str, source: str | None, rng: random.Random, s: DegradationSettings) -> Injected | Excluded:
    if not source:
        return Excluded("source_article_missing")
    src_tokens = norm_tokens(source)
    src_numbers = _source_numbers(src_tokens)
    tried: dict[str, str] = {}
    for method in s.contradiction_methods:
        if method == "number_substitution":
            cands = _number_candidates(summary, src_tokens, src_numbers)
            if not cands:
                tried[method] = "no source-supported number in the summary"
                continue
            rng.shuffle(cands)
            for c in cands:
                values = _replacement_values(c["int_part"], c["frac"], rng, src_numbers)
                if not values:
                    continue
                new_fmt, new_canon = values[0]
                modified = summary[:c["start"]] + new_fmt + summary[c["end"]:]
                side, seq = c["anchors"][0]
                new_seq = [seq[0], new_canon] if side == "left" else [new_canon, seq[1]]
                verification = {
                    "check": "lexical, source-anchored",
                    "original_value_in_article": c["canon"] in src_numbers,
                    "anchor_ngram": seq, "anchor_ngram_in_article": contains_seq(_canon_seq(src_tokens), seq),
                    "new_value_in_article": new_canon in src_numbers,
                    "modified_anchor_ngram_in_article": contains_seq(_canon_seq(src_tokens), new_seq),
                }
                verification["verified_inconsistent"] = (
                    verification["original_value_in_article"] and verification["anchor_ngram_in_article"]
                    and not verification["new_value_in_article"]
                    and not verification["modified_anchor_ngram_in_article"])
                if not verification["verified_inconsistent"]:
                    continue
                return Injected(modified, [new_fmt], {
                    "method": "number_substitution", "original_text": c["raw"], "new_text": new_fmt,
                    "char_span": [c["start"], c["end"]], "anchor_side": side, "verification": verification,
                    "removed": [c["raw"]],
                })
            tried[method] = "no verifiable replacement value"
        elif method == "negation_insertion":
            cands = _negation_candidates(summary, src_tokens, s.negation_support_window)
            if not cands:
                tried[method] = "no auxiliary verb inside a phrase copied from the article"
                continue
            c = rng.choice(cands)
            modified = summary[:c["end"]] + " not" + summary[c["end"]:]
            mod_tokens = norm_tokens(modified)
            verification = {
                "check": "lexical, source-anchored",
                "support_ngram": c["support_ngram"],
                "support_ngram_in_article": contains_seq(src_tokens, c["support_ngram"]),
                "negated_ngram": c["negated_ngram"],
                "negated_ngram_in_article": contains_seq(src_tokens, c["negated_ngram"]),
                "negated_ngram_in_modified": contains_seq(mod_tokens, c["negated_ngram"]),
            }
            verification["verified_inconsistent"] = (
                verification["support_ngram_in_article"] and not verification["negated_ngram_in_article"]
                and verification["negated_ngram_in_modified"])
            if not verification["verified_inconsistent"]:
                tried[method] = "verification failed"
                continue
            return Injected(modified, ["not"], {
                "method": "negation_insertion", "auxiliary": c["aux"], "insert_after_char": c["end"],
                "verification": verification, "removed": [],
            })
        else:
            raise ValueError(f"Unknown contradiction method {method!r}")
    return Excluded("no_verifiable_contradiction", {"tried": tried})


# ---------------------------------------------------------------------------
# C. Irrelevant information insertion
# ---------------------------------------------------------------------------
def donor_sentences(article: str, s: DegradationSettings) -> list[str]:
    # Complete sentences only: start with a letter/digit (not mid-quotation) and end with punctuation.
    return [x for x in sentences(article)
            if s.irrelevant_min_words <= word_count(x) <= s.irrelevant_max_words
            and re.match(r"[A-Za-z0-9]", x) and _closed(x) and '"' not in x and "'" not in x[:1]]


def irrelevant_insertion(
    summary: str, target_article: str | None, donors: list[tuple[str, str]], rng: random.Random,
    s: DegradationSettings,
) -> Injected | Excluded:
    """``donors``: (document_id, article) of OTHER documents in the same split, in a fixed order."""
    if not target_article:
        return Excluded("source_article_missing")
    if not donors:
        return Excluded("no_donor_document_in_split")
    target_words = content_tokens(target_article)
    order = list(range(len(donors)))
    rng.shuffle(order)
    rejected = 0
    for k in order:
        doc_id, art = donors[k]
        cands = donor_sentences(art, s)
        rng.shuffle(cands)
        for sent in cands:
            cw = content_tokens(sent)
            if not cw:
                continue
            overlap = len(cw & target_words) / len(cw | target_words)
            if overlap > s.irrelevant_max_overlap:
                rejected += 1
                continue
            style = surface_style(summary)
            inserted = match_surface(sent, style)
            spans = sentence_spans(summary)
            # Insert after a sentence that ends with punctuation (a clean boundary), or at the end.
            closed = [k + 1 for k, (a, b) in enumerate(spans) if _closed(summary[a:b])]
            if s.irrelevant_position == "end" or not closed:
                pos_index = len(spans)
            else:
                pos_index = rng.choice(closed)
            pos = spans[pos_index - 1][1] if pos_index > 0 else 0
            modified = join_at(summary, pos, inserted)
            return Injected(modified, [inserted], {
                "method": "foreign_sentence_insertion", "donor_document_id": doc_id,
                "donor_sentence_original": sent, "inserted_text": inserted,
                "surface_adaptation": style, "insert_after_sentence": pos_index,
                "content_word_jaccard_with_target_article": round(overlap, 4),
                "rejected_overlapping_sentences": rejected, "removed": [],
            })
    return Excluded("no_unrelated_donor_sentence", {"rejected": rejected})


# ---------------------------------------------------------------------------
# D. Repetition
# ---------------------------------------------------------------------------
def repetition(summary: str, rng: random.Random, s: DegradationSettings) -> Injected | Excluded:
    spans = sentence_spans(summary)
    cands = [i for i, (a, b) in enumerate(spans) if word_count(summary[a:b]) >= s.min_sentence_words]
    if not cands:
        return Excluded("no_meaningful_sentence_to_repeat")
    closed = [i for i in cands if _closed(summary[spans[i][0]:spans[i][1]])]
    cands = closed or cands  # prefer complete sentences so the copy reads as a repeated sentence
    i = rng.choice(cands)
    a, b = spans[i]
    dup = summary[a:b]
    modified = join_at(summary, b, dup)
    return Injected(modified, [dup], {
        "method": "sentence_duplication", "duplicated_text": dup, "sentence_index": i,
        "inserted_after_char": b, "n_sentences_original": len(spans), "removed": [],
    })


# ---------------------------------------------------------------------------
# E. Truncation
# ---------------------------------------------------------------------------
def truncation(summary: str, s: DegradationSettings) -> Injected | Excluded:
    words = list(re.finditer(r"\S+", summary))
    n = len(words)
    keep = math.ceil(n * s.truncation_keep_fraction)
    if keep < s.min_words_out:
        return Excluded("summary_too_short_to_truncate", {"words": n, "would_keep": keep})
    if n - keep < s.truncation_min_removed_words:
        return Excluded("too_little_text_removed", {"words": n, "would_keep": keep})
    cut = words[keep - 1].end()
    modified = summary[:cut]
    removed = summary[cut:].strip()
    return Injected(modified, [], {
        "method": "keep_leading_fraction", "keep_fraction": s.truncation_keep_fraction,
        "original_words": n, "modified_words": keep, "truncation_word_index": keep,
        "truncation_char_position": cut, "original_chars": len(summary), "modified_chars": len(modified),
        "removed_text": removed, "removed": [removed],
    })


def reverify_contradiction(original: str, modified: str, article: str, meta: dict[str, Any]) -> dict[str, Any]:
    """Recompute the contradiction check from scratch (used by the integrity audit).

    Uses only the original/modified text, the article and the recorded edit; it does
    not trust the stored ``verification`` flags.
    """
    src_tokens = norm_tokens(article)
    src_numbers = _source_numbers(src_tokens)
    method = meta.get("method")
    out: dict[str, Any] = {"method": method}
    if method == "number_substitution":
        a, b = meta["char_span"]
        old_c = _canon_number(meta["original_text"])
        new_c = _canon_number(meta["new_text"])
        side, seq = meta["anchor_side"], meta["verification"]["anchor_ngram"]
        new_seq = [seq[0], new_c] if side == "left" else [new_c, seq[1]]
        canon_src = _canon_seq(src_tokens)
        out.update({
            "edit_reproduces_modified": original[a:b] == meta["original_text"]
            and original[:a] + meta["new_text"] + original[b:] == modified,
            "original_value_in_article": old_c in src_numbers,
            "anchor_ngram_in_article": contains_seq(canon_src, seq),
            "anchor_contains_original_value": old_c in seq,
            "new_value_differs": new_c != old_c,
            "new_value_absent_from_article": new_c not in src_numbers,
            "modified_anchor_absent_from_article": not contains_seq(canon_src, new_seq),
        })
    elif method == "negation_insertion":
        p = meta["insert_after_char"]
        v = meta["verification"]
        out.update({
            "edit_reproduces_modified": original[:p] + " not" + original[p:] == modified,
            "support_ngram_in_article": contains_seq(src_tokens, v["support_ngram"]),
            "support_ngram_in_original": contains_seq(norm_tokens(original), v["support_ngram"]),
            "negated_ngram_absent_from_article": not contains_seq(src_tokens, v["negated_ngram"]),
            "negated_ngram_in_modified": contains_seq(norm_tokens(modified), v["negated_ngram"]),
        })
    else:
        out["unknown_method"] = True
        out["ok"] = False
        return out
    out["ok"] = all(v for k, v in out.items() if k != "method")
    return out
