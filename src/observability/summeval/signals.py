"""Runtime quality signals for a summary (Milestone 6D).

``compute_signals(summary, source)`` is the ONLY entry point. It receives the
summary text and the source article, which a summarisation application has at
runtime anyway, and nothing else: no ids, no labels, no references, no human
ratings, no transformation metadata. So the same text with the same article
always gives the same values, whatever case it belongs to.

The module is standard-library only and does not import the fault-injection
or evaluation packages. The text processing is written independently of the
SummEval degradation code (``src/faults/summeval``).

Language assumption: English (SummEval = CNN/DailyMail news). Syllable
counting and the stopword list are English heuristics.

Tokenisation (deterministic, documented):
* Many SummEval summaries are PTB-tokenised ("team 's", "do n't", " . ").
  Before word tokenisation, clitics are re-attached ("team's", "don't"), so
  tokenised and untokenised text of the same words gives the same word count.
* Word tokens: ``[A-Za-z0-9]+`` runs, joined across an inner apostrophe,
  period, comma or hyphen ("don't", "u.s", "1,200", "2.5", "semi-final").
  Comparisons with the source use lower-cased tokens.
* Sentences: split after ``.``, ``!`` or ``?`` (plus closing quotes/brackets)
  that are followed by whitespace. A full stop after a single letter or a
  common abbreviation does not end a sentence, unless it stands alone
  (" . ", as in tokenised text).

Lexical overlap with the source does NOT establish factual correctness or
entailment, and readability formulas are not quality judgements. All of these
signals are proxies.
"""

from __future__ import annotations

import math
import re
from typing import Any

SIGNALS_VERSION = "summeval-runtime-quality-v1"

# Settings that change values (recorded in the feature metadata).
NEAR_EMPTY_MAX_WORDS = 3          # is_near_empty: at most this many word tokens
READABILITY_MIN_WORDS = 5         # readability formulas are null below this many words
DUPLICATE_NGRAM_N = 3
SENTENCE_START_TOKENS = 3

_CLITIC = re.compile(r"\s+('s|'re|'ve|'ll|'d|'m|n't)\b", re.I)
_WORD = re.compile(r"[A-Za-z0-9]+(?:['’.,\-][A-Za-z0-9]+)*")
_END = re.compile(r"[.!?]+[\"'`)\]]*(?=\s+\S)")
_ABBREV = {"mr", "mrs", "ms", "dr", "st", "jr", "sr", "u.s", "u.k", "u.n", "vs", "prof", "gen", "sen",
           "rep", "gov", "lt", "col", "sgt", "capt", "inc", "co", "no", "jan", "feb", "aug", "sept", "oct",
           "nov", "dec"}
_PUNCT_CHARS = set("""!"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~""")
_TERMINAL = re.compile(r"[.!?][\"'`)\]\s]*$")
# Two or more clause/sentence punctuation marks in a row (whitespace allowed between),
# except a plain ellipsis "...".
_PUNCT_RUN = re.compile(r"[.,;:!?](?:\s*[.,;:!?])+")
_NUMERIC = re.compile(r"^\d+(?:[.,]\d+)*$")
STOPWORDS = frozenset("""a an the and or but of in on at to for from by with as is was are were be been being
has have had do does did will would can could should may might must it its this that these those he she they
we you i his her their our your him them us me who whom which what when where why how not no than then there
here also just only very so too s t into over after before about up down out off again said says""".split())


# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------
def detokenise_clitics(text: str) -> str:
    return _CLITIC.sub(r"\1", text)


def words(text: str) -> list[str]:
    """Word tokens in original case (clitics re-attached)."""
    return _WORD.findall(detokenise_clitics(text))


def lower_words(text: str) -> list[str]:
    return [w.lower() for w in words(text)]


def sentences(text: str) -> list[str]:
    out, start = [], 0
    for m in _END.finditer(text):
        before = text[start:m.start()].split()
        last = before[-1].lower().rstrip(".") if before else ""
        standalone = m.start() > 0 and text[m.start() - 1].isspace()
        if not standalone and ((len(last) == 1 and last.isalpha()) or last in _ABBREV):
            continue
        piece = text[start:m.end()].strip()
        if piece:
            out.append(piece)
        start = m.end()
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def syllables(word: str) -> int:
    """English vowel-group heuristic (deterministic). Numbers count as one syllable."""
    w = word.lower().replace("'", "").replace("’", "")
    if not any(c.isalpha() for c in w):
        return 1
    w = re.sub(r"[^a-z]", "", w)
    groups = re.findall(r"[aeiouy]+", w)
    n = len(groups)
    if w.endswith("e") and not w.endswith(("le", "ee", "ye")) and n > 1:
        n -= 1
    return max(1, n)


def _norm_sentence(s: str) -> str:
    return " ".join(lower_words(s))


def _ratio(num: float, den: float) -> float | None:
    return None if not den else num / den


# ---------------------------------------------------------------------------
# Signals
# ---------------------------------------------------------------------------
def _length_structure(text: str, toks: list[str], sents: list[str]) -> dict[str, Any]:
    sent_lens = [len(words(s)) for s in sents if words(s)]
    alpha = [w for w in toks if any(c.isalpha() for c in w)]
    return {
        "char_count": len(text),
        "word_count": len(toks),
        "sentence_count": len(sent_lens),
        "mean_sentence_words": (sum(sent_lens) / len(sent_lens)) if sent_lens else None,
        "max_sentence_words": max(sent_lens) if sent_lens else None,
        "min_sentence_words": min(sent_lens) if sent_lens else None,
        "mean_word_chars": (sum(len(re.sub(r"[^A-Za-z]", "", w)) for w in alpha) / len(alpha)) if alpha else None,
        "is_near_empty": int(len(toks) <= NEAR_EMPTY_MAX_WORDS),
    }


def longest_repeated_phrase(tokens: list[str]) -> int:
    """Length (in words) of the longest word sequence occurring at >= 2 non-overlapping positions."""
    best = 0
    n_tok = len(tokens)
    for n in range(1, n_tok // 2 + 1):
        first: dict[tuple[str, ...], int] = {}
        found = False
        for i in range(n_tok - n + 1):
            g = tuple(tokens[i:i + n])
            j = first.get(g)
            if j is None:
                first[g] = i
            elif i - j >= n:
                found = True
                break
        if found:
            best = n
        else:
            break  # if no n-gram repeats, no longer one can
    return best


def _repetition(low: list[str], sents: list[str]) -> dict[str, Any]:
    norm = [_norm_sentence(s) for s in sents]
    norm = [s for s in norm if s]
    seen, rep = set(), 0
    for s in norm:
        if s in seen:
            rep += 1
        seen.add(s)
    grams = ngrams(low, DUPLICATE_NGRAM_N)
    content = [w for w in low if w not in STOPWORDS and not _NUMERIC.match(w)]
    starts = [tuple(s.split()[:SENTENCE_START_TOKENS]) for s in norm if len(s.split()) >= SENTENCE_START_TOKENS]
    return {
        "repeated_sentence_count": rep,
        "repeated_sentence_ratio": _ratio(rep, len(norm)),
        "duplicate_trigram_ratio": _ratio(len(grams) - len(set(grams)), len(grams)),
        "repeated_content_word_ratio": _ratio(len(content) - len(set(content)), len(content)),
        "longest_repeated_phrase_words": longest_repeated_phrase(low),
        "repeated_sentence_start_ratio": _ratio(len(starts) - len(set(starts)), len(starts)),
    }


def _readability(toks: list[str], n_sent: int) -> dict[str, Any]:
    n = len(toks)
    if n < READABILITY_MIN_WORDS or n_sent == 0:
        return {"flesch_reading_ease": None, "flesch_kincaid_grade": None, "automated_readability_index": None}
    syl = sum(syllables(w) for w in toks)
    chars = sum(len(re.sub(r"[^A-Za-z0-9]", "", w)) for w in toks)
    wps, spw = n / n_sent, syl / n
    return {
        "flesch_reading_ease": 206.835 - 1.015 * wps - 84.6 * spw,
        "flesch_kincaid_grade": 0.39 * wps + 11.8 * spw - 15.59,
        "automated_readability_index": 4.71 * (chars / n) + 0.5 * wps - 21.43,
    }


def _linguistic(text: str, toks: list[str]) -> dict[str, Any]:
    non_space = [c for c in text if not c.isspace()]
    letters = [c for c in text if c.isalpha()]
    return {
        "punctuation_density": _ratio(sum(c in _PUNCT_CHARS for c in non_space), len(non_space)),
        "uppercase_ratio": _ratio(sum(c.isupper() for c in letters), len(letters)),
        "numeric_token_ratio": _ratio(sum(bool(_NUMERIC.match(w)) for w in toks), len(toks)),
    }


def _format(text: str) -> dict[str, Any]:
    stripped = text.strip()
    low = text.lower()  # PTB bracket tokens (-lrb- / -rrb-, -lsb- / -rsb-) count as brackets
    opens = text.count("(") + text.count("[") + low.count("-lrb-") + low.count("-lsb-")
    closes = text.count(")") + text.count("]") + low.count("-rrb-") + low.count("-rsb-")
    return {
        "unusual_punctuation_runs": sum(1 for m in _PUNCT_RUN.finditer(text)
                                        if not re.fullmatch(r"\.{3}", re.sub(r"\s", "", m.group()))),
        "ends_with_terminal_punctuation": (int(bool(_TERMINAL.search(stripped))) if stripped else None),
        "unbalanced_brackets": abs(opens - closes),
    }


def _source(low: list[str], source: str | None) -> dict[str, Any]:
    keys = ("source_unigram_overlap", "source_bigram_overlap", "novel_content_word_ratio", "novel_trigram_ratio",
            "novel_number_ratio", "source_content_coverage", "summary_source_length_ratio")
    if source is None or not source.strip():
        return dict.fromkeys(keys)
    src = lower_words(source)
    if not src:
        return dict.fromkeys(keys)
    src_uni = set(src)
    src_bi = set(ngrams(src, 2))
    src_tri = set(ngrams(src, 3))
    bi, tri = ngrams(low, 2), ngrams(low, 3)
    content = [w for w in low if w not in STOPWORDS and not _NUMERIC.match(w)]
    nums = [w for w in low if _NUMERIC.match(w)]
    src_nums = {w.replace(",", "") for w in src if _NUMERIC.match(w)}
    src_content = {w for w in src_uni if w not in STOPWORDS and not _NUMERIC.match(w)}
    return {
        "source_unigram_overlap": _ratio(sum(w in src_uni for w in low), len(low)),
        "source_bigram_overlap": _ratio(sum(g in src_bi for g in bi), len(bi)),
        "novel_content_word_ratio": _ratio(sum(w not in src_uni for w in content), len(content)),
        "novel_trigram_ratio": _ratio(sum(g not in src_tri for g in tri), len(tri)),
        "novel_number_ratio": _ratio(sum(w.replace(",", "") not in src_nums for w in nums), len(nums)),
        "source_content_coverage": _ratio(len(set(content) & src_content), len(src_content)),
        "summary_source_length_ratio": len(low) / len(src),
    }


def compute_signals(summary: str | None, source: str | None) -> dict[str, Any]:
    """All runtime quality signals for one summary. Undefined values are None."""
    text = summary or ""
    toks = words(text)
    low = [w.lower() for w in toks]
    sents = sentences(text)
    out: dict[str, Any] = {}
    out.update(_length_structure(text, toks, sents))
    out.update(_repetition(low, sents))
    out.update(_readability(toks, out["sentence_count"]))
    out.update(_linguistic(text, toks))
    out.update(_format(text))
    out.update(_source(low, source))
    for k, v in out.items():  # no NaN/inf ever leaves this function
        if isinstance(v, float) and not math.isfinite(v):
            out[k] = None
    return out
