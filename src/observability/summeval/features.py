"""SummEval feature registry, allowlist and leakage audit (Milestone 6D).

Every column that appears in the signal table, and every upstream field that
could tempt a detector, is registered in exactly one category:

``runtime_quality``               computed from the summary (+ source article) at runtime
``runtime_operational``           provider/application telemetry. SummEval has NONE: these fields are
                                  defined as an interface for future real inference runs and are never populated
``offline_evaluation``            needs references or human judgements (ROUGE, BERTScore, ratings, ...)
``injection_metadata``            produced by or revealing the controlled degradation (labels, edits)
``identifier_or_split_metadata``  ids, split, hashes: traceability only

Only ``runtime_quality`` features on the explicit ``RUNTIME_QUALITY_ALLOWLIST``
may become detector inputs. ``audit_feature_columns`` enforces this with an
allowlist (primary) plus forbidden-name checks (secondary, reusing the QASPER
detection patterns and SummEval-specific ones).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from src.detection.features import forbidden_reason as qasper_forbidden_reason

RUNTIME_QUALITY = "runtime_quality"
RUNTIME_OPERATIONAL = "runtime_operational"
OFFLINE_EVALUATION = "offline_evaluation"
INJECTION_METADATA = "injection_metadata"
IDENTIFIER = "identifier_or_split_metadata"
CATEGORIES = (RUNTIME_QUALITY, RUNTIME_OPERATIONAL, OFFLINE_EVALUATION, INJECTION_METADATA, IDENTIFIER)

PREFIX = "rq_"


class LeakageError(ValueError):
    """A non-allowlisted or forbidden column was about to be used as a feature."""


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    category: str
    group: str
    definition: str
    null_when: str = "never"
    interpretation: str = ""
    caveat: str = ""
    # A priori: the signal mechanically mirrors one of the 6C transformations, so its
    # separation of degraded vs original cases is partly by construction.
    mirrors_transformation: tuple[str, ...] = ()
    computed: bool = True


def _rq(name, group, definition, null_when="never", interpretation="", caveat="", mirrors=()):
    return FeatureSpec(PREFIX + name, RUNTIME_QUALITY, group, definition, null_when, interpretation, caveat,
                       tuple(mirrors))


LEX = "Lexical overlap is not evidence of factual correctness or entailment."
TOK = "Word tokens after re-attaching PTB clitics; see signals.py."

RUNTIME_QUALITY_FEATURES: list[FeatureSpec] = [
    # A. Length and structure
    _rq("char_count", "A_length_structure", "Characters in the summary string (including spaces).",
        interpretation="Very short or very long outputs", mirrors=("truncation", "information_omission",
                                                                   "irrelevant_insertion", "repetition")),
    _rq("word_count", "A_length_structure", f"Number of word tokens. {TOK}",
        interpretation="Output length", mirrors=("truncation", "information_omission", "irrelevant_insertion",
                                                 "repetition")),
    _rq("sentence_count", "A_length_structure", "Sentences that contain at least one word token.",
        interpretation="Structural size of the output", mirrors=("information_omission", "irrelevant_insertion",
                                                                 "repetition")),
    _rq("mean_sentence_words", "A_length_structure", "Mean word tokens per sentence.", "no sentence",
        "Run-on or fragmented output"),
    _rq("max_sentence_words", "A_length_structure", "Word tokens of the longest sentence.", "no sentence",
        "Run-on sentences"),
    _rq("min_sentence_words", "A_length_structure", "Word tokens of the shortest sentence.", "no sentence",
        "Fragments (e.g. a cut-off final sentence)", mirrors=("truncation",)),
    _rq("mean_word_chars", "A_length_structure", "Mean letters per alphabetic word token.", "no alphabetic word",
        "Lexical complexity"),
    _rq("is_near_empty", "A_length_structure", "1 if the summary has at most 3 word tokens, else 0.",
        interpretation="Empty / degenerate output"),
    # B. Repetition
    _rq("repeated_sentence_count", "B_repetition",
        "Sentences identical (lower-cased word tokens) to an earlier sentence of the same summary.",
        interpretation="Looping / degenerate generation", mirrors=("repetition",)),
    _rq("repeated_sentence_ratio", "B_repetition", "repeated_sentence_count / sentence_count.", "no sentence",
        "Looping / degenerate generation", mirrors=("repetition",)),
    _rq("duplicate_trigram_ratio", "B_repetition",
        "(trigram occurrences - distinct trigrams) / trigram occurrences, lower-cased word tokens.",
        "fewer than 3 word tokens", "Repeated phrasing", mirrors=("repetition",)),
    _rq("repeated_content_word_ratio", "B_repetition",
        "(content-word occurrences - distinct content words) / content-word occurrences "
        "(content word: not a stopword, not a number).", "no content word", "Lexical redundancy",
        mirrors=("repetition",)),
    _rq("longest_repeated_phrase_words", "B_repetition",
        "Length of the longest word sequence occurring at two non-overlapping positions.",
        interpretation="Copy loops", mirrors=("repetition",)),
    # C. Readability and linguistic
    _rq("flesch_reading_ease", "C_readability_linguistic",
        "206.835 - 1.015*(words/sentences) - 84.6*(syllables/words); English vowel-group syllable heuristic.",
        "fewer than 5 word tokens or no sentence", "Readability (English)",
        "Formula designed for running English prose; unstable for short texts; not a quality judgement."),
    _rq("flesch_kincaid_grade", "C_readability_linguistic",
        "0.39*(words/sentences) + 11.8*(syllables/words) - 15.59.", "fewer than 5 word tokens or no sentence",
        "Reading grade level (English)", "As Flesch Reading Ease."),
    _rq("automated_readability_index", "C_readability_linguistic",
        "4.71*(characters/words) + 0.5*(words/sentences) - 21.43; characters = letters and digits.",
        "fewer than 5 word tokens or no sentence", "Reading grade level (English)", "As Flesch Reading Ease."),
    _rq("punctuation_density", "C_readability_linguistic", "ASCII punctuation characters / non-space characters.",
        "no non-space character", "Unusual punctuation load",
        "Depends on the system's tokenisation style (PTB spacing does not change it, but quote styles do)."),
    _rq("uppercase_ratio", "C_readability_linguistic", "Uppercase letters / letters.", "no letter",
        "Casing anomalies", "Most SummEval systems output lower-cased text, so this mainly reflects the system."),
    _rq("numeric_token_ratio", "C_readability_linguistic", "Numeric word tokens / word tokens.", "no word token",
        "Density of numbers (fact-heavy output)"),
    # D. Source-grounded (source article only)
    _rq("source_unigram_overlap", "D_source_grounded",
        "Share of summary word-token occurrences (lower-cased) that occur in the source article. "
        "The share ABSENT from the source is exactly 1 minus this value, so it is not a separate feature.",
        "no word token, or source missing", "Extractiveness / grounding proxy", LEX,
        mirrors=("irrelevant_insertion",)),
    _rq("source_bigram_overlap", "D_source_grounded",
        "Share of summary bigram occurrences that occur in the source article (absent share = 1 minus this).",
        "fewer than 2 word tokens, or source missing", "Extractiveness / grounding proxy", LEX,
        mirrors=("irrelevant_insertion", "contradiction")),
    _rq("novel_content_word_ratio", "D_source_grounded",
        "Share of summary content-word occurrences not found in the source article.",
        "no content word, or source missing", "Content not grounded in the source (possible unsupported content)",
        LEX + " Paraphrase also produces novel words.", mirrors=("irrelevant_insertion",)),
    _rq("novel_trigram_ratio", "D_source_grounded",
        "Share of summary trigram occurrences not found in the source article.",
        "fewer than 3 word tokens, or source missing", "Abstractive / unsupported phrasing", LEX,
        mirrors=("irrelevant_insertion", "contradiction")),
    _rq("novel_number_ratio", "D_source_grounded",
        "Share of numeric tokens in the summary (commas ignored) that do not occur in the source article.",
        "no numeric token, or source missing", "Numbers not supported by the source (classic hallucination proxy)",
        LEX + " Null for the many summaries without numbers; reformatted numbers (e.g. '2' vs 'two') count as novel.",
        mirrors=("contradiction",)),
    _rq("source_content_coverage", "D_source_grounded",
        "Distinct source content words that appear in the summary / distinct source content words.",
        "source missing or without content words", "How much of the article the summary covers", LEX,
        mirrors=("information_omission", "truncation")),
    _rq("summary_source_length_ratio", "D_source_grounded", "Summary word tokens / source word tokens.",
        "source missing", "Compression rate", mirrors=("truncation", "information_omission", "irrelevant_insertion",
                                                       "repetition")),
    # E. Format
    _rq("repeated_sentence_start_ratio", "E_format",
        "Sentences (>= 3 words) whose first 3 word tokens repeat an earlier sentence's first 3 / such sentences.",
        "no sentence with >= 3 words", "Templated / looping sentence patterns", mirrors=("repetition",)),
    _rq("unusual_punctuation_runs", "E_format",
        "Runs of two or more of . , ; : ! ? in a row (whitespace allowed between), excluding a plain '...'.",
        interpretation="Malformed punctuation"),
    _rq("ends_with_terminal_punctuation", "E_format",
        "1 if the summary ends with . ! or ? (optionally followed by closing quotes/brackets), else 0.",
        "empty summary", "Incomplete output (e.g. a max-token cut-off)", mirrors=("truncation",)),
    _rq("unbalanced_brackets", "E_format", "|count of ( [ -lrb- -lsb-  minus  count of ) ] -rrb- -rsb-| (PTB bracket tokens included).",
        interpretation="Broken structure (e.g. cut-off parenthetical)", mirrors=("truncation",)),
]

RUNTIME_QUALITY_ALLOWLIST: list[str] = [f.name for f in RUNTIME_QUALITY_FEATURES]

# Interface only: what real inference would record. Never populated for SummEval
# (the dataset has no generation telemetry); see schemas.SummEvalOperationalSignals.
OPERATIONAL_INTERFACE: list[FeatureSpec] = [
    FeatureSpec(n, RUNTIME_OPERATIONAL, "operational", d, "always (not available in SummEval)",
                computed=False)
    for n, d in (
        ("op_latency_ms", "Wall-clock latency of the generation call"),
        ("op_attempts", "Provider attempts incl. retries"),
        ("op_request_success", "A response arrived"),
        ("op_error_type", "Provider error kind"),
        ("op_input_tokens", "Provider-reported input tokens"),
        ("op_output_tokens", "Provider-reported output tokens"),
        ("op_estimated_cost", "Cost from documented pricing"),
    )
]

PROVENANCE_COLUMNS = ["case_id", "original_case_id", "original_record_id", "document_id", "system_id", "split",
                      "text_sha256", "source_sha256"]
IDENTIFIER_FEATURES = [
    FeatureSpec("case_id", IDENTIFIER, "id", "6C case id. ENCODES the degradation type "
                "(<record>::<type>::s<seed>); must never be a feature or parsed into one.", computed=False),
    FeatureSpec("original_case_id", IDENTIFIER, "id", "6C id of the unmodified original", computed=False),
    FeatureSpec("original_record_id", IDENTIFIER, "id", "Processed SummEval record id", computed=False),
    FeatureSpec("document_id", IDENTIFIER, "id", "Source article id (grouping for splits/CIs)", computed=False),
    FeatureSpec("system_id", IDENTIFIER, "id", "SummEval system that wrote the original summary", computed=False),
    FeatureSpec("split", IDENTIFIER, "split", "Document-level split from the 6C run", computed=False),
    FeatureSpec("text_sha256", IDENTIFIER, "hash", "SHA-256 of the summary text the features were computed on. "
                "Different for original vs degraded text, so never a feature.", computed=False),
    FeatureSpec("source_sha256", IDENTIFIER, "hash", "SHA-256 of the source article text", computed=False),
]
UPSTREAM_EXCLUDED = [
    *[FeatureSpec(n, INJECTION_METADATA, "6C", d, computed=False) for n, d in (
        ("degradation_type", "Injected degradation (label)"), ("injection_label", "Injected degradation (label)"),
        ("is_degraded", "Label: degraded copy vs original"), ("transformation_method", "Reveals the type"),
        ("transformation_metadata", "Edit details incl. verification, donor ids, duplicate flags"),
        ("injected_content", "Inserted / substituted text"), ("removed_content", "Removed text"),
        ("human_ratings_apply", "True only for originals: reveals the label"), ("random_seed", "Per-case seed"),
        ("label_source", "Constant provenance"), ("original_summary", "Unmodified text (for degraded rows reveals the edit)"),
        ("original_sha256", "Hash of the unmodified text"), ("modified_sha256", "Same as text_sha256"),
    )],
    *[FeatureSpec(n, OFFLINE_EVALUATION, "6A/6B", d, computed=False) for n, d in (
        ("expert_annotations", "Human ratings (originals only)"), ("crowd_annotations", "Human ratings"),
        ("coherence", "Human rating dimension"), ("consistency", "Human rating dimension"),
        ("fluency", "Human rating dimension"), ("relevance", "Human rating dimension"),
        ("references", "Reference summaries"), ("rouge1_f_orig", "ROUGE vs reference"),
        ("rouge2_f_orig", "ROUGE vs reference"), ("rougeL_f_orig", "ROUGE vs reference"),
        ("rouge1_f_multi11", "ROUGE vs 11 references"), ("bertscore_f_orig", "BERTScore vs reference"),
        ("quality_evaluation", "Actual quality evaluation (not run)"),
    )],
]
REGISTRY: dict[str, FeatureSpec] = {f.name: f for f in
                                    RUNTIME_QUALITY_FEATURES + OPERATIONAL_INTERFACE + IDENTIFIER_FEATURES + UPSTREAM_EXCLUDED}

SUMMEVAL_FORBIDDEN = [re.compile(p) for p in (
    r"degrad", r"transform", r"is_degraded", r"human", r"expert", r"crowd", r"rating", r"annotat", r"rouge",
    r"bertscore", r"coherence", r"consistency", r"fluency", r"relevance", r"record_id", r"document_id",
    r"system_id", r"^split$", r"sha256", r"donor", r"original_summary", r"modified_summary", r"seed",
    r"verification", r"duplicate_modified", r"quality_evaluation", r"^op_",
)]


def forbidden_reason(column: str) -> str | None:
    r = qasper_forbidden_reason(column)
    if r:
        return r
    for p in SUMMEVAL_FORBIDDEN:
        if p.search(column):
            return f"matches SummEval forbidden pattern '{p.pattern}'"
    return None


def audit_feature_columns(columns: list[str]) -> dict:
    """Raise unless ``columns`` is exactly the runtime-quality allowlist (same order)
    and every column is registered as runtime_quality and has no forbidden name."""
    problems = []
    for c in columns:
        spec = REGISTRY.get(c)
        reason = forbidden_reason(c)
        if reason:
            problems.append(f"{c}: {reason}")
        elif spec is None:
            problems.append(f"{c}: not registered")
        elif spec.category != RUNTIME_QUALITY:
            problems.append(f"{c}: category {spec.category}")
        elif c not in RUNTIME_QUALITY_ALLOWLIST:
            problems.append(f"{c}: not on the allowlist")
    if list(columns) != RUNTIME_QUALITY_ALLOWLIST:
        missing = [c for c in RUNTIME_QUALITY_ALLOWLIST if c not in columns]
        problems.append(f"feature columns differ from the allowlist (missing {missing[:5]}, "
                        f"order/extra mismatch={list(columns) != RUNTIME_QUALITY_ALLOWLIST})")
    if problems:
        raise LeakageError("SummEval feature audit failed: " + "; ".join(problems))
    return {"passed": True, "columns_checked": len(columns)}


def feature_metadata() -> dict:
    return {
        "categories": list(CATEGORIES),
        "features": [asdict(f) for f in REGISTRY.values()],
        "runtime_quality_allowlist": RUNTIME_QUALITY_ALLOWLIST,
        "notes": [
            "Only runtime_quality features are computed in Milestone 6D; they are proxies, not measures of "
            "factual correctness.",
            "runtime_operational fields are an interface only: SummEval has no generation telemetry, so "
            "latency, tokens, cost, attempts and status are NOT populated (never invented).",
            "Proportions of summary unigrams/bigrams absent from the source equal 1 - overlap exactly and are "
            "not separate features (perfectly collinear).",
            "paragraph_count is not a feature: no SummEval summary (original or degraded) contains a line "
            "break, so it would be constant.",
            "mirrors_transformation lists, a priori, the 6C transformations a signal reacts to by construction; "
            "high separation for those pairs is partly circular.",
            "case_id encodes the degradation type and must never be used (or parsed) as a feature.",
        ],
    }
