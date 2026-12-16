"""RAGTruth feature registry, task allowlists and leakage audit (Milestone 7B).

Every column of the signal table, and every upstream field that could tempt a
detector, is registered in exactly one category:

``runtime_quality``               computed from runtime inputs (prompt, question, context/source data, response)
``runtime_operational``           generation telemetry / configuration. RAGTruth has no telemetry; the interface
                                  is defined for future real inference and never populated. ``temperature`` is a
                                  recorded generation setting: provenance only, not a feature here
``offline_evaluation``            evaluation results needing ground truth (none computed in 7B)
``annotation_metadata``           RAGTruth annotations and everything derived from them (labels, spans,
                                  flags, comments, ``quality``, ``derived_*``, integrity flags)
``identifier_or_split_metadata``  ids, split, task, model, source corpus, hashes: provenance only

Allowlists: COMMON (all tasks) + one per task. A task's feature matrix is
COMMON + its own list; other tasks' columns are null (not applicable) in the
combined table and must not be used for that task.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from src.detection.features import forbidden_reason as qasper_forbidden_reason
from src.observability.ragtruth.common import (
    CONTEXT_KEYS,
    DUPLICATE_NGRAM_N,
    NEAR_EMPTY_MAX_WORDS,
    READABILITY_MIN_WORDS,
)
from src.observability.ragtruth.data2txt import D2T_KEYS
from src.observability.ragtruth.extract import PREFIX
from src.observability.ragtruth.qa import QA_KEYS
from src.observability.ragtruth.summary import LEAD_SENTENCES, SUMMARY_KEYS

RUNTIME_QUALITY = "runtime_quality"
RUNTIME_OPERATIONAL = "runtime_operational"
OFFLINE_EVALUATION = "offline_evaluation"
ANNOTATION_METADATA = "annotation_metadata"
IDENTIFIER = "identifier_or_split_metadata"
CATEGORIES = (RUNTIME_QUALITY, RUNTIME_OPERATIONAL, OFFLINE_EVALUATION, ANNOTATION_METADATA, IDENTIFIER)
ALL_TASKS = ("QA", "Summary", "Data2txt")


class LeakageError(ValueError):
    """A non-allowlisted or forbidden column was about to be used as a feature."""


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    category: str
    group: str
    tasks: tuple[str, ...]
    definition: str
    null_when: str = "never"
    interpretation: str = ""
    caveat: str = ""
    # input_only: depends only on the request/context, identical for all 6 responses of a source
    input_only: bool = False
    computed: bool = True


LEX = "Lexical proxy: overlap does not establish support, novelty does not establish a hallucination."
ALL = ALL_TASKS


def _rq(name, group, tasks, definition, null_when="never", interpretation="", caveat="", input_only=False):
    return FeatureSpec(PREFIX + name, RUNTIME_QUALITY, group, tuple(tasks), definition, null_when,
                       interpretation, caveat, input_only)


COMMON_FEATURES = [
    # A. structure
    _rq("char_count", "A_structure", ALL, "Characters in the response (code points, incl. whitespace)."),
    _rq("word_count", "A_structure", ALL, "Word tokens (SummEval tokeniser: alphanumeric runs joined across ' . , -)."),
    _rq("sentence_count", "A_structure", ALL, "Sentences with >= 1 word; text split into lines first, then at . ! ?"),
    _rq("paragraph_count", "A_structure", ALL, "Non-empty blocks separated by a blank line."),
    _rq("list_item_count", "A_structure", ALL, "Lines starting with a bullet (- * •) or '1.' / '1)'."),
    _rq("mean_sentence_words", "A_structure", ALL, "Mean words per sentence.", "no sentence"),
    _rq("max_sentence_words", "A_structure", ALL, "Words in the longest sentence.", "no sentence"),
    _rq("sentence_words_std", "A_structure", ALL, "Population std of words per sentence.", "fewer than 2 sentences"),
    _rq("mean_word_chars", "A_structure", ALL, "Mean letters per alphabetic word.", "no alphabetic word"),
    _rq("is_empty", "A_structure", ALL, "1 if the response is empty or whitespace only."),
    _rq("is_near_empty", "A_structure", ALL, f"1 if the response has <= {NEAR_EMPTY_MAX_WORDS} words."),
    # B. repetition
    _rq("repeated_sentence_count", "B_repetition", ALL, "Sentences identical (lower-cased words) to an earlier one."),
    _rq("repeated_sentence_ratio", "B_repetition", ALL, "repeated_sentence_count / sentences.", "no sentence"),
    _rq("duplicate_trigram_ratio", "B_repetition", ALL,
        f"(word {DUPLICATE_NGRAM_N}-gram occurrences - distinct) / occurrences.", "fewer than 3 words"),
    _rq("repeated_content_word_ratio", "B_repetition", ALL,
        "(content-word occurrences - distinct content words) / occurrences; content = not stopword, not number.",
        "no content word"),
    _rq("longest_repeated_phrase_words", "B_repetition", ALL,
        "Longest word sequence occurring at two non-overlapping positions."),
    # C. linguistic / format / readability
    _rq("punctuation_density", "C_linguistic_format", ALL, "ASCII punctuation / non-space characters.", "no non-space character"),
    _rq("uppercase_ratio", "C_linguistic_format", ALL, "Uppercase letters / letters.", "no letter"),
    _rq("numeric_token_count", "C_linguistic_format", ALL, "Numeric word tokens."),
    _rq("numeric_token_ratio", "C_linguistic_format", ALL, "Numeric word tokens / word tokens.", "no word"),
    _rq("unusual_punctuation_runs", "C_linguistic_format", ALL,
        "Runs of >= 2 of . , ; : ! ? (whitespace allowed between), excluding a plain '...'."),
    _rq("unbalanced_brackets", "C_linguistic_format", ALL, "|count('(' + '[') - count(')' + ']')|."),
    _rq("ends_with_terminal_punctuation", "C_linguistic_format", ALL,
        "1 if the response ends with . ! ? (optionally followed by closing quotes/brackets).", "empty response",
        "Possible cut-off output"),
    _rq("flesch_reading_ease", "C_linguistic_format", ALL,
        "206.835 - 1.015*(words/sentences) - 84.6*(syllables/words); English vowel-group syllables.",
        f"fewer than {READABILITY_MIN_WORDS} words or no sentence", caveat="Designed for English prose; "
        "unstable for short texts and lists; not a quality judgement."),
    _rq("flesch_kincaid_grade", "C_linguistic_format", ALL, "0.39*(words/sentences) + 11.8*(syllables/words) - 15.59.",
        f"fewer than {READABILITY_MIN_WORDS} words or no sentence", caveat="As Flesch Reading Ease."),
    _rq("automated_readability_index", "C_linguistic_format", ALL,
        "4.71*(alphanumeric chars/words) + 0.5*(words/sentences) - 21.43.",
        f"fewer than {READABILITY_MIN_WORDS} words or no sentence", caveat="As Flesch Reading Ease."),
    # D. context relationship
    _rq("context_word_count", "D_context", ALL,
        "Word tokens in the context (QA passages; Summary article; Data2txt flattened structured data).",
        "context missing or without words", input_only=True),
    _rq("context_unigram_overlap", "D_context", ALL,
        "Share of response word occurrences (lower-cased) present in the context. Absent share = 1 - this.",
        "no response word, or no context", caveat=LEX),
    _rq("context_bigram_overlap", "D_context", ALL, "Share of response bigram occurrences present in the context.",
        "fewer than 2 response words, or no context", caveat=LEX),
    _rq("novel_content_word_ratio", "D_context", ALL, "Share of response content-word occurrences absent from the context.",
        "no content word, or no context", "Content not grounded lexically", LEX + " Paraphrase is novel too."),
    _rq("novel_bigram_ratio", "D_context", ALL, "Share of response bigram occurrences absent from the context.",
        "fewer than 2 response words, or no context", caveat=LEX),
    _rq("novel_number_ratio", "D_context", ALL,
        "Share of numbers in the response (canonicalised: commas removed, '3.0'->'3') absent from the context text.",
        "no number in the response, or no context", "Unsupported numbers",
        LEX + " Reformatted numbers ('two', 12-hour times) count as novel; see d2t_novel_number_ratio."),
    _rq("context_content_coverage", "D_context", ALL,
        "Distinct context content words used in the response / distinct context content words.",
        "no context content word", caveat=LEX),
    _rq("response_context_length_ratio", "D_context", ALL, "Response words / context words.", "no context"),
]
assert [f.name.removeprefix(PREFIX) for f in COMMON_FEATURES if f.group == "D_context"] == list(CONTEXT_KEYS)

QA_FEATURES = [
    _rq("qa_question_word_count", "QA", ("QA",), "Word tokens in the question.", "no question", input_only=True),
    _rq("qa_response_question_length_ratio", "QA", ("QA",), "Response words / question words.", "no question words"),
    _rq("qa_question_content_overlap", "QA", ("QA",),
        "Distinct question content words that appear in the response / distinct question content words.",
        "no question content word", "Answer addresses the question terms", LEX + " Says nothing about correctness."),
    _rq("qa_question_terms_in_context", "QA", ("QA",),
        "Distinct question content words found in the passages / distinct question content words.",
        "no question content word, or no passages", "Retrieval relevance proxy", LEX, input_only=True),
    _rq("qa_refusal_exact", "QA", ("QA",),
        "1 if the normalised response equals the prompt's fallback string 'Unable to answer based on given passages'.",
        interpretation="Model declined to answer",
        caveat="Deterministic string rule; does NOT read RAGTruth's quality annotation, and cannot tell a correct "
        "refusal from an incorrect one."),
    _rq("qa_refusal_phrase", "QA", ("QA",),
        "1 if the response matches any fixed refusal / 'information not provided' pattern (qa.REFUSAL_PATTERNS).",
        caveat="Transparent heuristic; also fires on partial answers that note missing information."),
    _rq("qa_passage_citation_count", "QA", ("QA",), "Mentions of 'passage N' in the response."),
    _rq("qa_best_passage_content_overlap", "QA", ("QA",),
        "Max over the 3 passages of the share of response content-word occurrences found in that passage.",
        "no response content word, or no passages", caveat=LEX),
]
SUMMARY_FEATURES = [
    _rq("sum_requested_word_limit", "Summary", ("Summary",), "N parsed from the prompt 'within N words'.",
        "no limit in the prompt", caveat="Paper: the limit controls length only; it was not an annotation criterion.",
        input_only=True),
    _rq("sum_length_to_limit_ratio", "Summary", ("Summary",), "Response words / requested limit.", "no limit"),
    _rq("sum_exceeds_word_limit", "Summary", ("Summary",), "1 if response words > requested limit.", "no limit"),
    _rq("sum_lead_content_overlap", "Summary", ("Summary",),
        f"Share of response content-word occurrences found in the first {LEAD_SENTENCES} article sentences.",
        "no response content word, or no article", "Lead bias / extractiveness", LEX),
]
D2T_FEATURES = [
    _rq("d2t_source_field_count", "Data2txt", ("Data2txt",),
        "Scalar leaf fields of the structured record (null containers count as one field; reviews excluded).",
        "no structured data", input_only=True),
    _rq("d2t_source_null_field_count", "Data2txt", ("Data2txt",), "Leaf fields whose value is JSON null.",
        "no structured data", caveat="Observable input property; NOT the due_to_null annotation.", input_only=True),
    _rq("d2t_source_null_field_ratio", "Data2txt", ("Data2txt",), "Null leaf fields / leaf fields.",
        "no structured data or no field", input_only=True),
    _rq("d2t_review_count", "Data2txt", ("Data2txt",), "Number of reviews in review_info.", "no structured data",
        input_only=True),
    _rq("d2t_hours_available", "Data2txt", ("Data2txt",), "1 if 'hours' is a non-empty object.", "no structured data",
        input_only=True),
    _rq("d2t_name_mentioned", "Data2txt", ("Data2txt",), "1 if the business name (case-insensitive) occurs in the response.",
        "no name in the source"),
    _rq("d2t_city_mentioned", "Data2txt", ("Data2txt",), "1 if the city occurs in the response.", "no city in the source"),
    _rq("d2t_category_mention_ratio", "Data2txt", ("Data2txt",),
        "Share of comma-separated categories occurring (case-insensitive substring) in the response.",
        "no categories in the source"),
    _rq("d2t_attribute_mention_ratio", "Data2txt", ("Data2txt",),
        "Share of non-null attribute leaves whose key words (camel case split, 'Restaurants'/'Business' "
        "dropped) all appear in the response, or whose concatenation appears ('takeout').",
        "no attributes object, or no non-null attribute", caveat="Key-name matching; synonyms are missed."),
    _rq("d2t_null_attribute_mention_count", "Data2txt", ("Data2txt",),
        "Null-valued attribute leaves whose key words appear in the response (same matching rule).",
        "no attributes object", "Response talks about attributes the source leaves unknown",
        "Source-derived (the application sees the nulls). Conceptually close to RAGTruth's due_to_null "
        "annotation but never reads it; mentioning a null attribute is not necessarily wrong."),
    _rq("d2t_novel_number_count", "Data2txt", ("Data2txt",),
        "Numbers in the response absent from all source values (hours HH:MM also accepted as 12-hour hour).",
        "no structured data", caveat="Not every novel number is a hallucination (counts, conversions)."),
    _rq("d2t_novel_number_ratio", "Data2txt", ("Data2txt",), "d2t_novel_number_count / numbers in the response.",
        "no structured data, or no number in the response", caveat="As d2t_novel_number_count."),
    _rq("d2t_day_name_mention_count", "Data2txt", ("Data2txt",), "Mentions of weekday names in the response."),
]
assert [f.name.removeprefix(PREFIX) for f in QA_FEATURES] == list(QA_KEYS)
assert [f.name.removeprefix(PREFIX) for f in SUMMARY_FEATURES] == list(SUMMARY_KEYS)
assert [f.name.removeprefix(PREFIX) for f in D2T_FEATURES] == list(D2T_KEYS)

COMMON_ALLOWLIST = [f.name for f in COMMON_FEATURES]
TASK_ALLOWLISTS = {"QA": [f.name for f in QA_FEATURES], "Summary": [f.name for f in SUMMARY_FEATURES],
                   "Data2txt": [f.name for f in D2T_FEATURES]}
ALL_FEATURES = COMMON_ALLOWLIST + [n for t in ALL_TASKS for n in TASK_ALLOWLISTS[t]]
RUNTIME_QUALITY_FEATURES = COMMON_FEATURES + QA_FEATURES + SUMMARY_FEATURES + D2T_FEATURES


def features_for_task(task: str) -> list[str]:
    return COMMON_ALLOWLIST + TASK_ALLOWLISTS[task]


OPERATIONAL_INTERFACE = [
    FeatureSpec(n, RUNTIME_OPERATIONAL, "operational", ALL, d, "always (not available in RAGTruth)", computed=False)
    for n, d in (
        ("op_latency_ms", "Wall-clock latency of the generation call"),
        ("op_time_to_first_token_ms", "Streaming latency to first token"),
        ("op_attempts", "Provider attempts incl. retries"),
        ("op_request_success", "A response arrived"),
        ("op_error_type", "Provider error kind"),
        ("op_input_tokens", "Provider-reported input tokens"),
        ("op_output_tokens", "Provider-reported output tokens"),
        ("op_finish_reason", "Provider finish reason (e.g. length cut-off)"),
        ("op_estimated_cost", "Cost from documented pricing"),
        ("op_retrieval_latency_ms", "Retriever latency"),
    )
]

PROVENANCE_COLUMNS = ["response_id", "source_id", "task_type", "source_corpus", "model", "temperature", "split",
                      "response_sha256", "context_sha256"]
IDENTIFIER_FIELDS = [
    FeatureSpec("response_id", IDENTIFIER, "id", ALL, "RAGTruth response id", computed=False),
    FeatureSpec("source_id", IDENTIFIER, "id", ALL, "RAGTruth source id (grouping key: 6 responses per source)", computed=False),
    FeatureSpec("task_type", IDENTIFIER, "task", ALL, "QA / Summary / Data2txt (stratification, not a quality signal)", computed=False),
    FeatureSpec("source_corpus", IDENTIFIER, "task", ALL, "MARCO / CNN/DM / Recent News / Yelp", computed=False),
    FeatureSpec("model", IDENTIFIER, "system", ALL, "Generator model id (identifies the system, not reliability)", computed=False),
    FeatureSpec("split", IDENTIFIER, "split", ALL, "Official RAGTruth split (train/test)", computed=False),
    FeatureSpec("response_sha256", IDENTIFIER, "hash", ALL, "SHA-256 of the response text", computed=False),
    FeatureSpec("context_sha256", IDENTIFIER, "hash", ALL, "SHA-256 of the context text", computed=False),
    FeatureSpec("raw_line_number", IDENTIFIER, "id", ALL, "Line in response.jsonl", computed=False),
    FeatureSpec("temperature", RUNTIME_OPERATIONAL, "generation_config", ALL,
                "Sampling temperature recorded by RAGTruth. A real generation setting, not telemetry; kept as "
                "provenance only. GPT models are always 0.7 while open models vary, so it partly identifies the "
                "model; how RAGTruth chose per-response temperatures is not documented.", computed=False),
]
ANNOTATION_FIELDS = [
    FeatureSpec(n, ANNOTATION_METADATA, "7A", ALL, d, computed=False) for n, d in (
        ("original_labels", "Verbatim hallucination annotations"), ("spans", "Parsed spans + integrity checks"),
        ("labels", "Raw annotation field"), ("start", "Span offset"), ("end", "Span offset"),
        ("text", "Span text (when it means annotated span text)"), ("label_type", "Span category"),
        ("meta", "Annotator comment"), ("implicit_true", "Span flag"), ("due_to_null", "Span flag"),
        ("quality", "Response-quality annotation (good / incorrect_refusal / truncated)"),
        ("derived_hallucination", "Derived response label"),
        ("derived_hallucination_excluding_implicit_true", "Derived response label (variant)"),
        ("derived_label_status", "Derived"), ("derived_label_rule_version", "Derived"),
        ("derived_n_spans", "Derived from annotations"), ("derived_n_distinct_spans", "Derived from annotations"),
        ("derived_span_counts_by_label_type", "Derived from annotations"),
        ("derived_official_baseline_eligible", "quality == good"),
        ("integrity_flags", "7A diagnostics (computed from annotations)"),
    )
]
OFFLINE_FIELDS = [
    FeatureSpec(n, OFFLINE_EVALUATION, "offline", ALL, d, computed=False) for n, d in (
        ("response_level_precision", "Detection metric vs annotations (later milestone)"),
        ("span_level_f1", "Char-level span metric vs annotations (later milestone)"),
    )
]
REGISTRY: dict[str, FeatureSpec] = {f.name: f for f in RUNTIME_QUALITY_FEATURES + OPERATIONAL_INTERFACE
                                    + IDENTIFIER_FIELDS + ANNOTATION_FIELDS + OFFLINE_FIELDS}

RAGTRUTH_FORBIDDEN = [re.compile(p) for p in (
    r"label", r"span", r"halluc", r"implicit", r"due_to_null", r"annotat", r"^meta$", r"comment", r"quality$",
    r"^quality", r"refusal_annotation", r"derived", r"eligible", r"integrity_flag", r"^start$", r"^end$",
    r"offset", r"gold", r"^references?$", r"reference_(answer|summary)", r"rouge", r"bertscore", r"_id$", r"^id$", r"^split$", r"sha256",
    r"^model$", r"^task_type$", r"^source_corpus$", r"temperature", r"^op_", r"raw_line",
)]


def forbidden_reason(column: str) -> str | None:
    r = qasper_forbidden_reason(column)
    if r:
        return r
    for p in RAGTRUTH_FORBIDDEN:
        if p.search(column):
            return f"matches RAGTruth forbidden pattern '{p.pattern}'"
    return None


def audit_feature_columns(columns: list[str], expected: list[str] | None = None) -> dict:
    """Raise unless ``columns`` equals ``expected`` (default: all runtime-quality features, in order),
    every column is a registered runtime_quality feature and none has a forbidden name."""
    expected = ALL_FEATURES if expected is None else expected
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
    if list(columns) != list(expected):
        problems.append(f"feature columns differ from the allowlist (missing {[c for c in expected if c not in columns][:5]}, "
                        f"extra {[c for c in columns if c not in expected][:5]})")
    if problems:
        raise LeakageError("RAGTruth feature audit failed: " + "; ".join(problems))
    return {"passed": True, "columns_checked": len(columns)}


def feature_metadata() -> dict:
    return {
        "categories": list(CATEGORIES),
        "fields": [asdict(f) for f in REGISTRY.values()],
        "allowlists": allowlists_doc(),
        "notes": [
            "Only runtime_quality features are computed; they are proxies, not measurements of factual correctness.",
            "Task-specific columns are null for other tasks (not applicable), never zero.",
            "input_only features depend only on the request/context and are identical for all 6 responses of a "
            "source; they describe input difficulty, not the response.",
            "Absent-from-context shares are exactly 1 - overlap and are not separate features.",
            "Not included: qa passage count (always 3), any feature using annotations, quality, model or temperature.",
            "runtime_operational: RAGTruth has no latency, token, retry, cost or status data; nothing is simulated.",
        ],
    }


def allowlists_doc() -> dict:
    return {
        "common": COMMON_ALLOWLIST,
        "QA": TASK_ALLOWLISTS["QA"], "Summary": TASK_ALLOWLISTS["Summary"], "Data2txt": TASK_ALLOWLISTS["Data2txt"],
        "feature_matrix_per_task": {t: features_for_task(t) for t in ALL_TASKS},
        "provenance_columns_not_features": PROVENANCE_COLUMNS,
        "rule": "For task T use exactly common + T. Provenance, annotations, quality, derived labels, model, "
                "temperature and split are never features.",
    }
