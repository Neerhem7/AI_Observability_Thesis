"""RAGTruth annotation semantics, label mapping and the derived response-level label.

Everything here is taken from the official sources, not invented:

* Paper: Niu et al. (2024), ACL, Sec. 3.1 (taxonomy), 3.3 (annotation), 3.4
  (``implicit_true``, ``due_to_null``), 5.3 (response- and span-level evaluation),
  Appendix A (examples), Appendix C (Table 10).
* README at the pinned commit (field table for ``response.jsonl``).
* Official baseline code (``baseline/prepare_dataset.py``,
  ``baseline/predict_and_evaluate.py`` at main@c103204):
  ``is_halu = len(labels) > 0``; only ``quality == "good"`` responses are used;
  ``label_type`` containing "baseless" -> "baseless info", otherwise "conflict".

The original labels are never altered. The mapping below is documentation plus
two derived response-level fields; it is not applied to the stored labels.
"""

from __future__ import annotations

import re
from typing import Any

from src.schemas import RAGTRUTH_LABEL_TYPES

LABEL_RULE_VERSION = "ragtruth-response-label-v1"
KNOWN_QUALITY_VALUES = ("good", "incorrect_refusal", "truncated")
KNOWN_SPLITS = ("train", "test")

# Paper Sec. 3.1 definitions (verbatim quotes), plus the grouping the official
# baseline uses. "axis"/"severity" are a documented decomposition of the four
# names, not new labels.
ANNOTATION_MAPPING: dict[str, dict[str, str]] = {
    "Evident Conflict": {
        "axis": "conflict", "severity": "evident", "official_baseline_group": "conflict",
        "paper_definition": "generative content presents direct contraction or opposition to the provided "
        "information. These conflicts are easily verifiable without extensive context, often involving "
        "clear factual errors, misspelled names, incorrect numbers, etc.",
    },
    "Subtle Conflict": {
        "axis": "conflict", "severity": "subtle", "official_baseline_group": "conflict",
        "paper_definition": "generative content presents a departure or divergence from the provided "
        "information, altering the intended contextual meaning. These conflicts often involve substitution "
        "of terms that carry different implications or severity, requiring a deeper understanding of their "
        "contextual applications.",
    },
    "Evident Baseless Info": {
        "axis": "baseless_info", "severity": "evident", "official_baseline_group": "baseless info",
        "paper_definition": "(Evident Introduction of Baseless Information) generated content includes "
        "information not substantiated in the provided information. It involves the creation of "
        "hypothetical, fabricated, or hallucinatory details lacking evidence or support.",
    },
    "Subtle Baseless Info": {
        "axis": "baseless_info", "severity": "subtle", "official_baseline_group": "baseless info",
        "paper_definition": "(Subtle Introduction of Baseless Information) generated content extends beyond "
        "the provided information by incorporating inferred details, insights, or sentiments. This "
        "additional information lacks verifiability and might include subjective assumptions or commonly "
        "observed norms rather than explicit facts.",
    },
}
assert tuple(ANNOTATION_MAPPING) == RAGTRUTH_LABEL_TYPES

SPAN_FLAG_SEMANTICS = {
    "implicit_true": "Span information is not mentioned in the context but may be true. RAGTruth still "
    "labels it a hallucination (strict RAG setting: responses must be supported by the context); the "
    "flag lets users adopt a laxer definition (paper Sec. 3.4).",
    "due_to_null": "Data-to-text only: the model interpreted a JSON null as a negation (e.g. 'no "
    "outdoor seating'). Labelled as a hallucination (mostly Evident Baseless Info) with this flag "
    "(paper Sec. 3.4).",
    "meta": "Free-text annotator comment; usually starts with an upper-case header such as 'EVIDENT "
    "CONFLICT' or 'HIGH INTRO OF NEW INFO'. Kept verbatim; not a label.",
}

RESPONSE_FIELD_SEMANTICS = {
    "quality": "Response-quality field separate from hallucination: 'incorrect_refusal' = the model "
    "refused although the context contained the answer; 'truncated' = the response was cut off "
    "unexpectedly; 'good' otherwise (README). The official baseline keeps only 'good' responses.",
    "split": "Official split, 'train' or 'test', assigned per source instance (paper Sec. 5.2: 450 "
    "test instances, 150 per task). There is no official validation split.",
    "temperature": "Sampling temperature used when the response was generated (README).",
}

DERIVATION_RULE = {
    "version": LABEL_RULE_VERSION,
    "field": "derived_hallucination",
    "positive": "the original 'labels' list contains at least one entry and every entry has one of the "
    "four documented label_type values",
    "negative": "the original 'labels' list is present and empty. This is an explicit negative, not "
    "missing data: every RAGTruth response was annotated (each by two annotators, paper Sec. 3.3), and "
    "the official evaluation code defines is_halu = len(labels) > 0",
    "undetermined (null)": "any entry is not an object or has a missing/unknown label_type; such labels "
    "are not interpreted",
    "not derived": "a missing or non-list 'labels' field makes the line malformed; it is excluded with "
    "a reason instead of being treated as negative",
    "invalid offsets": "do not change the label (the annotation still states a hallucination exists); "
    "they are flagged in integrity_flags and the span report, never repaired",
    "quality": "not used by the rule; derived_official_baseline_eligible = (quality == 'good') records "
    "the official baseline's filter separately",
    "variant": "derived_hallucination_excluding_implicit_true: positive iff at least one span is not "
    "flagged implicit_true (paper Sec. 3.4 'adaptive evaluation'); null when the primary label is null "
    "or an implicit_true value is not boolean",
    "text_heuristics": "none; the label depends only on the annotation, never on the response text",
}

# The four documented level-of-annotation definitions (paper Sec. 5.3).
ANNOTATION_LEVELS = {
    "span_level": "Character spans of the response (start/end offsets + text) annotated as hallucinated, "
    "each with one of four label types. Span-level evaluation in the paper is character-overlap "
    "precision/recall/F1.",
    "response_level": "Not a separate field in the data. A response is hallucinated iff it has at least "
    "one annotated span (derived here; same rule as the official evaluation code).",
}


def derive_response_labels(original_labels: list[Any]) -> dict[str, Any]:
    """Derived response-level fields from the verbatim ``labels`` list (no text heuristics)."""
    entries = list(original_labels)
    known = all(isinstance(e, dict) and e.get("label_type") in ANNOTATION_MAPPING for e in entries)
    if not entries:
        primary, status = False, "negative_no_annotated_span"
    elif known:
        primary, status = True, "positive_annotated_span"
    else:
        primary, status = None, "undetermined_unknown_or_missing_label_type"
    if primary is None:
        variant = None
    elif primary is False:
        variant = False
    elif all(isinstance(e.get("implicit_true"), bool) for e in entries):
        variant = any(e["implicit_true"] is False for e in entries)
    else:
        variant = None
    counts: dict[str, int] = {}
    for e in entries:
        key = e.get("label_type") if isinstance(e, dict) and isinstance(e.get("label_type"), str) else "<missing>"
        counts[key] = counts.get(key, 0) + 1
    distinct = {
        repr((e.get("start"), e.get("end"), e.get("label_type"))) if isinstance(e, dict) else repr(("<non-object>", i))
        for i, e in enumerate(entries)
    }
    return {
        "derived_label_rule_version": LABEL_RULE_VERSION,
        "derived_hallucination": primary,
        "derived_label_status": status,
        "derived_hallucination_excluding_implicit_true": variant,
        "derived_n_spans": len(entries),
        "derived_n_distinct_spans": len(distinct),
        "derived_span_counts_by_label_type": dict(sorted(counts.items())),
    }


# ---------------------------------------------------------------------------
# Diagnostic: annotator comment header vs label_type (never changes labels)
# ---------------------------------------------------------------------------
_HEADER_RE = re.compile(r"^[A-Z][A-Z .,/&-]*:?$")


def meta_header_implied(meta: Any) -> dict[str, str] | None:
    """Axis/severity implied by an upper-case header on the first meta line, if any.

    A transparent keyword reading of the annotators' own headers (e.g. "EVIDENT
    CONFLICT", "LOW INTRO OF NEW INFO"). Used only to *report* possible
    inconsistencies; ``label_type`` stays authoritative.
    """
    if not isinstance(meta, str) or not meta.strip():
        return None
    first = meta.strip().split("\n", 1)[0].strip()
    if not _HEADER_RE.match(first):
        return None
    implied: dict[str, str] = {}
    if "CONFLICT" in first:
        implied["axis"] = "conflict"
    elif "INTRO" in first or "INFO" in first:
        implied["axis"] = "baseless_info"
    if first.startswith(("EVIDENT", "HIGH")):
        implied["severity"] = "evident"
    elif first.startswith(("SUBTLE", "LOW")):
        implied["severity"] = "subtle"
    return implied or None


def meta_header_disagrees(label_type: Any, meta: Any) -> bool | None:
    """True/False when a header is readable and the label_type is known; else None."""
    implied = meta_header_implied(meta)
    if implied is None or label_type not in ANNOTATION_MAPPING:
        return None
    m = ANNOTATION_MAPPING[label_type]
    return any(m[k] != v for k, v in implied.items())
