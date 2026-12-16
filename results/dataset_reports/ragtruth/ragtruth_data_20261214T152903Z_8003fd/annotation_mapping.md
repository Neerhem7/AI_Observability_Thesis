# RAGTruth annotation semantics and label mapping

**Hallucination (RAGTruth):** Content of a generated response that conflicts with, or is not supported by, the context provided in the prompt (retrieved passages, news article, or structured business data). Defined relative to the provided context, not to world truth (paper Sec. 3.1, 3.4).

## Label types (original names, unchanged)

| label_type | axis | severity | official baseline group | paper definition |
|---|---|---|---|---|
| Evident Conflict | conflict | evident | conflict | generative content presents direct contraction or opposition to the provided information. These conflicts are easily verifiable without extensive context, often involving clear factual errors, misspelled names, incorrect numbers, etc. |
| Subtle Conflict | conflict | subtle | conflict | generative content presents a departure or divergence from the provided information, altering the intended contextual meaning. These conflicts often involve substitution of terms that carry different implications or severity, requiring a deeper understanding of their contextual applications. |
| Evident Baseless Info | baseless_info | evident | baseless info | (Evident Introduction of Baseless Information) generated content includes information not substantiated in the provided information. It involves the creation of hypothetical, fabricated, or hallucinatory details lacking evidence or support. |
| Subtle Baseless Info | baseless_info | subtle | baseless info | (Subtle Introduction of Baseless Information) generated content extends beyond the provided information by incorporating inferred details, insights, or sentiments. This additional information lacks verifiability and might include subjective assumptions or commonly observed norms rather than explicit facts. |

## Annotation levels

- **span_level**: Character spans of the response (start/end offsets + text) annotated as hallucinated, each with one of four label types. Span-level evaluation in the paper is character-overlap precision/recall/F1.
- **response_level**: Not a separate field in the data. A response is hallucinated iff it has at least one annotated span (derived here; same rule as the official evaluation code).

## Span flags

- **implicit_true**: Span information is not mentioned in the context but may be true. RAGTruth still labels it a hallucination (strict RAG setting: responses must be supported by the context); the flag lets users adopt a laxer definition (paper Sec. 3.4).
- **due_to_null**: Data-to-text only: the model interpreted a JSON null as a negation (e.g. 'no outdoor seating'). Labelled as a hallucination (mostly Evident Baseless Info) with this flag (paper Sec. 3.4).
- **meta**: Free-text annotator comment; usually starts with an upper-case header such as 'EVIDENT CONFLICT' or 'HIGH INTRO OF NEW INFO'. Kept verbatim; not a label.

## Response fields

- **quality**: Response-quality field separate from hallucination: 'incorrect_refusal' = the model refused although the context contained the answer; 'truncated' = the response was cut off unexpectedly; 'good' otherwise (README). The official baseline keeps only 'good' responses.
- **split**: Official split, 'train' or 'test', assigned per source instance (paper Sec. 5.2: 450 test instances, 150 per task). There is no official validation split.
- **temperature**: Sampling temperature used when the response was generated (README).

**Supported claims:** Not annotated. Anything not marked as a span is implicitly judged acceptable by the annotators; there are no 'supported' spans or evidence links.

**Evidence links:** None. Spans are not linked to passages/sentences of the context; the free-text meta comment sometimes explains the reason.

**Annotation process:** Each response independently labelled by two annotators (Label Studio); agreement 91.8% response-level, 78.8% span-level; a third review where they differed considerably. Only the final labels are released (no per-annotator labels, no adjudication record).

**Task specific definitions:** One taxonomy for all tasks. Task-specific conventions: Data2txt null values = unknown, not negation (due_to_null); QA prompt asks for the refusal string when the passages lack the answer; Summary word limit in the prompt is NOT a basis for annotation (paper Table 9 caption).

## Derived response-level label

- **version**: ragtruth-response-label-v1
- **field**: derived_hallucination
- **positive**: the original 'labels' list contains at least one entry and every entry has one of the four documented label_type values
- **negative**: the original 'labels' list is present and empty. This is an explicit negative, not missing data: every RAGTruth response was annotated (each by two annotators, paper Sec. 3.3), and the official evaluation code defines is_halu = len(labels) > 0
- **undetermined (null)**: any entry is not an object or has a missing/unknown label_type; such labels are not interpreted
- **not derived**: a missing or non-list 'labels' field makes the line malformed; it is excluded with a reason instead of being treated as negative
- **invalid offsets**: do not change the label (the annotation still states a hallucination exists); they are flagged in integrity_flags and the span report, never repaired
- **quality**: not used by the rule; derived_official_baseline_eligible = (quality == 'good') records the official baseline's filter separately
- **variant**: derived_hallucination_excluding_implicit_true: positive iff at least one span is not flagged implicit_true (paper Sec. 3.4 'adaptive evaluation'); null when the primary label is null or an implicit_true value is not boolean
- **text_heuristics**: none; the label depends only on the annotation, never on the response text

## Separation of concerns

- **1_original_annotation**: original_labels (verbatim) and spans[*].{start,end,text,label_type,meta,due_to_null,implicit_true}; also quality
- **2_derived_response_level_label**: derived_* fields (rule above)
- **3_runtime_observable_signals**: none in this milestone. Only prompt/context/response text and generation metadata (model, temperature) are observable at runtime; annotations are not
- **4_offline_evaluation_metrics**: none in this milestone. Response-level P/R/F1 and char-level span P/R/F1 (paper Sec. 5.3) will use the annotations as ground truth
- **rule**: Ground-truth annotations, derived labels, quality and integrity flags must never be used as runtime detector features.
