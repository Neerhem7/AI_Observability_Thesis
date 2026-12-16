# Annotation guidelines for new responses (`hybrid-annotation-v1`)

The schema is in `src/experiments/hybrid/annotation_schema.py`, and the JSON schemas are in `annotation_schema.json`.

**No real annotation exists yet.** The only annotations in this repository are synthetic test fixtures, which carry `is_synthetic: true`. Such fixtures are rejected from any evaluation dataset by `assert_no_synthetic`.

## Principles

1. **Annotate the new response against the context it was generated from**, that is, the exact prompt sent. Never copy labels from the historical RAGTruth response of the same source.
2. **Annotators are human** (`annotator_type: human`). Model-generated judgements are rejected as ground truth (`reject_model_annotations`). This covers LLM judges and the generator's self-evaluation.
3. **Blind to telemetry and signals.** Annotators see only the prompt or context and the response. They see no latency, tokens, model name, quality signals or detector scores.
4. **Identity separation.** `annotator_id` is a pseudonym and is stored only in the annotation files, keyed by `request_id`. Feature code has no access to these files; this is checked by an AST test.

## What to mark

Mark the minimal span of the response that carries the problem. Offsets are zero-based and end-exclusive, in Unicode code points, and `text` must equal `response[start:end]`.

| Category | Definition | Evidence |
|---|---|---|
| `contradicts_context` | the claim conflicts with information in the context | **required**: quote the conflicting passage in `context_evidence`, with its location (for example "passage 2" or a JSON field path) |
| `unsupported` | the claim is not stated in, and cannot be inferred from, the context (baseless information) | optional: the closest relevant passage |
| `potentially_true_unsupported` | the claim is not in the context but is plausibly or verifiably true world knowledge (RAGTruth's "implicit true") | optional |

Response-level flags:

| Flag | When to set it |
|---|---|
| `incorrect_refusal` | The response refuses or says the information is unavailable, although the context contains the answer. A *correct* refusal is not flagged and is not a hallucination. |
| `truncated` | The response visibly stops mid-sentence or mid-list. This is set independently of the provider's finish reason; the annotator does not see the finish reason. |

## Overall decision

| Decision | Rule |
|---|---|
| `hallucinated` | at least one span; spans are required |
| `not_hallucinated` | no span |
| `not_assessable` | empty or unreadable response, missing context, or a language the annotator cannot judge. Such a response is **ineligible**, never counted as a negative. |

Additional fields: `confidence` (1–3, optional) and free-text `notes`. Notes are never features.

## Procedure, adjudication and agreement

1. **Pilot.** At least one annotator per response gives the status `single_annotation`, reported as such. **Recommended:** a second, independent annotator on at least 20 % of responses, stratified by task, to measure agreement.
2. **Agreement statistics.**
   - Cohen's κ on the overall decision.
   - Agreement on the set of categories and on the flags.
   - Optionally, span-overlap F1 between annotators.
   - These are reported, not used as a gate.
3. **Resolution.**
   - Agreement on the decision, the category set and the flags gives `agreed`.
   - Otherwise a third person (the adjudicator) annotates, after seeing both annotations, and that annotation decides (`adjudicated`; `disagreement_notes` records both views).
   - Without adjudication the status is `unresolved` and the response is excluded.
4. **Targets.**
   - `strict` = any span.
   - `excluding_potentially_true` = any span other than `potentially_true_unsupported`.
   - `incorrect_refusal` and `truncated` are analysed separately and are never merged into the hallucination target.
5. **Guideline changes** increment `guidelines_version`. Annotations made under different versions are reported separately.
