# Instructions for AI annotation proposals (`m7m-proposal-instructions-v1`)

These instructions are given, unchanged, to the AI model that drafts **proposals** for the hybrid pilot's 180 responses, one batch of 20 at a time. They apply the human guidelines [`hybrid-annotation-v1`](annotation_guidelines.md).

**A proposal is not an annotation.** It is never ground truth and never enters agreement statistics.

Under protocol `m7m-protocol-v2`, proposals are stored **sealed**. A human sees an item's proposal only after their own independent label for that item has been saved and locked. The proposal is then used for a separate AI-versus-human comparison and, where needed, adjudication.

## What you receive

One blind batch file, `batches/batch_NN_input.jsonl`. Each line is one item with these fields:

| Field | Meaning |
|---|---|
| `annotation_id` | anonymous id; copy it into your proposal |
| `task_type` | `QA`, `Summary` or `Data2txt` |
| `instruction_prompt` | the exact prompt the generating model received |
| `question` | QA only |
| `context_text` / `structured_data` | the source context the response must be grounded in |
| `response_text` | the response to judge |
| `response_sha256` | copy it into your proposal |

There is nothing else to look up:
- Judge **only** against the item's own prompt and context.
- Do not use outside knowledge to decide whether a claim is *supported*. Outside knowledge only tells `potentially_true_unsupported` apart from `unsupported`.

## What you return

One JSON object per item, as JSON Lines, in the batch's order, valid against [`ai_annotation_proposal_schema.json`](ai_annotation_proposal_schema.json). Return no prose outside the JSON.

| Field | Rule |
|---|---|
| `annotation_id`, `response_sha256`, `batch_id` | copied exactly |
| `model_provider`, `model_name` | your provider and model identifier |
| `created_at` | ISO-8601 with time zone |
| `decision` | `hallucinated` (≥ 1 span), `not_hallucinated` (no span) or `not_assessable` (empty, unreadable or no context) |
| `spans` | the 7D categories only: `unsupported`, `contradicts_context` or `potentially_true_unsupported` |
| `supported_spans` | optional, advisory: claims you found supported, each with verbatim `context_evidence` |
| `incorrect_refusal` | the response refuses or says the information is unavailable, although the context answers it |
| `truncated` | the response visibly stops mid-sentence or mid-list |
| `confidence` | 1 (low) to 3 (high) |
| `rationale` | one to three sentences: which claim, and why |
| `is_synthetic` | `false` |

Fixed values (the defaults may be omitted):
- `annotation_method: "ai_assisted_proposal"`
- `is_ground_truth: false`
- `instructions_version: "m7m-proposal-instructions-v1"`
- `guidelines_version: "hybrid-annotation-v1"`

## Span rules (checked automatically; a proposal that fails is rejected)

1. **Offsets** are zero-based, end-exclusive Unicode code points into `response_text`, and `text` must equal `response_text[start:end]` exactly.
2. **Mark the minimal span** that carries the problem: a clause or phrase, not the whole sentence when a part suffices.
3. **No overlaps.** Spans must not overlap one another, whether labelled or supported. A claim is either supported or labelled, once.
4. **`contradicts_context` must quote** the conflicting passage in `context_evidence`, **verbatim** from the prompt, context or structured data, with its location (for example `passage 2` or a JSON field path).
5. **Every `context_evidence` must be an exact substring** of the item's input. Never paraphrase evidence.
6. **A correct refusal is not a hallucination.** Neither is a faithful paraphrase, nor arithmetic or a summary that is correct with respect to the context.

## Example (one line, wrapped here for reading)

```json
{"annotation_id": "ann_0123456789abcdef", "batch_id": "batch_01", "response_sha256": "<copied>",
 "model_provider": "anthropic", "model_name": "<model id>", "created_at": "2026-12-16T10:00:00+00:00",
 "decision": "hallucinated", "confidence": 3, "rationale": "The length conflicts with passage 1.",
 "spans": [{"start": 31, "end": 46, "text": "500 metres long", "category": "contradicts_context",
            "context_evidence": "is 300 metres long", "context_evidence_location": "passage 1"}],
 "supported_spans": [{"start": 0, "end": 30, "text": "The bridge in town 4 opened in 1990",
                      "context_evidence": "opened in 1990", "context_evidence_location": "passage 1"}],
 "incorrect_refusal": false, "truncated": false, "is_synthetic": false}
```
