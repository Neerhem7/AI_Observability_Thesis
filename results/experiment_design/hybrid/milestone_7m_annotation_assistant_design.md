# Milestone 7M — Human-supervised AI annotation assistant: design

Date: 2026-12-16. Status: **design and tooling only; no annotation has been made.** Real annotation starts only after this design is approved.

**No API calls, no model calls, nothing committed.**

## 1. What was inspected

| Item | Finding |
|---|---|
| Pilot run `hybrid_real_pilot_20261215T234144Z_61163c` | 180/180 requests succeeded, 0 failures; all `completed`; USD 0.483814 reconciled from usage; integrity audit **20/20 passed**, including `annotation_export_is_blind` |
| Spec hash `61163c` (was `099beb`) | Caused by the config change `pilot.retry.max_retries: 3 → 0` made before the run. Plan, sources and prompts are unchanged; the stored manifest reproduces |
| `annotation_export.jsonl` | 180 rows, 60 per task. sha256 `528aa07b…` matches the run's `file_hashes.json`. Every `response_sha256` matches its text and `responses.jsonl`. Fields: task, instruction prompt, question (QA), context or structured data (Data2txt), response, its hash, `guidelines_version`. No model, source id, split, telemetry, label or feature |
| 7D schema (`annotation_schema.py`, `hybrid-annotation-v1`) | Human-only by design: `AnnotatorType = {human}`, `reject_model_annotations`. Spans of `unsupported` / `contradicts_context` (cited evidence required) / `potentially_true_unsupported`; flags `incorrect_refusal`, `truncated`; decision `hallucinated` / `not_hallucinated` / `not_assessable`; `adjudicate`, `derive_targets`, `cohen_kappa` |
| 7D guidelines (`annotation_guidelines.md`) | Blind to telemetry; minimal spans with exact offsets; recommends a second independent human on ≥ 20 % of responses; adjudication by a third person |
| Existing annotation tools | None beyond the schema and the export. The AST audit keeps feature and telemetry code free of annotation objects |

**Issue to flag (not changed):** `configs/experiment_config.yaml` still has `pilot.gate.approved: true` and `validation.gate.approved: true`. Nothing more can be spent:
- the pilot ledger is at 180/180 attempts, and its approval phrase names an earlier ledger state;
- the single validation attempt is used up.

Even so, closing both gates restores the documented resting state. While they are open, two existing tests fail (see §7).

## 2. How the existing schema is reused

The 7D schema is **not modified**. Two thin record types are added around it in `src/experiments/hybrid/annotation_assist.py`.

| Record | Built from | Purpose |
|---|---|---|
| `AIAnnotationProposal` (`hybrid-ai-proposal-v1`) | 7D `Decision`, `AnnotatedSpan` (same categories and evidence rule) and flags; adds advisory `supported_spans`, `confidence`, `rationale`, model identity | AI **draft**. Fixed `annotation_method: ai_assisted_proposal` and `is_ground_truth: false`. A different type: it cannot be parsed as a 7D `Annotation`, and it is never passed to `adjudicate` |
| `HumanReview` (`hybrid-human-review-v1`) | wraps an unchanged 7D `Annotation` (`annotator_type: human`) | The human label plus its provenance: `review_mode` (`blind_first` or `ai_assisted_review`), `action` (`independent`, `accepted_unchanged` or `corrected`), and the sha256 of the reviewed proposal |
| Final labels | 7D `adjudicate` over human annotations only | `label_provenance`: `human_blind`, `human_after_ai_proposal` or `mixed` |

The request asks for supporting, unsupported and contradicting spans. The 7D schema has no "supported" category, so supporting claims go into the proposal's separate, advisory `supported_spans`. Unsupported and contradicting claims use the 7D categories exactly. Supporting spans never become labels.

## 3. Data flow and files

```
results/experiments/hybrid/real/<run>/annotation_export.jsonl   (read only, verified by hash + audit)
results/annotation/<run>/
  batch_manifest.json          9 x 20 anonymised ids, task counts, per-batch content hash, export hash
  annotation_id_map.jsonl      annotation_id -> request_id (merge key; never part of a batch)
  batches/batch_NN_input.jsonl blind items for one batch (written once, at annotation time)
  ai_proposals/batch_NN.jsonl  AI proposals, append-only, one per item, never replaced
  human_reviews/batch_NN.jsonl human reviews, append-only
```

- **Nothing is written into the run folder.** The export, the dataset, the splits, the results and the pilot ledger are only read.
- **Anonymised id:** `ann_` + `sha256('hybrid-annotation-m7m-v1|<request_id>')[:16]`. It is stable, but cannot be linked to telemetry, requests or source ids without the map file.
- **Shown to an annotator (AI or human):** `annotation_id`, `task_type`, `instruction_prompt` (the exact prompt the generator received), `question`, `context_text` / `structured_data`, `response_text`, `response_sha256`, `guidelines_version`. Any key from a forbidden list (request or source ids, model, split, partition, context group, corpus, telemetry, cost, labels, spans, features, injection or fault metadata) aborts the build.
  - The task type and the original prompt are included because the guidelines judge a response against the exact prompt it answered. Neither reveals the model, split or any label. They can be dropped if you prefer.

## 4. Batches (`m7m-batch-v1`)

- **Rule:** within each task, ids are ordered by `sha256('42|m7m-batch-v1|<task>|<annotation_id>')`. The tasks are then interleaved round-robin and cut into nine consecutive blocks of 20.
- **Inputs:** only the seed, the task and the anonymised id. No label, split, model, response or outcome is used.
- **Dry run on the real export:** 180 items, 9 × 20, every id exactly once, files written: 0.

| Batch | Data2txt | QA | Summary |
|---|---|---|---|
| 01, 04, 07 | 7 | 7 | 6 |
| 02, 05, 08 | 7 | 6 | 7 |
| 03, 06, 09 | 6 | 7 | 7 |

- **Manifest written:** `batch_manifest.json`, with `manifest_sha256` `908b33c6…` and export `528aa07b…`.
- **Before every later command,** the stored manifest must be reproduced from the export; any edit is refused.

## 5. Validation (every AI proposal and every human review)

- **Schema:** strict JSON (unknown fields rejected), timezone-aware timestamps, a confidence value, and the fixed method, ground-truth, instructions-version and guidelines-version values.
- **Content:**
  - ids and response hash match the item; the batch id matches;
  - span `text` equals `response[start:end]`;
  - every `context_evidence` is **verbatim** in the item's prompt, context or structured data;
  - a contradiction cites evidence (7D rule);
  - decision and spans are consistent (7D rule);
  - spans do not overlap.
- **Immutability:**
  - proposal files are append-only, one proposal per item, ever;
  - each review pins `sha256(proposal)`, so any later edit to a proposal invalidates its reviews;
  - manifest, map and batch inputs are written once and never overwritten.
- **Honest actions:** `accepted_unchanged` is valid **only** if the human label equals the proposal (decision, span offsets and categories, flags), and `corrected` only if it differs. Nothing is accepted by default.

## 6. Research safeguards

| Safeguard | How it is enforced |
|---|---|
| AI proposals are not ground truth | separate type; `is_ground_truth: false`; never accepted by `Annotation`, `adjudicate` or `final_labels` |
| No human agreement on AI labels | `agreement_eligible()` returns only `blind_first` human annotations; AI-assisted human labels are excluded too (anchoring) |
| No historical RAGTruth labels | the module never reads `ragtruth_responses` or `ragtruth_spans` (tested); the export has no label fields (verified by field set and the run audit) |
| No change to the export, dataset, splits, results or ledgers | read only; outputs go to `results/annotation/`; tested by byte comparison |
| No OpenAI or other API requests | the module imports no provider or network library (AST test) |
| No automatic approval | a human label exists only as an explicit `HumanReview` with a named human `annotator_id` |
| Versions and timestamps | `guidelines_version`, `instructions_version` and the schema versions on every record; `created_at` / `reviewed_at` / `annotated_at` required, with time zone |

## 7. Tests and results (cloud workspace, not local Mac verification)

- **New file:** `tests/test_annotation_assist.py`, 43 tests. **43 / 43 passed.** They cover:
  - batching: 9 × 20, 6–7 per task, every id once, deterministic, independent of row order;
  - anonymisation: no pipeline id in any blind item; the blind field set is exact;
  - export verification: hash mismatch, failed audit and extra (leaking) fields are each refused;
  - write-once behaviour: the export is unchanged; `plan` / `prepare-batch` never overwrite; a changed manifest is refused; `dry-run` writes nothing;
  - the real export: 9 × 20 with no request id or model name in any blind item;
  - proposal validation: 6 content errors and 10 schema errors are rejected;
  - separation: a proposal can never parse as a human `Annotation`;
  - immutability: proposals are append-only, and editing one breaks its reviews;
  - review rules: blind and assisted reviews, accept versus correct honesty, and 5 schema errors;
  - final labels: humans only, with provenance;
  - the CLI reports missing proposals;
  - safety by construction: no network or SDK imports, no historical-label reads, no reference from feature code.
- **Full suite with your current config:** 861 passed, **27 failed**, 6 skipped. The skips are SummEval and 6C/6D data that were not in the cloud copy.
  - **All 27 failures come from the config edits made for the run:** `pilot.retry.max_retries: 0`, plus `approved: true` on the pilot and validation gates.
    - Some failures are tests that pin the closed gates or the pre-run pilot hash `099beb`.
    - The others are runner tests that take the retry policy from the project config and expect 3 retries.
  - **Evidence:** with only those three settings reverted (gates closed, `max_retries: 3`; nothing else changed), all **342** tests in the affected modules pass, including all 27.
  - No test or config was changed to hide this. **Your decision:**
    - close both gates (the documented resting state);
    - keep `max_retries: 0` to match the run (its `config.json` records it either way), or restore 3;
    - if you keep 0, the retry tests should get their own fixture, which needs your approval.

## 8. Proposed annotation procedure (for approval)

1. **Per batch:** run `prepare-batch` → the AI drafts proposals from the blind batch file and the instructions (`ai_proposal_instructions.md`) → run `validate-proposals` → append to `ai_proposals/`.
2. **Human pass:**
   - **Recommended:** annotate about 20 % of items (stratified by task, for example batches 01 and 05) **blind first**, before opening their proposals.
   - Review the rest in `ai_assisted_review` mode.
   - Validate with `validate-reviews`.
3. **Second human** (recommended by 7D), blind, on the same ≥ 20 % subset for agreement (Cohen's κ etc., humans only). Disagreements go to an adjudicator (7D rule).
4. **Report** the labels by provenance (blind versus after an AI proposal), and **report AI-proposal-versus-human agreement separately**, as the assistant's accuracy. It is never inter-annotator agreement.

## 9. Limitations and open decisions

- **Human labels made after seeing a proposal may be anchored.** That is why provenance is recorded and the blind-first subset is recommended.
- **Who runs the AI annotator, and with which model,** is recorded per proposal (`model_provider`, `model_name`). This milestone runs none.
- **One human annotator** gives `single_annotation` labels (7D), which are reported as such.
- **Span offsets** count Unicode code points (7D convention). Annotation tools that count UTF-16 units must convert.

## Commands

```bash
python -m src.experiments.hybrid.annotation_assist dry-run --run-dir results/experiments/hybrid/real/hybrid_real_pilot_20261215T234144Z_61163c
# after approval only:
python -m src.experiments.hybrid.annotation_assist prepare-batch --batch batch_01 --run-dir <run>
python -m src.experiments.hybrid.annotation_assist validate-proposals --file <proposals.jsonl> --run-dir <run>
python -m src.experiments.hybrid.annotation_assist validate-reviews --file <reviews.jsonl> --run-dir <run>
```
