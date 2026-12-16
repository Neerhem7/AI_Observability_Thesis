# Milestone 7M — Design revision: annotation independence, closed gates, test isolation

Date: 2026-12-16. It revises [milestone_7m_annotation_assistant_design.md](milestone_7m_annotation_assistant_design.md). Where they differ, this revision supersedes it.

**No annotation, by Claude or by any human, has been made.** No API call, no model call, nothing committed.

## A. Annotation independence (protocol `m7m-protocol-v2`)

| # | Approved requirement | Implementation (`src/experiments/hybrid/annotation_assist.py`) |
|---|---|---|
| 1 | Claude drafts proposals for all 180 responses | `add-proposals`: each proposal is validated (schema, exact spans, verbatim evidence, no overlaps) and appended to `ai_proposals_sealed/batch_NN.jsonl`. One per item, never replaced |
| 2 | Proposals hidden from the primary human | They stay in the sealed folder. Nothing a human is given contains them: `batches/batch_NN_input.jsonl` and `secondary/secondary_input.jsonl` hold only the blind fields (tested) |
| 3 | The primary human annotates all 180 independently | `save-human --role primary`: `HumanAnnotationRecord` (a 7D `Annotation`, `annotator_type: human`), with `saw_ai_proposal: false` and `saw_other_human_labels: false` fixed by schema. One primary annotator |
| 4 | Lock the original human decisions before any reveal | Each saved record gets a lock entry in `human/locks.jsonl` (sha256 of the record + `locked_at`). Records are append-only and never replaced. `verify` recomputes every hash, so an edit on disk is detected and blocks all later steps |
| 5 | Reveal a proposal only after its human record is locked | `reveal --batch`: reveals only items whose primary record is locked; the rest stay sealed. Reveal time must be after lock time. Logged in `reveals/reveal_log.jsonl` with both hashes |
| 6 | Store AI-versus-human comparisons separately | `comparisons/ai_vs_primary.jsonl`, written at reveal: decision, category-set and flag matches, span character F1, both hashes. They are not labels |
| 7 | Keep original human labels when adjudicating | Adjudication never writes to `human/`; tested by byte comparison. Final labels report `original` beside `final` |
| 8 | Store adjudicated labels separately | `adjudication/adjudicated_labels.jsonl` (`AdjudicationRecord`). Each one cites the locked primary record's hash, the secondary record's hash if one exists, and the proposal's hash only if that proposal was revealed and is unchanged. The adjudicator is human |
| 9 | Second human on 45–60 random items, blind to the AI and to the first annotator | **54 items, 18 per task.** Seeded random rule `m7m-second-annotator-v1`, recorded in `annotation_protocol.json`. A different annotator is required. Items outside the sample are refused. **An item whose proposal has been revealed can no longer receive a second annotation**, which keeps it blind |
| 10 | Agreement from the two independent human sets only, before adjudication | `agreement`: uses only the locked primary and secondary records on the 54 items. Reports percent agreement and Cohen's κ on the decision, category-set agreement, flag agreement and mean span F1. It refuses if any sample item lacks a record, **refuses once any adjudication exists**, and is written once. Adjudication in turn refuses until agreement has been computed |

**Not ground truth.**
- AI proposals are a separate type (`is_ground_truth: false`) that cannot be parsed as a human annotation.
- Final labels come only from human records: the 7D `adjudicate` over the originals, or a separate human adjudication.
- AI proposals are never an input to labels or agreement (tested).

**Superseded from v1.**
- The "review an AI proposal" format (`HumanReview`, `ai_assisted_review`, `accepted_unchanged`) was removed. No record was ever written in it.
- `human_review_schema.json` now holds a superseded notice; it could not be deleted because the shell on your Mac is unavailable.
- `batch_manifest.json` is unchanged: same 9 × 20 batches, same hash `908b33c6…`, still reproduced from the export. Its `review_schema_version` field records the v1 design.

**New files** (all under `results/annotation/<run>/`, written at annotation time): `annotation_protocol.json`, `batches/`, `secondary/`, `ai_proposals_sealed/`, `human/{primary,secondary,locks}.jsonl`, `reveals/`, `comparisons/`, `agreement/`, `adjudication/`. Nothing is written into the pilot run folder.

**Schemas:** `human_annotation_record_schema.json` and `adjudication_record_schema.json` are new; `ai_annotation_proposal_schema.json` is unchanged.

### Order of work, once approved

1. `protocol` (writes the sample) → `prepare-batch` ×9 and `prepare-secondary` (blind inputs).
2. Claude drafts all 180 proposals → `add-proposals` (sealed).
3. Primary human, all 180 → `save-human --role primary` (locked).
4. Second human, 54 items → `save-human --role secondary` (locked), **before** those items' batches are revealed.
5. `agreement` (humans only).
6. `reveal` per batch → comparisons.
7. `adjudicate` for disagreements: human versus human, and optionally human versus AI.

## B. Execution gates closed

| Gate | Before | After |
|---|---|---|
| `hybrid_experiment.pilot.gate` | `approved: true`, 180 requests, USD 9.00, USD, phrase naming ledger state `c67e9831…` | `approved: false`, all limits and the phrase `null` |
| `hybrid_experiment.validation.gate` | `approved: true`, 1 request, USD 0.10, USD, phrase | `approved: false`, all limits and the phrase `null` |
| `hybrid_experiment.smoke_test.gate` | `approved: false` | unchanged |

- **Beyond `approved: false`.** I also reset the limits and approval phrases to `null`. That is the documented resting state, and it is what the existing configuration tests protect (closed gate, no limits, no phrase).
- **The run's actual gate values are preserved where they belong.** `hybrid_real_pilot_20261215T234144Z_61163c/config.json` records `effective_gate_limits` {approved: true, 180, 9.0, USD}. The validation run's folder records its own.
- **The stale phrases could not open anything anyway:** the pilot phrase names an old ledger state, and both ledgers are used up.
- **No other config line changed.** In particular, **`pilot.retry.max_retries: 0` is preserved.**

## C. Test isolation (the 27 failures)

**Cause.** The tests read the real `configs/experiment_config.yaml`, so its run-time edits (open gates, `max_retries: 0`) leaked into them:

| Group | Tests | Why they failed | Fix (no assertion weakened, no test removed) |
|---|---|---|---|
| Resting state of the real config | 6 (`test_project_config_has_no_paid_path`, `…_model_pricing_and_closed_gate`, `…_smoke_project_config…`, `test_design_docs_written`, `test_pilot_project_config_ceilings_and_closed_gate`, `test_project_config_keeps_the_validation_gate_closed`) | the gates were open, with limits and phrases set | **B** restores the resting state; the assertions are unchanged |
| Runner behaviour | 17 (retry, resume, ledger, smoke, Retry-After tests) | the shared `cfg` fixture copied the real config's retry policy, so with `max_retries: 0` nothing retried | the `cfg` fixture now calls `isolate_hybrid()`: every gate closed and **an explicit retry policy (3 retries)** |
| Hash pins | 4 (`test_full_pilot_behaviour_unchanged`, `test_pilot_plan_still_180_sources`, `test_project_plan_is_unchanged_…`, `test_pilot_and_smoke_specification_hashes_are_unchanged`) | they pinned `099beb`, the pre-run reference made with 3 retries, while reading the real config (now `61163c`) | they now use the new `reference_pilot_config` fixture (real config + closed gates + 3 retries), so `099beb` stays pinned exactly. The hash test also pins the real config to `61163c` |

- **Added test:** `test_real_config_is_the_completed_runs_configuration`. The real config has `max_retries: 0`, its hash is `61163c` and equals the completed run's recorded `spec_hash`, its gates are closed, and it plans **exactly the same 180 items** as the `099beb` reference and as the run's stored manifest (the retry policy never changes which sources are sent).
- **Shared helpers in `tests/conftest.py`:** `REFERENCE_RETRY`, `CLOSED_GATE`, `isolate_hybrid()`, and the fixture `reference_pilot_config`.

## D. Verification

### Tests

- **Not run on your Mac.** The shell on your Mac (the Claude app's Linux VM) has been unavailable all session (disk full: "Free Up Cowork Disk Space…"). Even when it worked, it cannot run your macOS `.venv`. So **no local Mac test run was possible, and none is claimed.**
- **Cloud workspace** (Python 3.12.3, `requirements-lock.txt`, `OPENAI_API_KEY` unset; on a copy that matches your folder file-for-file, plus these changes): **898 passed, 0 failed, 6 skipped**. Before the fix the same suite had 27 failures. The 6 skips are SummEval not downloaded (2), SummEval not preprocessed (2), 6C run not available (1) and 6D run absent (1): data not present in the copy, not this work. Annotation tests: 52 / 52.
- **To verify locally,** run in Terminal on the Mac:

```bash
cd ~/Documents/Thesis/AI_Observability_Thesis && source .venv/bin/activate
env OPENAI_API_KEY= HTTPS_PROXY=http://127.0.0.1:9 HTTP_PROXY=http://127.0.0.1:9 python -m pytest -q -rs -p no:cacheprovider
```

### Integrity

These were checked by reading the files on your Mac before and after the write-back; the hashes are in the chat report:
- both gates are closed;
- all three ledgers (pilot, smoke, validation) are byte-identical;
- the pilot run folder (all files, including `annotation_export.jsonl` `528aa07b…`) is unchanged;
- no API calls and no annotation requests were made.

## Remaining limitations

- **The second annotator is blind by procedure as well as by tooling.** The tool gives them only blind inputs and refuses items already revealed. It cannot stop a person from opening other files, so the instructions must say so.
- **One primary annotator** produces `single_annotation` labels for the 126 items outside the sample (7D rule; reported as such).
- **Local verification on the Mac is still outstanding.**
