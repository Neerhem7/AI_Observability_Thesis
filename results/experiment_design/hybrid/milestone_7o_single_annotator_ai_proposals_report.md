# Milestone 7O — Single-human-annotator design (Amendment 01) and sealed AI proposals

Date: 2026-12-16. Run: `hybrid_real_pilot_20261215T234144Z_61163c`. Builds on 7M (protocol `m7m-protocol-v2`) and 7N (annotation app).

**Not done:**
- No AI proposal has been revealed.
- No AI-versus-human comparison has been made.
- No agreement statistic has been computed.
- No paid API call was made.
- The pilot run, the dataset and splits, the experiment configuration and the budget ledgers are unchanged.

## 1. Design decision (Amendment 01)

The thesis uses a **single human annotator**. The primary human annotated and locked all 180 responses blind (7N app). The decision is recorded in a separate write-once file, `annotation_protocol_amendment_01.json` (sha256 `a4a1c337…`). The v2 protocol file is not rewritten.

| Rule | Effect |
|---|---|
| No second annotator | The 54-item sample in `annotation_protocol.json` stays recorded as *planned, not performed*. `save_human --role secondary`, the second-annotator workspace, `build-package` and `import-records` are refused. |
| No agreement | `agreement` is refused. No Cohen's κ is computed and **no inter-annotator reliability is claimed**. |
| Final labels | The primary human's locked records (7D status `single_annotation`), unless a separate human adjudication is made later. |
| AI proposals | Blind, sealed, AI-generated and never ground truth. |
| Reveal gate | `reveal`, in the CLI and the app, is refused until `reveal_approval.json` exists. It is written only by `approve-reveal` with the exact phrase *"I approve AI-versus-human comparison for this run"*. It does not exist. |
| Snapshot | The amendment stores the hashes of `human/locks.jsonl`, `human/primary.jsonl` and all 180 lock hashes. `verify-human-snapshot` re-checks them. |

The guidelines (`hybrid-annotation-v1`) are unchanged: only the procedure changed, so `guidelines_version` was not incremented.

## 2. AI proposal generation

**Generator:** nine fresh subagent sessions of **`claude-opus-5-5`** (provider `anthropic`), one per batch of 20, run inside this Claude workspace.
- No API key was used and no paid call was made.
- None of the sessions inherited the conversation in which the human annotation was discussed.
- No other model was substituted. All 180 proposals carry the same self-reported model ID, and `seal` refuses mixed models.

**Inputs:** each session received only:
- its blind batch file `inputs/batch_NN_input.jsonl`, byte-identical to 7M `prepare-batch`, holding only `annotation_id`, `task_type`, `instruction_prompt`, `question`, `context_text`, `structured_data`, `response_text`, `response_sha256` and `guidelines_version`;
- `ai_proposal_instructions.md` (`m7m-proposal-instructions-v1`), the guidelines and the proposal schema.

**Tooling (`src/experiments/hybrid/annotation_proposals.py`):**
- `prepare` builds the blind folder from the verified export.
- `validate` converts drafts (span text → offsets) and runs the unchanged `validate_proposal`: schema, exact span text, 7D categories, verbatim evidence and no overlaps.
- `seal` re-validates all 180 and seals them through the unchanged `add_proposals`.
- Every file it opens goes through `guarded_path`. That refuses `human/`, `app_state/`, `reveals/`, `comparisons/`, `agreement/`, `adjudication/`, `imports/`, `uploads/` and the known human file names, including the amendment, because it holds the lock snapshot.

| Result | Count |
|---|---|
| Proposals generated and valid | **180** (9 batches × 20; every batch valid at the first validation) |
| Failed or invalid | **0** |
| Sealed through `add_proposals` | **180** |
| Revealed | **0** |
| Marked `is_ground_truth: false`, `annotation_method: ai_assisted_proposal`, `is_synthetic: false` | 180 / 180 |

The distribution of the AI decisions is deliberately not reported here: reporting it would be a partial reveal before approval.

## 3. Integrity checks (on the real folder on the Mac)

| File | sha256 before | sha256 after sealing |
|---|---|---|
| `human/locks.jsonl` | `ac2cc761…f839c2` | `ac2cc761…f839c2` (unchanged) |
| `human/primary.jsonl` | `3b23d4e9…03496f` | `3b23d4e9…03496f` (unchanged) |
| 180 primary lock hashes (combined) | — | `fdce5290…2566d4`, equal to the amendment snapshot |
| `batch_manifest.json` / `annotation_id_map.jsonl` / `annotation_protocol.json` | `0ca68e5c…` / `d7b5e97b…` / `12cabdf7…` | unchanged |
| pilot `annotation_export.jsonl` | `528aa07b…` | unchanged; all 11 run files match `file_hashes.json` |

- `verify` reports 180 primary and 0 secondary locks, all hashes matching.
- `verify-human-snapshot` reports ok.
- `status` reports 180 sealed, 0 revealed, design `single_human_annotator`, reveal not approved.
- No `reveals/` or `comparisons/` folder exists.

## 4. Output paths

Everything is under `results/annotation/hybrid_real_pilot_20261215T234144Z_61163c/`:

| Path | Content |
|---|---|
| `annotation_protocol_amendment_01.json` | the amendment and the human hash snapshot |
| `ai_proposals_sealed/batch_01.jsonl` … `batch_09.jsonl` | the 180 sealed proposals (append-only) |
| `ai_proposal_generation/generation_record.json` | model, counts, sealed-file hashes and the sha256 of every proposal |
| `ai_proposal_generation/run_01/` | provenance: `GENERATION_MANIFEST.json`, `inputs/`, `docs/`, `drafts/`, `proposals/`, `reports/batch_NN_ok.json`, `scratch.tar.gz` (the sessions' helper scripts and dumps of their own inputs) |

## 5. Tests

**Environment:** Python 3.11.18 in the cloud workspace, on a copy of the code. The Mac's Linux VM could not install pytest because its disk is full. The real-folder checks were therefore run there with the CLI (section 3).

| Suite | Result |
|---|---|
| `tests/test_annotation_proposals.py` (new) | **30 passed, 1 skipped.** The skip is the real-folder test, which needs the Mac folder; its checks ran there via `verify-human-snapshot` and `status`. |
| `tests/test_annotation_app.py` | 37 passed |
| `tests/test_annotation_second_annotator.py` | 13 passed |
| `tests/test_annotation_assist.py` | 51 passed, 1 failed. The failure is `test_feature_code_does_not_reference_the_assistant`: `features.py` was not copied to the test workspace. It is an environment gap, not a code failure. |

**New tests cover:**
- **No human access, in a separate process:** an audit hook records every file open and directory listing during `prepare`, `validate` ×9 and `seal`. No human record, lock, app-state, reveal, comparison, adjudication or amendment file is touched.
- **Guarded paths:** `guarded_path` refuses those areas.
- **Static check:** the generator module never calls a human accessor.
- **Blind inputs:** they equal 7M `prepare-batch` and contain no human explanation, decision or confidence.
- **Human data unchanged:** sealing leaves `human/` byte-identical, with all 180 lock hashes the same and the snapshot verified. Any change, even a blank line, is detected.
- **Proposal records:** sealed proposals are AI, not ground truth, cannot be parsed as a human `Annotation`, and cannot be sealed twice.
- **Validation:** ten kinds of invalid draft are rejected, and nothing is sealed.
- **Seal refusals:** missing items, mixed models and tampered inputs are refused.
- **The amendment:** it requires all 180 locked and nothing revealed, and is write-once and tamper-evident. It closes the second-annotator path, agreement, the package and the secondary app. Reveal is refused in the workspace and the app until approval, and the approval phrase must be exact.

## 6. Protocol risks and limitations

1. **Single annotator.** There is no reliability estimate, and label noise cannot be quantified. Results must say so (see `limitations_and_unresolved_decisions.md`).
2. **The subagents' blindness is enforced by tooling and instructions, not by sandboxing.**
   - What is guaranteed:
     - The generator code cannot read human data (tested).
     - The sessions received only blind files.
     - The workspace they ran in held no human records.
   - What is not guaranteed: the sessions had general tools. The workspace still contained one read-only pasted chat attachment, which shows one item's locked decision and explanation (`ann_50891ecd2431af1b`). It could not be removed.
   - What the sessions reported: all nine read only the allowed files and used no tools that reach the Mac. Three noted harmless deviations: a tool-output spill file and a temporary `/tmp` dump, each holding only their own batch input.
   - No independent audit log of the sessions' tool calls exists.
3. **Same model family.** The proposer runs the same model as the assistant that built the tooling. Its context is independent, but its vendor is not.
4. **Reported model ID.** The model identity is self-reported by each session from its own system prompt. It is consistent across all nine, and the subagents were configured to inherit this session's model.

## 7. Next step (needs your explicit approval)

The AI-versus-human comparison is not run. When you approve it, run:

```bash
python -m src.experiments.hybrid.annotation_assist approve-reveal \
  --run-dir results/experiments/hybrid/real/hybrid_real_pilot_20261215T234144Z_61163c \
  --confirm "I approve AI-versus-human comparison for this run"
```

Then reveal per batch (`reveal --batch batch_NN`) or per item in the app. Comparisons go to `comparisons/ai_vs_primary.jsonl`, separate from the labels, and they measure assistant accuracy against one human. They are **not** inter-annotator agreement.
