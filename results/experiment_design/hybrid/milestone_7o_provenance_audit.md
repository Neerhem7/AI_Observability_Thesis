# Milestone 7O — AI proposal independence and provenance audit

Date: 2026-12-16. Run: `hybrid_real_pilot_20261215T234144Z_61163c`. Scope: the 180 sealed AI proposals (`ai_proposal_generation/run_01`, 9 sessions × 20 items).

**What this audit did not do:**
- It revealed no proposal and made no AI-versus-human comparison.
- It regenerated nothing.
- It modified no human record, lock, sealed proposal, pilot file or ledger.
- It reports proposal *content* nowhere: only hashes, counts and identifiers.

## Summary

| Independence class | Proposals | Annotation IDs |
|---|---|---|
| **Proven independent** (access to human information technically excluded and logged) | **0** | — |
| **Possible exposure** (a specific human label for this item was readable by its session) | **1** | `ann_50891ecd2431af1b` (batch_09, item 20) |
| **Independence cannot be verified** (no evidence of exposure, but access was not technically excluded or logged) | **179** | all other items of batches 01–09 |
| **Compromised** (positive evidence that human information was accessed or used) | **0** | — |

**Integrity: all verified on the real folder on the Mac.**
- **Inputs:** the 9 input files equal a fresh blind build from the export and the generation manifest.
- **Proposals:** 180 of 180 sealed proposals match their recorded sha256.
- **Human locks:** 180 of 180 human records match their lock hashes and the amendment snapshot. 0 revealed; reveal not approved.

## 1. The attachment that contains a human decision

These are the chat attachments present in the cloud workspace during generation, all in `/mnt/user-data/uploads/`, read-only:

| File | Content | Human annotation information |
|---|---|---|
| `e838b7b2-attachment.txt` | App screen for **`ann_50891ecd2431af1b`** (Summary, batch_09 item 20, 180 of 180) after locking | **Yes:** the locked decision, flags, confidence, the full explanation, the lock time and the record sha256 |
| `5695e7a1-attachment.txt` | App screen for `ann_ad3be977ca68e8e4` (batch_01), before any decision | No: blind item text and empty form |
| `67863489-attachment.txt` | App screen for `ann_f515bbc48bfdbfb5` (batch_07), before any decision | No: blind item text and empty form |
| `64a5a95e-image.png` | The confidence dropdown with "3" selected | Marginal: one confidence value for an **unidentified** item. No ID, decision or text. It cannot be linked to a proposal. |
| `c36d6d59-image.png` | Sign-in screen | No |

The uploads folder is read-only, so the planned quarantine of `e838b7b2` failed: the encryption ran, but the original could not be deleted. It was therefore readable by every session during generation.

## 2. Evidence examined

| Source | Available? | What it shows |
|---|---|---|
| Session transcripts / tool-call logs for the nine sessions | **No.** No transcript files were persisted (`/root/.claude/projects` holds only 5 tool-output spill files). | — |
| The prompts given to the sessions (in the orchestrating conversation) | Yes | They contain no annotation ID, human label, explanation or confidence. The sessions were started fresh (not forked), so they inherited no conversation context. |
| Read access times | Unusable | `e838b7b2` still shows atime = arrival time (17:42:04), although the orchestrator itself demonstrably read it at 17:48. Reads on this overlay do not update atime. On the Mac, `human/*.jsonl` atime is still the last-lock time despite many later reads. |
| Every file written anywhere on the cloud filesystem during the generation window (17:48:30–17:53:30) | Yes | Written by the sessions: only `proposal_gen/drafts|proposals|reports|scratch` and the harness's 5 tool-output spill files. Everything else was the orchestrator's own documentation. **No copy of any human data, and nothing outside the allowed areas.** |
| The 5 spill files | Yes | These are the harness's saved outputs of oversized commands, attributed by annotation ID to batches **04, 05, 06, 07 and 08**. Each contains only its own batch's blind input. |
| Scratch scripts (`make.py`, `show.py`, `write.py`) | Yes | They reference only their own batch's input and draft paths. No subprocess, network or directory walking. Batch_07 left no script. |
| A scan of all 85 session artefacts (drafts, proposals, reports, scratch, spill files) | Yes | It searched for upload file names, human file and folder names, the annotator ID, UI strings of the locked screen, the record hash prefix, and 6-gram overlap with the leaked human explanation. **No hit**, apart from: one 6-gram (`on all 30 charges, and`) that occurs in the item's own source article; and the word "reveal", which appears in source articles. |
| Whether the sealed proposals reproduce from the sessions' drafts | Yes | 180 of 180 sealed proposals are reproduced exactly by re-converting the drafts. The drafts were written by the sessions at 17:51:17–17:51:44, while the orchestrator ran only a `sleep`, so nothing was altered after drafting. |
| Self-reports | Yes, but **unreliable** | All nine claim they read only the allowed files. Two sessions (batches 05 and 08) reported "no exceptions" although the harness created spill files from their commands, so the self-reports are incomplete. Batch 09's reported `/tmp/b9.txt` cannot be verified, because the file no longer exists. |

## 3. Possible access paths per session

| Path | batch_09 | batches 01–08 |
|---|---|---|
| Inherited conversation context | excluded (fresh sessions; prompts contain no human data) | excluded |
| Human data in the cloud workspace | **`e838b7b2` was readable and concerns item 20 of this batch** | `e838b7b2` was readable but concerns no item of theirs. `64a5a95e` is unattributable. |
| Human records on the Mac (`human/primary.jsonl`, `locks.jsonl`) through the device-bridge tools | possible: the sessions were general-purpose agents, and the device tools were not technically removed | possible, for the same reason |
| Evidence of any access | none found | none found |

## 4. Classification rationale

- **Possible exposure (1):** `ann_50891ecd2431af1b`.
  - Its exact human label and explanation were readable by the session that drafted its proposal.
  - The audit found no trace of access, but reads leave no trace here, so exposure cannot be excluded.
- **Cannot be verified (179):**
  - What argues against exposure: the artefacts are clean, no out-of-scope writes occurred, and the scripts touched only allowed paths.
  - What prevents verification: no tool-call logs exist, reads are not recorded, and each session could in principle reach the human records on the Mac. Self-reports were shown to be incomplete, so they are not accepted as proof.
- **Proven independent (0):** proof would require either a sandbox without access to any human data or a complete tool-call log. Neither existed.

## 5. Recommended corrective action (none executed; your decision)

1. **Do not approve the comparison yet.**
2. **Minimum, if run_01 is kept:**
   - Flag `ann_50891ecd2431af1b` as *possible exposure*. Report the comparison on the 179 other items, and give the 180-item figure only as a sensitivity analysis.
   - State in the thesis that the proposals' independence is procedural, not verified: fresh sessions, blind inputs, clean artefacts, no access logs.
3. **Recommended, for verifiable independence:** generate a second proposal set, `run_02`, *before any reveal*, under conditions that make independence provable:
   - a workspace containing **only** the blind generation folder, with no chat attachments and no access to the Mac;
   - persisted tool-call transcripts kept with the proposals;
   - the same model, instructions and validation.

   Because sealed proposals are append-only (one per item), run_02 needs its own sealed namespace, for example `ai_proposals_sealed_run02/`. That is a small code and protocol change. Run_01 stays untouched and is reported as superseded or secondary. Whether run_02 becomes the primary proposal set must be decided before any reveal.
4. **For the rest of the project:** don't paste screens of locked or in-progress annotations into a chat that is also used for AI work on the same items.

## 6. Limitations of this audit

- **Absence of evidence is not proof.** The audit cannot prove that a read did *not* happen, because no read logs exist.
- **Unidentified confidence value.** The confidence screenshot cannot be attributed to an item.
- **Mac-side access.** Access through the device bridge to the Mac cannot be examined from the cloud side, and Mac file access times are not updated.
- **Who ran the audit.** The orchestrating assistant had seen `ann_50891ecd2431af1b`'s human label, because the user pasted it. The orchestrator did not edit any draft or proposal; the sealed records reproduce exactly from the sessions' drafts.
