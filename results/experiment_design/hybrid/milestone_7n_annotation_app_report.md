# Milestone 7N — Local Streamlit human annotation app: implementation and test report

Date: 2026-12-16. Builds on [milestone_7m_design_revision_report.md](milestone_7m_design_revision_report.md) (protocol `m7m-protocol-v2`).

**No annotation has been made.** No human record, proposal, reveal or adjudication was written to `results/annotation/hybrid_real_pilot_20261215T234144Z_61163c/`. No API or model call was made.

## Deliverables

| File | Status | Purpose |
|---|---|---|
| `src/experiments/hybrid/annotation_app.py` | new | Streamlit UI |
| `src/experiments/hybrid/annotation_app_core.py` | new | Session logic (no Streamlit): blind items, drafts, navigation, lock and reveal through the 7M workspace |
| `src/experiments/hybrid/annotation_app_launch.py` | new | Launcher. Binds 127.0.0.1 only, with usage statistics off |
| `src/experiments/hybrid/annotation_assist.py` | **one change** | `AnnotationWorkspace.reveal(…, only=None)`: an optional filter so that one item's proposal can be revealed and logged right after its lock. The default (whole batch) and the CLI are unchanged |
| `tests/test_annotation_app.py` | new | 37 tests |
| `results/experiment_design/hybrid/annotation_app_README.md` | new | Instructions |
| `.streamlit/config.toml` | new | Second safeguard: loopback, no statistics, no Deploy button |
| `requirements-annotation.txt` | new | `streamlit>=1.40,<2` (optional; the lock file is unchanged) |
| `README.md` | short section appended | Pointer to the app |

**Not changed:**
- the dataset, the splits and the experiment configuration;
- the pilot run folder;
- `batch_manifest.json` and `annotation_id_map.jsonl`;
- the 7D schema (`annotation_schema.py`);
- the human record, proposal and adjudication formats.

## How the requirements are met

| Requirement | Implementation |
|---|---|
| Blind primary annotation | `AnnotationSession.item` returns only `BLIND_FIELDS` and re-checks `FORBIDDEN_KEYS`. The UI reads nothing else. |
| No proposal before the lock | There is no reveal control on an unlocked item. `reveal()` refuses (`not_locked`). The workspace additionally requires reveal time > lock time. |
| Lock before reveal; locked records immutable | Locking goes only through `save_human`, followed by `verify_locks`, under an exclusive file lock (two tabs cannot double-lock). Drafts of locked items are refused, and a second lock is refused by both the app and the workspace. |
| Reveal only the matching proposal; log every reveal | `reveal(batch, only={aid})` writes `reveal_log.jsonl` and `comparisons/ai_vs_primary.jsonl`. Every later viewing is logged in `app_state/primary/proposal_views.jsonl`. Proposal model fields are not displayed. |
| Comparison separate from ground truth | Comparisons stay in `comparisons/`. A test confirms that `final_labels` is unaffected by a revealed, disagreeing proposal. |
| Separate second-annotator workspace | `--role secondary`, fixed per launch. It covers exactly the 54 items of `annotation_protocol.json` (3 × 18, in the `secondary_input.jsonl` order) and refuses all other items. It has no proposal method and never shows primary labels or primary lock status. The two roles need different IDs. |
| Keep the second annotation possible | Primary reveals of sample items are held until the secondary record is locked. Otherwise `save_human` would refuse the blind second annotation. This follows the 7M order of work: step 4 comes before step 6. |
| Schema validation and fingerprints | Records are built and validated with `HumanAnnotationRecord` and `AnnotatedSpan`. Span offsets are computed by the app and checked against the response. The protocol, manifest and id map are checked against the export at start-up. |
| Atomic writes | Drafts and positions use a temporary file, `fsync` and `os.replace`. Records use the unchanged 7M append-only writer. |
| Local only | The launcher passes `--server.address 127.0.0.1 --browser.gatherUsageStats false`, and the app refuses to run otherwise. App modules import no network or provider code. |

## Test results

**Environment:** cloud workspace, Python **3.11.18** (the project's venv version), pydantic 2.14.4, pytest 9.2.0, streamlit 1.68.0. The run used a copy of the project files involved. The real export and the real manifest and id map were used read-only.

```
tests/test_annotation_app.py      37 passed
tests/test_annotation_assist.py   51 passed, 1 failed*
```

\* `test_feature_code_does_not_reference_the_assistant` reads `features.py`, which was not copied into the test workspace. That test does not touch the app.

| Area | Tests |
|---|---|
| Blind primary annotation | `test_primary_sees_only_blind_fields`, `test_unlocked_items_never_expose_a_proposal`, `test_ui_primary_blind_then_lock_then_reveal` |
| Locking and fingerprints | `test_lock_uses_the_workspace_and_fingerprint_matches`, `test_tampering_with_a_locked_record_blocks_the_app`, `test_locked_annotation_cannot_be_modified_or_relocked`, `test_records_are_append_only` |
| Reveal restrictions | `test_reveal_only_the_matching_proposal_after_the_lock_and_log_it`, `test_reveal_does_not_change_human_records_or_labels`, `test_sample_items_stay_sealed_until_the_second_annotator_locked_them`, `test_item_without_a_proposal` |
| Second-annotator isolation | `test_secondary_workspace_holds_exactly_the_predetermined_54`, `test_secondary_never_sees_proposals_or_primary_labels`, `test_annotators_must_differ_and_one_id_per_role`, `test_original_labels_of_both_annotators_stay_independent`, `test_ui_secondary_shows_only_sample_and_no_primary_or_ai`, `test_ui_same_person_cannot_be_both_annotators` |
| Resume after interruption | `test_resume_restores_drafts_position_and_progress`, `test_resume_without_position_starts_at_first_open_item`, `test_draft_writes_are_atomic`, `test_ui_resume_after_reopen` |
| No overwriting | `test_workflow_never_modifies_run_folder_manifest_or_id_map` (byte comparison), `test_changed_id_map_or_missing_protocol_is_refused` |
| Batch navigation | `test_batch_navigation_matches_the_manifest` |
| Schema validation | `test_invalid_drafts_are_refused` ×4, `test_span_validation`, `test_annotator_id_required_before_locking` |
| No network / local only | `test_app_modules_import_no_network_or_provider_code` ×3, `test_full_session_workflow_makes_no_network_call` and the UI tests (socket connections patched to fail), `test_launcher_binds_loopback_only_with_stats_off`, `test_ui_refuses_non_loopback_binding` |
| Real pilot, read-only | `test_real_pilot_opens_blind_and_read_only`: 180 items, 9 batches, 54 sample items, no source ID in any displayed field, run and annotation folders byte-identical |

### Live check

The app was started with the launcher on synthetic data and checked as follows:
- The server reported `Uvicorn server started on 127.0.0.1:8501`. It answered on 127.0.0.1 and was not reachable on the external interface.
- A headless browser went through the full flow: sign in, add a `contradicts_context` span with evidence, write an explanation, confirm, Save & Next, the 🔒 banner, Previous to the read-only locked view.
- The browser made **zero requests to any host other than 127.0.0.1**.
- The lock entry in `locks.jsonl` matched the banner's hash.

## Findings and limitations

1. **The manifest depends on the Python version.** `batch_rule_description` is taken from a docstring. Python 3.13 strips docstring indentation, so on 3.13 the stored manifest (`908b33c6…`) is no longer reproduced and the workspace refuses to start. That is a safe failure, but **use the project's Python 3.11 venv**. I left this unchanged: fixing it would change the stored manifest's hash.
2. **Blinding of the second annotator is also procedural.** The app never shows them proposals or primary labels, but it cannot stop a person from opening files on disk.
3. **A crash between appending a record and appending its lock** would leave a record without a lock. `verify_locks` then stops the app rather than accepting it. This comes from the 7M append-only writer, which is unchanged; restore from backup.
4. **Not yet run on the Mac.** Run the command in the README, section 7, to verify locally.

## Addendum: second annotator on another computer

**New files:** `src/experiments/hybrid/annotation_second_annotator.py` (`build-package`, `export-return`, `import-records`) and `tests/test_annotation_second_annotator.py`.

**One app change:** a clearer error on Python 3.13, which cannot reproduce the manifest.

**What the package holds:** an allowlist of app code, the blind export with its hash and audit files, and the manifest, ID map and protocol.
- It also has instructions and Mac/Windows start and return scripts.
- `PACKAGE_MANIFEST.json` records the sha256 of every file.
- It never includes human records, proposals, reveals, comparisons, adjudications, app state, backups, configs, ledgers, telemetry, responses or `.env`.

**How the import works:** it verifies each returned record against its lock hash, then imports through `AnnotationWorkspace.save_human("secondary", …)`.
- Identical re-imports are skipped and conflicting ones refused.
- `--dry-run` runs every check on a temporary copy.
- A provenance log keeps the friend's original lock times.

**Tests:** 13 passed (Python 3.11.18). The friend's side runs the package's own code copy in a separate process. The tests cover:
- the allowlist, and that no secret, proposal or primary marker appears in any package byte;
- that the package is never overwritten;
- that the 54 items open blind from the package;
- the loopback launch command;
- the round trip, including a later partial return;
- dry run, and import from a folder;
- refusals for: an edited record, primary entries, an empty lock file, the same person as primary, an item already revealed locally, a conflicting re-import, and a non-sample item;
- no network imports.

**Live check:** I built the package from the real pilot, unzipped it into a fresh folder and ran `bash start_mac.command`. It created `.venv`, installed the requirements and served on 127.0.0.1:8501. The second-annotator screen showed 54 items in 3 sets, and the browser made zero external requests.
