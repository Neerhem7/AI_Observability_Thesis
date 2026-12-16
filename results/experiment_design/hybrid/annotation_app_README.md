# Local human annotation app (Milestone 7N)

A small Streamlit app for annotating the 180 responses of the real pilot `hybrid_real_pilot_20261215T234144Z_61163c` by hand. It runs on your own computer, on `127.0.0.1` only. It sends nothing over the network and calls no API.

The app sits on top of the 7M workspace (`annotation_assist.AnnotationWorkspace`, protocol `m7m-protocol-v2`). Locking, lock verification, AI proposal reveals, comparisons and the second-annotator sample all go through that workspace. The app does not re-implement or bypass any of them.

> **Amendment 01 (2026-12-16): single human annotator.** The real pilot uses one human annotator. While `annotation_protocol_amendment_01.json` exists:
> - the second-annotator workspace, the friend package and the import refuse to run, so sections 4 and 4b no longer apply to this run;
> - agreement is never computed;
> - AI proposals stay sealed. The app shows "stays sealed" until a separate approval file exists. That file is written only by
>   `python -m src.experiments.hybrid.annotation_assist approve-reveal --run-dir <run> --confirm "I approve AI-versus-human comparison for this run"`.
>
> See [milestone_7o_single_annotator_ai_proposals_report.md](milestone_7o_single_annotator_ai_proposals_report.md).

## 1. One-time setup

Run these in Terminal on the Mac, from the project root, with the project's Python 3.11 venv:

```bash
cd ~/Documents/Thesis/AI_Observability_Thesis
source .venv/bin/activate
pip install -r requirements-annotation.txt          # Streamlit only; no paid service
```

**Write the protocol file once, before anyone annotates.** It fixes the 54-item second-annotator sample in advance. The app refuses to start without it.

```bash
python -m src.experiments.hybrid.annotation_assist protocol \
  --run-dir results/experiments/hybrid/real/hybrid_real_pilot_20261215T234144Z_61163c
```

**Optional: seal the AI proposals** with `add-proposals` (see the 7M revision report), *before* the primary annotator starts. Until then, every locked item shows "No sealed AI proposal exists".

## 2. Launch

**Primary annotator** (all 180 items, 9 batches):

```bash
python -m src.experiments.hybrid.annotation_app_launch --role primary
```

Then open <http://127.0.0.1:8501>.

**Second annotator** (only the 54 predetermined items; a different person with a different ID):

```bash
python -m src.experiments.hybrid.annotation_app_launch --role secondary --port 8502
```

Then open <http://127.0.0.1:8502>.

The launcher always passes these settings:

- `--server.address 127.0.0.1`
- `--browser.gatherUsageStats false`
- `--server.headless true`
- `--client.toolbarMode viewer` (no Deploy button)

It has no option for another address and no sharing option. The app also checks these settings itself and refuses to run if the server is bound elsewhere or usage statistics are on. `.streamlit/config.toml` sets the same values as a second safeguard.

To stop the app, press `Ctrl+C` in the Terminal.

## 3. Using the app

1. **Sign in.** Enter a pseudonymous annotator ID, such as `A1`. Use letters, digits, `_` or `-`, and not your real name. Use the same ID every time you come back. A workspace belongs to one ID, and the two roles must use different IDs.
2. **Compare the source and the response.**
   - The left pane shows the question (QA), the source context, the structured data (Data2txt) and, folded away, the full prompt sent to the generator.
   - The right pane shows the generated response, with your spans highlighted:
     - yellow: `unsupported`
     - red: `contradicts_context`
     - blue: `potentially_true_unsupported`
   - You see only the anonymised `ann_…` ID. You never see the source ID, the model, any label or any AI proposal.
3. **Annotate.** Use the 7D schema, unchanged:
   - **Overall decision:** `hallucinated` / `not_hallucinated` / `not_assessable`.
   - **Flags and confidence:** `incorrect_refusal`, `truncated`, and confidence 1–3 (optional).
   - **Spans** (only with `hallucinated`):
     1. Paste the exact span text from the response.
     2. If the text appears more than once, choose which occurrence you mean.
     3. Choose the category.
     4. Add the context evidence. It is **required for `contradicts_context`** and should be a verbatim quote.
     5. Optionally add its location and a note, then click **Add span**.

     The app computes the code-point offsets itself. It warns about overlapping spans and about evidence that is not quoted verbatim.
   - **Explanation:** stored as the record's `notes`.
4. **Lock it.** Tick *"I have finished this item…"*, then click **Save & Next ▶**.
   - The record is validated and saved through `save_human`, and its hash goes into `human/locks.jsonl`.
   - The app then checks every lock again.
   - A green **🔒 Locked** banner shows the time and the record hash.
   - **A locked annotation can never be edited**, neither in the app nor through the workspace.
5. **Navigate.**
   - **◀ Previous** and **Next ▶** move one item without locking. Your draft is kept.
   - The sidebar has a batch (or set) selector, an item list (🔒 locked, ○ open), **Go to next unlocked item**, and a progress bar showing locked and remaining items.
6. **Resume.** Close the app whenever you like.
   - Locked records are the source of truth.
   - Open items keep their drafts in `app_state/<role>/drafts/`, written atomically.
   - On return you go back to the last item you viewed.
7. **AI proposal (primary only, after the lock).**
   - On a locked item, **Reveal AI proposal (logged)** reveals *that one item's* proposal through `AnnotationWorkspace.reveal`. The workspace logs the reveal in `reveals/reveal_log.jsonl` and writes the AI-versus-human comparison to `comparisons/ai_vs_primary.jsonl`.
   - Each later viewing is logged in `app_state/primary/proposal_views.jsonl`.
   - The proposal is advisory. It never changes your record or any label. The proposal's model fields are not displayed.
   - Items in the second-annotator sample stay **sealed until the second annotator has locked them**, because a revealed item can no longer get a blind second annotation. Those items show "protocol hold".

## 4. Second-annotator workspace

- It shows only the 54 items from `annotation_protocol.json`, in three sets of 18, in the same order as `secondary/secondary_input.jsonl`. Every other item is refused.
- It has no AI proposal controls. It never shows whether, or how, the primary annotator labelled an item: progress counts only the second annotator's own locks.
- The workspace refuses the primary annotator's ID.
- **This blinding is procedural as well as technical.** The second annotator must not open the files under `results/annotation/…` (`human/`, `ai_proposals_sealed/`, `reveals/`, `comparisons/`, `app_state/primary/`).

## 4b. Second annotator on another computer

Your friend gets a small package with **only**:
- the annotation app code;
- the blind export with its hash and audit files;
- the manifest, ID map and protocol.

It has no human records, AI proposals, reveals, comparisons, backups, configs, ledgers or `.env`. An allowlist enforces this, and so do tests.

**1. Build the package (you, once, from the project root):**

```bash
python -m src.experiments.hybrid.annotation_second_annotator build-package
```

It writes `results/annotation_packages/second_annotator_<run>.zip` and the same content as a folder next to it. Send the zip.

**2. Your friend's steps** (described in their `README_SECOND_ANNOTATOR.md`):
1. Unzip the package.
2. Double-click `start_mac.command` or `start_windows.bat`. This needs Python 3.10–3.12, and it installs Streamlit and pydantic into a local `.venv`.
3. Annotate at <http://127.0.0.1:8501>.
4. Run `return_results.command` or `return_results.bat`. This creates `second_annotator_return_<ID>.zip`, containing only `human/secondary.jsonl` and `human/locks.jsonl`. They send that file back.

**3. Import their records (you):**

```bash
python -m src.experiments.hybrid.annotation_second_annotator import-records --from ~/Downloads/second_annotator_return_B2.zip --dry-run
python -m src.experiments.hybrid.annotation_second_annotator import-records --from ~/Downloads/second_annotator_return_B2.zip
```

The import refuses, and writes nothing, if:
- a record no longer matches its lock hash;
- the file contains primary entries or more than one annotator;
- an item is outside the 54-item sample;
- the annotator ID is yours;
- an item's proposal was already revealed on your side;
- an item was already imported with a different record.

It goes through `save_human`, so every 7M rule applies. Records already imported with the identical hash are skipped, so a partial return can be followed by a complete one. Each import writes `imports/secondary_import_<time>.json`, with the hashes of the returned files and your friend's original lock times. The import time becomes the local lock time.

Your proposals for the 54 sample items stay sealed until their records are imported.

## 5. What the app writes

Everything goes under `results/annotation/hybrid_real_pilot_20261215T234144Z_61163c/`:

| Path | Written by | Content |
|---|---|---|
| `human/primary.jsonl`, `human/secondary.jsonl`, `human/locks.jsonl` | `save_human` (7M) | locked records, append only |
| `reveals/reveal_log.jsonl`, `reveals/batch_NN_revealed.jsonl` | `reveal` (7M) | reveal log and revealed proposals |
| `comparisons/ai_vs_primary.jsonl` | `reveal` (7M) | AI-versus-human comparisons, separate from labels |
| `app_state/<role>/drafts/*.json`, `position.json` | app (atomic) | unfinished drafts and the last position; never labels |
| `app_state/primary/proposal_views.jsonl` | app | every display of an already-revealed proposal |
| `imports/secondary_import_*.json` | `import-records` | provenance of imported second-annotator records |

**Never written:**
- the pilot run folder, including `annotation_export.jsonl`;
- `batch_manifest.json`, `annotation_id_map.jsonl` and `annotation_protocol.json` (read and checked against the export at start-up);
- `ai_proposals_sealed/`;
- `adjudication/`. Adjudication stays a separate 7M CLI step: `agreement` first, then `adjudicate`.

## 6. Troubleshooting

| Message | Meaning |
|---|---|
| `annotation_protocol.json is missing` | Run the `protocol` command in section 1. |
| `the stored batch manifest is not reproduced from the export` | Use the project's **Python 3.11** venv. Python 3.13 strips docstring indentation, and the manifest's `batch_rule_description` comes from a docstring, so 3.13 does not reproduce the stored manifest (hash `908b33c6…`). |
| `lock verification failed` | A file under `human/` was changed by hand. The app stops. Restore the file from backup; never edit records. |
| `this ID is used by the primary annotator` | The second annotator needs their own ID. |

## 7. Tests

```bash
env OPENAI_API_KEY= HTTPS_PROXY=http://127.0.0.1:9 HTTP_PROXY=http://127.0.0.1:9 \
  python -m pytest -q -p no:cacheprovider tests/test_annotation_app.py tests/test_annotation_assist.py
```

The tests use synthetic run folders under `tmp_path` only. They write nothing to the real annotation folder, and they open the real export read-only.
