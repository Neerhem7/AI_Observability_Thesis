# Milestone 7P — Independently auditable AI proposals (run_02): architecture, tests, dry-run

Date: 2026-12-16. Run: `hybrid_real_pilot_20261215T234144Z_61163c`.

**Status:** the architecture, tests and dry-run are implemented. **No API request has been made and no proposal has been generated.**

**Unchanged:**
- the run_01 proposals (`ai_proposals_sealed/`), which stay *independence uncertain* per the 7O audit;
- the 180 human records and their locks;
- the pilot and its ledgers.

## 1. Model and prices (official documentation, checked 2026-12-16)

| Fact | Value | Source |
|---|---|---|
| API model ID for Claude Opus 5.5 | **`claude-opus-5-5`** | [Models overview](https://platform.claude.com/docs/en/about-claude/models/overview) |
| `claude-opus-5` | Not listed as an ID for Opus 5.5. "Claude Opus 5" is a separate, older model ($5 / $25 per MTok). | [Pricing](https://platform.claude.com/docs/en/about-claude/pricing) |
| Opus 5.5 prices | $4 / MTok input, $20 / MTok output; no long-context surcharge | Pricing |
| Token counting | Free, but an *estimate* | [Token counting](https://platform.claude.com/docs/en/build-with-claude/token-counting) |

Because token counting is only an estimate, the budget is enforced with a provable byte bound instead (section 3).

**Run-time model check:**
- Before the first request, `GET /v1/models/claude-opus-5-5` (free) must return that ID.
- Every proposal records the `model` field *as returned by the API*, not as self-reported by the model.

## 2. Architecture

```
<root> = ~/AI_Obs_run02           (outside the project folder; staged once)
  sandbox/   inputs/ (9 blind batch files)  docs/ (instructions, guidelines, schema)
             code/ (generator + validator)  venv/ (pydantic)  gw/gateway.sock  out/
  control/   STAGE_MANIFEST.json  dry_run_report.json|md  probe_*.json  approval.json
             transcripts.jsonl  ledger.jsonl  run_summary.json  sandbox.sb
```

1. **`stage`** (outside the sandbox):
   - It rebuilds the 180 blind records from the verified export and requires them to be **byte-identical to run_01's inputs**. The docs must equal run_01's too.
   - It copies the code, creates a dedicated venv and writes `STAGE_MANIFEST.json` with every hash.
   - It reads only the export, the batch manifest, run_01's *input-hash* manifest and the design docs. A test with an audit hook proves it never opens `human/` or `ai_proposals_sealed/`.
2. **Sandbox:** the generator process sees only `sandbox/`.
   - **On the Mac:** `sandbox-exec` with a deny-by-default profile.
     - It may read only system libraries, the Homebrew Python and `sandbox/{inputs,docs,code,venv,gw,out}`.
     - It may write only `sandbox/out`.
     - Its only network permission is the gateway's Unix socket.
   - **On Linux** (used for the tests here): user, mount, net and PID namespaces plus a chroot into a fresh root. There is no `/home`, `/root`, `/mnt`, `/tmp`, `/var`, project or network interface.
3. **The isolation probe runs inside the sandbox** and must show *denied* for every check:
   - the project folder, `human/primary.jsonl` and `human/locks.jsonl`, run_01's sealed proposals and generation folder;
   - `control/` and the home folder, plus the chat-attachment and Claude-app folders where present;
   - a direct connection to `api.anthropic.com` and `1.1.1.1`.

   It must also show that the inputs are readable. It runs in the dry-run and again immediately before a paid run. If it fails, nothing is sent.
4. **Gateway** (outside, the only holder of the key and network):
   - The key is read from `ANTHROPIC_API_KEY` in *your* terminal. It is never logged, written or shown.
   - It forwards a request only if the system prompt is the staged one, the first message is one of the **180 precomputed blind prompts**, the model is `claude-opus-5-5` and `max_tokens` is 2048. A repair is forwarded only if it is a repair of an answer the gateway itself logged.
   - Everything else is refused and logged. That makes it technically impossible to send human data to the model.
5. **Budget, enforced strictly:**
   - Before each HTTP request the gateway reserves that request's provable worst case. Input tokens ≤ UTF-8 bytes + 64, which holds because a token covers at least one byte; output tokens ≤ `max_tokens`.
   - It sends only if *spent + worst case ≤ budget*.
   - After the response it books the actual usage the provider reports. A transport error with unknown billing books the full worst case.
   - When the budget cannot cover the next request, it stops safely: remaining items are recorded as *not attempted*, never silently skipped.
   - There is also a request cap and a 200 kB per-request size cap.
6. **Transcripts:** each request and response is logged in full in `transcripts.jsonl`.
   - Each entry records: the item, attempt, HTTP retry number, start and finish times, request body and its sha256, status, selected response headers (including `request-id`), response body and its sha256, transport error, reserved and actual cost, and running spend.
   - Entries are hash-chained, so editing or deleting any entry breaks the chain, and `seal` refuses.
7. **Worker** (inside the sandbox): one request per item and at most **one repair**, which sends only the validator's error message.
8. **`seal`** (outside):
   - It **rebuilds every proposal from the transcript**, not from the worker's files, and validates it with the unchanged `validate_proposal` (schema, exact span text, 7D categories, verbatim evidence, no overlaps).
   - It cross-checks each proposal with the worker output and verifies the hash chain.
   - It then writes `results/annotation/<run>/ai_proposals_independent_run_02/`, which contains:
     - `sealed/batch_NN.jsonl`;
     - `provenance/`, with every control file, the worker outputs and the sandbox profile;
     - `generation_record.json`, which holds the response ID, model, transcript entry and proposal hash per item, the failures, the deviations, and the file hashes.

   It is write-once. It never touches `ai_proposals_sealed/` or `human/`, and reveals nothing.

**Gates for a paid run:**
1. a staged root;
2. a dry-run whose isolation probe passed;
3. `--approve <sha256 of that dry-run report>`;
4. an unchanged stage;
5. the key present in the terminal;
6. a budget at least as large as one request's worst case;
7. a passed probe at run time;
8. a passed model check.

## 3. Dry-run (rehearsal on the real 180 blind inputs, Linux backend, no key, no network)

| Quantity | Value |
|---|---|
| Requests planned | 180 (one per item); `max_tokens` 2048; ≤ 1 repair per item |
| Prompt size per request | 18,455–39,491 bytes (mean 23,341). 16,384 bytes are the shared system prompt: instructions, guidelines, schema and output format. |
| **Expected cost** (≈3.5 bytes/token, ~700 output tokens per item) | **≈ $7.37** with no repairs; **≈ $8.50** with 10 % repairs |
| **Provable maximum, initial requests** | **$24.22** |
| **Provable maximum, one repair for every item** | **$55.95** |
| Isolation probe | **PASSED**. Every target was absent inside the sandbox, including the chat-attachment folder; both network connections were blocked. |

**How the maximum is computed:**
- It is deliberately pessimistic. It counts every byte as a token, every answer as 2,048 tokens and every item as repaired.
- Prompt caching and the Batch API are not used. Both would only lower the cost.
- HTTP retries re-reserve the worst case. They can stop the run earlier, but never push it over the budget.

**Suggested budget:** $15 covers the expected cost with a wide margin. If it is ever reached, the run stops safely, with a complete transcript, and the unfinished items are listed. $25 covers the provable maximum without repairs.

## 4. Steps on your Mac (none executed yet)

```bash
cd ~/Documents/Thesis/AI_Observability_Thesis && source .venv/bin/activate
python -m src.experiments.hybrid.independent_proposals stage                    # creates ~/AI_Obs_run02 (no key, no API)
python -m src.experiments.hybrid.independent_proposals dry-run --budget-usd 15  # macOS sandbox probe + cost report
```

Review `~/AI_Obs_run02/control/dry_run_report.md`.

**Only after you have explicitly approved it,** set the key in that terminal yourself (never in the chat) and run:

```bash
python -m src.experiments.hybrid.independent_proposals run --approve <report sha256> --budget-usd 15
python -m src.experiments.hybrid.independent_proposals seal
```

## 5. Tests

`tests/test_independent_proposals.py`: **19 passed**, run in the cloud workspace with Python 3.11 and real Linux namespaces. It covers:
- the official model and prices;
- staging:
  - the sandbox holds only the allowlist;
  - its inputs are byte-identical to run_01's;
  - staging refuses inputs that differ from run_01's;
  - staging refuses a root inside the project, and re-staging;
  - staging never opens human data or previous proposals (audit hook);
- the isolation probe denies everything required, plus a **negative control**: without the sandbox, the probe *does* read the human file;
- the macOS profile, checked statically: deny-by-default, no project or home access, one socket, writes only to `out/`;
- the dry-run's cost bound, with no network;
- the run gates: approval token, probe, key, changed stage and tiny budget;
- the gateway:
  - it refuses a prompt carrying human text, the wrong model, the wrong `max_tokens`, an altered system prompt, a mismatched item and a forged repair;
  - it never exceeds the budget and stops safely;
  - it books the worst case on a transport error and logs retries;
  - the key appears only in the HTTP header, never in any file;
- an **offline end-to-end run and seal** through a fake API (180 valid, one logged repair):
  - every proposal maps to its transcript response ID and model;
  - the hashes verify;
  - `human/` and `ai_proposals_sealed/` stay byte-identical;
  - nothing is revealed;
  - the set is write-once;
- seal refuses a tampered transcript;
- a budget stop mid-run is recorded as failures and never overspent;
- the module imports no provider SDK or human accessors.

Existing suites (re-run): `test_annotation_proposals` 30 passed and 1 skipped (the real-folder check), `test_annotation_app` 37, `test_annotation_second_annotator` 13, `test_annotation_assist` 51 passed and 1 failed. That failure is the known missing `features.py` in the test copy.

## 6. Limitations

1. **The macOS sandbox has not been executed yet.** It can only run on your Mac. The tests check the profile statically and exercise the identical architecture on Linux. The Mac dry-run runs the real probe under `sandbox-exec`: if Python cannot start under the profile, or any forbidden target is readable, the report says **NOT PASSED** and no paid run is possible.
2. **The macOS profile allows `file-read-metadata` everywhere.** Python needs it to resolve paths. It reveals that a file exists and its size, never its content. `sandbox-exec` is deprecated by Apple but still functional.
3. **Byte bound assumption.** The maximum-cost bound assumes that a token covers at least one UTF-8 byte, which holds for byte-level tokenisers. The +64 framing allowance covers message overhead.
4. **Who orchestrates.** The orchestrating assistant has seen one human label (7O audit). It authors no prompt: prompts are built by code from the blind inputs, and the gateway admits only those.
5. **Same model family as run_01.** Run_02 has independent *context and access*, not an independent vendor.

## 7. Fix 1 (2026-12-16): macOS probe failure and budget policy

### Diagnosis of the macOS failure

The Mac dry-run (budget $15) stopped at `PermissionError: [Errno 1] Operation not permitted`, raised in `importlib._bootstrap_external._path_importer_cache` while the probe ran `import json, os, socket, sys`.

- **Cause:** `python -c` puts `''` (the current working directory) first on `sys.path`. The launcher started the sandboxed Python from the project folder, so the import system called `getcwd()` and touched the project folder. The deny-by-default profile refused it, *correctly*.
- **Conclusion:** the sandbox was not too narrow. The launcher's working directory was wrong.

### Changes, all minimal

| Change | Why |
|---|---|
| The sandboxed Python is started with **`-P`** (and `-s`) | The working directory is never on `sys.path` |
| Its **working directory is `sandbox/out`** | Nothing outside the sandbox is touched on start-up |
| `file-read-metadata` narrowed from *everywhere* to the allowed trees plus the parent directories on their paths (`/`, `/Users`, your home folder itself, `~/AI_Obs_run02`, `/opt`, ...) | A stat of the project, `human/` or run_01 is now denied too |
| `file-read*` (data) limited to system libraries, the Homebrew `python@3.11` installation (and its linked libraries) and `sandbox/{inputs,docs,code,venv,gw,out}` | Minimum for Python and the job |
| `process-exec` limited to the sandbox venv and the Python installation; the unused shared-memory permission removed | Nothing but Python can run |
| Network: still only `connect` to `sandbox/gw/gateway.sock` | Unchanged |
| Linux backend: the sandbox is mounted read-only except `out/` and `gw/`, and the chroot root is read-only | The write tests are meaningful on both backends |

### Stricter probe, with negative controls

**Inside the sandbox, every one of these must hold:**
- *read or list* is denied for the project folder, `human/primary.jsonl`, `human/locks.jsonl`, `ai_proposals_sealed/`, run_01's generation folder, `control/`, your home folder, and (where present) the Claude app's data folder, Downloads, Desktop and the chat-attachment folder;
- *stat* is denied for all of them except the home folder itself. Python must stat that one directory entry to reach `~/AI_Obs_run02`; its listing and content stay denied;
- the allowed inputs and docs are readable;
- the **gateway socket is reachable**, and a **decoy Unix socket** (live, outside the sandbox) is **not**;
- TCP to `api.anthropic.com` and `1.1.1.1` is blocked;
- writes into `inputs/`, `code/`, the temp folder and the project are denied, and a write into `out/` works;
- on macOS, executing `/bin/echo` is denied.

**Negative control (same probe, outside the sandbox, without network or write tests):** every forbidden target that exists must be readable, and the decoy socket must be reachable. Otherwise the probe proves nothing and the result is *NOT PASSED*.

### Budget policy (strict, request-level)

- **Preflight:** `run` is refused unless the budget is at least the provable maximum of all 180 initial requests ($24.22).
- **Per request:** a request is sent only if *spent + its worst case + the reserved worst cases of every not-yet-attempted item ≤ budget*. A repair or HTTP retry therefore can never use money needed for another item's first request.
- **Booking:** the actual provider-reported usage is booked after the response. A transport error with unknown billing books the full worst case.
- **If a repair or retry is not affordable,** it is refused and logged (`not_affordable`) and that item is recorded as failed. Every item is still attempted, nothing is skipped silently, and the total never exceeds the budget.

| Budget | All 180 initial requests guaranteed | Worst-case repairs guaranteed affordable |
|---|---|---|
| $15 | no, so `run` is refused | — |
| $25 | yes | 3 |
| **$30 (recommended)** | yes | 28 (expected need: 0–18) |

Expected spend is unchanged at ~$7.4–8.5. The maximum is unchanged: $24.22 for the initial requests, and $55.95 if every item also needed a worst-case repair.

### Staged files on the Mac (checked read-only, not changed)

- All 20 files match `STAGE_MANIFEST.json`, with no extra files.
- All 9 input files are byte-identical to run_01's.
- `out/` and `gw/` are empty.
- The staged generator code is an earlier version of this module, but its prompts, constants (`e4ffd98b…`), `worker` and `parse_draft` are byte-identical to the fixed version. Only the launcher and the profile changed, so no re-staging is needed. Both hashes are recorded in each dry-run report.

### Status

- **Tests:** 22 passed, including the evaluator's requirement that every denial holds and the negative control works, the leak-detection test, and the budget-policy tests. The Linux rehearsal on the real inputs passed every check.
- **The macOS probe has not been re-run; only you can run it, on the Mac.** Isolation is not claimed until it reports PASSED.

## 8. Fix 2 (2026-12-16): "probe did not run" on macOS

### What the Mac report showed

`Probe failures: probe did not run`, with `error: ""`. The probe command was `/usr/bin/sandbox-exec -f …/control/sandbox.sb …/venv/bin/python -s -P`.

### Diagnosis

- **The launcher hid the failure.** It treated any non-zero exit as "did not run" and recorded only `stderr`, which was empty. The exit code, any signal, any exception and the output were discarded.
- **What an empty `stderr` with a failed exit means here:** either the sandboxed process was **killed by a signal** (typical for a macOS sandbox denial during start-up), or it **could not write to its output pipes**. The profile allows writes only to `sandbox/out`, so even an error message could not get out.
- **The exact cause cannot be read from the existing report.** The macOS sandbox cannot be executed from this workspace.

### Minimal fix (no permission added)

1. **Full capture.** Every sandboxed and control execution is run by `run_captured`, which records the exit code, the signal name, any launcher exception, the duration, and the `stdout` and `stderr` tails. All of it goes into the report, and "did not execute" names these values.
2. **No pipes.** The sandboxed process's `stdout` and `stderr` go to **files inside `sandbox/out/`**, the one place the profile already lets it write. The files are removed after reading. The worker in a real run uses the same mechanism.
3. **Execution diagnostics in every dry-run** (`diagnose`; no network, no key):
   - is `/usr/bin/sandbox-exec` present, and which macOS version is running;
   - does the venv Python resolve, and to which installation;
   - does Python start unsandboxed;
   - does the profile compile, tested by running it on a non-existent program: a compile error is reported as a syntax error, a valid profile as `execvp … failed`;
   - does Python start under a permissive `(allow default)` sandbox. This is a diagnostic only, to separate "sandbox-exec or Python broken" from "profile too strict", and never counts for the verdict;
   - does Python start under the **strict** profile;
   - do the probe's imports work under the strict profile;
   - the macOS unified log's own sandbox **denial lines** for Python from the last 3 minutes. These name the exact operation that was refused.

   The isolation verdict still comes only from the strict-profile probe and its negative control.
4. **Regression tests:**
   - a probe that is killed (`SIGABRT`), exits non-zero with empty `stderr`, or exits 0 without a result is reported with its exit code and signal, is **never** marked passed, and blocks `run`;
   - `run_captured` records exceptions, signals and output;
   - the Linux diagnostics execute;
   - the macOS diagnostic sequence uses the strict profile, with the working directory in `sandbox/out` and no key in the environment.

**Tests:** 29 passed. The Linux rehearsal on the real inputs passed every check, and its report lists every security check, both execution records and the diagnostics.

**Mac status:** not yet re-run. If the strict-profile steps fail on the Mac, the next report will name the exact cause, and the profile will be widened by exactly the operation the sandbox log reports as denied and nothing more.
