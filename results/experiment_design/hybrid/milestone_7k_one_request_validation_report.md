# Milestone 7K — Separately gated one-request validation

Date: 2026-12-16. Purpose: send exactly **one** real OpenAI Responses API request to check billing, model access and the integration before the 180-source pilot. This milestone **implements** that capability only.

**No API call, no spend, validation ledger not created, validation gate closed, nothing committed.**

The milestone number continues after 7J. 7J (local verification on the Mac) could not be carried out, because the desktop workspace's disk is full. It remains open.

## Approved configuration (implemented exactly)

| Item | Value |
|---|---|
| Source | QA `15384`: official-train; checked at plan time to be outside the pilot's 180 sources **and** its context groups |
| Hard ceilings (code constants) | 1 source, **1 attempt ever**, USD 0.10 |
| Worst-case reservation | **USD 0.045118** (computed by `validation-dry-run` from the prompt bound and 4,096 output tokens at $2 / $10 per 1M) |
| Ledger | `results/experiments/hybrid/validation/real_budget_ledger.jsonl` (type `validation-budget-ledger-v1`) — **not created** |
| Results | `results/experiments/hybrid/validation/{real,mock,dry_run}/` |
| Approval phrase | `I approve exactly one paid validation request of at most 0.10 USD` |
| Spec hash (validation only) | `c940e5`; pilot `099beb` and smoke `37df1e` unchanged |

## Files changed

| File | Change |
|---|---|
| `src/experiments/hybrid/cumulative_ledger.py` | New `VALIDATION` ledger type and `ValidationLedgerError`; the init hint names `validation-ledger-init` (+14 / −2 lines) |
| `src/experiments/hybrid/pilot_runner.py` | Validation mode (+241 / −35): constants, `ValidationSettings`, `load_validation`, `validation_plan`, `check_validation_plan`, `validation_plan_check`; `ModeContext` support (`is_pilot`, `check_plan`, `ledger_key`); dry-run pre-flight block; execution safeguards; audit; 4 CLI commands |
| `configs/experiment_config.yaml` | New `hybrid_experiment.validation` section, gate closed and unset. Pilot and smoke sections unchanged |
| `tests/test_validation_request.py` | **New:** 27 test functions, 44 cases |
| `README.md` | Status row and "One-request validation (Milestone 7K)" section |
| this report | New |

## Design and safety decisions

1. **The pilot and smoke code paths keep their behaviour.**
   - Every branch that previously meant "not smoke, therefore pilot" is now an explicit `is_pilot` check, so validation can never inherit pilot-only behaviour.
   - Unchanged: the pilot execution order, source-ownership checks, the approval phrase naming the ledger head, and the pilot config.json format (the `validation` key is written only for validation runs).
   - The pilot ledger reconciles `hybrid/real/` and the smoke ledger `hybrid/smoke_test/real/`. Validation folders live in `hybrid/validation/real/`, so neither of them ever sees them.
2. **One attempt, enforced three ways:**
   - **(a) The ledger:** a hard ceiling of 1 cumulative attempt. The attempt is reserved, at its full worst case, before the intent record and the network call. An interrupted request stays reserved, so it is consumed.
   - **(b) The loop:** allowed attempts are capped at 1, so the retry policy has `max_retries = 0`, and the loop stops after one request.
   - **(c) Before execution:** a used attempt refuses the run before any network client exists.
3. **No re-send path.**
   - `--resume`, `--retry-failed` and `--retry-uncertain` are refused (`ValidationRefused`) before anything else runs, for real and mock runs alike.
   - The CLI subcommand does not offer those flags.
   - The ledger refuses re-initialisation, so a failed validation cannot reopen its own ledger.
   - The ceiling is **not** raised automatically. A further attempt requires your explicit approval and a code change.
4. **Gate isolation.**
   - Own config section and phrase. Pilot and smoke phrases do not open it; it does not open them.
   - The config may lower `max_cost`, but `max_requests` must be exactly 1, `max_cost` at most 0.10, and the currency USD.
   - `source_id` and `task_type` are fixed by type: only `15384` / `QA` validate.
5. **Fail closed.** With the ledger missing, the gate closed or unapproved, the phrase wrong, `--confirm-real-run` absent or the API key variable unset, the run is refused before any network client is created. Nothing is created implicitly.
6. **Recording.** The request uses the existing instrumented path:
   - provider-reported input, output and total tokens, plus usage details (cached and reasoning tokens);
   - resolved model, response id, finish reason, HTTP status;
   - end-to-end and final-attempt latency;
   - cost from reported usage × the configured prices.

   Missing usage stays `null` and the worst case stays charged (nothing is invented). Raw provider messages and keys are never stored.
7. **Retry-After (7I) still applies.** After a 429 carrying a Retry-After value, a second execution is also refused by the pending-wait guard, in addition to the exhausted ledger.

## Tests (fake clients, fake clocks, real SDK exception objects from a local mock transport; no network)

| Group | What is proven |
|---|---|
| Plan | Exactly one item (QA 15384, official-train, slot 0, `outside_pilot`); deterministic; not in the pilot's sources or context groups; on the **real** data the 180-source plan excludes 15384 and its context group; refusals for a test-split, wrong-task or empty source and for a source or context group inside the pilot; no other source id can be configured |
| Config / gate | Ceilings cannot be raised (`max_requests` 2, `max_cost` 0.11, EUR); a missing section never falls back to another mode; the project config's gate is closed; the phrase renders as `…at most 0.10 USD`; closed gate, wrong phrase, pilot phrase and smoke phrase are each refused before any client, with the ledger byte-identical; missing ledger, flag or key are refused before any client; a validation approval does not open pilot or smoke and a pilot approval does not open validation |
| One attempt | Success is 1 call with tokens, resolved model, response id, finish reason, latency and exact cost recorded, and the ledger reads genesis → run_open → session → reserve (1 attempt, worst case) → settle (reported cost). Missing usage stays null with the worst case still charged. Exactly 1 call and 0 waits each for a 429 with a short Retry-After, a 429 with a long Retry-After, a 503, credit exhaustion, an unclassified 429 and a timeout, with no key or raw message in the outputs. An interrupted request (process killed mid-call) is 1 call, stays reserved, and cannot be re-sent |
| No resend | A second execution after a success or a failure is refused before any client, with the ledger and run folders unchanged; the ledger cannot be re-initialised; resume and both retry options are refused for real and mock runs; the CLI rejects those flags |
| Isolation | A pilot run and a smoke run followed by a validation run leave every non-validation file byte-identical, and both ledgers still reconcile. Validation folders are unknown to the pilot reconciliation. Pilot `099beb` and smoke `37df1e` are unchanged, including with the validation section removed. The pilot dry run still records its order; the validation manifest has none |
| Dry run | Worst case reported and within the ceiling; never creates a client or a ledger; correct gate section and phrase; refused without a ledger and allowed once one exists (in a temporary folder); on the real data the worst case is 0.04–0.10 |
| Mock | Simulated, written under `validation/mock/`, ledger-free |

## Results (cloud workspace, NOT local Mac verification)

- **New tests:** 44 / 44 passed.
- **Full suite:** **845 passed, 6 skipped, 0 failed.** Python 3.12.3, packages from `requirements-lock.txt`, `OPENAI_API_KEY` unset.
- **Skips** (data not present in the cloud copy; unrelated to this work):
  - SummEval not downloaded (2);
  - SummEval not preprocessed (2);
  - 6C run not available (1);
  - 6D run absent (1).
- **Not verified on the Mac.** These runs were done on a copy of the project in the cloud workspace, because the desktop workspace's disk is full and its shell has failed. The project's `.venv` is macOS-only. Run the suite locally before initialising the ledger.

## Integrity evidence

- **Before editing:**
  - the seven files to be modified were re-read from the Mac and were byte-identical to the working copy;
  - the protected files had been re-verified against the pre-7I hashes after the 7I write-back, including both ledgers (`d7f86fa3…`, `776fa0c9…`), the config, the sources file, the 7F pilot manifest and the smoke real-run records.
- **After the full suite:** all 111 files under `results/experiments`, `data/processed` and `configs`, except the config, are byte-identical to the baseline. The config differs only by the added `validation` section (diff checked).
- **No folders created:** the suite created no `validation/` folder in the project (tests write to temporary directories only).
- **Pilot unchanged:** spec hash `099beb`; the 180-source plan is reproduced by the existing tests and is unchanged.
- **Gates:** pilot, smoke and validation gates all `approved: false`.

## Remaining blockers before the one request

1. **Local verification on the Mac:** free the disk (**Help → Troubleshooting → Free Up Cowork Disk Space…**) or run the suite in Terminal with the project `.venv`.
2. **Billing:** confirm OpenAI credit or a payment method. If credit is still exhausted, the single attempt fails (fatal, recorded) and is consumed.
3. **Your approval to initialise the validation ledger** (`validation-ledger-init`).
4. **Your approval to open the validation gate** with the exact settings and phrase.

## Limitations

- One shot by design: a failed attempt (billing, outage, timeout) needs an approved code change to try again.
- Cost is computed from reported usage and the configured prices (verified against the official page on 2026-12-15). A 10% data-residency surcharge, if your project uses it, is not modelled.
- The response is a technical check only; it is not pilot data and is not used in any analysis.

## Confirmation

- Zero API calls; no network client created.
- Zero spend.
- Validation ledger not created; validation gate closed; pilot and smoke gates unchanged and closed.
- Pilot and smoke ledgers, the pilot specification (`099beb`), the 180-source plan and all historical results are unchanged.
- Nothing committed.
