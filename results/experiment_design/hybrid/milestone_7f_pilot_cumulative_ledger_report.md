# Milestone 7F: Full-pilot cumulative budget and execution safeguards

**Status.** This milestone is infrastructure and safety work only.
- **No API call was made and no money was spent.**
- The full-pilot gate is closed: `approved: false`, with no budget, no request limit and no acknowledgement set.
- The smoke-test gate is closed, and its allowance is exhausted (12/12).

**Where things are.**
- **Code:**
  - `src/experiments/hybrid/cumulative_ledger.py`: the one ledger implementation, with a smoke scope and a pilot scope.
  - `smoke_ledger.py`: now a thin wrapper around it.
  - `pilot_runner.py`: integration.
- **Tests:** `tests/test_hybrid_pilot_runner.py`, section "7F".
- **Ledger:** `results/experiments/hybrid/real_budget_ledger.jsonl`. It was initialised on 2026-12-15 with no real pilot runs, so it holds only the genesis entry, head `c67e9831ad6c5582…`.

## 1. What changed

| File | Change |
|---|---|
| `cumulative_ledger.py` (new; the 7E `smoke_ledger.py` code moved here and generalised) | `Scope` (SMOKE, PILOT); hash-chained append-only ledger; `flock`; reserve/settle accounting; reconciliation against run folders; init and migration; status. The smoke schema is frozen, so the existing smoke ledger still verifies byte for byte (same file hash). |
| `smoke_ledger.py` | Wrapper that keeps the 7E interface. |
| `pilot_runner.py` | Pilot ceilings and fresh-approval phrase; `ModeContext.scope / limits / required_acknowledgement`; the ledger is opened, verified and reconciled for **every** real execution before any network client exists; per-source checks; `session` / `reserve` / `settle` entries; response hash in `settle`; resume-mismatch check before source checks; dry-run ledger status; audit check `cumulative_pilot_ledger_reconciles`; CLI `pilot-ledger-init` / `pilot-ledger-status`. |
| `tests/test_hybrid_pilot_runner.py` | 23 new test cases (7F section). Helpers `approve()`/`run()` now set up the pilot ledger and the fresh acknowledgement. 5 existing tests adapted (see §6). |
| Config, dataset, plan, prompts, features, labels | **Unchanged.** |

## 2. Ledger architecture and accounting rules

- **Files:**
  - `results/experiments/hybrid/real_budget_ledger.jsonl` (pilot) and `results/experiments/hybrid/smoke_test/real_budget_ledger.jsonl` (smoke).
  - Each has a `real_budget_ledger.lock` file next to it.
  - Each scope's real run folders are in `<root>/real/`.
- **Entries:** every entry carries `seq`, `type`, `utc`, `prev_sha256` and its own `sha256`. Every write is flushed and fsynced. The entry types are:
  - `genesis`: ledger version and the hard ceilings;
  - `run_open`: written before the run folder exists;
  - `session` (pilot only): `new` or `resume`, plus the `retry_uncertain` / `retry_failed` flags. Every execution session is recorded.
  - `reserve`: `allowed_attempts × attempt_bound`, `source_key` (`source_id|slot`) and `request_sha256`. It is written before the in-flight intent and before the network call.
  - `settle`: attempts (retries included), failed attempts, usage-derived cost or null, success, and `response_sha256`. It is written after the telemetry and response/failure records.
- **Locking:** an exclusive non-blocking `flock` is held from before the first check until the run ends, however it ends. A second concurrent real execution is refused.
- **Accounting:** the entries are replayed through the existing `budget.Ledger`, so there is no second accounting implementation. Three quantities are kept separate:
  1. **Confirmed usage cost:** provider-reported usage × configured prices, for settled rounds. This is not an invoice: `billing_confirmed_cost` is always null, because no billing data is available.
  2. **Outstanding reservations:** the full `allowed_attempts × attempt_bound` of every unsettled reservation (in flight or interrupted: possibly sent, possibly billed).
  3. **Worst-case total:** 1 + 2 + the worst-case bound of every settled attempt without reported usage. Missing usage is never treated as zero.
- **Attempt accounting:** every attempt counts: retries, failed requests and in-flight rounds (at their full allowance).
- **Cumulative limits:** a run may use only `limit − (ledger total − this folder's own view)`. A new folder, a resume, or closing and reopening the gate never resets anything.
- **Sources:**
  - A source key belongs to the first run that reserves it. The ledger refuses a second owner even if someone edits the files (the chain breaks), and the runner never reserves one.
  - A new run **skips** sources owned by other runs and counts them as `owned_by_other_run`. It is refused when none of its planned sources is unowned, or when the cumulative source cap is reached.
  - Within one run, resume follows the 7E rules: a completed source is never re-sent; a failed source only with `--retry-failed`; an uncertain source only with `--retry-uncertain`.
  - Result: at most one successful response per source across the experiment (tested).

## 3. Full-pilot limits and approval requirements

| Limit | Code ceiling | Config (`hybrid_experiment.pilot.gate`) |
|---|---|---|
| Unique planned sources | 180 (and ≤ planned 60/60/60) | from the plan |
| API attempts, retries included, cumulative | 720 (180 × 4 attempts) | `max_requests`: **unset**; must be ≥ 180 and ≤ 720 |
| Worst-case cost, cumulative | USD 40.00 | `max_cost`: **unset**; ≤ 40.00 |

- **The USD 40.00 ceiling** is a safety limit chosen to sit above the USD 33.38 worst case of all 720 attempts (7E dry run). It is **not a budget**: the budget stays unset until you choose it. Exceeding any ceiling in the config raises `PilotConfigError`.
- **Fresh approval:** the acknowledgement must equal `I approve a paid pilot run of at most {n} requests and {cost} USD from ledger state {head16}`, where `head16` is the first 16 hex characters of the current ledger head.
- **When approval goes stale:** any recorded pilot activity, including the start of the approved run itself, moves the head. So every new session, including a resume, needs a new acknowledgement copied from a new `dry-run`.
- **Stale-approval check:** the head is checked again under the lock, so a stale phrase is refused even if the head moves between the gate check and the lock.
- **Separate gates:** the smoke gate and its phrase cannot open the pilot, and the pilot gate and its phrase cannot open the smoke test.
- **Order of checks, all before a network client exists:**
  1. the gate, including the API key variable;
  2. `--confirm-real-run`;
  3. complete pricing and currency;
  4. the lock;
  5. ledger verification and reconciliation;
  6. fresh acknowledgement;
  7. cumulative attempts and budget;
  8. sources.

  A failure at any step creates no network client, no run folder and no ledger entry (tested with a provider factory and an SDK import that raise if touched).
- **Dry and mock runs:** a dry run reads the ledger without locking or writing, and reports its status and any problems. Mock runs never touch any ledger.

## 4. Recovery, backup and restoration

**Interrupted run.**
1. Run `dry-run`, read the ledger status, and copy the new acknowledgement into the config.
2. Run `execute --confirm-real-run --resume results/experiments/hybrid/real/<run_id>`.
- Uncertain rounds (intent and reservation, no outcome) are **not** re-sent. They stay charged at their full allowance until `--retry-uncertain` is given explicitly.
- Failed rounds need `--retry-failed`.
- Resume only proceeds when the ledger verifies and reconciles with every real folder, the request bodies hash identically, and the configuration, manifest and sources file are unchanged.

**What reconciliation detects (fail closed, and reported by the audit):**
- ledger file: a missing, cut-off, edited, re-ordered or emptied ledger; a wrong version or wrong ceilings;
- ledger contents: orphaned or duplicate reservations and settlements; a source owned by two runs;
- run folders: a real folder the ledger does not know; an intent or outcome without a reservation; a reservation that differs from its intent; an altered `requests.jsonl` hash or source; a settlement that differs from telemetry; a missing or edited response (`response_sha256` is checked against the stored text); a deleted folder that has reservations.

**Backup.** Back up only while no real execution is running; the lock file tells you.
1. Check: `python -m src.experiments.hybrid.pilot_runner pilot-ledger-status`. It must report `"ok": true`. Record `head_sha256`, `attempts_used` and `worst_case_total`.
2. Archive the ledger **together with** every real run folder of the scope, in one archive:
   ```bash
   tar -czf hybrid_real_backup_$(date -u +%Y%m%dT%H%M%SZ).tgz \
       results/experiments/hybrid/real_budget_ledger.jsonl results/experiments/hybrid/real \
       results/experiments/hybrid/smoke_test/real_budget_ledger.jsonl results/experiments/hybrid/smoke_test/real
   shasum -a 256 hybrid_real_backup_*.tgz      # keep this hash with the recorded head
   ```
   Store the archive and the recorded head and totals outside the repository. Never store `.env`.

**Restore.**
1. Make sure no execution is running.
2. Restore the ledger and the run folders **from the same archive**, never one without the other. A mixed restore fails closed by design.
3. Run `pilot-ledger-status` and `smoke-ledger-status`. Both must report `"ok": true`, and `head_sha256` must equal the recorded value.
4. **Never restore an older archive over newer activity.** An older but internally consistent pair would understate the usage. Compare `attempts_used` and `worst_case_total` with the last recorded values and with the provider's usage page before any further real run.

**Rebuilding a lost ledger** from intact run folders: `pilot-ledger-init` refuses while a ledger exists. With the ledger moved aside, it re-derives every reservation and settlement from the folders' own intents, telemetry, requests and responses. The test `test_pilot_ledger_reinitialisation_reproduces_history` confirms the accounting is identical. This is a documented recovery, not a reset.

## 5. Diagnostics

**7G update.** HTTP 429s now follow the documented decision order in `classify_429` (see the 7E report §14 and the incident note).
- **Fatal, stopping a pilot run after the first such attempt:** credit exhaustion, insufficient quota, billing hard limits, other billing or account codes, and unexplained 429s.
- **Retryable:** genuine rate limits only, honouring `Retry-After`.
- **Ledger:** unchanged. A fatal 429 settles as one failed attempt, reserved at its worst case.


The 7E structured diagnostics (status, `error.code`/`type`, `Retry-After`, rate-limit headers, `req_…` id; allowlisted and pattern-validated; no messages, no other headers) apply unchanged to pilot runs. Ledger entries contain no provider text at all. Retry and fatal-error behaviour is unchanged.

## 6. Tests

23 new test cases, all with fake clients and no network:
- **Config and limits:** project config ceilings and closed gate (including 721 attempts / USD 40.01 / EUR / 181 sources refused); cumulative attempts across runs including retries (4 + 8 = 12, then refused).
- **Accounting:** cost split (confirmed / without usage / outstanding); missing usage is never zero.
- **Sources and recovery:** no source sent by two runs (5 + 7, disjoint, then refused); uncertain and failed rounds recovered only in their own run, with sessions recorded and exactly one successful response per source.
- **Approval:** stale, foreign and old-format acknowledgements refused; closing and reopening the gate doesn't reset usage; the smoke approval can't open the pilot.
- **Refusals:** no network client on any refusal (gate, missing ledger, lock, budget).
- **Fail closed:** 6 ledger corruption variants; 6 altered or missing history variants, each refused and each failing the audit check.
- **Dry and mock runs** never touch the ledger.
- **Credentials:** none in the ledger or the run folder.
- **Rebuild:** re-initialisation reproduces the history.
- **Plan:** the 180-source plan is unchanged.

Adapted existing tests (behaviour is now stricter, nothing weakened):
- A pilot budget below one attempt is refused before any folder exists, instead of producing a stopped run.
- Two tests that resume after using up 12 attempts now get 40 attempts, so they still test the resume mismatch.
- The pilot acknowledgement test checks the new head-bound phrase.
- `approve()` and `run()` set up the ledger and renew the acknowledgement; the stale-approval tests call `execute` directly.

## 7. Remaining limitations

1. Restoring an older but internally consistent backup of the ledger **and** folders would understate usage. The documented check against recorded heads and the provider's usage page is procedural, not enforced.
2. Billing data is not integrated, so worst-case amounts stay charged until a documented billing reconciliation entry type exists.
3. The lock is advisory (`flock`) and local. Two machines sharing the results over a network file system are not protected.
4. A new run that skips other runs' sources produces a partial run folder. Analysis must combine runs through the ledger's source ownership, or a single run must be resumed. Resuming one run is the recommended path.
5. The USD 40.00 and 720-attempt ceilings are engineering limits chosen from the 7E dry run. Your actual budget and request limit are still to be decided.
