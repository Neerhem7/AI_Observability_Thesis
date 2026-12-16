# Milestone 7I — Pilot execution fairness and Retry-After safety

Date: 2026-12-15. Scope: the two operational improvements identified in the 7H pre-pilot readiness review.
**No API calls, no spend, no network client, both approval gates closed, nothing committed.**

## Summary

| Change | Status |
|---|---|
| Task-balanced, deterministic execution order (recorded in the manifest, audited, resume-safe) | Done |
| Retry-After honoured, never shortened; long waits stop the run as a resumable failure | Done |
| Final-attempt Retry-After no longer dropped (gap found in review) | Done |
| Recorded `retry_not_before_utc` enforced at session start (gap found in review) | Done |
| Research design, source selection, splits, ledger format, historical runs | **Unchanged** |

Nothing in either change needed a change to the research design, the source selection, historical results or the ledger format, so neither had to be stopped.

### How the work was done

The implementation was carried out in two sessions on 2026-12-15:
- **Session 1:** implemented the execution order, Retry-After parsing and the "too long → stop" path, with tests and the README section. It ended before writing this report.
- **Session 2 (this report):** reviewed that work, found two remaining ways a request could still be sent before the provider's requested time, fixed them, and added tests. It then ran the full test suite and the integrity checks and wrote this report.

## 1. Task-balanced execution order

**Before.** Requests were sent in plan order: all 60 Data2txt items, then 60 QA, then 60 Summary. A run that stopped early (budget, fatal error, interruption) could hold only Data2txt results.

**After. Rule `pilot-execution-order-v1`, seed 42 (the plan's seed).**
1. Within each task, items are sorted by `sha256("<seed>|pilot-execution-order-v1|<task>|<source_id>|<slot>")`.
2. The tasks are then interleaved round-robin in sorted task order (Data2txt, QA, Summary).

**Properties, checked on the real 180-source plan:**
- 60 / 60 / 60 items, and the plan is identical to the stored 7F dry-run manifest (`hybrid_dryrun_pilot_20261215T210044Z_099beb`).
- Any prefix of the order differs by at most **1** request between tasks.
- The order begins Data2txt, QA, Summary, Data2txt, QA, Summary, …
- Order sha256 prefix: `f86a5f923b4aa1f2`.
- Inputs: only the seed and item identities (task, source id, slot). No labels, annotations, responses or outcomes are used.
- Unchanged: source selection, partitions (per task: 36 train / 12 validation / 12 test), context groups and spec hash `099beb`.

**Recorded and enforced:**
- A full-pilot run's `source_manifest.json` holds the unchanged plan plus an `execution_order` block: rule, seed, ordered keys and sha256.
- **Resume:** refuses a stored plan that differs from today's, or an order that the rule does not reproduce.
- **Audit:** a new check, `execution_order_reproduced_and_followed`, confirms that the order is reproduced and that first sends followed it.
- **Duplicates:** skipping, resuming and retrying are still decided per request id, and source ownership in the cumulative ledger is still checked before every send. The order therefore cannot cause a duplicate.
- **Backward compatibility:** runs created before 7I (no recorded order) keep plan order and are audited exactly as before. Smoke-test runs keep plan order and their manifest format.

## 2. Retry-After safety

**Before.** The wait was capped at 60 s. If the provider asked for longer, the retry still happened after 60 s, which was earlier than requested.

**After.**

| Situation | Behaviour |
|---|---|
| Valid hint ≤ 60 s (`retry.max_backoff_seconds`) before a retry | Waited in full; jitter only lengthens it |
| Valid hint > 60 s before a retry | No retry. The failure is recorded (`retry_after_wait_exceeded_seconds`) and the run stops; it is resumable |
| Valid hint on the **final** allowed attempt, ≤ 60 s | **New:** reported as `retry_after_pending_seconds` and waited in full before the next request |
| Valid hint on the final attempt, > 60 s | **New:** the run stops as above (previously dropped) |
| Any unwaited hint | **New:** `retry_not_before_utc` is written to `failures.jsonl` |
| A new or resumed session of the same kind and mode before that time | **New:** refused with `RetryAfterPending` before any ledger append or network client. An unreadable value fails closed |
| Malformed hint: negative, signed, NaN/inf, exponent, text, non-IMF date, more than 12 digits | Ignored and reported in diagnostics; bounded exponential back-off applies |
| Billing, quota, credit exhaustion, unclassified 429 | Still fatal after one attempt, whatever the hint |

**Accepted formats**, in the SDK's precedence:
1. `retry-after-ms`
2. `retry-after` in delta-seconds
3. `retry-after` as an IMF-fixdate HTTP-date (a past date means 0)

**No unbounded loops:**
- Attempts never exceed `1 + max_retries`.
- Each wait is at most 60 s × (1 + jitter).
- Longer requests stop the run instead of waiting.

**Ledger accounting is unchanged:**
- Every attempt made is counted.
- A refused session appends nothing to the ledger, so the approval phrase does not go stale.

## Files

**Modified**

| File | Change |
|---|---|
| `src/llm/retry.py` | Retry-After floor, `retry_after_exceeds`, `valid_wait`; final-attempt hint reported (`retry_after_pending_seconds` / `retry_after_exceeded_seconds`) |
| `src/llm/openai_provider.py` | `parse_retry_after`: all three formats, strict patterns, malformed reported (session 1) |
| `src/experiments/hybrid/experiment_spec.py` | `execution_order`, `order_items` (session 1) |
| `src/experiments/hybrid/instrumentation.py` | Passes both Retry-After fields through `InstrumentedResult` |
| `src/experiments/hybrid/pilot_runner.py` | Manifest order, resume and audit checks (session 1); `RetryAfterPending`, `retry_not_before`, `check_retry_not_before`, pending wait before the next request, `retry_not_before_utc` in failures |
| `tests/test_retry_after.py` | Extended (29 test functions, 70 cases including parameters) |
| `README.md` | Milestone 7I section |

**Created**
- `tests/test_pilot_execution_order.py` (session 1; 11 tests)
- this report

## Tests (fake clients, fake clocks, no network)

**New in session 2:**
- A long hint on the final attempt is reported, not dropped.
- A permitted final-attempt hint is owed to the caller.
- Unusable final-attempt hints (none, 0, negative, NaN, inf) owe nothing.
- A single-attempt policy still reports a long hint.
- Fatal kinds owe nothing, even with long hints.
- **Runner:**
  - Waits the owed 7 s in full before the next request.
  - Stops when the final attempt asks for 300 s.
  - An immediate resume after a 120 s stop is refused. Nothing is sent and the ledger bytes are unchanged; the resume succeeds once a fake clock passes the deadline, with no duplicates and a clean audit.
  - A pending hint also blocks a **new** run: no folder is created and nothing is recorded in the ledger.
  - An unreadable deadline fails closed; the deadline is exact to the second; mock runs never see real waits.

**Results:**

| Run | Result |
|---|---|
| Before changes (session 2 baseline) | 787 passed, 7 skipped; 1 environment failure because raw RAGTruth was not yet copied (passes once copied) |
| Targeted suites (7I + 429 + runner) | all pass |
| **Full suite after changes** | **801 passed, 6 skipped, 0 failed** (Python 3.12.3, `requirements-lock.txt`, `OPENAI_API_KEY` unset) |

The skips are SummEval and Milestone 6C/6D data that were not present in the test copy; they are unrelated to this milestone.

The tests ran on a copy of the project because the desktop workspace's own disk was full. The edited files were written back afterwards.

## Integrity (before / after)

- **Before:** sha256 of all 111 files under `results/experiments`, `data/processed` and `configs`, read from the project folder before any session-2 change.
- **After the final write-back:**
  - **Re-hashed byte-for-byte, all identical to before:** both ledgers, `configs/experiment_config.yaml`, `ragtruth_sources.jsonl`, the 7F pilot dry-run `source_manifest.json`, and the smoke real run's `telemetry.jsonl` and `failures.jsonl`.
  - **Re-listed:** all 92 files under `results/experiments/hybrid`. Every size and modification time is identical, and no file or folder was added.
  - **Test runs:** these write only to temporary directories.
- **Ledgers** (byte-identical, and equal to the hashes taken on the device at the start of the session):
  - `real_budget_ledger.jsonl`: `d7f86fa3…a463f7d5`
  - `smoke_test/real_budget_ledger.jsonl`: `776fa0c9…29b2d3568`
- **Historical run folders** (3 pilot dry runs, 1 pilot mock run, 6 smoke dry runs, 1 smoke mock run, 1 smoke real run): unchanged. Their last-modified times (all ≤ 21:00 UTC) also predate session 1's code edits (from 21:43 UTC).
- **Pilot plan:** 180 sources and splits identical to the stored 7F manifest; spec hash `099beb`.
- **Gates:** pilot gate `approved: false` with budget, request limit and acknowledgement unset; smoke gate `approved: false` with acknowledgement unset. The config file was not modified.
- **Secrets:** no credential patterns in new code, docs or output. The only `sk-` strings are the fake test key used to prove keys never reach output. Failure records still store kinds and sanitised diagnostics only, never provider messages.

## Remaining limitations

- `retry_not_before_utc` uses the local wall clock. A badly wrong system clock could shift it; the next request would then simply get a 429 again, with no extra spend beyond one attempt.
- The deadline check covers runs of the same kind and mode (the pilot does not consult smoke-test folders, and vice versa). Both use the same account, but they never run at the same time by design.
- The obsolete RFC 850 and asctime date forms are treated as malformed (back-off applies). OpenAI sends seconds or milliseconds.
- The 7H report itself is not in the repository, so its findings were taken from the task description.

## Confirmation

- Zero real API calls; no network client created.
- Zero spend.
- Both approval gates closed; no budget, limit, pricing, model or phrase changed.
- Neither ledger nor any historical run modified.
- Nothing committed (the repository still has no commits).
