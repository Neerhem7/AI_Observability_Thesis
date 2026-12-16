# Incident note: live smoke test of 2026-12-15, HTTP 429 on all 12 attempts

**Run:** `results/experiments/hybrid/smoke_test/real/hybrid_smoke_real_20261215T203344Z_37df1e`. The run folder, its stored audit and the cumulative smoke ledger are **unchanged**; this note is the only record of the confirmed cause.

## Confirmed cause: prepaid credit balance exhausted

**Evidence:** the OpenAI Analytics dashboard, read by the user after the run, lists all 12 attempts as

> HTTP 429 — Credit balance exhausted: "The organization has no prepaid API credits remaining."

It was not a rate limit. The organisation's limits for `gpt-6.2-sol` (5,000 RPM / 1,000,000 TPM / 1,350,000 TPD, usage tier "Build") were far from reached: 12 attempts in 47 s used about 0.24 % of RPM and at most about 7 % of TPM.

## What the runner recorded, and why it was wrong

**What was recorded:** `http_status: 429` and `final_error_kind: rate_limit` (retryable) for every attempt. Each of the 3 requests was retried 3 times, so 12 attempts were made and the run stopped after 3 consecutive failed requests.

**Why it was wrong:** the classifier at the time treated a 429 as fatal only if `insufficient_quota` appeared in the error code or text. Credit exhaustion has a different message ("no prepaid API credits remaining"), so it fell through to the default `rate_limit`.

**What can't be reconstructed:** the run predates the structured diagnostics (7E follow-up), so the provider's `error.code` / `error.type`, rate-limit headers and request IDs were not recorded.

**Consequences:**
- **11 unnecessary attempts.** One attempt would have been enough.
- **The smoke-test allowance is exhausted.** The ledger counts all 12 attempts, as it must, and the allowance is not reset.
- **Cost:** the ledger holds a USD 0.52856 worst-case reservation. No usage was reported, and with no prepaid credits nothing should have been billed. The reservation stays until a documented billing reconciliation replaces it.

**Correction to the earlier investigation (7E follow-up):**
- What it got right: it showed that the *code* `insufficient_quota` was not what the classifier saw.
- What it got wrong: it then judged a project-level limit or budget most likely. In fact it was a credit-exhaustion 429 that the classifier did not recognise. The investigation had listed billing-related 429s as "not ruled out".

## Fix (Milestone 7G)

`src/llm/openai_provider.py` (`classify_429`) now applies a documented decision order to every HTTP 429:

1. **Billing code:** a known billing/quota `error.code` or `type` → **fatal**. The known codes are `insufficient_quota`, `billing_hard_limit_reached`, `billing_not_active`, `access_terminated`, `account_deactivated`, plus defensive names for credit exhaustion.
2. **Rate-limit code:** `rate_limit_exceeded`, or type `requests`/`tokens` → retryable.
3. **Billing word in the code or type** (quota, billing, credit, prepaid, balance, payment) → fatal.
4. **Specific billing phrase in the message** → fatal. This is what catches "no prepaid API credits remaining" → `credit_balance_exhausted`.
5. **Rate-limit phrase in the message** → retryable.
6. **Rate-limit evidence in the headers:** `x-ratelimit-remaining-*` = 0, or a `Retry-After` header → retryable, honouring `Retry-After`.
7. **Anything else** → `unclassified_429`, **fatal**: one attempt, then the run stops.

The diagnostics record `error_category` and `classification_basis`, both from a fixed vocabulary. The message is used for matching in memory only and is never stored.

**Regression test:** `test_dec15_credit_exhaustion_now_stops_after_one_attempt` replays twelve SDK-generated credit-exhaustion 429s. The runner now makes **1** attempt and stops with `fatal provider error: insufficient_quota`, with diagnostics `error_category: credit_balance_exhausted` and `classification_basis: message_pattern`.

## Before any further real request

1. Add prepaid credits to the organisation, and set a budget alert.
2. The smoke-test allowance (12/12) is exhausted. Another live smoke test needs a new, explicit, documented decision and approval; it is not a reset of this record.
