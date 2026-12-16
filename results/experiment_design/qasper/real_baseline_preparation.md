# QASPER real-model baseline: preparation (no request sent)

Date: 2026-12-16. Module: `src/experiments/qasper_real_baseline.py`. Tests: `tests/test_qasper_real_baseline.py`.

**Scope.** 78 questions of the existing 20-paper validation pilot (QASPER revision `06806e46…`), model `gpt-6.2-sol`. Evaluation uses the existing official Answer-F1 and Evidence-F1. This is a baseline only: no fault injection, no detectors, no hybrid comparison.

## Why a wrapper, not `run_qa` directly

`run_qa` lacked the required safeguards:
- no USD budget and no per-request reservation (only a `--yes` gate);
- retries up to 3 by default;
- no record before sending, so a crash mid-request leaves nothing and a resume could send the same question twice;
- the config's pricing is unset;
- `temperature: 0.0` and `max_output_tokens: 512`, which `gpt-6.2-sol` rejects or truncates (the hybrid pilot sends no temperature and 4,096 tokens).

The wrapper reuses everything else **unchanged**: the loader, selection, context, prompt, OpenAI provider (Responses API, `store=False`, SDK retries off), parsing, signals, record and metadata formats. So `run_evaluation` works unchanged.

## Safeguards

- **Hard budget USD 5.00.** Before each request, an fsynced intent records that request's provable worst-case cost. The request is sent only if *committed + worst case ≤ 5.00*; otherwise the run stops before sending.
- **Worst-case bound:** input tokens ≤ UTF-8 bytes of the instructions and input, plus 64. Output tokens ≤ 4,096, reasoning included.
- **One attempt per question, no retries.** A question with any recorded intent is never sent again.
  - An unknown outcome (timeout, connection error, crash) is `uncertain`, and its worst case stays charged.
  - An HTTP error answer releases the reservation (no output), with cost null.
- **Fatal stops:** credit exhaustion, insufficient quota, billing hard limit, unclassified 429, authentication, permission, model not found.
- **Cost from provider usage only,** at the prices verified 2026-12-16 ($2.00 / $10.00 per 1M input / output tokens, Standard, short context). Cached input is charged at the full rate, which makes it an upper bound. Missing usage gives a null cost, and the worst case stays charged.
- **Key handling:** the API key is read from `.env` by the provider only. It is never printed or stored.
- **Execution gate:** a READY dry-run report, `--approve <its sha256>`, `--confirm-real-run`, an unchanged plan, and unchanged mock results and hybrid ledgers.

## Outputs

| Path | Content |
|---|---|
| `results/experiments/qasper/baseline_preparation/<run_id>/dry_run_report.{json,md}` | the dry run |
| `results/experiments/qasper/baseline/<run_id>/` | after an approved run: `run_metadata.json`, `qa_records.jsonl`, `summary.json`, `attempt_ledger.jsonl`, `budget_summary.json`, `approval.json` |

The mock results (`…/qasper/mock/`) are separate and fingerprinted; `results/experiments/` is git-ignored.

## v2 (2026-12-16 evening): making the provable worst case fit $5

The v1 dry run was READY but its worst case was $6.80 > $5: the run was capped, but not guaranteed to finish.

**Where the worst case comes from (78 requests).**

| Part | Bound | Total |
|---|---|---|
| Input | UTF-8 bytes + 64 per request (11,325–36,269 bytes) | $3.608 |
| Output, v1 | 78 × 4,096 tokens | $3.195 |

The input bound is the provable one (byte-level tokens), so it is kept. In real use, input is about 23 % of the bound (hybrid pilot: mean 0.23, max 0.29). The largest output ceiling that keeps all 78 questions within $5 is 1,784 tokens.

**Is 4,096 needed?** No.
- In the 180 real `gpt-6.2-sol` hybrid responses, all finished `completed`. Output tokens: median 140, max 264. Reasoning tokens: max 94.
- QASPER answers are longer because evidence is quoted verbatim. The longest gold answer + evidence is about 1,440 tokens (about 1,725 with a 20 % JSON-escaping allowance); the median is about 270.
- Truncation risk at the 1,664-token ceiling (gold + 256 reasoning tokens > ceiling): **1 question** (`2740e3d7…`, paper 2002.01207).
- A truncated response keeps its usage-based cost, is recorded with `finish_reason=max_output_tokens`, and is never resent.

| Option | Questions | Worst case | Expected | Fits $5 | Truncation risk |
|---|---|---|---|---|---|
| v1: ceiling 4,096 | 78 | $6.80 | ≈ $1.22 | no | none expected |
| ceiling 2,048 | 78 | $5.21 | ≈ $1.22 | no | none expected |
| **ceiling 1,664 (chosen)** | **78** | **$4.91** | **≈ $1.22** | **yes** | **1 question** |
| ceiling 1,536 | 78 | $4.81 | ≈ $1.22 | yes | 1–2 questions |
| ceiling 1,024 | 78 | $4.41 | ≈ $1.22 | yes | about 5 questions; reasoning headroom too small |
| ceiling 4,096, random paper-level subset | ≈ 54 (44–60) from ≈ 14 papers | ≤ $5 | ≈ $0.85 | yes | none expected |

The expected cost does not depend on the ceiling, because the ceiling is only a limit.

**Decision.** Use a 1,664-token ceiling with all 78 questions. The validation set stays whole, and the subset's loss of about 30 % of questions (wider confidence intervals, plus a subsetting choice to defend) is avoided.

**Code changes (spec `qasper-real-baseline-v2`).**
- A dry run is now NOT READY if the worst case exceeds the budget.
- The report records the ceiling evidence and the at-risk questions.
- `execute` refuses any report made with another spec or ceiling, which includes the v1 report.
- The ceiling is read at call time.
- The tests cover a full worst-case run (every response at the byte-bound input and the full output ceiling completes within $5), truncated responses, and the budget guard on its own.

Unchanged: one attempt per question, no retries, reservation before each request, fail-closed recovery, the same 78 validation questions, the same prompts (prompt hashes identical to v1), mock results and historical ledgers (fingerprints identical).
