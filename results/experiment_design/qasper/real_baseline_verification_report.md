# Verification report: QASPER real baseline analysis

Analysis `qasper-baseline-analysis-v1`, run `qasper_baseline_20261216T180345Z_ce3a07`. **API calls made: 0.** Every figure is recomputed from the raw per-question records. No raw output, ledger, evaluation file or annotation was modified (hashes below; the test suite also asserts this).

## Record counts

| Source | Records | Notes |
|---|---|---|
| Planned question ids (`run_metadata.json`) | 78 | 78 unique; 20 papers; all `split=validation` |
| `qa_records.jsonl` | 78 | 77 `success`, 1 `error` (HTTP 503); 0 mock; 0 extra, 0 missing |
| `attempt_ledger.jsonl` | 156 | 78 intents + 78 settlements: 77 success, 1 `failed_http_error` (charge 0.0) |
| `evaluation_records.jsonl` | 78 | 77 `evaluated`, 1 `skipped_no_response` (the 503) |
| Predicted evidence quotes | 162 | 3 flagged `not_found_in_paper`: all verbatim abstract quotes |

## Missing values and exclusions

- **Exactly one question has no model output:** `8d4ac4afbf5b14f412171729ceb5e822afcfa3f4` (HTTP 503 server overloaded, 1 attempt, no response text, no token usage, cost 0).
  - Its Answer-F1 and Evidence-F1 are *missing* (empty in the per-question CSV), not zero.
  - It is excluded from answered_77 and scored 0 in strict_78 (`strict_score_imputed_zero=True`).
  - It is not classified as invalid JSON (`generation_format_valid` is null), as a refusal or as a hallucination.
- **No other question is excluded.** 77 + 1 = 78 in every file.
- **Missing usage:** only the 503 question has token usage and cost null; it is not counted as zero tokens in the token statistics.

## Checks (all must pass)

| # | Check | Result |
|---|---|---|
| 1 | 78 planned question ids, unique | PASS |
| 2 | qa_records: one per planned question, no extras | PASS |
| 3 | evaluation_records: one per planned question, no extras | PASS |
| 4 | all planned questions in the validation split | PASS |
| 5 | no mock records | PASS |
| 6 | 20 papers | PASS |
| 7 | 77 successful generations, 1 failure | PASS |
| 8 | the failure is HTTP 503 server_error, 1 attempt, no response text, no usage | PASS — {'question_id': '8d4ac4afbf5b14f412171729ceb5e822afcfa3f4', 'error': 'InternalServerError: Error code: 503 - Our servers are currently overloaded. Please try again later.'} |
| 9 | the 503 question is not scored by the project evaluator (skipped_no_response, scores null, not format-invalid) | PASS |
| 10 | per-question Answer-F1 and Evidence-F1 match an independent official re-scoring | PASS |
| 11 | official evaluate() counts exactly 1 missing prediction | PASS |
| 12 | re-scored means equal the official evaluate() aggregates | PASS |
| 13 | 77-question means equal evaluation_summary.json | PASS |
| 14 | strict mean = answered sum / 78 (the 503 contributes exactly 0) | PASS |
| 15 | precision/recall means equal evaluation_summary.json | PASS |
| 16 | 1 intent and 1 settlement per question; calls = 78; no retries | PASS |
| 17 | ledger tokens equal qa_records tokens | PASS |
| 18 | cost: ledger = recomputed from usage x price = budget summary | PASS — 0.87634 |
| 19 | 503 settled with charge 0.0 and status failed_http_error | PASS |

## Independent re-scoring

Method:
- Gold references were rebuilt with the official `get_answers_and_evidence` from the processed QASPER questions.
- Predictions come from `prediction_for_scoring` and the mapped evidence strings.
- Scoring used the official `token_f1_score`, `paragraph_f1_score` and `evaluate`.

Results:
- All 77 per-question Answer-F1 and Evidence-F1 values match the stored scores (tolerance 1e-9).
- Official `evaluate()` on all 78 gold questions (1 missing prediction): Answer-F1 0.328899, Evidence-F1 0.557387.
- On the 77 answered questions: Answer-F1 0.333170, Evidence-F1 0.564626.
- Without whitespace normalisation of gold evidence: strict Evidence-F1 0.557387, identical.
- Strict = answered × 77 / 78 exactly, so the 503 contributes exactly 0.

## Discrepancies found

1. **Earlier confidence intervals** were question-level (seed 0, n = 77 only). They are replaced by the paper-level cluster bootstrap (seed 42, 10,000 replicates). Evidence-F1 widens from 0.476–0.654 to 0.446–0.672.
2. **The earlier "three fabricated evidence candidates" claim is incorrect.** The quotes (`ef721207…`, `7ae38f51…`, `a9337636…`) occur verbatim in the papers' abstracts, which were part of the model input. The evidence locator does not index abstracts. 0 fabricated quotes.
3. **Yes/no polarity agreement** (0.83) is computed over 6 parseable answers among 9 questions with a yes/no reference, not over the 7 questions typed yes/no.
4. **No discrepancy** in Answer-F1, Evidence-F1, precision, recall, latency, token counts, JSON validity, the not-answerable count (8) or cost ($0.87634: ledger, usage × price and budget summary agree).

## Input file hashes (sha256, verified unchanged before and after analysis)

| File | sha256 |
|---|---|
| `results/experiments/qasper/baseline/qasper_baseline_20261216T180345Z_ce3a07/approval.json` | `30a186f70ca5b8180cfc0b909868b9854c79ce9b9d327dd3d77a0112465690b6` |
| `results/experiments/qasper/baseline/qasper_baseline_20261216T180345Z_ce3a07/attempt_ledger.jsonl` | `4bd90dcaedffbc38edbbcaed68e2e00ed0ce377210109e64bec93d767fae8ec7` |
| `results/experiments/qasper/baseline/qasper_baseline_20261216T180345Z_ce3a07/budget_summary.json` | `f087f52f2ba51f2d74fc911b5fbe38415b3784f53b371db15f722ee64663cfe0` |
| `results/experiments/qasper/baseline/qasper_baseline_20261216T180345Z_ce3a07/qa_records.jsonl` | `fc0dc4c5226eb66c48f19cbf54f6c146e4d6d3b9ec2002ebe9943e377eef4f97` |
| `results/experiments/qasper/baseline/qasper_baseline_20261216T180345Z_ce3a07/run_metadata.json` | `5e8170a0cc7766296ede8f1c3e36a8a9e97834d2db76070373a960dcdf5dcd60` |
| `results/experiments/qasper/baseline/qasper_baseline_20261216T180345Z_ce3a07/summary.json` | `6f49bd589b1d655ed7d77ccc94666af3005606e284e9571ebf58d789a6f731e3` |
| `results/evaluations/qasper/baseline/qasper_baseline_20261216T180345Z_ce3a07/answer_type_breakdown.csv` | `d7989c44d1f478c1f40b9e424409b86dd8d4b405029b25f0aa8aeb2cf1a1500f` |
| `results/evaluations/qasper/baseline/qasper_baseline_20261216T180345Z_ce3a07/evaluation_metadata.json` | `57bcbc531c897c1fac1045e3ac3d90289078f02eb44a9c1b134021bf2ddf8c43` |
| `results/evaluations/qasper/baseline/qasper_baseline_20261216T180345Z_ce3a07/evaluation_records.jsonl` | `131d38d813f0f72bca191f9b3b6c391db991aa8c4f794e0884005b2dae9c5eab` |
| `results/evaluations/qasper/baseline/qasper_baseline_20261216T180345Z_ce3a07/evaluation_report.md` | `a60271d0e9ec3d0d58386280109989705ed3c013f5b77118ccd73f41f7e306b7` |
| `results/evaluations/qasper/baseline/qasper_baseline_20261216T180345Z_ce3a07/evaluation_results_long.jsonl` | `55dc61124648c76455cefa1404483d31905731e0c6b3bf98134b00fadb1412df` |
| `results/evaluations/qasper/baseline/qasper_baseline_20261216T180345Z_ce3a07/evaluation_summary.json` | `9ff5c88f11bc6dcd1604750a2017fa1ae2c89ed006c0b9c4e4e8b9053a4c6597` |
| `results/evaluations/qasper/baseline/qasper_baseline_20261216T180345Z_ce3a07/evidence_evaluation_summary.json` | `7f2f9cd0aa42bfefceab2bceea6f9c4cd96c7088ec4b00f6e614366cbfb56a6a` |
| `data/processed/qasper/pilot/qasper_validation_questions.jsonl` | `6ad14802502cf100cda2ad10ce5f80aea6d2b4f37217a81be27adbe625330710` |
| `data/processed/qasper/pilot/qasper_validation_papers.jsonl` | `fd3afbb52431991c1a3952970c8ad6542ea6cb34dfc2ad3f1a396c0832f617c1` |
