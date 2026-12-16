# QASPER real-model baseline: final results (gpt-6.2-sol)

Final, verified version (analysis `qasper-baseline-analysis-v1`, 2026-12-16).

**Supersedes.** The first version of this file reported question-level confidence intervals and three "fabricated evidence candidates". Both were corrected after verification; see "Discrepancies" below.

**Companion files** (all in `results/experiment_design/qasper/`):

| File | Content |
|---|---|
| `real_baseline_bootstrap.json` | full analysis output |
| `real_baseline_bootstrap_ci.csv` | confidence intervals |
| `real_baseline_per_question_scores.csv` | per-question scores |
| `real_baseline_statistical_methodology.md` | bootstrap method |
| `real_baseline_verification_report.md` | 19 checks |

Reproduce, offline with no API calls:

`python -m src.evaluation.qasper_baseline_analysis --run-id qasper_baseline_20261216T180345Z_ce3a07`

## Dataset and model configuration

| Item | Value |
|---|---|
| Dataset | QASPER, revision `06806e4608976fc2fac0a090ac425d5b2b29caf4`, official **validation** split (pilot selection) |
| Selection | 78 questions from 20 papers (1–12 questions per paper); no train or test data used; no overlap with the train or test splits |
| Model | `gpt-6.2-sol`, OpenAI Responses API, `store=false`, no temperature or top_p sent, `max_output_tokens` 1,664 (reasoning included), timeout 120 s |
| Input | title + abstract + full paper text + figure and table captions; prompt `qasper-qa-v1` (unchanged from the mock pipeline) |
| Output | JSON with `answer`, `evidence` (verbatim quotes), `answerable` |
| Execution | one attempt per question, no retries; run `qasper_baseline_20261216T180345Z_ce3a07`, 2026-12-16 18:03–18:07 UTC, after explicit approval |
| Scoring | official QASPER evaluator functions (allenai/qasper-led-baseline `evaluator.py`, vendored verbatim): token Answer-F1 and paragraph Evidence-F1, best reference per question |

## Main results

The cluster bootstrap resamples papers (10,000 replicates, seed 42, 95 % percentile intervals).

| Metric | Answered (n = 77) | 95 % CI | Strict (n = 78, 503 scored 0) | 95 % CI |
|---|---|---|---|---|
| **Answer-F1** | **0.333** | 0.273–0.396 | **0.329** | 0.269–0.391 |
| **Evidence-F1** | **0.565** | 0.446–0.672 | **0.557** | 0.440–0.663 |

**Which population to report.**
- **Strict (n = 78)** is the official QASPER convention: the official `evaluate()` scores a missing prediction 0 and keeps it in the mean. Use it as the headline.
- **Answered (n = 77)** describes the quality of the responses that were received.

The two differ only by the one HTTP 503 question. The bootstrap standard error is 0.031 for Answer-F1 and 0.057 for Evidence-F1.

**Answer components** (answered, n = 77):

| Measure | Value |
|---|---|
| Precision | 0.309 |
| Recall | 0.491 |
| Exact match | 0.065 |

**Answer-F1 by type.** The official grouping uses the type of the best-matching reference; the project grouping uses the question-level answer type.

| Official type | n | Answer-F1 | Project type | n | Answer-F1 |
|---|---|---|---|---|---|
| Extractive | n/a | 0.375 | Extractive | 27 | 0.400 |
| Abstractive | n/a | 0.234 | Mixed (annotators disagree on type) | 24 | 0.344 |
| Boolean (yes/no) | n/a | 0.208 | Abstractive | 13 | 0.242 |
| None (unanswerable) | n/a | 0.444 | Yes/no | 7 | 0.208 |
| | | | Unanswerable | 6 | 0.333 |

The subgroups are small, so there are no confidence intervals per type.

**Yes/no questions** (n = 7):
- Precision 0.178, recall 0.714.
- Polarity agreement (over the 9 questions with at least one yes/no reference, including mixed-type questions): 5 of 6 answers with a parseable yes/no (0.83); 3 answers had no parseable polarity.

**Evidence** (answered, n = 77):
- Precision 0.538, recall 0.654.
- Of the 77 questions: 51 matched a gold evidence item exactly, 12 had no match, 5 had no predicted evidence, and 9 had no reference evidence available.
- On the 69 questions with reliable references, Evidence-F1 is 0.601.

## Operational results

All figures come from provider-reported telemetry and the attempt ledger; none are estimated.

| Measure | Value |
|---|---|
| Provider calls / attempt intents / settlements | 78 / 78 / 78 |
| Retries | 0 |
| Successful responses | 77 (all `finish_reason=completed`) |
| Failures | 1: HTTP 503 `server_is_overloaded` |
| Latency (successful, final attempt) | median 2.59 s, p95 4.45 s, mean 2.80 s, max 8.12 s |
| Output tokens (reasoning included) | median 136, p95 302, max 393; total 11,700. No truncation: max 393 of the 1,664 limit |
| Input tokens | median 4,899, max 8,756; total 379,670 |
| JSON validity | 77/77 responses valid |
| "Not answerable" claims | 8/77 (10.4 %) |
| Usage-derived cost | **$0.8763** (ledger = recomputed from tokens × $2 / $10 per 1M = budget summary); budget $5.00; no uncertain requests; no budget stop |

## Failure analysis

**The HTTP 503 failure.**
- Question `8d4ac4af…` (paper 1612.06685, a yes/no question) received an HTTP 503 "server overloaded" response after 0.68 s.
- It was one attempt, with no response text and no token usage, so its cost is $0.
- It is an **operational availability failure** (1/78 = 1.3 % of requests). It is not an invalid-JSON response, not a refusal and not a hallucination.
- By design, it was not retried.
- It is excluded from the answered population, where its score is missing rather than zero, and scored 0 in the strict population.

**"Quote not found in the paper": no fabricated evidence found.**
- The project's evidence locator flagged 3 of the 162 predicted quotes as not found in the paper: `ef721207…`, `7ae38f51…` and `a9337636…`.
- Checked against the full text the model was given, all three are **verbatim sentences from the paper's abstract**, for example "Our best models achieve an average accuracy of …".
- The locator searches only body paragraphs, captions and headings. No QASPER gold evidence string in these 78 questions comes only from the abstract (0 of 167 text-evidence strings), so abstract quotes cannot earn evidence credit. They lower evidence precision, but they are correct, grounded quotes.
- **Result: 0 of 162 predicted quotes are fabricated.** The earlier label "fabricated-evidence candidates" was wrong and is withdrawn.

**Answer-level errors.** Lexical scores do not show whether an answer is factually wrong. Answerability disagreement (counted per annotation) is the clearest observable error type:

| Reference annotation | Model claim | Count |
|---|---|---|
| Answerable | Unanswerable | 10 |
| Unanswerable | Answerable | 8 |
| Unanswerable | Unanswerable | 4 |

## Interpretation

- **Lexical Answer-F1 is not factual correctness.** Token F1 measures word overlap with short human answers. The model answers in full sentences: recall (0.49) is well above precision (0.31), and exact match is 6.5 %. The effect is strongest for yes/no questions, where polarity agreement is 5/6 but Answer-F1 is only 0.21, because "Yes. The authors …" overlaps with "Yes" in one token. Answer-F1 therefore understates correctness.
- **Evidence selection is the stronger capability.** Evidence-F1 (0.56) is clearly above Answer-F1 (0.33), and every quote was verbatim from the given context.
- **The run is operationally reliable.** No retries were needed, all 77 responses were valid JSON, latency was low and cost was below $1. The only failure was provider-side.

## Limitations

- **Small sample.** 78 questions from 20 papers give wide intervals (Evidence-F1 spans about 0.22). Questions within a paper are correlated, which is why the bootstrap resamples papers. The results are a descriptive single-run baseline for one model. They do not support significance claims or generalisation to the full QASPER validation or test set, other models, or other prompts.
- **One run.** The model was not run repeatedly, so run-to-run variance is not measured.
- **The prompt was not tuned.** It was not changed after seeing results. A length instruction would probably raise Answer-F1 without changing correctness.
- **Evidence scoring adaptation.** Quotes are mapped to their containing paragraph before the official paragraph F1 (documented in `qasper_evidence_eval.py`). Abstract quotes score as non-matching. Whitespace normalisation of gold evidence does not change the result: strict Evidence-F1 is 0.5574 with and without it.
- **Subgroup sizes.** The by-type and yes/no figures rest on 6–27 questions and are indicative only.
- **Cost is an upper bound.** Cached input was charged at the full input price.
- **Gold labels and evaluator outputs are offline only.** They are used for evaluation, never as runtime detector features.

## Discrepancies with the first version of this report

1. **Confidence intervals.** The first version used a question-level bootstrap (seed 0, answered n = 77 only): Answer-F1 0.270–0.401, Evidence-F1 0.476–0.654. The paper-level cluster bootstrap gives Answer-F1 0.273–0.396 and a **wider** Evidence-F1 interval of 0.446–0.672, because evidence quality varies by paper. The cluster intervals replace the earlier ones.
2. **"Three fabricated evidence candidates" was wrong.** All three are verbatim abstract quotes; the correct count of fabricated quotes is 0.
3. **Point estimates were correct.** They are confirmed by an independent re-scoring with the official evaluator: 0.333 / 0.329 Answer-F1 and 0.565 / 0.557 Evidence-F1.
