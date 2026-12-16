# Statistical methodology: QASPER baseline confidence intervals

Implementation: `src/evaluation/qasper_baseline_analysis.py` (`cluster_bootstrap`). Results are in `real_baseline_bootstrap_ci.csv`.

## Per-question score

For each question, the official QASPER evaluator (vendored `qasper_official.py`) gives:
- **Answer-F1**: the maximum token F1 over the reference annotations.
- **Evidence-F1**: the maximum paragraph F1 over the reference annotations.

The reported metric is the mean over questions.

## Two scoring populations

| Population | Questions | How the HTTP 503 question is treated |
|---|---|---|
| **answered_77** | the 77 questions with a model response | It has no score: it is a missing value, not a zero, and it is left out of the population. |
| **strict_78** | all 78 selected questions | It is scored 0 for both metrics, the official evaluator's rule for a missing prediction. |

- No question is excluded silently. The per-question CSV keeps the 503 question's answered-population scores empty and marks its strict zero with `strict_score_imputed_zero=True`.
- The 503 is an operational failure. It is not counted as invalid JSON, a refusal or a hallucination.

## Cluster (paper-level) bootstrap

- **Why resample papers.** Questions about the same paper share one context and often related evidence, so their scores are correlated. Resampling questions independently would treat 78 correlated observations as independent and understate the uncertainty.
- **Resampling unit: the paper.** Each of 10,000 replicates (seed 42) draws 20 papers with replacement from the 20 selected papers, as many as in the sample.
- **Whole papers enter.** Every question of a drawn paper enters the replicate. In answered_77, that means every *answered* question, since the 503 question's paper (1612.06685, 3 questions) contributes its 2 answered questions. In strict_78, the 503 question enters with score 0 whenever its paper is drawn.
- **Replicate statistic:** the mean over all question rows in the replicate. This is the ratio estimator (sum of scores ÷ number of questions), so papers with more questions weigh more, exactly as in the point estimate.
- **Interval:** the 95 % percentile interval, the 2.5th and 97.5th percentiles of the 10,000 replicate means. The bootstrap standard error is the standard deviation of the replicates.
- **Comparison only:** a question-level bootstrap is reported in the JSON. It gives a narrower Evidence-F1 interval (0.475–0.652 compared with 0.446–0.672), which is consistent with positive within-paper correlation.

## Caveats

- **Few clusters.** With only 20 clusters, percentile intervals are approximate and may be slightly too narrow.
- **No inference beyond the selection.** The intervals describe sampling variability of papers similar to these 20. They do not cover prompt, model or run-to-run variability, and they do not support claims about the full validation or test split.
- **No significance tests.** No hypothesis test is performed, because nothing is being compared.
