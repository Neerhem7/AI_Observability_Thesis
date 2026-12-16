# Exploratory analysis of operational and hybrid signals (real data, no API calls)

| Item | Value |
|---|---|
| Date | 2026-12-16 |
| Code | `src/evaluation/pilot_exploratory_analysis.py` (new; no existing code or results changed) |
| Output | `pilot_exploratory_analysis.json` |
| Inputs | Pilot run `hybrid_real_pilot_20261215T234144Z_61163c`, the locked human labels (hashes unchanged: `ac2cc7619b08`, `3b23d4e9c957`), RAGTruth sources, and the QASPER baseline records and per-question scores |
| AI proposals | Not read |

**Status: EXPLORATORY.** This analysis does not replace the powered comparison required by the hybrid protocol. The pilot was not powered for detector comparison. All 60 Summary responses are used in cross-validation; the held-out pilot test partition has only 4 positives.

## Pre-specified design

- **Features:** the project's unchanged `build_matrix` (allowlists and leakage audit). Operational features that are constant on the task (`attempts`, `failed_attempts`, `finish_reason_length`) were dropped, leaving 32 quality, 8 operational and 40 hybrid features for Summary.
- **Detector:** L2 logistic regression with fixed C = 0.1, `class_weight=balanced`, and median imputation and standardisation fitted within each fold. No hyper-parameter tuning.
- **Evaluation:** stratified 5-fold cross-validation repeated 20 times (seeds 0–19). Bootstrap 95 % CIs use 2,000 replicates with seed 42. Each source has one response, so resampling responses equals resampling sources.
- **Scope:** only the Summary task is modelled (14/60 positives). QA (2/60) and Data2txt (0/60) cannot be modelled.

## A. Operational signals: hallucinated vs not (Summary, n = 60, 14 positives)

| Feature | Median hallucinated | Median not | Univariate ROC-AUC [95 % CI] |
|---|---|---|---|
| End-to-end latency (ms) | 2,282 | 2,602 | 0.478 [0.299, 0.666] |
| Input tokens | 530 | 563.5 | 0.515 [0.335, 0.690] |
| Output tokens | 127 | 138 | 0.519 [0.346, 0.694] |
| Output/input token ratio | 0.220 | 0.223 | 0.463 [0.284, 0.637] |
| Output tokens per second | 57.0 | 53.0 | 0.593 [0.427, 0.745] |

Every interval includes 0.5, so no single operational signal separates hallucinated from non-hallucinated summaries.

## B. Exploratory detection: quality-only vs operational-only vs hybrid (Summary, prevalence 0.233)

| Family | Features | AP of averaged out-of-fold score [95 % CI] | AP mean ± SD over 20 repeats | ROC-AUC mean |
|---|---|---|---|---|
| Quality-only | 32 | 0.299 [0.162, 0.535] | 0.282 ± 0.035 | 0.562 |
| Operational-only | 8 | 0.180 [0.106, 0.299] | 0.197 ± 0.023 | 0.361 |
| Hybrid | 40 | 0.270 [0.152, 0.486] | 0.265 ± 0.031 | 0.530 |

Paired AP differences (bootstrap):

| Comparison | Difference [95 % CI] |
|---|---|
| Hybrid − quality | −0.032 [−0.101, 0.018] |
| Hybrid − operational | +0.106 [−0.008, 0.265] |
| Quality − operational | +0.137 [−0.002, 0.322] |

**Interpretation (exploratory).**
- No family is distinguishable from another, and all intervals are wide.
- Operational-only performs *below* chance (ROC-AUC 0.361). This is the pattern expected when features carry no signal and the model overfits fold-specific noise.
- Adding the operational features to the quality features did not improve detection in this sample; the point estimate is slightly lower.
- With 14 positives in one task, one model and one annotator, these results cannot establish superiority or inferiority. They provide no evidence that operational telemetry helps detect content hallucinations when every request succeeds.

## C. QASPER: operational signals vs answer quality (answered n = 77; paper-level bootstrap)

| Association | Spearman ρ [95 % CI] |
|---|---|
| Latency ~ Answer-F1 | −0.270 [−0.561, 0.024] |
| Output tokens ~ Answer-F1 | −0.251 [−0.570, 0.058] |
| Latency ~ Evidence-F1 | −0.204 [−0.502, 0.076] |
| Output tokens ~ Evidence-F1 | −0.242 [−0.529, 0.036] |
| Input tokens ~ Answer-F1 | −0.018 [−0.274, 0.182] |
| Input tokens ~ Evidence-F1 | −0.154 [−0.392, 0.071] |

- Longer and slower responses tended to have lower lexical overlap, but every interval includes zero.
- Part of the association is mechanical: verbose answers lower token-F1 precision.
- Responses that claimed the question was unanswerable had a median of 74.5 output tokens, against 148 for answerable claims. Output length therefore tracks one kind of model behaviour, but that behaviour is also visible in the content itself.
