# Thesis results tables

**Source of every number:** `docs/thesis/THESIS_EVIDENCE_MASTER.md` (audit of 2026-12-16), which cites the underlying report for each value. All values are measured results from real data or real runs. Mock runs are excluded.

**Abbreviations.**
- AP: average precision.
- CI: 95 % percentile cluster-bootstrap interval. The cluster unit is the document (SummEval), the source (RAGTruth) or the paper (QASPER).
- n.s.: the CI includes 0.

## Table 1. Dataset statistics

| Dataset | Task | Unit | Size used | Labels / ratings | Splits used |
|---|---|---|---|---|---|
| QASPER (rev. `06806e46`) | Document QA | Question over a full paper | Full: 5,049 questions / 1,585 papers. Real baseline: 78 validation questions / 20 papers | 140 answer annotations (pilot validation); official Answer-F1 / Evidence-F1 | Official splits; pilot 20 papers per split (seed 42) |
| SummEval | Summarisation | Summary | 1,600 (100 articles × 16 systems) + 7,749 degraded copies | 3 expert + 5 crowd ratings × 4 dimensions | Document-level 60 / 20 / 20 (seed 42) |
| RAGTruth | RAG generation (QA, Summary, Data2txt) | Response | 17,790 responses / 2,965 sources; 14,289 spans | Response label = ≥ 1 hallucination span | Official test (2,700 responses); validation = 20 % of train source groups (seed 42) |
| Hybrid pilot | RAG generation (QA, Summary, Data2txt) | Response from `gpt-6.2-sol` | 180 RAGTruth train sources (60 per task) | 1 human annotator, binary hallucination | Pilot partitions 36 / 12 / 12 per task |

### Table 1a. RAGTruth composition

| Task | Sources | Responses | Positive | Rate | Test prevalence |
|---|---|---|---|---|---|
| QA | 989 | 5,934 | 1,724 | 0.290 | 0.178 |
| Summary | 943 | 5,658 | 1,686 | 0.298 | 0.227 |
| Data2txt | 1,033 | 6,198 | 4,254 | 0.686 | 0.643 |

### Table 1b. SummEval synthetic degradations

| Type | Succeeded | Excluded | Test prevalence (one-vs-original) |
|---|---|---|---|
| Information omission | 1,531 | 69 | 0.490 |
| Contradiction | 1,423 | 177 | 0.457 |
| Irrelevant insertion | 1,600 | 0 | 0.500 |
| Repetition | 1,600 | 0 | 0.500 |
| Truncation | 1,595 | 5 | 0.498 |
| **Total degraded** | **7,749** | **251** | Primary task (any vs original): 0.827 |

## Table 2. Experimental configurations

| Experiment | Model / data | Signals | Detectors | Selection / thresholds | Statistics |
|---|---|---|---|---|---|
| QASPER real baseline | `gpt-6.2-sol`, Responses API, `store=false`, max output 1,664, timeout 120 s, 1 attempt, cap $5 | Answer/evidence quality + operational telemetry | None (task-quality evaluation) | n/a | Paper-level bootstrap, 10,000 replicates, seed 42 |
| SummEval detection | Real summaries + rule-based degradations | 30 `rq_*` (full) / 11 (conservative, primary) | Majority, random, single-feature rule, a-priori rules, logistic regression | Validation: C grid, class weight; precision target 0.9 | Document bootstrap, 1,000 replicates, seed 42 |
| RAGTruth detection | Historical responses of 6 generators | 59 `rq_*` (QA 42, Summary 38, Data2txt 47); feature-family ablations | Majority, random, single-feature rule, hallucination rules, logistic regression; generator prior (diagnostic) | Validation: precision target 0.9 and validation-F1 threshold | Source bootstrap, 1,000 replicates, seed 42 |
| Hybrid pilot | `gpt-6.2-sol`, original RAGTruth prompts, max output 4,096, cap $9 | Telemetry captured; hybrid feature families defined | **None evaluated** | n/a | Descriptive only |

## Table 3. Main evaluation results

### Table 3a. QASPER real baseline (official evaluator)

| Metric | Strict, n = 78 (503 = 0) | Answered, n = 77 |
|---|---|---|
| Answer-F1 | 0.329 [0.269, 0.391] | 0.333 [0.273, 0.396] |
| Evidence-F1 | 0.557 [0.440, 0.663] | 0.565 [0.446, 0.672] |
| Answer precision / recall | n/a | 0.309 / 0.491 |
| Evidence precision / recall | n/a | 0.538 / 0.654 |
| Yes/no polarity agreement | n/a | 5 / 6 parseable |
| Fabricated evidence quotes | n/a | 0 / 162 |

### Table 3b. SummEval detection, primary task (test n = 1,855, prevalence 0.827)

| Feature set | Model | AP [CI] | ROC-AUC | Specificity |
|---|---|---|---|---|
| none | Prevalence | 0.827 | 0.500 | 0.000 |
| full | Single-feature rule | 0.881 [0.88, 0.89] | 0.622 | 0.766 |
| full | A-priori rules | 0.909 [0.90, 0.92] | 0.747 | 0.884 |
| full | Logistic regression | 0.964 [0.96, 0.97] | 0.852 | 0.516 |
| conservative | Single-feature rule | 0.839 [0.83, 0.85] | 0.513 | 0.959 |
| conservative | Logistic regression | 0.848 [0.84, 0.86] | 0.519 | 0.941 |

### Table 3c. SummEval per-degradation logistic regression AP (one-vs-original)

| Degradation | Prevalence | Full [CI] | Conservative [CI] |
|---|---|---|---|
| Omission | 0.490 | 0.867 [0.84, 0.90] | 0.744 [0.72, 0.78] |
| Contradiction | 0.457 | 0.727 [0.62, 0.83] | 0.670 [0.60, 0.74] |
| Irrelevant insertion | 0.500 | 0.995 [0.99, 1.00] | 0.750 [0.71, 0.80] |
| Repetition | 0.500 | 1.000 [1.00, 1.00] | 0.535 [0.53, 0.55] |
| Truncation | 0.498 | 0.992 [0.99, 1.00] | 0.942 [0.91, 0.97] |

### Table 3d. RAGTruth detection (strict label; test n = 900 per task)

| Task | Prevalence | LR full AP [CI] | ROC-AUC | Best single rule AP | Generator prior AP | LR − prior [CI] |
|---|---|---|---|---|---|---|
| QA | 0.178 | 0.541 [0.438, 0.633] | 0.825 | 0.378 | 0.294 | +0.248 [0.166, 0.327] |
| Summary | 0.227 | 0.410 [0.356, 0.478] | 0.710 | 0.377 | 0.467 | −0.058 [−0.125, 0.012] n.s. |
| Data2txt | 0.643 | 0.857 [0.826, 0.886] | 0.788 | 0.763 | 0.864 | −0.007 [−0.032, 0.019] n.s. |

## Table 4. Operational metrics (real runs only)

| Run | Requests | Success | Failures | Median latency | p95 latency | Median output tokens (max) | Usage-derived cost |
|---|---|---|---|---|---|---|---|
| QASPER baseline | 78 | 77 | 1 × HTTP 503 | 2.59 s | 4.45 s | 136 (393) | $0.8763 |
| Hybrid pilot: QA | 60 | 60 | 0 | 1.55 s | 2.40 s | 70 (154) | $0.0897 |
| Hybrid pilot: Summary | 60 | 60 | 0 | 2.37 s | 4.27 s | 132 (264) | $0.1714 |
| Hybrid pilot: Data2txt | 60 | 60 | 0 | 3.35 s | 4.81 s | 218 (263) | $0.2227 |
| Hybrid pilot: all | 180 | 180 | 0 | 2.51 s | 4.24 s | 140 (264) | $0.483814 |
| Hybrid validation (1 request) | 1 | 1 | 0 | n/a | n/a | n/a | $0.001326 |
| Hybrid smoke test | 3 (12 attempts) | 0 | 12 × HTTP 429 (credit exhausted) | n/a | n/a | n/a | $0 usage; $0.52856 reservation unreconciled |

**Notes on the latency figures.**
- QASPER latency is the final-attempt latency of successful requests.
- Hybrid latency is end-to-end latency. The pilot and QASPER p95s use the same nearest-rank rule.
- Retries were 0 in both the QASPER and hybrid runs. JSON validity is QASPER only: 77 / 77.

## Table 5. Cross-task comparison

| Task family | Data | Failure origin | Prevalence (test) | Best quality-only AP | AP − prevalence | Operational evidence |
|---|---|---|---|---|---|---|
| Document QA | QASPER | Natural + 1 operational | n/a (quality score, not detection) | n/a | n/a | 1 / 78 HTTP 503 |
| Summarisation (synthetic) | SummEval | Injected | 0.827 | 0.964 full / 0.848 conservative | +0.137 / +0.021 | None available |
| RAG QA | RAGTruth | Natural | 0.178 | 0.546 (LR, common features) | +0.368 | None available |
| RAG Summary | RAGTruth | Natural | 0.227 | 0.410 (LR full) | +0.183 | None available |
| RAG Data2txt | RAGTruth | Natural | 0.643 | 0.861 (LR, full minus input-only) | +0.217 | None available |
| RAG (3 tasks, modern model) | Hybrid pilot | Natural, human-labelled | 4 test positives in total (QA 0, Summary 4, Data2txt 0) | Not evaluated | n/a | 180 / 180 success; latency and tokens differ by task |

## Table 6. Limitations and RQ mapping

| Limitation | Validity type | Affects | Consequence for claims |
|---|---|---|---|
| Synthetic injection; features mirror mechanisms | Internal / construct | RQ1, RQ3, RQ4 (SummEval) | Report full-vs-conservative; no real-world detection claim |
| Generator confounding | Internal | RQ3, RQ4 (RAGTruth) | Always report the generator prior; Summary and Data2txt are not above the prior |
| No telemetry in public datasets | External | RQ2, RQ3 | Operational and hybrid detection untested |
| No fitted hybrid detector; 4 pilot test positives | Internal / statistical power | RQ3 | No hybrid-superiority claim |
| Single human annotator, no κ | Reliability | RQ1, RQ3 (pilot) | Pilot labels are indicative only |
| run_01 proposal independence unverified; run_02 not executed | Reliability | Annotation | No AI-vs-human claims |
| Lexical Answer-F1 ≠ correctness | Construct | RQ1 (QASPER) | Report as overlap; give precision/recall and polarity |
| One HTTP 503 | Reliability / external | RQ1 | Anecdotal operational failure; no rate estimate |
| Small samples (20 papers; 20 SummEval test documents; 150 sources per task) | External | All | Wide CIs; descriptive scope |
| One modern model; 2023-era RAGTruth generators | External | RQ4 | No generalisation to other models or production |
| No retrieval pipeline | Construct / external | "RAG" scope | RAG = generation over supplied context |

### Table 6a. RQ status summary

| RQ | Status | Evidence base |
|---|---|---|
| RQ1 | Answered (descriptive taxonomy + candidate signals) | RAGTruth, SummEval, QASPER, pilot, incident |
| RQ2 | Answered at design level (implemented combination scheme + real telemetry) | Hybrid design, pilot telemetry |
| RQ3 | **Not answered empirically for hybrid vs individual signals**; quality-only performance reported | SummEval, RAGTruth |
| RQ4 | Partially answered for quality signals (task and failure-type dependence); not for hybrid | RAGTruth per task, SummEval per category, pilot prevalence |
