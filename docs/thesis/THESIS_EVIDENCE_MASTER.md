# Thesis evidence master: AI Observability for Reliable LLM Applications

| Item | Value |
|---|---|
| Status | Authoritative evidence record for thesis writing |
| Audit date | 2026-12-16 |
| Audit type | Read-only. No API request, no model generation, no change to any experiment output, dataset, annotation or ledger |
| Companion | `docs/thesis/THESIS_RESULTS_TABLES.md` (thesis-ready tables) |

**Labels used in this document.**
- **[M]** = measured result, taken from the file cited.
- **[I]** = interpretation.
- **[P]** = planned or proposed, not implemented or not executed.
- **[U]** = could not be verified.

All paths are relative to the project root `AI_Observability_Thesis/`. Mock or simulated outputs are never reported as results; they appear only in §5.6 as pipeline verification.

---

## 1. Thesis overview

**Topic.** The thesis studies whether *observability signals* can identify unreliable behaviour in LLM applications at runtime, that is, without access to gold labels. It covers two signal families:
- **Quality-related signals:** text-derived proxies computed from the response and its input or context.
- **Operational signals:** latency, tokens, attempts, errors, finish reason and cost.

**Empirical basis.**
1. **Three public datasets** covering three LLM application tasks:
   - document QA: QASPER;
   - summarisation: SummEval;
   - retrieval-augmented generation, i.e. responses to supplied retrieved context: RAGTruth (QA, Summary and Data2txt).
2. **Two real, instrumented runs with `gpt-6.2-sol`** (OpenAI Responses API):
   - a QASPER baseline (78 questions);
   - a hybrid pilot of 180 requests on RAGTruth sources, with human hallucination labels.

**Bottom line [I].**
- Quality-related signals separate failures from non-failures above prevalence baselines on RAGTruth (all three tasks) and on SummEval with synthetic degradations. Much of the SummEval separation is explained by injection artefacts, and part of the RAGTruth separation by generator identity.
- Operational telemetry was successfully captured in the real runs and documents operational failures: one HTTP 503, and credit-exhaustion HTTP 429s in a smoke test.
- **No statistically adequate comparison of quality-only, operational-only and hybrid detectors was performed.** RQ3 therefore cannot be answered with a superiority claim.

---

## 2. Problem statement and research objective

**Problem.** LLM applications fail in ways that conventional monitoring does not show:
- hallucinated or unsupported content;
- omissions and irrelevant content;
- truncation;
- refusals;
- malformed output;
- provider errors, latency anomalies and cost overruns.

Quality failures are usually judged offline with gold references or human labels, which are not available at runtime. Operational monitoring sees latency and errors but not content quality.

**Objective.** To design, implement and empirically evaluate an observability approach for LLM applications that:
1. defines runtime-computable quality-related and operational signals;
2. combines them;
3. evaluates how well they identify failures across tasks and failure types, under strict leakage control and reproducibility discipline.

---

## 3. Confirmed research questions (unchanged)

- **RQ1 — Failure Identification:** What types of failures occur in LLM applications, and which observability signals can be used to identify them?
- **RQ2 — Hybrid Observability:** How can quality-related and operational observability signals be combined to identify unreliable behaviour in LLM applications?
- **RQ3 — Failure Detection Performance:** How effectively does a hybrid observability approach detect failures compared with individual quality-related and operational signals?
- **RQ4 — Generalisation and Limitations:** How does the effectiveness of hybrid observability vary across different LLM application tasks and controlled failure scenarios?

---

## 4. Research methodology

### 4.1 Research approach

**Approach.** Quantitative, applied experimental research (design-and-evaluate). The project builds artefacts (signal extractors, failure injectors, detectors and an instrumented provider layer) and evaluates them on public benchmark data and on real model runs. All analyses are offline and reproducible from stored inputs.

### 4.2 Methods as implemented [M], and what remains planned [P]

| Element | Implemented | Where | Not implemented / planned |
|---|---|---|---|
| Tasks | Document QA (QASPER), summarisation (SummEval), RAG-style generation over supplied context (RAGTruth: QA, Summary, Data2txt) | `src/data/`, `src/experiments/` | **No retrieval component.** `src/rag_pipeline.py` is a placeholder (no chunking or retriever). "RAG" evidence uses RAGTruth's pre-retrieved contexts [P] |
| Controlled failure injection | SummEval: 5 rule-based degradations on real summaries (`results/faults/summeval/summeval_faults_20261213T080315Z_9e645b/`) | `src/faults/` | QASPER fault injection (semantic and operational) exists **only with the mock provider**; it was not run on real outputs [P] |
| Naturally occurring failures | RAGTruth human span labels; hybrid pilot human labels; real operational failures (one 503; 429s in the smoke test) | n/a | n/a |
| Quality-related signals | SummEval: 30 `rq_*` features. RAGTruth: 59 `rq_*` features (QA 42, Summary 38, Data2txt 47). QASPER: answer and evidence quality signals | `src/observability/`, `src/experiments/qa_signals.py` | n/a |
| Operational signals | Real telemetry per request: latency (end-to-end, final attempt), attempts, input/output tokens (provider-reported), finish reason, HTTP status, error kind, cost from usage | `src/experiments/hybrid/instrumentation.py`, `src/llm/` | Public datasets contain **no** telemetry; none was invented |
| Hybrid feature design | Families `quality_only` / `operational_only` (11 `op_*` features) / `hybrid` defined, with leakage rules | `results/experiment_design/hybrid/feature_families_and_leakage_rules.md`, `src/experiments/hybrid/features.py` | **No hybrid, quality-only or operational-only detector was fitted or evaluated on the real pilot** [P] |
| Detectors | Majority / always-positive / random baselines; single-feature threshold rule; hand-written rule sets (SummEval a-priori rules, RAGTruth hallucination rules); L2 logistic regression (C grid, class weight chosen on validation; scikit-learn 1.9.1) | `src/detection/` | No neural or LLM-judge detector |
| Splits | SummEval: document-level 60/20/20 documents (seeded). RAGTruth: official test unchanged; validation = 20 % of official-train source groups (seed 42, stratified task × corpus). QASPER: official splits, pilot selection of 20 papers per split (seed 42) | Split manifests in each run folder | n/a |
| Train / validation / test discipline | Preprocessing fitted on train; model and threshold selection on validation (precision target 0.9, fallback max-precision, plus validation-F1 threshold); test evaluated once; leakage audits passed (SummEval 16 checks; RAGTruth audit list in §9) | Detection reports | n/a |
| Metrics | Detection: AP (primary, read against prevalence), ROC-AUC, precision/recall/F1/specificity at validation thresholds. QA: official QASPER Answer-F1 / Evidence-F1. Summaries: ROUGE and source-overlap correlations with human ratings (exploratory) | n/a | n/a |
| Statistical analysis | Cluster bootstrap 95 % percentile CIs: SummEval documents, RAGTruth sources, QASPER papers. Paired AP differences with grouped bootstrap | n/a | No significance tests beyond CI-excludes-zero |
| Cost / latency / token tracking | Per-request ledger with worst-case reservation before sending, single attempt (QASPER), fsynced intents, usage-derived cost | `src/experiments/qasper_real_baseline.py`, `src/experiments/hybrid/budget.py`, `cumulative_ledger.py` | No billing-dashboard reconciliation [U] |
| Human annotation | Hybrid pilot: 180 responses labelled by **one** human annotator in a local app (blind to AI proposals: `saw_ai_proposal=false` for all 180), records locked with hashes | `results/annotation/hybrid_real_pilot_20261215T234144Z_61163c/` | No second annotator, no κ, no adjudication [P] |
| AI annotation proposals | run_01: 180 sealed proposals (independence **not verifiable**). run_02: architecture and tests only, **not executed** | `milestone_7o_provenance_audit.md`, `milestone_7p_independent_proposals_run02.md` | AI-vs-human comparison not performed (not approved) |

---

## 5. System architecture and implementation

### 5.1 Data layer
- Loaders and preprocessing for QASPER (HF `allenai/qasper`, revision `06806e46…`), SummEval (Yale-LILY, README commit `81b59ad5…`) and RAGTruth (GitHub commit `a7e058e0`).
- Preprocessing manifests with SHA-256 hashes: `data/processed/*/preprocessing_manifest.json`.

### 5.2 Provider layer (`src/llm/`)
- OpenAI Responses API with `store=False`.
- SDK retries are off, so every attempt is visible.
- A typed `ProviderError` with 13 kinds; credit, quota and billing 429s are classified as fatal after the incident of 2026-12-15.

### 5.3 Instrumentation (`InstrumentedProvider`)
- Logs a per-attempt record: timestamps, latency, HTTP status, error kind, request and response ids, usage and finish reason.
- Records the provenance of every telemetry field: measured, derived or provider-reported.

### 5.4 Signal extraction
- **SummEval:** 30 `rq_*` features in five groups: length/structure, repetition, readability, source-grounded, format.
- **RAGTruth:** 59 `rq_*` features, common plus task-specific. They are computed only from runtime-visible inputs; an audit shows that annotation changes do not change features.

### 5.5 Detection framework (`src/detection/`)
- Baselines, rules and logistic regression; grouped bootstrap; paired comparisons.
- Leakage audits: allowlist-only feature matrices, preprocessing fitted on train, validation-only thresholds, unchanged inputs.

### 5.6 Mock pipeline [simulated, verification only]
- QASPER mock QA, mock fault injection and mock detection runs live under `results/*/qasper/mock/`. Every report there is labelled "MOCK PROVIDER: pipeline verification only".
- **None of their numbers are results.**

### 5.7 Safety and budget architecture for paid runs
- Dry-run reports with a sha256 approval token.
- Worst-case per-request reservation; hard budget caps (QASPER $5; hybrid pilot $9).
- Intent-before-send ledgers; uncertain outcomes are never resent; fatal stop on billing errors.

### 5.8 Annotation tooling
- Local Streamlit app (127.0.0.1) with blind single-item view and locking.
- AI-proposal generation (run_01) and a sandboxed independent-proposal design (run_02, not executed).

---

## 6. Dataset descriptions [M]

### 6.1 QASPER (document QA)

Source: `results/dataset_reports/qasper/{full,pilot}/qasper_summary.md`.

- **Full dataset:** 5,049 questions over 1,585 NLP papers, 7,993 answer annotations.

  | Split | Papers | Questions | Annotations |
  |---|---|---|---|
  | Train | 888 | 2,593 | 2,675 |
  | Validation | 281 | 1,005 | 1,764 |
  | Test | 416 | 1,451 | 3,554 |

- **Pilot selection:** 20 papers per split (seed 42).

  | Split | Questions | Annotations |
  |---|---|---|
  | Train | 68 | 71 |
  | Validation | 78 | 140 |
  | Test | 72 | 198 |

- **Real baseline:** uses the **validation** pilot only (78 questions, 20 papers, 1–12 questions per paper). No overlap with train or test papers or questions.

### 6.2 SummEval (summarisation)

Source: `results/dataset_reports/summeval/summeval_summary.md`.

- **Composition:** 100 CNN/DailyMail test articles (87 DailyMail, 13 CNN) × 16 systems = 1,600 summaries, plus 1,100 reference summaries (11 per article).
- **Human ratings:** on the four dimensions coherence, consistency, fluency and relevance (1–5). There are 3 expert and 5 crowd annotations per summary: 4,800 expert and 8,000 crowd annotations, i.e. 19,200 and 32,000 individual ratings.
- **Skew:** expert consistency and fluency are strongly skewed; 86.8 % and 83.2 % of ratings are 5.
- **No official split:** the project uses a seeded document-level split of 60/20/20 documents.

### 6.3 RAGTruth (RAG hallucination)

Source: `results/dataset_reports/ragtruth/ragtruth_data_20261214T152903Z_8003fd/dataset_statistics.md`.

- **Size:** 2,965 sources, 17,790 responses, 14,289 hallucination spans. The official README statistics are reproduced exactly.

| Task (source corpus) | Sources | Responses | Hallucinated responses | Rate |
|---|---|---|---|---|
| QA (MS MARCO) | 989 | 5,934 | 1,724 | 0.290 |
| Summary (CNN/DM + recent news) | 943 | 5,658 | 1,686 | 0.298 |
| Data2txt (Yelp) | 1,033 | 6,198 | 4,254 | 0.686 |

- **Generators:** 6 (gpt-3.5-turbo-0613, gpt-4-0613, llama-2-7b/13b/70b-chat, mistral-7B-instruct). Hallucination rates range from 0.135 (GPT-3.5) to 0.659 (Mistral).
- **Span label types:**

  | Label type | Spans |
  |---|---|
  | Evident Baseless Info | 6,237 |
  | Evident Conflict | 5,324 |
  | Subtle Baseless Info | 2,527 |
  | Subtle Conflict | 201 |

- **Splits:** official test 2,700 responses, 150 sources per task. The project adds a validation set: 20 % of official-train source groups (seed 42), stratified by task and corpus (`split_manifest.json`).

---

## 7. QASPER results (real baseline) [M]

**Sources:** `results/experiment_design/qasper/real_baseline_results.md`, `real_baseline_statistical_methodology.md`, `real_baseline_verification_report.md`, `real_baseline_bootstrap.json`, `real_baseline_bootstrap_ci.csv` and `real_baseline_per_question_scores.csv`. The run folder is `results/experiments/qasper/baseline/qasper_baseline_20261216T180345Z_ce3a07/`.

**Configuration.**
- Model `gpt-6.2-sol`, Responses API, `store=false`, no temperature or top_p sent, `max_output_tokens` 1,664 (reasoning included), timeout 120 s.
- Full paper context (title, abstract, text, captions).
- JSON output with answer, evidence quotes and answerability.
- One attempt per question, 0 retries; budget cap $5.00.

**Execution.**
- 78 provider calls: 77 successful (`finish_reason=completed`) and 1 failed with **HTTP 503 `server_is_overloaded`** (`8d4ac4af…`, paper 1612.06685, a yes/no question), with no output, no usage and $0 cost.
- No uncertain outcomes and no budget stop.

**Quality (official QASPER evaluator, best reference per question).**

| Metric | Strict n = 78 (official convention: 503 = 0) | Answered n = 77 |
|---|---|---|
| Answer-F1 | **0.329** [0.269, 0.391] | 0.333 [0.273, 0.396] |
| Evidence-F1 | **0.557** [0.440, 0.663] | 0.565 [0.446, 0.672] |

- **Confidence intervals:** paper-level cluster bootstrap, 10,000 replicates, seed 42, 95 % percentile.
- **Answer components** (n = 77): precision 0.309, recall 0.491, exact match 0.065.
- **Evidence components:** precision 0.538, recall 0.654.
- **Yes/no:** precision 0.178, recall 0.714. Polarity agreement is 5/6 parseable answers, among 9 questions with at least one yes/no reference; 3 answers had no parseable polarity.
- **Answerability disagreement**, counted per annotation:

  | Reference annotation | Model claim | Count |
  |---|---|---|
  | Answerable | Unanswerable | 10 |
  | Unanswerable | Answerable | 8 |

**Operational.**
- Latency median 2.59 s, p95 4.45 s, maximum 8.12 s.
- Output tokens median 136, p95 302, maximum 393. No truncation (limit 1,664).
- Input tokens median 4,899; 379,670 in total.
- JSON valid: 77/77. Not-answerable claims: 8/77.
- **Cost: $0.8763.** The ledger, the recomputation from usage × $2 / $10 per 1M tokens, and the budget summary all agree.

**Evidence grounding.**
- The evidence locator flagged 3 of 162 predicted quotes as "not found in paper". All three are **verbatim sentences from the paper abstracts**, which were part of the model input; the locator does not index abstracts.
- **Verified fabricated quotes: 0 of 162.**
- Abstract quotes cannot match QASPER gold evidence: 0 of 167 gold text-evidence strings occur only in an abstract.

**Verification.**
- 19/19 checks pass, including an independent re-scoring with the vendored official evaluator; all 77 per-question scores match.
- Strict = answered × 77/78 exactly.
- The 503 counts 0 in strict and is missing (not zero) in answered.

---

## 8. SummEval results [M]

**Sources:**
- Faults: `results/faults/summeval/summeval_faults_20261213T080315Z_9e645b/report.md`
- Signals: `results/observability/summeval/summeval_obs_20261213T082530Z_cfcbae/report.md`
- Detection: `results/detection/summeval/summeval_detect_20261214T150617Z_a87a4d/report.md`
- Metric–human correlations: `results/evaluation/summeval/summeval_eval_20261213T071457Z_89aa53/evaluation_report.md`

### 8.1 Synthetic degradations

Each degradation is applied to a copy of a real summary. Labels mean "transformed", not "worse".

| Type | Attempted | Succeeded | Excluded |
|---|---|---|---|
| A. information_omission | 1,600 | 1,531 | 69 |
| B. contradiction (894 number substitutions, 529 negation insertions; all re-verified lexically) | 1,600 | 1,423 | 177 |
| C. irrelevant_insertion | 1,600 | 1,600 | 0 |
| D. repetition | 1,600 | 1,600 | 0 |
| E. truncation | 1,600 | 1,595 | 5 |
| **Total** | n/a | **7,749 degraded** (+ 1,600 originals = 9,349 cases) | 251 |

- **Splits** (documents / cases): train 60 / 5,615; validation 20 / 1,879; test 20 / 1,855.
- **Integrity audit:** passed, 13 checks.

### 8.2 Detection

- **Setup:** quality-only. SummEval has no telemetry, so no operational or hybrid detector is possible.
- **Test set (primary task: any degradation vs original):** n = 1,855, prevalence 0.827.
- **CIs:** document bootstrap, 1,000 replicates, seed 42.

| Feature set | Model | AP [95 % CI] | ROC-AUC | Specificity |
|---|---|---|---|---|
| none | prevalence / majority | 0.827 | 0.500 | 0.000 |
| full (30) | single-feature rule | 0.881 [0.88, 0.89] | 0.622 | 0.766 |
| full | a-priori rules | 0.909 [0.90, 0.92] | 0.747 | 0.884 |
| full | logistic regression | **0.964** [0.96, 0.97] | 0.852 | 0.516 (155/320 originals flagged) |
| conservative (11) | single-feature rule | 0.839 [0.83, 0.85] | 0.513 | 0.959 |
| conservative | a-priori rules | 0.828 [0.83, 0.83] | 0.501 | 1.000 |
| conservative | logistic regression | **0.848** [0.84, 0.86] | 0.519 | 0.941 |

**One-vs-original tasks (prevalence about 0.46–0.50), logistic regression AP:**

| Degradation | Full features | Conservative features |
|---|---|---|
| Omission | 0.867 | 0.744 |
| Contradiction | 0.727 | 0.670 |
| Irrelevant insertion | 0.995 | 0.750 |
| Repetition | 1.000 | 0.535 |
| Truncation | 0.992 | 0.942 |

**Paired comparisons:**
- Full vs conservative LR (primary): ΔAP 0.116 [0.11, 0.13].
- Conservative LR vs conservative single rule: 0.009 [−0.00, 0.02], i.e. the interval includes 0.

**Leakage audit:** passed.

### 8.3 Why full-feature performance is high, and conservative performance is near baseline [I]

**Full features largely reproduce the injection mechanisms.** The full set contains features that mirror how the degradations were built:
- repetition counters for repetition;
- source overlap for insertion;
- length and sentence count for omission and truncation;
- terminal punctuation for truncation.

The near-perfect APs for repetition, insertion and truncation are therefore expected by construction. The report itself calls the full-vs-conservative gap "a measure of circularity, not of real-world detection ability".

**Conservative features lose most of the signal.** The conservative set removes features within the (0.10, 0.90) training-AUC band, i.e. features that nearly reproduce the target. What remains carries little of the transformation's footprint:
- primary ROC-AUC 0.519;
- conservative AP 0.848 against prevalence 0.827.

**The conservative set is not mechanism-free either.** The report notes that the full-vs-conservative gap is a *lower bound* on circularity.

### 8.4 Quality metrics vs human ratings (exploratory, all 1,600 summaries)

- Correlations are summary-level Spearman with expert ratings; the CIs use an article-grouped bootstrap.
- **Source novel-bigram rate vs consistency:** −0.41 [−0.45, −0.37].
- **ROUGE-1 (original reference) vs relevance:** 0.33 [0.26, 0.39].
- **ROUGE vs consistency:** weak (0.14–0.18).

These correlations are descriptive; they are not a held-out evaluation.

---

## 9. RAGTruth results [M]

**Sources:**
- Signals: `results/observability/ragtruth/ragtruth_obs_20261214T173344Z_d04dca/report.md`
- Detection: `results/detection/ragtruth/ragtruth_detect_20261214T192735Z_7e65ff/evaluation_report.md`

**Setup.**
- Quality-only, per task, on historical responses. RAGTruth has no telemetry, so no operational or hybrid detector exists.
- Label: strict, i.e. a response with at least one annotated span, `implicit_true` included.
- Test: 900 responses from 150 sources per task.
- CIs: source-grouped bootstrap, 1,000 replicates, seed 42.

| Task | Test prevalence | LR full AP [95 % CI] | ROC-AUC | Best single-feature rule AP | Generator-identity prior AP (diagnostic) |
|---|---|---|---|---|---|
| QA | 0.178 | **0.541** [0.438, 0.633] | 0.825 | 0.378 (`rq_char_count`) | 0.294 |
| Summary | 0.227 | **0.410** [0.356, 0.478] | 0.710 | 0.377 (`rq_context_unigram_overlap`) | 0.467 |
| Data2txt | 0.643 | **0.857** [0.826, 0.886] | 0.788 | 0.763 (`rq_novel_content_word_ratio`) | 0.864 |

**Paired comparisons (ΔAP, LR full minus …):**

| Comparison | QA | Summary | Data2txt |
|---|---|---|---|
| vs prevalence | +0.364 [0.276, 0.449] | +0.183 [0.135, 0.244] | +0.214 [0.186, 0.242] |
| vs single-feature rule | +0.163 [0.100, 0.217] | +0.033 [−0.007, 0.076] (n.s.) | +0.094 [0.061, 0.126] |
| vs hallucination rules | +0.240 | +0.136 | +0.146 (all CIs exclude 0) |
| vs generator prior | +0.248 [0.166, 0.327] | −0.058 [−0.125, 0.012] (n.s.) | −0.007 [−0.032, 0.019] (n.s.) |

**Removing model-identifying features:**

| Task | AP without them | Comparison |
|---|---|---|
| QA | 0.523 | ΔAP vs full 0.019, n.s. |
| Summary | 0.405 | n.s. |
| Data2txt | 0.826 | Below the generator prior: −0.038 [−0.070, −0.007] |

**Sensitivity analyses** (in the report, §3–4):
- a label that excludes `implicit_true` spans;
- refitting on the `quality == good` subset.

**Generator confounding [I].**
- Hallucination rates differ strongly by generator; train QA rates range from 0.052 (GPT-4) to 0.543 (Llama-2-7B).
- For Summary and Data2txt, the logistic-regression detector is **not distinguishable from simply knowing which generator wrote the response**.
- Only for QA does it clearly exceed the generator prior.
- Per-generator APs have wide CIs. For low-prevalence generators (GPT-3.5 and GPT-4 on QA and Summary, prevalence 0.007–0.04), the APs are unreliable.

**Leakage audit.** Reported as passed: input verification, allowlist-only matrices, labels recomputed, source groups intact, train-only preprocessing, validation-only thresholds, label-free test scoring, annotation-invariance, no operational features, unchanged inputs.

**Discrepancy:** the report header says "16/16 checks", while the audit section lists 19 items. The extra 3 are the "unchanged: processed / observability_run / raw" lines. This is a labelling inconsistency, not a failed check.

---

## 10. Hybrid pilot results (real `gpt-6.2-sol`) [M]

**Sources:**
- Run: `results/experiments/hybrid/real/hybrid_real_pilot_20261215T234144Z_61163c/` (`run_summary.json`, `telemetry.jsonl`, `source_manifest.json`, `cost_report.json`)
- Annotation: `results/annotation/hybrid_real_pilot_20261215T234144Z_61163c/human/`
- Design: `results/experiment_design/hybrid/*.md`

### 10.1 Design
- **Sources:** 180 RAGTruth sources, all from the **official train split** (0 official test sources used). 60 per task (QA, Summary, Data2txt), divided into pilot partitions train 36 / validation 12 / test 12 per task.
- **Prompting:** original RAGTruth prompts (`ragtruth-original-prompt-v1`), no system prompt, `max_output_tokens` 4,096, `store=false`.
- **Execution:** one attempt per source; budget cap $9.00.

### 10.2 Execution and operational telemetry

180 requests were sent and 180 succeeded (all `finish_reason=completed`); 180 attempts, 0 failures.

| Task | Median latency | p95 latency | Median input tokens | Median output tokens (max) | Cost |
|---|---|---|---|---|---|
| QA | 1.55 s | 2.40 s | 370 | 70 (154) | $0.0897 |
| Summary | 2.37 s | 4.27 s | 560 | 132 (264) | $0.1714 |
| Data2txt | 3.35 s | 4.81 s | 711 | 218 (263) | $0.2227 |
| **All** | **2.51 s** | **4.24 s** | 561 | 140 (264) | **$0.483814** |

- **Reasoning tokens:** non-zero in 5 of 180 requests; maximum 94.
- **Cost reconciliation:** the committed and reconciled cost are both $0.483814. Billing-dashboard reconciliation is not available [U].
- **Related real runs:**
  - A one-request validation run (`hybrid_validation_real_20261215T232551Z_c940e5`) succeeded, cost $0.001326.
  - A smoke test (`hybrid_smoke_real_20261215T203344Z_37df1e`) failed: 3 requests, 12 attempts, all HTTP 429 because the prepaid credit balance was exhausted (incident note `incident_2026-12-15_smoke_test_429_credit_exhaustion.md`). Its $0.52856 worst-case reservation is unreconciled; no usage was reported.

### 10.3 Human labels

**Annotation set-up.**
- 180 responses were labelled by **one** human annotator (`Mehreen_Sajid`).
- `saw_ai_proposal=false` and `saw_other_human_labels=false` for all 180.
- Records are locked with hashes: `locks.jsonl` sha256 prefix `ac2cc7619b08`; `primary.jsonl` prefix `3b23d4e9c957`.

| Task | Hallucinated | Pilot-train | Pilot-validation | Pilot-test |
|---|---|---|---|---|
| QA | 2 / 60 | 1 | 1 | **0** |
| Summary | 14 / 60 | 8 | 2 | **4** |
| Data2txt | 0 / 60 | 0 | 0 | **0** |
| **Total** | **16 / 180 (8.9 %)** | 9 | 3 | **4** |

- Additional flags: 3 incorrect refusals and 1 truncation.
- **Confidence carries no information:** it was 3 (the maximum on the 1–3 scale) for all 180 items, so it cannot support sensitivity analysis.

### 10.4 AI annotation proposals
- **run_01:** 180 proposals, sealed and hash-verified. Provenance audit (`milestone_7o_provenance_audit.md`):

  | Classification | Proposals |
  |---|---|
  | Proven independent | 0 |
  | Independence cannot be verified | 179 |
  | Possible exposure (`ann_50891ecd2431af1b`) | 1 |
  | Compromised | 0 |

- **run_02** (sandboxed, auditable): architecture, tests and a dry-run only. **Not executed**; the macOS sandbox probe never passed on the Mac.
- No AI-vs-human comparison was performed. AI proposals are never labels.

### 10.5 What the pilot demonstrates and what it cannot establish [I]

**It demonstrates:**
1. End-to-end real instrumentation: per-request latency, attempts, provider-reported tokens, finish reason and usage-derived cost were captured for 180/180 requests with complete provenance.
2. The budget and ledger safeguards work under real conditions: a credit-exhaustion incident was detected and later handled as fatal.
3. With a single annotator, the human-labelled hallucination prevalence of a modern model on RAGTruth inputs is low (8.9 %) and very task-dependent (Summary 23 %, QA 3 %, Data2txt 0 %).
4. Operational signals vary systematically by task (latency and tokens).

**It cannot establish:**
- Any detector performance, because the pilot test partition has 4 positives, all Summary, and 0 positives for QA and Data2txt.
- Any comparison between quality-only, operational-only and hybrid detection.
- Inter-annotator reliability.
- Generalisation beyond one model and 180 sources.

---

## 11. Cross-dataset analysis [I]

| Aspect | QASPER (real) | SummEval | RAGTruth | Hybrid pilot |
|---|---|---|---|---|
| Failure origin | Natural (model run) + operational (503) | Synthetic injection | Natural (6 historical generators) | Natural (`gpt-6.2-sol`), human-labelled |
| Quality signals | Yes | Yes | Yes | Defined; not evaluated as a detector |
| Operational signals | Yes (measured) | No | No | Yes (measured) |
| Detector evaluated | No (task-quality evaluation only) | Yes (quality-only) | Yes (quality-only) | No |
| Main caveat | Lexical F1 ≠ correctness; 20 papers | Injection artefacts | Generator confounding | 16 positives, one annotator |

**Patterns.**
- **Detectability depends on task and failure type** (RQ4):
  - Mechanical failures (repetition, truncation, insertion) are trivially detectable by matching signals.
  - Semantic failures are much harder, for example SummEval contradiction (AP 0.73 against prevalence 0.46) and RAGTruth Summary (AP 0.41 against 0.23).
- **Prevalence differs enormously:** RAGTruth Data2txt 0.64 vs QA 0.18; hybrid pilot Data2txt 0 / 60. Absolute APs are therefore not comparable across tasks; AP − prevalence and ROC-AUC are the fairer comparison.
- **Operational signals cannot be studied on public datasets.** They exist only in the two real runs, which together contain one natural operational failure (the 503) plus the 429 smoke-test incident.

---

## 12. Research-question evidence mapping

| RQ | Relevant experiments | Verified evidence | What can be concluded | What cannot be concluded | Remaining limitations |
|---|---|---|---|---|---|
| **RQ1** Failure identification | RAGTruth labels; SummEval taxonomy; QASPER real baseline; hybrid pilot; smoke-test incident | **Natural content failures:** RAGTruth's 4 span types (14,289 spans); 16/180 human-labelled hallucinations in the pilot; 10 + 8 answerability disagreements in QASPER. **Operational failures:** HTTP 503 (1/78), HTTP 429 credit exhaustion (12/12 attempts in the smoke test). **Signals:** source-grounded overlap/novelty, length, repetition and format signals associate with failures; operational fields capture provider failures directly | A failure taxonomy spanning content (unsupported or conflicting content, omission, irrelevance, repetition, truncation, refusal, answerability errors) and operational (server errors, quota/credit errors) failures, each with candidate runtime signals | Frequency of each failure type in production; that lexical signals measure factual correctness | Synthetic types in SummEval; one model in the real runs; one annotator |
| **RQ2** Hybrid observability | Hybrid feature-family design; instrumentation; pilot telemetry | A concrete, implemented combination scheme: `quality_only` (38–47 `rq_*`) ∪ `operational_only` (11 `op_*`) = `hybrid`; explicit exclusion rules (cost, identity, wall clock, failure status) and provenance per field; real telemetry captured for 180 + 78 requests | **How** the signals can be combined without leakage, and that the required telemetry is obtainable in practice | That the combination improves detection | No fitted hybrid detector; operational features are nearly constant when every request succeeds |
| **RQ3** Detection performance (hybrid vs individual) | SummEval and RAGTruth quality-only detectors; hybrid pilot (no detector) | Quality-only detection exceeds prevalence baselines (RAGTruth ΔAP +0.18 to +0.36; SummEval full ΔAP +0.14, conservative +0.02). **No operational-only or hybrid detector was evaluated on any dataset** | Quality-only performance and its limits (circularity, generator confounding) | **Any claim that hybrid detection is better, worse or equal to quality-only or operational-only detection.** The pilot test split has 4 positives, which is insufficient | Requires a larger, powered real experiment with labels (outstanding / future work) |
| **RQ4** Generalisation and limitations | Per-task RAGTruth; per-category SummEval; QASPER by answer type; pilot by task | AP varies by task (RAGTruth 0.41–0.86 against prevalence 0.18–0.64) and by failure type (SummEval contradiction 0.73 vs repetition 1.00); the generator prior matches LR for Summary and Data2txt; pilot prevalence 0–23 % by task | Effectiveness of *quality* signals is task- and failure-type-dependent and partly confounded with generator identity | How **hybrid** effectiveness varies (no hybrid results); generalisation to unseen models, domains or production traffic | 6 historical generators; 20-document SummEval test split; synthetic failures |

---

## 13. Discussion and interpretation [I]

1. **Quality signals are informative but not semantic detectors.** They work where the failure leaves a lexical or structural trace. On subtle content failures they degrade towards the baseline. The SummEval full-vs-conservative contrast quantifies how much apparent performance comes from signals that mirror the injection.
2. **Pooled hallucination detection can learn the generator rather than the hallucination.** On RAGTruth Summary and Data2txt, knowing which generator wrote a response is as predictive as the 38–47 signals. Detector evaluations should therefore report a generator prior.
3. **Operational observability is necessary but answers a different question.** It reliably detects *service* failures (the 503 and the 429s), which content signals cannot see. In successful runs, however, operational features vary mainly with task and length, so their value for *content* failure detection is untested.
4. **The QASPER baseline shows the gap between lexical metrics and correctness.** Answer-F1 is 0.33, yet polarity agreement is 5/6 and evidence F1 is 0.56; verbose answers depress token F1. The earlier "fabricated evidence" flags were locator artefacts, which shows that automatic grounding checks need verification before being reported as hallucinations.
5. **Rigour as a contribution.** The project shows engineering discipline for trustworthy LLM evaluation:
   - leakage audits;
   - grouped splits and cluster bootstraps;
   - worst-case budget reservation;
   - intent-before-send ledgers;
   - mock and real separation;
   - locked human labels.

---

## 14. Limitations and validity threats

### 14.1 Internal validity
- **Circularity:** SummEval labels are produced by rule-based transformations that some features mirror. The conservative set is only a partial remedy and gives a lower bound on circularity.
- **Generator confounding:** in RAGTruth, length and style features identify the generator. The generator prior matches the LR detector for Summary and Data2txt.
- **Single annotator:** the 180 pilot labels come from one person. Label noise cannot be quantified; there is no κ and no adjudication.
- **Unverified AI-proposal independence (run_01):** 0 proven independent and 1 possible exposure. run_02 was not executed. No AI-vs-human comparison exists.
- **Threshold selection:** thresholds are chosen on validation splits whose prevalence differs from test (RAGTruth QA validation 0.30 vs test 0.18).

### 14.2 Construct validity
- **Lexical vs correct:** QASPER Answer-F1 is lexical overlap, not factual correctness. Overlap and novelty signals are proxies for groundedness, not entailment.
- **Synthetic vs natural failures:** SummEval degradations are "modified", not "worse"; degraded copies have no human ratings.
- **RAGTruth label scope:** labels judge support by the supplied context, not objective truth. The choice of `implicit_true` changes positives (sensitivity analysis in the report).
- **No retrieval:** "RAG" refers to generation over supplied contexts; no retriever was implemented or evaluated.

### 14.3 External validity
- **Sample sizes:**
  - QASPER: 78 questions, 20 papers;
  - SummEval: test split of 20 documents;
  - RAGTruth: 150 test sources per task;
  - pilot: 180 sources and 16 positives.
- **Models:** one modern model in the real runs (`gpt-6.2-sol`) and six 2023-era generators in RAGTruth. No evidence for unseen models.
- **Telemetry:** public datasets lack operational telemetry, so operational signals were observed only in two small real runs on one provider.
- **Task imbalance:** prevalence ranges from 0 % (pilot Data2txt) to 69 % (RAGTruth Data2txt train).
- **Production:** no production traffic, concurrency, load, multi-turn or tool-use settings, and no drift over time.

### 14.4 Reliability and reproducibility
- **Single runs:** real model runs were executed once, so run-to-run variance is unmeasured.
- **The single HTTP 503** is one operational event and supports no failure-rate estimate.
- **Billing:** costs are usage-derived; there is no billing-dashboard reconciliation. The smoke test's $0.52856 reservation is unreconciled.
- **Provider drift:** the model alias may change over time; `resolved_model` is recorded per response.
- **Python version:** stored manifests require Python ≤ 3.12 for exact reproduction (docstring dedent changes in 3.13).

---

## 15. Research integrity and reproducibility

- **Run identification:** every run has an id, a config snapshot, input hashes and an audit. All runs cited here passed their audits.
- **Mock/real separation:** mock and real outputs live in separate directories; mock reports are watermarked; fingerprints were checked before paid runs.
- **Paid runs:** each required a dry-run report hash plus explicit confirmation, ran within hard caps with one attempt per request (QASPER), and never resent an uncertain request.
- **Human labels:** locked and hash-verified (180/180); AI proposals sealed (180/180). No reveal or comparison without approval.
- **Corrections made during the audit and recorded:**
  - QASPER intervals were replaced by the paper-level cluster bootstrap.
  - The "3 fabricated evidence" claim was withdrawn (0/162).
  - The smoke-test 429 diagnosis was corrected (credit exhaustion, not a rate limit).
- **Reproduction commands** are recorded in each report. For example, QASPER: `python -m src.evaluation.qasper_baseline_analysis --run-id qasper_baseline_20261216T180345Z_ce3a07`.

---

## 16. Verified bibliography

These are the sources actually used or cited in the project code and reports. Bibliographic details were checked on 2026-12-16 against the ACL Anthology, NeurIPS Proceedings, JMLR and arXiv.

| # | Reference | Venue | DOI / stable URL | Use in project |
|---|---|---|---|---|
| 1 | Dasigi, P., Lo, K., Beltagy, I., Cohan, A., Smith, N. A., & Gardner, M. (2021). *A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers.* | NAACL-HLT 2021, pp. 4599–4610 | 10.18653/v1/2021.naacl-main.365 | QASPER data and official metrics |
| 2 | Fabbri, A. R., Kryściński, W., McCann, B., Xiong, C., Socher, R., & Radev, D. (2021). *SummEval: Re-evaluating Summarization Evaluation.* | TACL 9, pp. 391–409 | 10.1162/tacl_a_00373 | SummEval data and human ratings |
| 3 | Niu, C., Wu, Y., Zhu, J., Xu, S., Shum, K., Zhong, R., Song, J., & Zhang, T. (2024). *RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models.* | ACL 2024 (Long), pp. 10862–10878 | 10.18653/v1/2024.acl-long.585 (preprint arXiv:2401.00396) | RAGTruth data and labels. In `src/data/ragtruth/download.py` the preprint is attributed to "Wu et al., 2023"; that is the arXiv v1 date, and the published first author is Niu. Cite as Niu et al. (2024) |
| 4 | Hermann, K. M., Kočiský, T., Grefenstette, E., Espeholt, L., Kay, W., Suleyman, M., & Blunsom, P. (2015). *Teaching Machines to Read and Comprehend.* | NeurIPS 28 (2015), pp. 1693–1701 | https://proceedings.neurips.cc/paper/5945-teaching-machines-to-read-and-comprehend | CNN/DailyMail source articles (SummEval) |
| 5 | See, A., Liu, P. J., & Manning, C. D. (2017). *Get To The Point: Summarization with Pointer-Generator Networks.* | ACL 2017, pp. 1073–1083 | 10.18653/v1/P17-1099 | Cited for the novel n-gram / abstractiveness metric |
| 6 | Grusky, M., Naaman, M., & Artzi, Y. (2018). *Newsroom: A Dataset of 1.3 Million Summaries with Diverse Extractive Strategies.* | NAACL-HLT 2018, pp. 708–719 | 10.18653/v1/N18-1065 | Cited for extractiveness / novelty measures |
| 7 | Lin, C.-Y. (2004). *ROUGE: A Package for Automatic Evaluation of Summaries.* | Text Summarization Branches Out (ACL workshop), pp. 74–81 | https://aclanthology.org/W04-1013/ | ROUGE (via `rouge-score` 0.1.2) |
| 8 | Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python.* | JMLR 12, pp. 2825–2830 | https://jmlr.org/papers/v12/pedregosa11a.html | Logistic regression and metrics (scikit-learn 1.9.1) |
| 9 | AllenAI. *qasper-led-baseline*, `scripts/evaluator.py` (Apache-2.0), retrieved 2026-12-13 | Software | https://github.com/allenai/qasper-led-baseline | Official QASPER evaluator (vendored verbatim) |

**Not used: do not cite as implemented.**
- **RAGAS, RAGChecker, TruLens, OpenTelemetry, Langfuse, SelfCheckGPT, FActScore** appear nowhere in the code or reports.
- **BERTScore** is implemented but **disabled**; no BERTScore result exists.

**Gap.** The repository cites **no** observability, LLM-monitoring or hallucination-detection survey literature. These must be added from a verified literature search before submission (see §19). None are listed here, to avoid unverified citations.

---

## 17. Recommended thesis chapter structure

1. **Introduction:** problem, objective, RQ1–RQ4, contributions, scope (§1–3).
2. **Background and related work:** LLM failure modes, evaluation vs observability, hallucination benchmarks, monitoring practice. *Needs the verified literature (§19).*
3. **Methodology:** research design, datasets, failure injection, signals, detectors, splits, metrics, statistics, annotation, ethics and budget (§4, §6).
4. **System design and implementation:** architecture, instrumentation, leakage controls, safety for paid runs (§5).
5. **Results:**
   - 5.1 QASPER;
   - 5.2 SummEval;
   - 5.3 RAGTruth;
   - 5.4 hybrid pilot (§7–10).
6. **Discussion:** cross-dataset patterns, RQ answers with explicit scope limits (§11–13).
7. **Limitations and threats to validity** (§14).
8. **Conclusion and future work:**
   - a powered hybrid experiment;
   - a second annotator;
   - run_02;
   - a retrieval pipeline;
   - semantic detectors.
9. **Appendices:** feature definitions, audit checklists, run ids and hashes, reproduction commands.

---

## 18. Claims that must NOT be made

1. "Hybrid observability detects failures better than quality-only or operational-only signals." There is no such evaluation, so this claim is unsupported.
2. "Operational signals detect hallucinations or content failures." This is untested.
3. "The SummEval detector detects real-world summary failures / hallucinations." It detects injected transformations, and the high full-feature performance is largely circular.
4. "RAGTruth results show detection of hallucinations independent of the generating model." For Summary and Data2txt, the result is indistinguishable from the generator prior.
5. "The model fabricated evidence in QASPER." 0 of 162 quotes were fabricated; the three flags were abstract quotes.
6. "QASPER Answer-F1 of 0.33 means the model was correct a third of the time." Token F1 is lexical overlap, not accuracy.
7. "The hybrid pilot shows X % detection accuracy." No detector was evaluated, and the pilot test split has 4 positives.
8. "Annotations are reliable / validated by inter-rater agreement." There is a single annotator and no κ.
9. "AI proposals were independent" or "AI proposals agree with humans at X %." Independence is unverified and no comparison was made.
10. "The system implements a RAG pipeline with retrieval." The retrieval module is a placeholder.
11. "Results generalise to production LLM applications / other models." There are no data for that.
12. Any statistical significance claim beyond the reported CIs, or any result from mock runs presented as real.

---

## 19. Outstanding items before submission

| # | Item | Type |
|---|---|---|
| 1 | Add verified related-work literature (LLM observability/monitoring, hallucination detection, evaluation frameworks); none is in the repository now | Writing (blocking) |
| 2 | State RQ3 as not answered empirically: present the design (RQ2) and the quality-only evidence, and frame hybrid comparison as future work | Writing (blocking) |
| 3 | Decide whether to report run_01 AI proposals at all. If yes, describe them only as "independence unverified", with no comparison | Decision |
| 4 | Optional: billing-dashboard reconciliation for all real runs (QASPER $0.8763; hybrid $0.483814; validation $0.001326; smoke reservation $0.52856) | Verification |
| 5 | Fix the minor citation label "Wu et al., 2023" in `src/data/ragtruth/download.py` (code comment) to Niu et al. (2024) when code edits are allowed; for now only the thesis citation matters | Minor |
| 6 | Note the RAGTruth report's "16/16 checks" header vs 19 listed items in the appendix | Minor |
| 7 | The run_02 macOS dry-run was never completed. Report it as not executed; do not run it now | Status |
| 8 | If space allows: a figure for per-task AP − prevalence (RAGTruth) and per-category full vs conservative AP (SummEval) | Optional |
