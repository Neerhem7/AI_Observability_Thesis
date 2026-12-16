# Stage 1: repository and source inventory

| Item | Value |
|---|---|
| Audit date | 2026-12-16 |
| Scope | Read-only audit of `AI_Observability_Thesis` and the literature workbook |
| Changes to experiment outputs, datasets, annotations, ledgers or evidence reports | None |

## 1. Authoritative evidence for the author's own results

| Priority | Source | Role |
|---|---|---|
| 1 | `docs/thesis/THESIS_EVIDENCE_MASTER.md` | Authoritative consolidated record (audit of 2026-12-16): all headline numbers, RQ mapping, limitations, claims that must not be made |
| 1 | `docs/thesis/THESIS_RESULTS_TABLES.md` | Thesis-ready tables derived from the master |
| 2 | `results/experiment_design/qasper/real_baseline_results.md`, `real_baseline_statistical_methodology.md`, `real_baseline_verification_report.md`, `real_baseline_bootstrap.json`, `real_baseline_bootstrap_ci.csv`, `real_baseline_per_question_scores.csv` | QASPER real baseline (78 questions, cluster bootstrap) |
| 2 | `results/faults/summeval/summeval_faults_20261213T080315Z_9e645b/report.md` | SummEval controlled degradations (5 types, 7,749 degraded) |
| 2 | `results/observability/summeval/summeval_obs_20261213T082530Z_cfcbae/report.md` | SummEval runtime-quality signals (30 features) |
| 2 | `results/detection/summeval/summeval_detect_20261214T150617Z_a87a4d/report.md` | SummEval detection (full vs conservative features) |
| 2 | `results/evaluation/summeval/summeval_eval_20261213T071457Z_89aa53/evaluation_report.md` | ROUGE / source-overlap vs human ratings (exploratory) |
| 2 | `results/dataset_reports/ragtruth/ragtruth_data_20261214T152903Z_8003fd/` | RAGTruth statistics, splits, span integrity |
| 2 | `results/observability/ragtruth/ragtruth_obs_20261214T173344Z_d04dca/report.md` | RAGTruth runtime-quality signals (59 features) |
| 2 | `results/detection/ragtruth/ragtruth_detect_20261214T192735Z_7e65ff/evaluation_report.md` | RAGTruth detection, generator confounding |
| 2 | `results/experiments/hybrid/real/hybrid_real_pilot_20261215T234144Z_61163c/` | Real pilot: 180 requests, telemetry, cost |
| 2 | `results/annotation/hybrid_real_pilot_20261215T234144Z_61163c/human/` | Locked single-annotator labels (read only) |
| 2 | `results/experiment_design/hybrid/*.md` | Hybrid design: feature families and leakage rules, telemetry schema, evaluation protocol, limitations, provenance audit (7O), run_02 (7P), 429 incident |
| 3 | `results/dataset_reports/{qasper,summeval}/…` | Dataset composition reports |
| 3 | `data/processed/*/preprocessing_manifest.json` | Dataset revisions and hashes |
| 3 | `configs/experiment_config.yaml`, `pyproject.toml`, `README.md` | Configuration and environment (scikit-learn 1.9.1, rouge-score 0.1.2) |

**Mock outputs** (`results/*/qasper/mock/`, `results/experiments/hybrid/mock/`) are pipeline verification only. They are excluded from the thesis results.

## 2. Literature sources found

| Source | Content | Status |
|---|---|---|
| Uploaded workbook `QASPER_Literature_Review.xlsx` (sha256 `66abd489e237…f086`) | 4 sheets, 9 papers (see §3) | Copied unchanged to `docs/thesis/research/QASPER_Literature_Review.xlsx`. It was **not** in the repository before this task |
| Citations inside code and reports | QASPER, SummEval, RAGTruth, CNN/DM (Hermann et al.), See et al., Grusky et al., ROUGE, scikit-learn, the QASPER official evaluator | Verified in the evidence master, §16 |
| `.bib` / `.tex` files | None in the repository | A new bibliography was created: `thesis/references.bib` |
| University (GISMA) LaTeX template | **None in the repository** | Not followed; a neutral academic layout is used (see gaps) |

## 3. Workbook summary (all four sheets inspected)

**Sheet 1, "QASPER Papers"** (9 papers). Columns: authors, year, title, research area, method, models, QASPER use, publication status, link, finding.

| Paper | Workbook entry |
|---|---|
| Dasigi et al. 2021 | QASPER dataset; LED baseline |
| Jiang, Ma & Chen 2024 | LongRAG |
| DTCRS (2025) | ACL 2025 |
| DISRetrieval | Year cell **corrupted** (`0.9995…`) |
| VecTree-RAG (2026) | n/a |
| Banerjee et al. 2026 | Findings of EMNLP |
| Zhao 2026 | Cost-aware retrieval |
| ScholarStack (2026) | n/a |
| SARA (2026) | n/a |

**Sheet 2, "Research Areas":** maps each paper to one dominant area:
- non-RAG long-document QA;
- RAG / long context;
- hierarchical summarisation;
- retrieval architecture;
- hybrid or agentic retrieval;
- evidence grounding;
- adaptive retrieval and cost;
- scientific QA agents;
- selective RAG.

**Sheet 3, "F1-P-R Comparison":** 11 metric rows. It warns correctly that answer F1, evidence F1, retrieval F1, LLM-judge correctness and answerability F1 are not interchangeable, and that NR means not reported.

**Sheet 4, "Sources & Notes":** the method notes:
- the paper list is preliminary;
- metric warnings;
- precision and recall must not be derived from F1;
- 2026 items need verification;
- derivative datasets (SARA-QASPER) must be kept distinct from original QASPER use.

**Coverage gap.** The workbook covers themes 1–3 (long-document QA, RAG and retrieval, evidence grounding) only. It contains **no** sources on:
- hallucination detection;
- LLM evaluation frameworks;
- operational or LLM observability;
- MLOps monitoring;
- statistical method.

Those were verified separately (`literature_verification.md`, part B).

## 4. Verification requirements and missing information

1. **University template and referencing style.** No GISMA template or style guide is in the repository. The thesis uses `report` class, A4, 12 pt, 1.5 spacing and natbib author-year (Harvard-like). **Confirm against official M599 guidance.**
2. **Title-page details.** Student name and ID, supervisor, programme name, submission date and declaration wording are not in the repository.
3. **Ethics.** The only human data are the author's own annotations of model outputs; the datasets are public. Confirm whether a GISMA ethics form or statement is required.
4. **No biber on the build machine.** natbib + BibTeX (`plainnat`) is used instead of biblatex, so the project compiles with standard TeX Live or Overleaf.
5. **Observability literature.** Peer-reviewed academic literature that *empirically* combines operational telemetry with content-quality signals was not found in the targeted searches. The two closest items are 2026 arXiv preprints. The search was targeted, **not systematic**; the gap is worded accordingly.
