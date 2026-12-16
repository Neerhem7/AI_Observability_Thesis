# AI Observability for Reliable LLM Applications

Research code for the Master's thesis **"AI Observability for Reliable LLM Applications"**.

## Overview

LLM applications can fail in ways that standard software monitoring misses: hallucinated answers, ignored evidence, poor summaries, slow responses or high costs. This project studies how **observability signals** (latency, token usage, cost, application status, errors and task-specific quality signals) can help **identify failures** in LLM applications, and how **configuration choices** (model, prompt, retrieval) affect **quality, reliability, latency and cost**.

### Research objective

1. Build a common, reproducible observability record for LLM application calls.
2. Set baselines on three different tasks (scientific QA, summarisation evaluation, RAG hallucination).
3. Inject controlled faults and measure how they show up in observability signals.
4. Test whether observability signals can detect failures, and report the results with appropriate statistical analysis.

## Datasets

The three datasets cover **different tasks**. Each has its own loader, preprocessing and evaluation, and all share one observability and experiment-recording structure.

| Dataset | Task | Task-specific evaluation | Official sources |
|---|---|---|---|
| **QASPER** | QA and evidence selection over full NLP papers | Answer-F1, Evidence-F1 (official evaluator) | [AllenAI page](https://allenai.org/data/qasper) · [HF](https://huggingface.co/datasets/allenai/qasper) · Dasigi et al., NAACL 2021, [arXiv:2105.03011](https://arxiv.org/abs/2105.03011) |
| **SummEval** | Summarisation quality evaluation (16 systems × 100 CNN/DM articles, expert ratings for coherence/consistency/fluency/relevance) | Correlation with human judgements | [GitHub](https://github.com/Yale-LILY/SummEval) · Fabbri et al., TACL 2021, [arXiv:2007.12626](https://arxiv.org/abs/2007.12626) |
| **RAGTruth** | Hallucination detection in RAG outputs (QA, summary, data-to-text), span-level labels | Response- and span-level precision/recall/F1 | [GitHub](https://github.com/ParticleMedia/RAGTruth) · Niu et al., ACL 2024, [arXiv:2401.00396](https://arxiv.org/abs/2401.00396) |

**Datasets are never downloaded implicitly.** QASPER is fetched only by the explicit command `python -m src.data.qasper_pipeline download` (see [QASPER pipeline](#qasper-pipeline)). SummEval is fetched only by `python -m src.data.summeval_pipeline download` (see [SummEval pipeline](#summeval-pipeline)). RAGTruth is fetched only by `python -m src.data.ragtruth.pipeline download`, from commit-pinned official URLs (see [RAGTruth pipeline](#ragtruth-pipeline-milestone-7a)). Raw files are treated as read-only, and processed versions go to `data/processed/<dataset>/`. Check the licence terms of each dataset (QASPER: CC BY 4.0).

## Project structure

```text
AI_Observability_Thesis/
├── notebooks/            # 00 setup (implemented) … 08 statistical analysis (planned)
├── data/
│   ├── raw/{qasper,summeval,ragtruth}/        # original data, never modified (git-ignored)
│   ├── processed/{qasper,summeval,ragtruth}/  # cleaned/validated records (git-ignored)
│   └── experimental/<experiment_id>/          # per-run metadata + JSONL records (git-ignored)
├── src/
│   ├── config.py             # YAML loading, path resolution, directory creation
│   ├── schemas.py            # Pydantic schemas (dataset, experiment, observability, evaluation, faults)
│   ├── data_loader.py        # common loader interface + per-dataset loaders (QASPER implemented)
│   ├── data/                 # dataset-specific modules (one per dataset and stage)
│   │   ├── qasper_loader.py         # explicit HF download, raw snapshot, schema inspection
│   │   ├── qasper_preprocessing.py  # raw papers -> QasperPaper / QasperRecord (pure functions)
│   │   ├── qasper_pipeline.py       # CLI: download | inspect | preprocess | all
│   │   ├── ragtruth/                # RAGTruth: pinned download, preprocessing, span/split integrity (Milestone 7A)
│   │   └── dataset_statistics.py    # dataset summaries (missing values, distributions)
│   ├── llm/                  # provider abstraction (mock, OpenAI), retries with back-off
│   ├── experiments/          # baseline QA application + experiment runner (run_qa CLI)
│   │                         #   hybrid/ = telemetry, instrumentation, pilot spec, annotation schema (7D),
│   │                         #             pilot runner + budget ledger (7E; real run not executed)
│   ├── preprocessing.py      # text normalisation, reproducible sampling, raw-data protection
│   ├── evaluation/           # metric registry + QASPER evaluation (official evaluator vendored)
│   ├── observability/        # logging setup, latency timer, cost estimation (__init__.py);
│   │                         #   summeval/ = SummEval runtime quality signals (Milestone 6D)
│   │                         #   ragtruth/ = RAGTruth runtime quality signals (Milestone 7B)
│   ├── experiment_tracker.py # experiment IDs, metadata, JSONL/CSV records
│   ├── rag_pipeline.py       # placeholder (retrieval variant; full-context baseline is in experiments/)
│   ├── faults/               # controlled failure injection (scenarios A–C, operational anomalies, runner)
│   ├── fault_injection.py    # entry point re-exporting src/faults
│   ├── detection/            # quality-only / operational-only / hybrid detectors, leakage audit, runner
│   │                         #   summeval/ (6E), ragtruth/ (7C: per-task hallucination detection)
│   └── failure_detection.py  # entry point re-exporting src/detection
├── configs/experiment_config.yaml
├── results/{metrics,figures,tables,dataset_reports,experiments,evaluations,detection}/
│   └── experiment_design/hybrid/   # 7D design documents + SIMULATED mock validation
├── tests/
├── logs/
├── .env.example
├── requirements.txt          # initial dependencies (version ranges)
├── requirements-lock.txt     # exact versions installed (reproducibility)
└── pyproject.toml            # package metadata, optional extras, pytest config
```

## Environment setup

Requires **Python 3.11** (3.12 also supported). Commands are for macOS/Linux.

```bash
cd AI_Observability_Thesis

# 1. Create the virtual environment
python3.11 -m venv .venv

# 2. Activate it (run this in every new terminal)
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies and the project itself (editable, so `import src` works everywhere)
python -m pip install --upgrade pip
pip install -r requirements.txt     # or for exact versions: pip install -r requirements-lock.txt
pip install -e . --no-deps

# 4. Register the environment as a Jupyter kernel
python -m ipykernel install --user --name ai-observability-thesis \
    --display-name "Python 3.11 (AI Observability Thesis)"
```

Deactivate with `deactivate`.

Later-phase dependencies are optional extras and are installed only when needed:

```bash
pip install -e ".[models]"   # transformers + torch (local models)
pip install -e ".[api]"      # FastAPI + uvicorn (application layer)
```

## Running Jupyter

```bash
source .venv/bin/activate
jupyter notebook notebooks/        # or: jupyter lab
```

Open `00_Project_Setup.ipynb` and select the kernel **"Python 3.11 (AI Observability Thesis)"** (Kernel → Change kernel). The notebooks already have this kernel set. In VS Code, open the notebook and pick the same kernel, or the `.venv` interpreter.

## Running tests

```bash
source .venv/bin/activate
pytest            # all tests
pytest -v         # verbose
pytest tests/test_schemas.py
pytest tests/test_qasper_preprocessing.py -v   # QASPER preprocessing, missing values, pipeline
pytest tests/test_qa_experiment.py -v          # QA baseline: prompt, context, providers, signals, resume
pytest tests/test_qasper_evaluation.py -v      # answer/evidence evaluation, aggregation, CLI
```

No API key or network access is needed for any test.

The tests use temporary directories and never touch `data/` or `results/`.

## Configuration

All settings are in `configs/experiment_config.yaml`: project info, dataset paths/splits/sample sizes, random seed, model, prompts, retrieval, evaluation, observability/logging, fault injection and output paths. Paths are relative to the project root. To use a different config file, set `THESIS_CONFIG_PATH=path/to/config.yaml`.

Values marked `PLACEHOLDER` are open research decisions (e.g. the model, its pricing, the retriever and the sample sizes). Unknown pricing makes `estimated_cost` stay empty. Costs are never guessed.

## API keys

Only real-model QA experiments (`--provider openai`) need a key. Tests and mock runs do not.

```bash
cp .env.example .env    # then fill in values locally
```

- `.env` is git-ignored. **Never** put keys in source code, notebooks or the YAML config.
- Load the keys in code with `src.config.load_env_file()` and read them with `os.environ["..."]`.
- If a key is ever committed by mistake, revoke it with the provider immediately.

## Experiment records

Each run writes to `data/experimental/<experiment_id>/`:

- `metadata.json`: `ExperimentMetadata` (seed, model, prompt version, retrieval settings, git commit, config snapshot)
- `observability.jsonl`: one `ObservabilityRecord` per application call
- `evaluation.jsonl`: one `EvaluationResult` per metric value, using only metrics registered for that dataset

Experiment IDs look like `qasper_20261124T153000Z_1a2b3c`, which sorts chronologically and is collision-safe. Commit your code before a run so `git_commit` is recorded.

## Implementation status

| Component | Status |
|---|---|
| Project structure, environment, kernel, `.gitignore`, `.env.example` | ✅ Done |
| YAML configuration + loader | ✅ Done (research choices are placeholders) |
| Pydantic schemas | ✅ Done |
| Logging, latency timer, cost estimation | ✅ Done |
| Experiment IDs, metadata, JSONL/CSV tracking | ✅ Done |
| Loader interfaces, sampling, availability checks | ✅ Done |
| QASPER download, inspection, preprocessing, summary | ✅ Done (`src/data/`) |
| SummEval download, inspection, preprocessing, validation | ✅ Done (`src/data/summeval_*.py`) |
| RAGTruth download, inspection, preprocessing, span/split integrity, validation (Milestone 7A) | ✅ Done (`src/data/ragtruth/`) |
| RAGTruth runtime quality signals (59 allowlisted proxies: 34 common + QA/Summary/Data2txt; annotation-invariance + integrity audit; no operational telemetry) (Milestone 7B) | ✅ Done (`src/observability/ragtruth/`) |
| RAGTruth hallucination detection per task (baselines, single-feature rules, a-priori rules, LR; strict / implicit_true / quality-good; generator-confounding and leave-one-model-out analyses; leakage audit) (Milestone 7C) | ✅ Done (`src/detection/ragtruth/`); quality-only |
| Operational telemetry + hybrid experiment preparation (telemetry schema with provenance, provider instrumentation, pilot spec + execution gate, annotation schema, hybrid feature families, integrity checks; mock validation only) (Milestone 7D) | ✅ Design done (`src/experiments/hybrid/`, `results/experiment_design/hybrid/`); **no real inference, telemetry or annotations yet** |
| Real-inference pilot runner for `gpt-6.2-sol` (dry run, budget pre-flight + ledger, request limit, fatal/consecutive-failure stops, crash-safe resume, blind annotation export, 18-check run audit) (Milestone 7E) | ✅ Implemented and tested (dry run + mock only). ⏸ **Real pilot not executed**: needs budget, request limit, approval phrase, API key and `--confirm-real-run` |
| Stage 1 three-request live smoke test (one pilot-train source per task, separate gate, ≤ 12 API attempts, ≤ USD 1.00, `smoke_test/` results folder) (Milestone 7E) | ✅ Implemented and tested (dry run + mock only). ⏸ **Live smoke test not executed**: needs API key, `smoke_test.gate.approved`, the smoke acknowledgement phrase and `--confirm-real-run` |
| Full-pilot cumulative ledger: 180 sources / 720 attempts / USD 40 code ceilings, fresh ledger-bound approval, duplicate-source prevention, fail-closed reconciliation, backup/restore procedure (Milestone 7F) | ✅ Implemented and tested (no API calls). Pilot ledger initialised empty; ⏸ **pilot not approved**: budget, request limit and acknowledgement unset |
| HTTP 429 classification fix: credit exhaustion / insufficient quota / billing limit are fatal (1 attempt), genuine rate limits retryable with `Retry-After`, unknown 429s stop conservatively (Milestone 7G) | ✅ Implemented and tested (no API calls). Confirmed cause of the 2026-12-15 failure documented; historical records unchanged |
| Task-balanced pilot execution order (recorded in the manifest, audited) and safe `Retry-After` handling (never retried early; long waits stop the run as a resumable failure) (Milestone 7I) | ✅ Implemented and tested (no API calls). 180-source plan, splits, spec hash `099beb`, ledgers and historical runs unchanged |
| Separately gated one-request validation (source 15384, outside the pilot; 1 attempt ever, no retries, USD 0.10 ceiling; own gate, phrase, ledger and folder) (Milestone 7K) | ✅ Implemented and tested (no API calls). ⏸ **Not run**: validation ledger not initialised, gate closed |
| Human-supervised AI annotation assistant for the 180 real pilot responses: verified blind export, 9 × 20 batches, anonymised ids, AI proposal + human review formats on the 7D schema, append-only proposals, human-only final labels (Milestone 7M) | ✅ Protocol v2 (blind primary annotator on all 180 + blind second annotator on 54; AI proposals sealed until the human label is locked; agreement from humans only, before adjudication) + tooling + batch manifest. No annotation yet |
| Generic `SummEvalLoader`/`RAGTruthLoader` stubs in `src/data_loader.py` | ⏳ Placeholder (dataset pipelines live in `src/data/`) |
| Baseline QASPER QA application (providers, context, signals, runner) | ✅ Done (`src/llm/`, `src/experiments/`) |
| QASPER answer + evidence evaluation (official evaluator, EM/P/R/F1, evidence matching) | ✅ Done (`src/evaluation/`) |
| SummEval automatic metrics vs human ratings (ROUGE, source overlap, optional BERTScore; grouped-bootstrap correlations) | ✅ Done (`src/evaluation/summeval/`) |
| RAGTruth metric computation | ⏳ Placeholder |
| Controlled failure injection (QASPER: A–C, latency/error simulation, case records, split checks) | ✅ Done (`src/faults/`) |
| SummEval controlled summary degradations (A–E, verified contradictions, integrity audit) | ✅ Done (`src/faults/summeval/`) |
| SummEval runtime quality signals (30 allowlisted proxies, leakage + integrity audit; no operational telemetry) | ✅ Done (`src/observability/summeval/`) |
| SummEval comparative detection of injected degradations (quality-only; baselines, rules, LR; full vs conservative features; leakage audit) | ✅ Done (`src/detection/summeval/`) |
| QASPER-framework summary degradation (D), token-anomaly simulation | ⏳ Interface / label only (SummEval degradations live in `src/faults/summeval/`) |
| Comparative failure detection (rules + logistic regression, leakage audit, grouped CIs) | ✅ Done (`src/detection/`); mock-verified only |
| Retrieval variant | ⏳ Placeholder |
| Notebook 00 | ✅ Implemented and executed |
| Notebooks 01–08 | 📝 Purpose and research questions only |
| FastAPI application layer | ⏳ Later phase |

### Next steps

1. ~~Download QASPER, implement `QasperLoader`~~ (done). Use the summary in notebook 01 to choose the experiment split and sample size.
2. ~~SummEval data pipeline~~ (done; Milestone 6A). Next: the summarisation application. RAGTruth data pipeline (7A), runtime-quality signals (7B) and quality-only hallucination detection (7C) done; no RAG application yet, and no operational/hybrid RAGTruth experiment yet. Its design and instrumentation are ready (7D); the first real pilot needs the user decisions, API key, real-run script and explicit approval listed in `results/experiment_design/hybrid/limitations_and_unresolved_decisions.md`.
3. ~~Baseline QA application~~ (done). Choose the model(s) and pricing, run a small real pilot, then the full baseline. Decide whether to add retrieval.
4. Implement the evaluation wrappers and the baseline pipeline (notebook 04).
5. ~~Design the fault taxonomy~~ (done, `src/faults/`). Run fault experiments with a real model once the baseline model is chosen.
6. Compare external observability platforms (MLflow, Langfuse, Phoenix) against the file-based tracker.


## QASPER pipeline

Loads the official QASPER dataset (Dasigi et al., 2021; 1,585 NLP papers, 5,049 questions) with the Hugging Face `datasets` library, documents its structure, and writes clean, reproducible processed files and a dataset summary.

### Commands

Run from the project root with the virtual environment active:

```bash
source .venv/bin/activate
pip install -r requirements.txt        # includes datasets>=2.19

# 1. Download the raw snapshot once (network; refuses to overwrite an existing snapshot)
python -m src.data.qasper_pipeline download

# 2. Document the actual raw structure (splits, fields, types)
python -m src.data.qasper_pipeline inspect

# 3. Preprocess. The mode comes from the config (pilot.enabled: true by default)
python -m src.data.qasper_pipeline preprocess            # config default = pilot
python -m src.data.qasper_pipeline preprocess --pilot    # 20 papers per split
python -m src.data.qasper_pipeline preprocess --pilot --examples-per-split 50
python -m src.data.qasper_pipeline preprocess --full     # all 1,585 papers

# Or all steps at once (downloads only if no snapshot exists)
python -m src.data.qasper_pipeline all --pilot

# Tests
pytest tests/test_qasper_preprocessing.py -v
```

In Python, `get_loader("qasper", config).load()` returns `QasperRecord`s for the configured split, with the full text attached.

### Source and reproducibility

- The HF repo `allenai/qasper` contains only a loading script (`qasper.py`). That script downloads AllenAI's official v0.3 archives and maps `train`/`dev`/`test` to `train`/`validation`/`test`. Current `datasets` releases no longer run loading scripts, so the pipeline loads the **Parquet export that Hugging Face generated from that script** (branch `refs/convert/parquet`). It is pinned to commit `06806e4608976fc2fac0a090ac425d5b2b29caf4` (`datasets.qasper.hf_revision` in the config).
- The raw snapshot is saved once to `data/raw/qasper/hf_snapshot/` with a `DOWNLOAD_MANIFEST.json` (revision, `datasets` version, timestamp, split sizes) and is never overwritten. Preprocessing refuses to run if the snapshot revision differs from the configured one.
- Pilot mode selects papers per split with `random_seed` (42); re-running produces byte-identical files. The `preprocessing_manifest.json` records the SHA-256 hash of every output file.
- One HF example is one **paper**, and each paper has one or more questions. The pilot therefore has 20 papers per split (60 papers, 218 questions in total), not 20 questions.

### Outputs

| Path | Content |
|---|---|
| `data/raw/qasper/hf_snapshot/` | Raw HF snapshot + `DOWNLOAD_MANIFEST.json` (read-only) |
| `data/processed/qasper/<mode>/qasper_<split>_questions.jsonl` | One `QasperRecord` per question: paper ID, title, abstract, question, all annotator answers with evidence, question-writer metadata, data-quality issues. Full text is omitted (see papers file). |
| `data/processed/qasper/<mode>/qasper_<split>_papers.jsonl` | One `QasperPaper` per paper: title, abstract, full text as ordered sections, figure/table captions, question IDs |
| `data/processed/qasper/<mode>/qasper_<split>_answers.csv` | Flat table, one row per (question, annotation); list cells are JSON arrays |
| `data/processed/qasper/<mode>/preprocessing_manifest.json` | Source, settings, conversion reports (skips, issues), output hashes |
| `results/dataset_reports/qasper/qasper_raw_structure.{md,json}` | Inspected raw structure: splits, HF features, Python types |
| `results/dataset_reports/qasper/<mode>/qasper_summary.{md,json}` | Summary statistics |

`<mode>` is `pilot` or `full`. `<split>` is `train`, `validation` or `test` (the original splits).

### Transformations and assumptions

- **Text is verbatim.** Questions, answers, evidence and paragraphs are not lower-cased or whitespace-normalised, because the official evaluator matches evidence strings exactly. Answer normalisation belongs to evaluation (`src.preprocessing.normalize_answer`).
- **Missing values become `null`.** This covers `None` and empty or whitespace-only strings in scalar fields. For example, the raw data uses `""` for an unused `free_form_answer` and for unanswered question-writer fields. Lists stay lists (empty if absent).
- **All annotations are kept.** Each question keeps every annotator's answer (`annotation_id`, `worker_id`, `unanswerable`, `extractive_spans`, `yes_no`, `free_form_answer`, `evidence`, `highlighted_evidence`).
- **`answer_type` and `answer_text` are derived** per annotation with the precedence of the official evaluator (`get_answers_and_evidence` in [allenai/qasper-led-baseline `scripts/evaluator.py`](https://github.com/allenai/qasper-led-baseline/blob/main/scripts/evaluator.py)): unanswerable → extractive (spans joined with `", "`) → abstractive → yes/no (`"Yes"`/`"No"`). Labels: `extractive`, `abstractive`, `yes_no` (evaluator: `boolean`), `unanswerable` (evaluator: `none`). An annotation with no answer content would get `answer_type: null` and an issue flag, not a wrong answer. None occur in QASPER v0.3.
- **The full text is an ordered list of sections**, not a dict, because section names repeat or are missing in some papers.
- **`sample_id` = `question_id`**, which matches how the official evaluator keys predictions.
- **Malformed data is never dropped silently.** Structurally invalid papers or questions (missing ID, missing question text, duplicate question ID, misaligned nested lists, wrong types) are skipped and listed in the manifest. Smaller anomalies are counted and stored in `metadata.data_quality_issues`. Fields the converter does not know are reported (and kept for question-level fields). None occur in QASPER v0.3.

### Dataset statistics (full run, revision `06806e46`)

| split | papers | questions | answer annotations |
|---|---|---|---|
| train | 888 | 2,593 | 2,675 |
| validation | 281 | 1,005 | 1,764 |
| test | 416 | 1,451 | 3,554 |
| **total** | **1,585** | **5,049** | **7,993** |

Answer types (per annotation, overall): extractive 4,142 (51.8%), abstractive 1,931 (24.2%), yes/no 1,110 (13.9%), unanswerable 810 (10.1%).

Full details, including per-split distributions, annotator agreement on answer type, evidence statistics and missing-value tables, are in `results/dataset_reports/qasper/full/qasper_summary.md`.

### Known limitations of the data (preserved, not corrected)

- **Evidence that is not a paragraph.** 925 of 12,761 evidence strings do not match a full-text paragraph verbatim:
  - 488 are section headings (e.g. `"Experimental Studies ::: Comparison with State-of-the-art Methods"`).
  - 377 are substrings of a paragraph.
  - 60 match neither.

  A further 1,098 are figure/table references (`FLOAT SELECTED: …`). This matters for retrieval and Evidence-F1 design.
- **Answerable annotations without evidence.** 213 of 7,183 answerable annotations have no evidence.
- **One paper without full text.** Train paper `1801.07804` has no full text; its 3 questions are kept and flagged `full_text_missing`. 20 sections have no section name.
- **Uneven annotation across splits.** Train questions mostly have one annotation; validation and test have more (1.76 and 2.45 per question), so per-annotation distributions should be read per split.
- **Missing question-writer metadata.** `nlp_background`, `topic_background`, `paper_read` and `search_query` are often empty (23–70%). This is how the source data is, not a processing error.
- **Size of full-mode output.** Full-mode processed files are about 73 MB, and `data/processed/` is git-ignored. Regenerate them with the commands above.

## SummEval pipeline

SummEval (Fabbri et al., 2021) contains 1,600 summaries: 16 systems × 100 CNN/DailyMail test articles. Each summary has individual human ratings for coherence, consistency, fluency and relevance. This milestone only loads, inspects, preprocesses and validates the data. There is no summarisation application, fault injection or detection for SummEval yet.

### Commands

```bash
python -m src.data.summeval_pipeline download     # network, free; skips files already present and verified
python -m src.data.summeval_pipeline inspect      # raw structure report
python -m src.data.summeval_pipeline preprocess   # processed files, dataset report, validation
python -m src.data.summeval_pipeline validate     # integrity and validation checks only
pytest tests/test_summeval_data.py                # no network; real-data tests skip if not downloaded
```

### Source and reproducibility

- **Annotations:** `model_annotations.aligned.jsonl`, linked from the "Human annotations" section of the official README ([Yale-LILY/SummEval](https://github.com/Yale-LILY/SummEval), README consulted at commit `81b59ad5`). It is hosted on Google Cloud Storage. The download is checked against the MD5 that the host publishes (`AaTN3afelE3R1rBNphjvRQ==`).
- **Article text:** the annotation file has none. As the README instructs, the articles come from the original CNN/DailyMail story archives ([DMQA](https://cs.nyu.edu/~kcho/DMQA/)).
  - The archives (~159 MB CNN, ~376 MB DailyMail) are streamed. Only the 100 story files referenced by `filepath` are kept, as byte-identical archive members.
  - The archives' SHA-256 and sizes are recorded, but the archives are not stored.
- **Pairing:** article text = `parse_story_file` from the official `data_processing/pair_data.py`, copied unchanged. It drops everything from the first `@highlight`, strips lines, removes empty lines and joins with spaces.
- **Manifest:** `data/raw/summeval/DOWNLOAD_MANIFEST.json` stores, for every raw file, the URL, retrieval time, size and SHA-256, plus the licence and citation.
- **Re-runs and integrity:** a re-run downloads nothing that is already present and verified. An altered raw file raises an error and is never overwritten. Preprocessing refuses to run if the integrity check fails.
- **Licence:** SummEval code and annotations are MIT-licensed. The README asks users to cite Fabbri et al. (2021) and, for model outputs, the original system papers. The CNN/DailyMail stories (Hermann et al., 2015) are distributed for research use.

### Outputs

| Path | Content |
|---|---|
| `data/raw/summeval/` | `model_annotations.aligned.jsonl`, `cnndm/{cnn,dailymail}/stories/*.story` (100), `DOWNLOAD_MANIFEST.json` |
| `data/processed/summeval/summeval_summaries.jsonl` | 1,600 `SummEvalSummaryRecord`, one per (document, system), with all expert and crowd annotations |
| `data/processed/summeval/summeval_documents.jsonl` | 100 `SummEvalDocument`: article text, its SHA-256 and the 11 references |
| `data/processed/summeval/summeval_ratings_long.csv` | one row per individual rating (51,200) |
| `data/processed/summeval/summeval_exclusions.jsonl` | excluded raw lines with reasons (empty for the official file) |
| `data/processed/summeval/preprocessing_manifest.json` | source hashes, counts, decisions, output hashes |
| `results/dataset_reports/summeval/` | `summeval_raw_structure.{json,md}`, `summeval_summary.{json,md}` (dataset report), `summeval_validation.json` |

### Preprocessing decisions

- **Schemas:** the SummEval schemas in `src/schemas.py` (`SummEvalDocument`, `SummEvalSummaryRecord`, `SummEvalAnnotation`, `SummEvalExclusion`) are separate from QASPER's and have no answer or evidence fields.
- **Verbatim text and identifiers:** summary text (`decoded`), references and identifiers are kept as they are. `record_id` = `<id>::<model_id>`, and the raw line number is stored.
- **Every rating is kept:** each individual rating stays as an integer, and expert and crowd annotations are kept in separate lists in raw order. Nothing is averaged and nothing is binarised. The report's means are descriptive only.
- **No annotator identities:** the raw file has none, so `annotator_id` is null and `annotator_position` is the list position. Position is not documented as identifying the same person across summaries.
- **Missing and invalid ratings:**
  - Missing ratings stay null; there are none in the official file.
  - A rating that is not an integer in 1–5, or an unexpected dimension, excludes the line with a recorded reason. Nothing is altered.
- **Duplicates:**
  - An exact duplicate (document, system) key keeps the first copy.
  - Conflicting duplicate keys exclude all copies.
  - Identical summaries from different systems are kept, because they are separate outputs with their own ratings.
- **Splits:** SummEval has no train/validation/test split. All articles come from the CNN/DailyMail test split, which is stored as `source_partition = cnn_dailymail_test`.

### Dataset statistics (official file, retrieved 2026-12-13)

- **Size:** 1,600 summaries, 100 documents (87 DailyMail, 13 CNN), 16 systems (4 extractive, 12 abstractive). Each summary has 3 expert and 5 crowd annotations (4,800 and 8,000), giving 51,200 individual ratings. There are 11 references per document.
- **Data quality:** no exclusions, no missing values, no duplicate keys, all ratings in 1–5. Validation passed all 14 checks, including reproducibility and source integrity.
- **Expert rating distributions:** consistency and fluency are heavily skewed: 86.8% and 83.2% of expert ratings are 5. Coherence and relevance are spread out (expert means 3.41 and 3.78).
- **Crowd vs expert:** crowd ratings are much less skewed on consistency (27.9% are 5).
- **Identical summaries:** 52 summaries duplicate another system's summary of the same article. The most common pair is M0 (Lead-3) = M2, with 18 cases. They are kept.
- **Lengths:** documents have a median of 367 whitespace tokens, summaries 61 and references 35.

### Known limitations of the data (preserved, not corrected)

- **No annotator identities**, so inter-annotator agreement per person cannot be computed. The report gives descriptive agreement only: the share of summaries where all annotators agree, and the within-summary SD.
- **Identical crowd ratings:** in 807 of 1,600 summaries, all 5 crowd annotations are identical on all four dimensions. Experts agree like this in only 46. The crowd ratings should therefore be treated with caution (Fabbri et al., 2021, base their metric analysis on the expert annotations).
- **Skew:** expert consistency and fluency ratings are concentrated at 5, which matters for any future failure definition. No binary label is derived in this milestone.
- **Summary text format:** some systems produce lower-cased, tokenised text (e.g. `team 's`). It is kept verbatim.
- **First reference vs highlights:** the first reference contains every story highlight in 87 of 100 articles, comparing letters and digits only. In the rest it omits some bullets, mostly site boilerplate such as "CLICK HERE for…".
- **Small sample:** 100 articles, all from the CNN/DailyMail test split. There is no official split for training detectors; any future split must be by document.

## SummEval evaluation: automatic metrics vs human ratings

This milestone (6B) compares automatic summary-quality metrics with the SummEval human ratings. There is no summarisation application and no detector yet. The analysis is **exploratory and descriptive** over the full dataset (no split), and it does **not** show that any metric measures factual correctness. Automatic scores and human ratings are offline evaluation quantities. They must never be used as runtime observability inputs or detector features.

### Commands

```bash
python -m src.evaluation.summeval.run                    # settings: evaluation.summeval in the config
python -m src.evaluation.summeval.run --n-boot 200       # fewer bootstrap replicates (faster)
python -m src.evaluation.summeval.run --bertscore        # optional BERTScore (pip install -e '.[summeval-models]')
python -m src.evaluation.summeval.run --write-split train=0.6,validation=0.2,test=0.2   # also save a document-level split
pytest tests/test_summeval_evaluation.py
```

Input: `data/processed/summeval/`, checked against its preprocessing manifest. Output: `results/evaluation/summeval/<evaluation_id>/`, a new folder per run that is never overwritten.

### Metrics

| Metric | Measures | References | Notes |
|---|---|---|---|
| ROUGE-1/2/L F (`*_orig`) | unigram / bigram / LCS overlap | reference 0: the original CNN/DM reference | `rouge-score` 0.1.2 (Google), Porter stemming. Its tokenizer lower-cases and drops punctuation, so tokenised system output is not penalised |
| ROUGE-1/2/L F (`*_multi11`) | same | all 11 references; best-F reference per ROUGE type (`score_multi`) | 10 of the 11 references are crowd-written |
| Source unigram precision | share of summary words found in the article | article (reference-free) | measures extractiveness, not correctness |
| Source novel-bigram rate | share of summary bigrams not in the article | article | abstractiveness (See et al., 2017; Grusky et al., 2018) |
| BERTScore F (optional, off) | contextual-embedding similarity to the references | orig / multi11 | needs torch and a model download (`roberta-large`, ~1.4 GB). When disabled, scores are null with the reason recorded |

No separate sentence-embedding "semantic similarity" metric is added: optional BERTScore already covers embedding similarity, and another model download is not justified. Each score records the reference indices it used (`per_summary_evaluations.jsonl`). The package versions are in `evaluation_metadata.json`.

### Human ratings and aggregation

- Individual ratings are never changed. Expert (3 per summary) and crowd (5 per summary) ratings are always analysed **separately** and never pooled or binarised.
- The **per-summary score** for correlations is the mean of the group's available ratings. The median is used as a sensitivity analysis, and `_n` records how many ratings went in. A summary with no ratings gets null, never an imputed value.
- Reported per group × dimension: individual rating distribution, mean, median, SD and IQR. Also per system, per document, the distribution of per-summary means, and within-summary dispersion.
- Within-summary dispersion is descriptive only. **Annotator-level agreement is not reported**, because the data has no annotator identities.

### Correlation analysis

- **Methods:** Pearson and Spearman (average ranks for ties) on pairwise complete cases. A constant input gives `n/a` with a reason, never 0. Each row records n, n_docs and missing pairs.
- **Levels:**
  - *summary*: pooled 1,600 summaries
  - *system*: 16 system means
  - *within-document*: the correlation across the 16 systems inside each article, averaged over articles
- **Confidence intervals:** 95% percentile bootstrap that resamples **source articles** (1,000 replicates, seed = `random_seed`). The 16 summaries of an article share its source and references, so they are not independent. At system level the intervals reflect the article sample only; the 16 systems are fixed.
- **Sensitivity analyses** (summary level):
  - first copy only of each duplicate group
  - crowd correlations without the summaries whose 5 crowd ratings are identical
  - median instead of mean aggregation

### Splits

SummEval has no official split. This analysis uses none and is labelled exploratory. For future held-out work, `src/evaluation/summeval/splits.py` provides a reproducible **document-level** split that keeps all summaries of an article together. A random summary-level split is never used. `--write-split` saves the seed and the document ids.

### Outputs: `results/evaluation/summeval/<evaluation_id>/`

| File | Content |
|---|---|
| `per_summary_scores.csv`, `per_summary_evaluations.jsonl` | every metric score per summary, with references used, human aggregates, duplicate/format flags |
| `human_rating_stats*.csv`, `human_rating_aggregate_stats.csv`, `human_rating_dispersion.csv` | human-rating tables, overall and per system |
| `per_system.csv`, `per_document.csv` | per-system and per-document views |
| `correlations.csv`, `correlations_sensitivity.csv` | r, CI, n, n_docs and missing pairs for every metric × group × dimension × level × method |
| `evaluation_results_long.jsonl` | the correlations as `EvaluationResult` rows |
| `dataset_limitations.json` | measured ceiling effects, identical crowd sets, duplicates, text format |
| `evaluation_report.md`, `figures/*.png` | report and charts (rating distributions, correlation heatmaps, CI plots, system scatters) |
| `evaluation_metadata.json`, `output_manifest.json` | inputs and hashes, settings, versions; SHA-256 of every output |

### Results on the real dataset (run `summeval_eval_20261213T071457Z_89aa53`, exploratory)

- **Validation:** all 384 primary correlations were checked independently against SciPy. They match exact arithmetic, including tie handling. Every output file matches its SHA-256 in `output_manifest.json`.
- **Summary level, expert ratings** (Spearman, 95% CI, articles resampled):
  - ROUGE-1 (11 refs) correlates most with relevance (0.33 [0.27, 0.40]). Coherence (0.22), consistency (0.18) and fluency (0.12) are weaker.
  - The source novel-bigram rate is the strongest signal for expert consistency (−0.41 [−0.45, −0.37]). That reflects extractiveness, not verified correctness.
- **Crowd ratings:** correlations with every metric are near zero (≤ 0.10, many intervals include 0).
- **System level** (n = 16, expert): ROUGE-1 (11 refs) vs relevance is 0.73 [0.49, 0.87]. System-level crowd correlations all have intervals that include or nearly reach 0.
- **Within-document level** (expert): values are similar to the summary level (e.g. ROUGE-1 (11 refs) vs relevance 0.29).
- **Reference set:** using all 11 references gives equal or higher summary-level correlations than the original reference alone.
- **Sensitivity:** changes in Spearman r against the primary analysis are small. Keeping only the first copy of each duplicate changes r by at most 0.02. Using the median instead of the mean, or dropping the summaries whose crowd ratings are identical, changes it by at most 0.06.

None of this shows that a metric measures factual reliability.


## SummEval controlled summary degradations (Milestone 6C)

`src/faults/summeval/` produces controlled, reproducible degraded copies of real SummEval summaries. It is separate from the QASPER fault framework, whose behaviour is unchanged. No LLM, network or paid API is used.

> **Labels.** An injected label (`degradation_type` / `injection_label`, `label_source = controlled_transformation`) names the transformation applied to a copy. It does **not** prove that the copy is unreliable, and it is not a human quality judgement. Original SummEval human ratings apply only to unmodified originals (`human_ratings_apply = true`; the ratings stay in the processed file and are not copied into cases). Degraded copies have no human rating. `quality_evaluation` stays empty until an actual evaluation is run. Source articles are used only offline, to build and verify transformations; they are not runtime observability features.

### Commands

```bash
python -m src.faults.summeval.run              # settings from config: summeval_faults
python -m src.faults.summeval.run --seed 7
```

### Taxonomy (`src.schemas.SummEvalDegradationType`)

| | Type | Rule | Excluded when |
|---|---|---|---|
| A | `information_omission` | Remove one sentence of at least 3 words (seeded choice). | single-sentence summary; fewer than 5 words left; result equals another original summary of the article |
| B | `contradiction` | (1) A number that the article has next to the same non-stopword anchor is replaced by a value that does not occur anywhere in the article. Otherwise (2) `not` is inserted after an auxiliary verb inside a 5-gram copied from the article, provided its negation is absent from the article. | no fact that can be verified in this way |
| C | `irrelevant_insertion` | Insert a complete sentence from **another article of the same split**, with content-word Jaccard ≤ 0.05 against the target article, at a sentence boundary, in the summary's case and tokenisation. | no donor document in the split; no low-overlap sentence |
| D | `repetition` | Duplicate one sentence right after itself. | no sentence of at least 3 words |
| E | `truncation` | Keep the first ⌈0.5 × words⌉ whitespace tokens (no randomness). | fewer than 5 words would remain, or fewer than 3 would be removed |

The audit re-verifies every contradiction from scratch against its article.

### Reproducibility and integrity

- **Seeds and ids:** each case seed is derived by SHA-256 from (run seed, record id, type), so a case does not depend on which other records were processed. Case ids are `<record_id>::<type>::s<seed>`, and originals are `<record_id>::original`.
- **Document-level split** (default 60/20/20, seeded): every variant of an article stays in its article's split. Insertion donors come only from other articles of the same split.
- **Recorded per case:** original and modified text, SHA-256 hashes, injected and removed text, parameters and seed.
- **Duplicates:** identical degraded texts within an article and type are kept and flagged (`duplicate_modified_text`). A degraded text that equals any original summary of the same article is excluded.
- **Integrity audit:**
  - Raw files are re-hashed against the download manifest, and processed files are hashed before and after the run.
  - Every case is linked back to its processed record. Hashes are checked, and the audit confirms that no annotation fields appear in cases.
  - Label rules, non-empty output, and each edit matching its metadata are checked.
  - Contradictions are re-verified and split integrity is checked.
  - Coverage is checked: every (summary, type) pair has exactly one case or exclusion.
  - A second independent build must give identical cases.

### Output: `results/faults/summeval/<fault_run_id>/`

`cases.jsonl`, `excluded.jsonl`, `document_split.json`, `cases_summary.csv` (no text), `statistics.json`, `integrity_audit.json`, `report.md`, and `run_manifest.json` (config, settings, versions, input and output hashes). A new folder is created per run, and existing folders are never overwritten.

### Real run (`summeval_faults_20261213T080315Z_9e645b`, seed 42)

| Type | Succeeded / 1,600 | Exclusions |
|---|---:|---|
| A omission | 1,531 | 50 single sentence; 17 would equal another original; 2 too short |
| B contradiction | 1,423 (894 number, 529 negation) | 177 not verifiable |
| C insertion | 1,600 | none |
| D repetition | 1,600 | none |
| E truncation | 1,595 | 5 too short |

- **Cases:** 9,349 in total: 1,600 originals and 7,749 degraded.
- **Splits:** train 60, validation 20 and test 20 articles.
- **Duplicates:** 154 identical-text groups. 93 of them come from duplicate SummEval system outputs, and 61 from different originals that were mapped to the same text.
- **Audit:** passed. Raw and processed data are unchanged.

### Limitations

- The transformations are rule-based. Contradiction verification is lexical and anchored to the source, not semantic entailment, so it cannot rule out paraphrased support elsewhere in the article.
- Omission removes a sentence, not a semantically delimited information unit.
- Inserted sentences are real article text. They are low-overlap by construction, not judged irrelevant by a human, and may be off-topic or sensitive.
- Surface adaptation tokenises abbreviations, e.g. `St.` becomes `st .`.
- Whether a degraded copy is actually worse needs a separate quality evaluation.

## SummEval runtime observability signals (Milestone 6D)

`src/observability/summeval/` computes **runtime quality signals** for every case of a Milestone 6C run: the 1,600 originals and 7,749 degraded copies. The inputs are only the summary text and its source article, which a summarisation application has at runtime. No detector is built here (that is Milestone 6E). No LLM, network or paid API is used.

> **These signals are proxies, not measures of factual correctness.** Lexical overlap with the source does not establish entailment, and readability formulas are not quality judgements. Separation between signals and injected labels reflects the transformations, partly by construction. It is not evidence that a signal detects real hallucinations.

### Commands

```bash
python -m src.observability.summeval.run                    # 6C run from config: summeval_observability.fault_run_dir
python -m src.observability.summeval.run --fault-run results/faults/summeval/<run_id>
```

### Feature separation

Every column, and every tempting upstream field, is registered in exactly one category in `features.py`:

| Category | Contents | Used as a feature? |
|---|---|---|
| `runtime_quality` | the 30 signals below | **yes, explicit allowlist** |
| `runtime_operational` | latency, attempts, status, error, tokens, cost | **no data:** an interface only (`schemas.SummEvalOperationalSignals`); never populated for SummEval |
| `offline_evaluation` | human ratings, references, ROUGE, BERTScore, quality evaluation | no |
| `injection_metadata` | degradation type, `is_degraded`, transformation metadata, injected/removed text | no; analysis only |
| `identifier_or_split_metadata` | `case_id`, `original_case_id`, record, document and system ids, split, hashes | no; traceability only |

How leakage is blocked:
- **Primary guard: the allowlist.** `audit_feature_columns` requires the feature columns to equal the allowlist exactly.
- **Secondary guard: forbidden-name patterns,** from both QASPER detection and SummEval.
- **Inputs:** `compute_signals(summary, source)` cannot receive ids, labels, references or ratings, and its module imports only `math`, `re` and `typing`.

> `case_id` encodes the degradation type, and `case_id != original_case_id` exactly for degraded rows. Provenance columns must never be used as features, parsed into features or combined into features.

### Runtime quality signals (prefix `rq_`)

Word tokens are `[A-Za-z0-9]` runs joined across an inner `'`, `.`, `,` or `-`. PTB clitics are re-attached first (`team 's` → `team's`). The text is assumed to be English.

- **A. Length and structure:** `char_count`, `word_count`, `sentence_count`, `mean`/`max`/`min_sentence_words`, `mean_word_chars`, `is_near_empty` (≤ 3 words).
- **B. Repetition:**
  - `repeated_sentence_count` / `_ratio` (case- and tokenisation-insensitive)
  - `duplicate_trigram_ratio`
  - `repeated_content_word_ratio`
  - `longest_repeated_phrase_words` (non-overlapping)
- **C. Readability and linguistic:**
  - `flesch_reading_ease`, `flesch_kincaid_grade` and `automated_readability_index`: null below 5 words, with a vowel-group syllable heuristic
  - `punctuation_density`, `uppercase_ratio`, `numeric_token_ratio`
- **D. Source-grounded** (article only; never references):
  - `source_unigram_overlap`, `source_bigram_overlap`
  - `novel_content_word_ratio`, `novel_trigram_ratio`
  - `novel_number_ratio`: null when there is no number
  - `source_content_coverage`, `summary_source_length_ratio`
  - The share of unigrams/bigrams *absent* from the source is exactly 1 − overlap, so it is not a separate feature.
- **E. Format:**
  - `repeated_sentence_start_ratio`
  - `unusual_punctuation_runs`: e.g. `, .`, `; ;`, `!!`; a plain `...` is not counted
  - `ends_with_terminal_punctuation`
  - `unbalanced_brackets`: counts `-lrb-`/`-rrb-` too

Full definitions and null conditions are in each run's `feature_metadata.json`. `paragraph_count` is not a feature, because no SummEval text contains a line break.

### Output: `results/observability/summeval/<run_id>/`

- `runtime_quality_signals.csv`: provenance columns, then the allowlisted features. There is **no label column**; join labels from the 6C `cases.jsonl` by `case_id`, for targets only.
- `feature_metadata.json`, `feature_allowlist.json`, `summary_statistics.json`
- `distribution_by_split.csv`
- `distribution_by_case_type.csv`: offline analysis only
- `correlation_analysis.csv`: computed on the train split only. It holds feature-pair Spearman/Pearson correlations and a label-association AUC diagnostic, used for screening rather than selection.
- `integrity_audit.json`, `report.md`
- `manifest.json`: input and output hashes

### Real run (`summeval_obs_20261213T082530Z_cfcbae`, input 6C run `summeval_faults_20261213T080315Z_9e645b`)

- **Rows:** 9,349 (train 5,615, validation 1,879, test 1,855). Every 6C case is present, and the 251 excluded pairs stay out.
- **Missing values:** only `novel_number_ratio` has any (49.7%, summaries without numbers).
- **Constant:** `is_near_empty`, since no text has ≤ 3 words. It is kept because it is meaningful for real LLM outputs.
- **Redundant on train** (|ρ| ≥ 0.9; reported, nothing dropped):
  - ARI ~ FK grade
  - chars ~ words
  - max ~ mean sentence words
  - novel content words ~ unigram overlap
  - novel trigrams ~ bigram overlap
  - repeated-sentence count ~ ratio ~ repeated sentence starts
- **Signals that nearly reveal a transformation** (train AUC ≥ 0.9 or ≤ 0.1). All were flagged a priori as mirroring that transformation:
  - repetition signals vs repetition (0.97–0.99)
  - source overlap / novel content words vs insertion
  - length and terminal punctuation vs truncation
- **Weaker associations:**
  - Contradiction is weakly separated (best: `novel_number_ratio`, AUC 0.82 on rows that contain numbers).
  - Omission is mainly visible through length.
  - No single signal separates any degradation from originals well (best 0.38).
- **Duplicate texts:** 206 groups have identical text and article, hence identical features. 10 of them mix different injected labels.
- **Audit:** passed (13 checks plus immutability of the raw, processed and 6C data).

### Known weaknesses

- **Overlap and novelty** reward extractive copying. A correct abstractive summary looks "novel", and copied but misleading text looks "grounded".
- **Readability** is English-only, heuristic and unstable on short texts.
- **System artefacts:** most SummEval systems emit lower-cased, PTB-tokenised text, so casing and punctuation signals partly identify the system.
- **Circularity:** several signals mirror the 6C transformations by construction, so detection built on them partly measures the injection mechanism.
- **Operational signals:** RQ2/RQ3 comparisons on SummEval cannot use them without real inference runs.

## SummEval comparative failure detection (Milestone 6E)

`src/detection/summeval/` tests whether the 6D runtime-quality signals separate summaries that received a controlled transformation (6C) from unmodified originals. QASPER detection is unchanged. The SummEval code reuses `select_threshold`, `binary_metrics` and the paired grouped bootstrap from `src/detection/metrics.py`. No LLM, network or paid API is used.

> **Three different things.**
> 1. Detection of *injected transformations*: what this milestone measures.
> 2. Detection of *actual quality failures*: not measured.
> 3. Detection of *factual errors or hallucinations*: not measured.
>
> These are not interchangeable. A target of 1 means "a transformation was applied", not "unreliable". A target of 0 means "unmodified", not "correct".

> **Quality-only.** SummEval has no generation telemetry, so operational-only and hybrid detectors cannot be built on these records, and no telemetry is invented. Transformation run time is not inference latency. Hybrid RQ2/RQ3 comparisons for summarisation need real, measured inference runs.

### Commands

```bash
python -m src.detection.summeval.run                 # 6D run from config: summeval_detection.observability_run_dir
python -m src.detection.summeval.run --n-boot 200
```

### Data, targets, split

**Input:** the 6D table (verified by manifest hashes and its audit), with targets joined by `case_id` from the 6C `cases.jsonl` (also verified). There are 9,349 cases: 1,600 originals and 7,749 degraded copies.

| Task | Positive | Negative | Test prevalence |
|---|---|---|---:|
| Primary | any injected degradation | original | 0.827 |
| One-vs-original (×5) | that category | originals only | ≈ 0.46–0.50 |
| One-vs-rest (×5, secondary) | that category | everything else | ≈ 0.15–0.17 |

- **No multiclass model:** the binary tasks answer the per-category questions, and identical texts with different injected types make a multiclass target ambiguous.
- **Split:** the 6C document-level split (custom; SummEval has no official split). Train has 60 documents, validation 20 and test 20, with every variant of an article in its article's split.
- **What each split is used for:**
  - Training fits all model parameters, the rule features and the fences.
  - Validation selects hyper-parameters and thresholds.
  - Test is used once, after every decision is fixed.

### Feature sets

- **Full:** all 30 allowlisted 6D features.
- **Conservative** (per category) excludes two kinds of features:
  - (a) features the 6D registry marks as mirroring that category's transformation, fixed before any detection result;
  - (b) features with a train-only univariate AUC (category vs original) of ≥ 0.90 or ≤ 0.10.
- **Conservative, primary task:** excludes the union of the per-category sets, because its positive class contains every mechanism. That leaves 11 of 30 features: sentence length, word length, readability, punctuation, casing and numeric density.
- **Conservative, one-vs-rest:** uses its category's set.
- **Not mechanism-free:** weaker features inside the AUC band can still carry a transformation's footprint. For example, after truncation `sentence_count` has a train AUC of 0.13 and is not excluded. The full-vs-conservative gap is therefore a lower bound on circularity.
- **Never used as inputs:** labels, transformation metadata, case/document/system ids, human ratings, references, ROUGE/BERTScore, or any operational field.

### Models and baselines

- **Baselines:** majority class (from train), always-positive, and random (seeded; expected AP equals prevalence).
- **R1, single-feature rule:** the feature with the largest train |AUC − 0.5| and its direction are chosen on train, and the cut-off on validation. Missing values never fire.
- **R2, a-priori rule count:** 11 rules written down in advance (repeated sentence, no terminal punctuation, novel numbers, high novel content, short/long output, malformed punctuation, unbalanced brackets, near-empty, long sentence, hard to read). Fences are Tukey fences (k = 3) on unlabelled train values. The minimum number of fired rules is chosen on validation.
- **Logistic regression:** median imputation with missing-value indicators, standard scaling and an L2 penalty, all fitted on train. C ∈ {0.01, 0.1, 1, 10} × class weight ∈ {none, balanced} is chosen by validation AP.
- **Threshold:** M5.1 `select_threshold` (precision target 0.90, `max_precision` fallback) on validation. The method, threshold, validation precision/recall/F1, whether the target was met, and any fallback reason are all recorded.

### Metrics and uncertainty

- **Primary metric:** AP (PR-AUC), always shown next to prevalence. Also reported: precision, recall, F1, specificity, FPR, confusion matrices, and ROC-AUC as a secondary metric.
- **Imbalance:** always-positive F1 is 0.906 on the primary task, so F1 alone is not evidence of detection.
- **Intervals:** 95% CIs come from a percentile bootstrap over documents (1,000 resamples). Paired bootstraps give AP differences: full vs conservative, LR vs single-feature rule, and LR vs a-priori rules.
- **Why the CIs are narrow:** the test split has only 20 documents. Each document has the same design, so the CIs are narrow for mechanical transformations. They reflect between-document variation only, not other systems, other transformation rules or other corpora.

### Duplicate ambiguity

- **Counts:** 206 groups have identical text and article (444 rows). 10 groups mix injected types, all information omission with truncation (removing the final sentence gives the same text as keeping the leading half). No group mixes an original with a degraded copy.
- **Effect:** no identical content spans splits. Conflicts arise only in the omission and truncation one-vs-rest tasks (24 rows, 10 errors unavoidable for any detector).
- **Handling:** every row stays in the primary evaluation. Two sensitivity variants (without conflicting groups; deduplicated by text, article and target) change test AP by at most 0.02.

### Leakage audit (automated, in every run)

- The feature matrix is exactly the allowlist and is byte-identical to the verified 6D table, which catches labels smuggled in under feature names.
- Every model uses only its own feature set.
- **Permuted test labels:** every decision is re-run with permuted test labels. Feature sets, rules, C, class weight, coefficients, thresholds and all test scores must come out identical.
- A second run is identical (reproducibility).
- Imputer and scaler statistics equal the train statistics.
- Thresholds are selected on validation.
- Documents never span splits.
- All eligible cases are accounted for.
- The ambiguity count matches 6D.
- No operational features are present.
- Raw, processed, 6C and 6D files are unchanged.

### Output: `results/detection/summeval/<run_id>/`

`dataset_summary.json`, `feature_sets.json`, `baseline_results.csv`, `model_results.csv`, `per_category_results.csv`, `threshold_selection.json`, `confusion_matrices/`, `feature_importance.csv`, `bootstrap_intervals.csv`, `duplicate_ambiguity_analysis.json`, `sensitivity_analysis.csv`, `leakage_audit.json`, `report.md`, `manifest.json`, `figures/` (primary PR curves; full vs conservative AP).

### Results (`summeval_detect_20261214T150617Z_a87a4d`, test split, 20 documents)

| Task (prevalence) | LR full AP [95% CI] | LR conservative AP [95% CI] | Best single-feature rule (full) |
|---|---|---|---|
| Any degradation (0.83) | 0.96 [0.96, 0.97] | 0.85 [0.84, 0.86] | 0.88 (`source_unigram_overlap` ≤ 0.97) |
| Omission (0.49) | 0.87 [0.84, 0.90] | 0.74 [0.72, 0.78] | 0.78 (`sentence_count` ≤ 2) |
| Contradiction (0.46) | 0.73 [0.62, 0.83] | 0.67 [0.60, 0.74] | 0.65 (`novel_number_ratio` ≥ 0.25) |
| Irrelevant insertion (0.50) | 0.995 [0.99, 1.00] | 0.75 [0.71, 0.80] | 0.92 (`novel_content_word_ratio`) |
| Repetition (0.50) | 1.00 | 0.54 [0.53, 0.55] | 0.99 (`repeated_sentence_count` ≥ 1) |
| Truncation (0.50) | 0.99 | 0.94 [0.91, 0.97] | 0.92 (no terminal punctuation) |

- **Mechanical transformations are easiest.** Repetition, insertion and truncation are near-perfectly detected with full features, but almost entirely through the features that mirror them.
- **Contradiction is hardest.** It is also the only category where removing the mirroring features changes AP by a non-significant amount (0.06, CI includes 0).
- **The primary detector depends almost entirely on mirroring features.** With full features: AP 0.96, but it flags 48% of originals at the validation-chosen threshold (the 0.90 precision target is barely above the 0.83 prevalence). With conservative features: AP 0.85 against 0.83 prevalence, ROC-AUC 0.52, which is close to chance.
- **Combining signals helps over single signals** with full features: LR beats the single-feature rule by +0.08 AP on the primary task, with a CI that excludes 0.

None of this shows that the signals detect real quality failures or hallucinations.

## RAGTruth pipeline (Milestone 7A)

RAGTruth (Niu et al., ACL 2024) contains 17,790 LLM responses generated in a RAG setting for 2,965 inputs: 989 QA (MS MARCO), 943 news summarisation (628 CNN/DM, 315 recent news) and 1,033 data-to-text (Yelp). Six models (GPT-3.5/GPT-4, Llama-2 7B/13B/70B chat, Mistral-7B-Instruct) each answered every input once. Annotators marked hallucinated **character spans** in each response. This milestone covers data only: there is no RAG application, observability signal or detector yet.

### Commands

```bash
python -m src.data.ragtruth.pipeline download     # network: pinned official files only (idempotent)
python -m src.data.ragtruth.pipeline verify       # re-hash raw files (no network)
python -m src.data.ragtruth.pipeline preprocess   # verify -> convert -> processed files + report run
```

### Source and reproducibility

- **Repository:** [ParticleMedia/RAGTruth](https://github.com/ParticleMedia/RAGTruth), MIT licence. Pinned to release tag **v1.1**, commit `a7e058e0`. The dataset files there are identical to `main@c103204` (same git blob SHA-1s, checked 2026-12-14).
- **Files:**
  - `dataset/response.jsonl`: 21,458,735 B, SHA-256 `e4c2e4ac…`.
  - `dataset/source_info.jsonl`: 15,117,971 B, SHA-256 `0dffc26e…`.
  - `LICENSE` and `README.md`.
  - The ACL Anthology paper PDF (CC BY 4.0) in `data/raw/ragtruth/docs/`, kept for interpretation.
- **Hash checks:** every file is checked against the pinned git blob SHA-1, the SHA-256 and the size in `configs/experiment_config.yaml` before it is written. Preprocessing refuses to run if a raw file differs from those values or from `DOWNLOAD_MANIFEST.json`.
- **Citation:** Niu, C., Wu, Y., Zhu, J., Xu, S., Shum, K., Zhong, R., Song, J., & Zhang, T. (2024). *RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models.* ACL 2024, pp. 10862–10878. doi:10.18653/v1/2024.acl-long.585 (preprint arXiv:2401.00396).
- **Usage:** research use with citation. The inputs come from MS MARCO, the Yelp Open Dataset (academic or non-commercial terms) and CNN/DM, and their own terms apply to that content.

### Annotation semantics

- **Hallucination:** RAGTruth calls content a hallucination when it conflicts with, or is not supported by, the **provided context** (passages, article or business JSON). It is not judged against world truth.
- **Span-level labels:** four categorical types, copied unchanged:
  - Evident Conflict (5,324 spans).
  - Subtle Conflict (201).
  - Evident Baseless Info (6,237).
  - Subtle Baseless Info (2,527).
- **Span flags:**
  - `implicit_true` (1,928): possibly true but absent from the context. Still a hallucination under RAGTruth's strict definition.
  - `due_to_null` (1,642): the model read a JSON `null` as "no".
  - `meta`: a free-text annotator comment; it is not a label.
- **Response-level label:** RAGTruth has no response-level field. `derived_hallucination` is positive if the response has at least one annotated span and negative if its `labels` list is empty. Every response was double-annotated, and the official evaluation code uses the same rule (`is_halu = len(labels) > 0`).
  - A missing `labels` field is never read as negative; the line is excluded with a reason.
  - An unknown label type makes the label undetermined (`null`).
  - A variant, `derived_hallucination_excluding_implicit_true`, applies the laxer definition the paper allows.
- **`quality`:** this field (`good` 17,617, `incorrect_refusal` 144, `truncated` 29) is a **separate** response-quality judgement. It is preserved and never folded into the hallucination label. The official baseline keeps only `good` responses; this is recorded as `derived_official_baseline_eligible`.
- **Not used as features:** annotations, derived labels, `quality` and integrity flags are ground truth or diagnostics. They must never be used as runtime detector features.

### Offsets

- **Convention:** `start` and `end` are **zero-based, end-exclusive Unicode code-point offsets into `response`**, so that `response[start:end] == text`. This was verified on all 14,289 spans.
- **Ruled out:** byte offsets would break 670 spans, and inclusive-end or one-based readings fail.
- **Tokenisation:** none; the offsets are character positions.
- **Spans are never repaired or deduplicated.** The data contains:
  - 115 responses with overlapping spans (61 nested pairs, 5 partial, 64 with identical offsets).
  - 53 responses with exact duplicate spans. These mostly differ only in `implicit_true`, which looks like a v1.1 update artefact.
  - 93 spans whose comment header disagrees with `label_type`; this is a diagnostic only.

### Splits

- **Official splits:** `train` (2,515 sources, 15,090 responses) and `test` (450 sources = 150 per task, 2,700 responses), assigned per source. This matches the paper.
- **No validation split** is released and none is created here.
- **Cross-split checks:**
  - No question, passages, article, business, prompt or `source_info` is duplicated across splits.
  - 3 cross-split pairs of CNN/DM articles share more than 50% of their 8-gram shingles. They are related reports on the same story, not duplicates, and they are reported, not removed.
  - The only identical response text that spans splits is the refusal string requested by the QA prompt (235 responses).

### Outputs

| Location | Contents |
|---|---|
| `data/raw/ragtruth/` | `response.jsonl`, `source_info.jsonl`, `docs/` (LICENSE, README, paper), `DOWNLOAD_MANIFEST.json`. Never modified. |
| `data/processed/ragtruth/` | `ragtruth_sources.jsonl` (task-specific source records), `ragtruth_responses.jsonl` (verbatim response + `original_labels` + per-span checks + `derived_*`), `ragtruth_spans.csv` (one row per span), `ragtruth_exclusions.jsonl`, `preprocessing_manifest.json`. Deterministic; the pipeline refuses to overwrite different content. |
| `results/dataset_reports/ragtruth/<run_id>/` | Inspection, statistics, annotation mapping, span and split integrity, exclusion and official-statistics reports, `validation.json`, `processing_manifest.json` (input and output hashes), one heatmap, `README.md`. |

The run reproduces every number in the official README tables, both per task and per model. It excluded 0 lines, found 0 invalid spans, and passed all 13 validation checks.

## RAGTruth runtime observability signals (Milestone 7B)

This milestone computes **runtime-quality signals** for every RAGTruth response. Each signal uses only what a RAG application sees when it answers: the task, the prompt, the question, the retrieved passages or source data, and the generated response. It does not include a detector, a new RAG application or any LLM/API call.

### Commands

```bash
python -m src.observability.ragtruth.run            # verify 7A files -> signals -> analysis -> audit
python -m pytest tests/test_ragtruth_observability.py
```

The run refuses to start in three cases:
- the raw files do not match their pinned hashes;
- any processed file differs from the `output_files_sha256` in its 7A `preprocessing_manifest.json`;
- the counts differ from that manifest.

### Runtime inputs (`RuntimeInput`, the only object the extractor receives)

| task | question | context_text | structured_data |
|---|---|---|---|
| QA | `source_info.question` | the three MS MARCO passages | none |
| Summary | none | the news article | none |
| Data2txt | none | the Yelp JSON flattened to text (keys split on camel case, string/number values; JSON `true`/`false`/`null` give no words) | deep copy of the Yelp JSON |

The prompt and the response text are always included. The annotated response record is never passed to the extractor. That record holds the labels, spans, offsets, `implicit_true`, `due_to_null`, `meta`, `quality` and the `derived_*` fields.

### Signals (prefix `rq_`; 59 columns)

**Common (34 columns, all tasks).** Groups A–D below. Every task gets the same 34 columns.

- **A, structure:**
  - characters, words, sentences, paragraphs, list items;
  - mean, max and standard deviation of sentence length;
  - mean word length;
  - empty, and near-empty (≤ 3 words).
- **B, repetition:**
  - repeated sentences and their ratio;
  - duplicate trigram ratio;
  - repeated content-word ratio;
  - longest repeated phrase.
- **C, linguistic:**
  - punctuation density, uppercase ratio;
  - numeric token count and ratio;
  - unusual punctuation runs, unbalanced brackets;
  - ends with terminal punctuation;
  - Flesch reading ease, Flesch–Kincaid grade, ARI (null below 5 words).
- **D, context:**
  - context word count;
  - unigram and bigram overlap with the context;
  - novel content-word, bigram and number ratios;
  - context content coverage;
  - response/context length ratio.

**QA (8 columns):**
- question length;
- response/question length ratio;
- question-term overlap with the response;
- question terms found in the passages;
- exact prompt-fallback refusal (`Unable to answer based on given passages`);
- refusal-phrase heuristic (fixed regex list, recorded in `feature_metadata.json`);
- passage citations (`passage 2`);
- best single-passage content overlap.

**Summary (4 columns):**
- requested word limit, parsed from the prompt's "within N words";
- length/limit ratio;
- whether the limit is exceeded;
- content-word overlap with the article's first 3 sentences.

No reference summary or ROUGE is used.

**Data2txt (13 columns):**
- source field count, null-field count and null-field ratio;
- review count;
- whether hours are given;
- whether the name and city are mentioned;
- category mention ratio;
- mention ratio of known attributes;
- mentions of attributes that are JSON `null` in the source;
- novel-number count and ratio (hours also accept 12-hour forms);
- day-name mentions.

JSON nulls in the *source* are observed. The `due_to_null` annotation is not used.

Every definition, null rule, interpretation and caveat is in `feature_metadata.json`.

### Feature separation and allowlists

There are five categories: `runtime_quality` (the only one computed), `runtime_operational`, `offline_evaluation`, `annotation_metadata` and `identifier_or_split_metadata`.

The allowlist for task *T* is `common + T`. The table stores all 59 columns. Columns for other tasks are **null (not applicable), never zero**.

The following are provenance only and never features: `response_id`, `source_id`, `task_type`, `source_corpus`, `model`, `temperature`, `split` and the text hashes. `temperature` partly identifies the model, because GPT runs are always 0.7.

### Leakage and integrity controls (`integrity_audit.json`)

- **Feature columns:** they equal the allowlist, and every name passes the QASPER and RAGTruth forbidden-name patterns.
- **Extractor structure:**
  - `extract_signals(inp)` accepts only a `RuntimeInput`;
  - an AST check confirms the signal modules import nothing outside an allowlist;
  - no signal module reads an annotation field by name.
- **Adversarial check:** every annotation field is changed (labels flipped, spans added or removed, `quality` randomised, `derived_*` changed). The table is then rebuilt and must be identical. It is identical for all 17,790 rows.
- **Other checks:**
  - all responses are present exactly once;
  - official splits are unchanged;
  - response and context hashes match;
  - a deterministic recompute matches;
  - identical runtime inputs give identical features;
  - null handling is correct;
  - no `op_*` column exists;
  - raw and processed files are byte-identical before and after the run.

### Operational telemetry

RAGTruth has no latency, token counts, retries, request status or cost. `features.OPERATIONAL_INTERFACE` documents the `op_*` fields such data would need, but nothing is computed or simulated. Preprocessing time is not inference latency. An operational or hybrid RAGTruth experiment needs new, real inference runs.

### Output: `results/observability/ragtruth/<run_id>/`

| file | contents |
|---|---|
| `runtime_quality_signals.csv` | provenance columns plus the 59 features |
| `feature_metadata.json` | feature definitions, null rules, interpretations and caveats |
| `feature_allowlists.json` | the common and per-task allowlists |
| `summary_statistics.json` | per-task statistics, missing values and constant features |
| `distribution_by_split.csv`, `distribution_by_task.csv`, `distribution_by_model.csv` | distributions |
| `correlation_analysis.csv` | train-only Spearman correlations, plus the task/model identification η² |
| `offline_label_diagnostics.csv` | train-only label diagnostic, not feature selection |
| `integrity_audit.json` | all audit checks |
| `report.md` | the run report |
| `manifest.json` | input and output SHA-256 hashes |

### Real run (`ragtruth_obs_20261214T173344Z_d04dca`)

**Scale.** 17,790 responses (train 15,090 / test 2,700). There are 42 QA, 38 Summary and 47 Data2txt features. The audit passed. Raw, processed, QASPER and SummEval files are unchanged (845 file hashes compared).

**Missing values.** The no-context rows: none. `novel_number_ratio` is null when a response contains no number (QA 32%, Summary 25%, Data2txt 11%). The sentence-length standard deviation is null for single-sentence answers (QA 7%).

**Constant features.**
- `is_empty`: in every task (there are no empty responses).
- Summary: near-empty, repeated sentences and unbalanced brackets.
- Data2txt: `d2t_review_count`, because every Yelp source has exactly 3 reviews.

**Redundancy** (|Spearman| ≥ 0.9, train):
- characters and words;
- the three readability scores;
- each overlap measure and its novelty complement;
- each count and its ratio;
- in Summary, context length with the word limit.

**Task and model identification** (rank η² ≥ 0.25, train):
- Context-overlap and length-ratio features largely identify the **task** (η² up to 0.53).
- Within each task, paragraph count (η² 0.50–0.62) and length features identify the **model**.

These features may partly learn the generator or the task rather than reliability.

**Offline diagnostic** (train only, AUC versus `derived_hallucination`; not used for any selection):
- QA: response length 0.72 and novel content-word ratio 0.70.
- Summary: novel content-word ratio 0.66.
- Data2txt: novel content-word ratio 0.71.

These are associations, not detection results.

**QA refusals.** The exact-fallback refusal matched 209 train responses: 106 annotated `incorrect_refusal` and 103 `good`. The broader phrase heuristic matched 1,010, of which 892 are `good`. Refusal therefore does not mean an incorrect refusal.

### Limitations

- **Lexical proxies only.** Overlap does not establish support. Paraphrases and synonyms count as novel, and copied text can still contradict the source.
- **English-only tokenisation.** Readability formulas are unreliable for short answers and lists.
- **Data2txt flattening.** Flattening the Yelp JSON loses structure. Attribute-name matching is heuristic: "take out" matches "takeout", but values such as `"u'free'"` are not interpreted.
- **Input-only features.** Context length and question terms in context are the same for all 6 responses to a source. They describe the input, not the response.
- **Model-identifying features.** Length and formatting features partly identify the model. Any detector must be evaluated with this in mind, for example per model or with grouped splits.
- **No operational signals.** See above.

## RAGTruth comparative hallucination detection (Milestone 7C)

**Question.** How well do the runtime-quality signals from 7B identify responses that RAGTruth annotators marked as hallucinated? Each task (QA, Summary, Data2txt) is a separate experiment.

**Scope.** This is quality-only detection. RAGTruth has no operational telemetry, so there is no operational-only or hybrid detector here. The milestone contributes evidence to RQ1, RQ3 and RQ4. No LLM or API call is made.

### Commands

```bash
python -m src.detection.ragtruth.run                # settings: ragtruth_detection in the config
python -m src.detection.ragtruth.run --n-boot 200   # faster confidence intervals
python -m pytest tests/test_ragtruth_detection.py
```

### Inputs

- **7B run:** named in `ragtruth_detection.observability_run_dir`. Its manifest is re-hashed and its audit must have passed.
- **7A processed files:** must be byte-identical to the 7B run's inputs.
- **Raw files:** must match their pinned hashes.
- **Feature matrix:** the 7B table only.
- **Targets:** come from the 7A responses, are kept in a separate frame, and never enter the feature matrix.

### Targets

| target | positive when | negative when |
|---|---|---|
| **strict** (primary) | at least 1 annotated span, `implicit_true` included | the `labels` list is empty |
| **excluding implicit_true** (sensitivity) | at least 1 span not marked `implicit_true` | no spans, or only `implicit_true` spans |

- Unknown or missing label information makes a record **ineligible, never negative**. The label is recomputed with the 7A rule and must equal the stored value.
- `quality` is never a feature and is never merged into the target. A separate sensitivity experiment refits everything on the `quality == good` responses only.

### Split

- **Official test:** the 450 official test sources (150 per task) are untouched.
- **Validation:** 20% of the official-train **source groups**. A group is all sources with an identical context. The draw is seeded and stratified by task and source corpus.
- **Result:** train/validation/test sources are QA 671/168/150, Summary 635/158/150 and Data2txt 706/177/150. All six responses of a source are in one split.
- **Duplicates:** no identical response+context pair crosses a split. The only repeated response text that crosses splits is the generic "Unable to answer based on given passages." (235 QA responses).

### Feature families (subsets of the 7B allowlist of that task only)

- `common`;
- `task_specific`;
- `full` (common + task-specific);
- `full_minus_model_identifying` (removes the features 7B flagged as identifying the generator);
- `full_minus_task_identifying`;
- `full_minus_input_only` (removes source-level features, which are identical for all six responses).

Constant features are reported and dropped by the logistic regression. Missing values are median-imputed with a missing indicator, never set to zero.

### Methods

These reuse the 6E detectors, with a RAGTruth feature validator.

- **Baselines:** majority (AP = prevalence) and random.
- **Single-feature rule:** the feature and its direction are chosen on train; the cut-off on validation. The top 5 train features are also reported as individual baselines.
- **`hallucination_rules`:** a transparent count of a-priori rules, such as novel numbers, unusually novel content or low bigram overlap. Quantile cut-offs come from unlabelled train values.
- **L2 logistic regression:** C and class weight are chosen by validation AP.

**Thresholds** are chosen on validation only, at two operating points:
- the configured precision target of 0.90 (fallback: maximum precision);
- the validation-F1 threshold.

At QA and Summary prevalence, the 0.90 target is met only at about 1% recall, which is why both are reported.

**Statistics:**
- AP is the primary metric, always read against the test prevalence; ROC-AUC is secondary.
- Confidence intervals are 95% source-level bootstrap intervals with 1,000 resamples.
- Paired AP differences are computed on the same test responses.

### Audit (`integrity_audit.json`)

- the feature matrix contains only allowlisted columns and equals the verified 7B table, so a label copied into a feature column is caught;
- the task allowlists are respected;
- labels are recomputed with the 7A rule;
- source groups and official test sources are intact, and the split reproduces from its seed;
- imputer and scaler are fitted on train;
- all thresholds come from validation;
- test rows are scored without labels;
- permuting every annotation column among the test rows changes no decision, threshold or test score;
- the run reproduces exactly;
- the 7B features are rebuilt from adversarially changed annotations and stay identical;
- all records are accounted for;
- there are no operational features;
- raw, processed and 7B files are unchanged.

### Real run (`ragtruth_detect_20261214T192735Z_7e65ff`; input 7B run `ragtruth_obs_20261214T173344Z_d04dca`)

The audit passed (16/16 checks; all source files unchanged).

**Test results** (900 responses / 150 sources per task, strict label):

| task | prevalence | LR full AP [95% CI] | ROC-AUC | best single feature AP | rules AP | P / R / F1 at validation-F1 threshold |
|---|---|---|---|---|---|---|
| QA | 0.178 | 0.541 [0.438, 0.633] | 0.825 | 0.378 (`char_count`) | 0.301 | 0.380 / 0.775 / 0.510 |
| Summary | 0.227 | 0.410 [0.356, 0.478] | 0.710 | 0.377 (`context_unigram_overlap`) | 0.273 | 0.304 / 0.873 / 0.451 |
| Data2txt | 0.643 | 0.857 [0.826, 0.886] | 0.788 | 0.763 (`novel_content_word_ratio`) | 0.711 | 0.733 / 0.926 / 0.818 |

**Main findings:**
- **Above prevalence.** Every task is clearly above its prevalence: the paired AP lift is +0.36, +0.18 and +0.21.
- **Logistic regression versus simpler baselines.** It beats the hallucination rules everywhere, and the single-feature rule on QA and Data2txt. On Summary it is not significantly better than the single-feature rule.
- **Feature families.**
  - The common features carry almost all the signal: full and common do not differ significantly.
  - Task-specific features alone are weaker.
  - Removing task-identifying features hurts QA and Summary.
  - Removing input-only features changes nothing.
- **Sensitivities.** Excluding implicit_true spans and restricting to `quality == good` leave AP essentially unchanged relative to prevalence.
- **Generator confounding** is the main caveat. Hallucination rates differ strongly by generator: in train they range from 5% (GPT-4) to 54% (Llama-2-7B) on QA.
  - A diagnostic score that uses only the generator's train rate (it needs the model ID, so it is not a detector) reaches AP 0.294 (QA), 0.467 (Summary) and 0.864 (Data2txt).
  - On **Summary and Data2txt the pooled detector does not beat this generator-identity shortcut**: the paired difference is −0.058 [−0.125, 0.012] and −0.007 [−0.032, 0.019].
  - Within generators the signal is weaker. The mean within-generator ROC-AUC is 0.78 (QA), 0.65 (Summary) and 0.62 (Data2txt), and the mean AP lift over each generator's prevalence is +0.25, +0.09 and +0.07.
  - Removing the model-identifying features costs little: −0.019 (QA, not significant), −0.004 (Summary) and −0.031 (Data2txt).
- **Exploratory leave-one-model-out.** AP on a held-out generator is close to the in-distribution AP on the same rows (mean difference within ±0.005). This covers only these six generators from two families, so it does not show generalisation to unseen LLMs.

**Interpretation.** The signals detect hallucination in QA beyond what generator identity explains. In Summary and Data2txt much of the pooled performance is consistent with recognising generators that hallucinate more. That is a useful operational property, but not evidence of response-level detection.

### Limitations

- **Lexical proxies only.** Overlap does not prove support.
- **What the labels mean.** RAGTruth labels mean "unsupported by or conflicting with the supplied context", not objective truth. They also inherit annotation ambiguity, such as `implicit_true` and span boundaries.
- **Small, dependent test set.** There are 150 test sources per task, with dependent responses, so intervals are wide and per-generator results are noisy.
- **Prevalence shift.** The official test prevalence is lower than train for QA and Summary.
- **Historical data.** No operational telemetry exists, so nothing here supports a claim about operational or hybrid observability.

## Operational telemetry and hybrid experiment preparation (Milestone 7D)

**Design only. No LLM call, real or paid, was made.** This milestone prepares a future experiment. That experiment will generate *new* responses for RAGTruth inputs, record real operational telemetry, collect independent human annotations, and compare quality-only, operational-only and hybrid detectors. All of the documentation is in `results/experiment_design/hybrid/`, starting from its README.

### Commands

```bash
python -m src.experiments.hybrid.design_docs   # schemas, allowlists, pilot template -> results/experiment_design/hybrid/
python -m src.experiments.hybrid.run_mock      # SIMULATED validation run (MockProvider only) -> .../mock_validation/<run_id>/
pytest tests/test_hybrid_experiment.py
```

### Components (`src/experiments/hybrid/`)

| Module | Purpose |
|---|---|
| `telemetry.py` | `OperationalTelemetry` (`hybrid-telemetry-v1`). Every field is `measured`, `provider_reported`, `derived` or `unavailable`; an unavailable field is null and has a documented reason. `data_origin` is `real` or `simulated`, and the two origins cannot be mixed. Cost is set only for real data with provider-reported usage and a cited price list. |
| `instrumentation.py` | `InstrumentedProvider` and `instrumented_call` wrap any provider and reuse `call_with_retries` unchanged. They give monotonic per-attempt timing, retries and failures from the attempt log, the original error kind and HTTP status, response ids, and a deterministic `request_id`. The response passes through unchanged. |
| `experiment_spec.py` | `PilotSpec`. Task inputs are the original RAGTruth prompt, sent verbatim. Sampling draws from official-train sources only, grouped by identical context and seeded; it partitions into train/validation/test. `check_execution_gate` refuses real runs unless explicitly configured and approved. |
| `annotation_schema.py` | Human-only annotations of new responses with three categories: unsupported, contradicts_context and potentially_true_unsupported. Response flags are incorrect_refusal and truncated. Also includes adjudication, Cohen's κ and target derivation. |
| `features.py` | Three families: `quality_only` (the 7B `rq_*` extractor, unchanged), `operational_only` (11 `op_*`) and `hybrid`. Each has an allowlist and a forbidden-name audit. The builders cannot receive annotations, and simulated data is refused. |
| `integrity.py` | Checks: single origin, simulated marking, no invented usage or cost, a credential scan, an AST check that feature code ignores annotations, matrix columns, and file-tree hashes. |
| `run_mock.py` | 15 mock scenarios with a deterministic fake clock. The runner refuses non-mock providers. |

### Safeguards

- **No default paid path.** In `configs/experiment_config.yaml: hybrid_experiment.pilot`, `provider`, `model` and `pricing` are null and `gate.approved` is false. No real-run entry point exists.
- **Credentials.** Only the name of the key variable is configured.
- **Mock outputs** carry `data_origin: simulated`, a `_mock_` run id and a `SIMULATED_DATA.txt` notice.

### Mock validation (`hybrid_mock_20261214T195328Z_e426f6`, SIMULATED)

15/15 scenarios passed, and so did 5/5 integrity checks. Two runs give the same digest. These are software checks, not observations.

## Real-inference pilot runner (Milestone 7E)

**Implemented and tested. Not executed against the API.** No request was sent and nothing was spent. The full report is `results/experiment_design/hybrid/milestone_7e_pilot_runner_report.md`.

### Model and pilot

- **Model:** OpenAI `gpt-6.2-sol` via the Responses API. It is one model and serves only as metadata.
- **Price:** USD 2.00 / 10.00 per 1M input/output tokens. Source: https://developers.openai.com/api/docs/pricing, retrieved 2026-12-14. The page states no effective date.
- **Generation settings:** `temperature` and `top_p` are not documented for the model, so they are not sent. `max_output_tokens` is 4096, because this limit includes reasoning tokens.
- **Pilot:** 60 official-train sources each for QA, Summary and Data2txt, one response per source, 180 requests in total.
  - Seed 42; identical-context groups; train/validation/test 36/12/12 per task.
  - The prompt is the original RAGTruth prompt, sent verbatim, with no system prompt.

### Commands

```bash
python -m src.experiments.hybrid.pilot_runner dry-run          # default; no API call
python -m src.experiments.hybrid.pilot_runner execute --mock   # simulated run -> results/experiments/hybrid/mock/
python -m src.experiments.hybrid.pilot_runner audit <run_dir>
# real run, ONLY after explicit approval and gate configuration (see the report):
python -m src.experiments.hybrid.pilot_runner execute --confirm-real-run [--resume <run_dir>]
```

### Safeguards

- **Disabled by default.** The gate is closed, and there is no request limit or USD ceiling until the user sets them.
- **What a real run needs:** the 7D gate (approval, limits, acknowledgement phrase), the `OPENAI_API_KEY` variable present, complete pricing for this model, and the `--confirm-real-run` flag.
- **Budget pre-flight.** Before each request the runner computes a worst-case attempt cost: prompt bytes count as an upper bound on input tokens, and the output is assumed to be the full `max_output_tokens`. Retries are cut down so that neither the budget nor the attempt limit can be crossed. Usage is reconciled from provider-reported counts afterwards.
- **Stops:** on a fatal error (authentication, quota, unknown model, and similar) and after 3 consecutive failures.
- **Resume** never re-sends completed or in-flight requests.
- **Secrets:** error messages are not stored, and every run is scanned for credentials.

### Dry run and mock run

| Run | Result |
|---|---|
| Dry run `hybrid_dryrun_pilot_20261214T202842Z_099beb` | 180 planned requests. Cost upper bound USD 8.34 for first attempts, USD 33.38 if every request used all 4 attempts. All plan checks passed. |
| Mock run `hybrid_mock_pilot_20261214T202936Z_099beb` | SIMULATED. 180/180 requests, 18/18 audit checks passed. |

### Stage 1: three-request live smoke test

**Purpose.** Before spending up to the full pilot budget, the smoke test sends exactly three real requests, one per task, through the same code path. This checks the API key, model access, the request body, the telemetry, usage and cost reconciliation, and the audit, with very little money at risk.

**Sources.**
- The runner builds the full pilot plan first (same seed, same context grouping, official-train sources only).
- From each task's pilot `train` partition it keeps the item with the smallest `sha256("<selection_seed>|smoke_test|<task>|<source_id>")`.
- Only source ids are used. No label, span, historical response or score is read.
- `selection_seed` is 42. The seed, the method and the hash of the full pilot manifest are recorded in `source_manifest.json`.
- Current selection: QA `12202` (MARCO), Summary `15718` (CNN/DM), Data2txt `14768` (Yelp).

**Model.** Identical to the pilot: `gpt-6.2-sol` via the Responses API, `store=False`, `max_output_tokens` 4096, no temperature or top_p, and the original RAGTruth prompt sent verbatim.

**Limits.** These come from `hybrid_experiment.smoke_test.gate`, which is separate from `pilot.gate`.
- **Sources:** exactly 3 distinct sources, one per task. The runner refuses any other plan and also caps distinct sources inside the request loop.
- **API attempts:** at most 12, retries included.
- **Spending:** at most USD 1.00, a hard ceiling rather than a target.
- **Ceilings in code:** 12 attempts and USD 1.00. The config may lower them but never raise them.
- **Separate approval phrase:** `I approve a paid smoke test of exactly 3 sources with at most 12 requests and 1.0 USD`. An approval written for the full pilot cannot open the smoke gate, and the reverse is also true.
- **Worst case (dry run):** USD 0.132 if all three succeed on the first attempt; USD 0.545 if all 12 attempts are used.

```bash
python -m src.experiments.hybrid.pilot_runner smoke-dry-run                      # no API call
python -m src.experiments.hybrid.pilot_runner smoke-execute --mock               # simulated -> smoke_test/mock/
python -m src.experiments.hybrid.pilot_runner audit <smoke_run_dir>
# live, ONLY after explicit approval (API key in .env, smoke_test.gate.approved: true, exact phrase):
python -m src.experiments.hybrid.pilot_runner smoke-execute --confirm-real-run [--resume <smoke_run_dir>]
```

Results go to `results/experiments/hybrid/smoke_test/{dry_run,mock,real}/hybrid_smoke_<kind>_<stamp>_<hash>/`. The smoke-test and full-pilot folders can never be resumed into each other. The smoke responses are kept apart from the pilot data and stay unlabelled until independent human annotation.

**Check before the full 180-request pilot:**
1. Status `complete`, 3/3 succeeded, and all audit checks OK.
2. Each response has `finish_reason` `stop`/`completed`, not `max_output_tokens`. If any answer was cut off, revisit `max_output_tokens` before the pilot.
3. Provider-reported tokens are present and `reconciled_cost` is plausible against the invoice or usage dashboard.
4. The reasoning-token share of output tokens, which drives the cost bound for the full pilot.
5. Latencies are within `timeout_seconds`.
6. `resolved_model` matches the configured model.
7. No credentials appear in any output file.

| Run | Result |
|---|---|
| Smoke dry run `hybrid_smoke_dryrun_20261214T210811Z_37df1e` | 3 planned sources, one per task, all checks passed, 0 API calls |
| Smoke mock run `hybrid_smoke_mock_20261214T210819Z_37df1e` | SIMULATED. 3/3 requests, 19/19 audit checks passed |
| **Live** smoke run `hybrid_smoke_real_20261215T203344Z_37df1e` (approved 2026-12-15) | REAL. 0/3 succeeded: all 12 attempts were rejected with HTTP 429. **Confirmed cause (OpenAI Analytics): prepaid credit balance exhausted** ("The organization has no prepaid API credits remaining."). The runner at the time misrecorded this as retryable `rate_limit`, so it made 12 attempts instead of 1; fixed in 7G. USD 0.52856 worst-case reservation, nothing expected to be billed. Audit 19/19 at run time, 20/20 with the ledger check. Records unchanged; see [incident note](results/experiment_design/hybrid/incident_2026-12-15_smoke_test_429_credit_exhaustion.md). |

#### Cumulative smoke-test ledger and error diagnostics

- **Limits are cumulative.** The 12 attempts and USD 1.00 apply across *all* real smoke runs, so a new run folder never resets them.
  - They are tracked in `results/experiments/hybrid/smoke_test/real_budget_ledger.jsonl`. This is an append-only, hash-chained log; each entry is written to disk (`fsync`) before the next step.
  - An exclusive file lock is held for the whole run, so two real runs cannot overlap.
  - Each request round is reserved (attempts allowed × worst-case cost of one attempt) **before** the network call and settled afterwards.
  - Provider-reported (usage-derived) cost and worst-case reservations are reported separately. `billing_confirmed_cost` is always null, because the runner has no billing data.
- **Current state:** 12/12 attempts used (all from the run above), USD 0.52856 reserved, 0 attempts remaining. Any new real smoke run is refused before a network client is created.
- **Fail closed.** The runner refuses before any network client exists if:
  - the ledger is missing, unparsable, cut off mid-line, edited or re-ordered;
  - a real smoke folder is not in the ledger;
  - a request round in a folder has no reservation;
  - a settlement disagrees with the folder's telemetry;
  - reserved evidence is missing.

  Mock and dry runs never touch the ledger; the dry run shows its status.
- **Commands:** `smoke-ledger-init` (one-time; accounts every existing real smoke folder and is never re-initialised) and `smoke-ledger-status` (read only).
- **Error diagnostics.** Each failed attempt now stores an allowlisted, pattern-checked record:
  - HTTP status, OpenAI `error.code` and `error.type`;
  - `Retry-After`;
  - the six `x-ratelimit-{limit,remaining,reset}-{requests,tokens}` headers;
  - the OpenAI request id (`req_…`).

  Raw messages, authorization headers and other headers are never stored. Values that fail their pattern are dropped and listed under `malformed`.
- **429 classification (revised in 7G).** OpenAI uses HTTP 429 for both temporary rate limits and billing stops. Every 429 goes through a documented decision order (`classify_429` in `src/llm/openai_provider.py`):
  - **Fatal, one attempt, the run stops** (`insufficient_quota`): credit exhaustion ("no prepaid API credits remaining"), insufficient quota, billing hard limit and other billing/account codes.
  - **Retryable, honouring `Retry-After`:** genuine rate limits, recognised by `rate_limit_exceeded`, by type `requests`/`tokens`, by a rate-limit phrase in the message, or by rate-limit headers.
  - **Conservative default:** a 429 with **no** billing or rate-limit evidence (missing or unknown code, malformed or empty body, no headers) is `unclassified_429` and also fatal.
  - The error code takes precedence over the message, because OpenAI's genuine rate-limit messages also link the billing page.
  - The diagnostics add `error_category` and `classification_basis`. The message itself is never stored.

### Full-pilot cumulative budget (Milestone 7F)

The full pilot now uses the same cumulative ledger as the smoke test (`cumulative_ledger.py`, pilot scope), stored at `results/experiments/hybrid/real_budget_ledger.jsonl`.

**Limits (cumulative across all real pilot runs):**
- **Code ceilings:** 180 unique sources, 720 API attempts (retries included), USD 40.00 worst case. The gate's `max_requests` and `max_cost` can lower them but never raise them; both are still unset.
- **What counts as an attempt:** every retry, every failed request, and every in-flight (uncertain) round. In-flight rounds count at their full allowance.

**Accounting** keeps three amounts apart:
1. confirmed usage cost (from provider-reported usage);
2. outstanding reservations;
3. the worst-case total.

Missing usage is never treated as zero.

**Duplicate sources:**
- A source is never sent by two real runs. A new run skips sources other runs own.
- The documented recovery for failed or uncertain sources is resuming their original run with `--retry-failed` / `--retry-uncertain`.

**Fresh approval:**
- The acknowledgement names the current ledger head: `I approve a paid pilot run of at most {n} requests and {cost} USD from ledger state {head16}`.
- It goes stale after any recorded pilot activity, so each session needs a new phrase from `dry-run`.

**Fail closed.** The runner refuses before any network client exists if:
- the ledger is missing, corrupt, edited or locked;
- a folder is unknown, or its requests, telemetry or responses are altered or missing.

The audit reports the same problems (`cumulative_pilot_ledger_reconciles`).

**Commands:**

```bash
python -m src.experiments.hybrid.pilot_runner pilot-ledger-status   # read only
python -m src.experiments.hybrid.pilot_runner dry-run               # prints the fresh acknowledgement
```

Backup and restoration (ledger and folders together; verify the head after restoring) are described in [milestone_7f_pilot_cumulative_ledger_report.md](results/experiment_design/hybrid/milestone_7f_pilot_cumulative_ledger_report.md).

### Execution order and `Retry-After` (Milestone 7I)

**Task-balanced execution order.** The plan (which 180 sources, their partitions and context groups) is unchanged; only the order in which they are *sent* changed.
- **Rule `pilot-execution-order-v1`:** within each task, items are sorted by `sha256("<seed>|pilot-execution-order-v1|<task>|<source_id>|<slot>")`, then the tasks are interleaved round-robin (Data2txt, QA, Summary).
  - Any prefix of the order differs by at most one request per task, so a run that stops early (budget, fatal error, interruption) stays balanced across tasks.
  - The order uses only the seed and item identities: no labels, annotations, responses or outcomes.
- **Recorded and audited:** a pilot run's `source_manifest.json` holds the unchanged plan plus `execution_order` (rule, seed, ordered keys, sha256).
  - Resume refuses an order that is not reproduced from the plan.
  - The audit adds `execution_order_reproduced_and_followed` (the order is reproduced, and requests were first sent in that order).
  - Skipping, resuming and retrying are still decided per request id, so the order can never cause a duplicate.
- **Unchanged:** runs created before 7I (no recorded order) keep their plan order and are audited exactly as before. Smoke-test runs keep plan order and their manifest format. The spec hash stays `099beb`.

**`Retry-After`.**
- **Accepted forms:** `retry-after-ms`, `retry-after` in seconds, and `retry-after` as an HTTP-date (a past date means "now").
  - Negative, signed, NaN or infinite values, exponent notation, text and other date formats are malformed. They are reported in the diagnostics and ignored, and the bounded exponential back-off applies.
- **Never early:** a valid wait up to `retry.max_backoff_seconds` (60 s) is waited in full; jitter only lengthens it.
- **Too long:** if the provider asks for more than 60 s, the request is **not** retried early. It is recorded as a failed request (`retry_after_wait_exceeded_seconds` in `failures.jsonl`), and the run stops.
  - Resume later with `--resume RUN_DIR --retry-failed`.
- **Final attempt:** a hint on the last allowed attempt is not dropped. A permitted wait is waited in full before the next request (`retry_after_pending_seconds`); a long one stops the run as above.
- **Recorded deadline:** every unwaited hint is stored as `retry_not_before_utc` in `failures.jsonl`. A new or resumed session of the same kind and mode refuses to start before the latest such time (`RetryAfterPending`, nothing sent or recorded in a ledger). An unreadable value fails closed.
- **Unchanged:**
  - the attempt limit (`1 + max_retries`);
  - the ledger counts exactly the attempts made;
  - billing, quota, credit-exhaustion and unclassified 429s are still fatal after one attempt.

Details: [milestone_7i_execution_order_retry_after_report.md](results/experiment_design/hybrid/milestone_7i_execution_order_retry_after_report.md).

### One-request validation (Milestone 7K)

Exactly **one** real request, to check billing, model access and the Responses API integration before the pilot. It is separate from the pilot and the smoke test: its own gate (`hybrid_experiment.validation.gate`), approval phrase, ledger (`results/experiments/hybrid/validation/real_budget_ledger.jsonl`) and results folder (`results/experiments/hybrid/validation/`).

- **Source:** QA `15384`, fixed. At plan time it is checked to be official-train and outside the 180-source pilot's sources **and** context groups. Its response is never pilot data.
- **Hard ceilings in code:** 1 source, **1 attempt ever** (across all runs), USD 0.10. The config can lower the cost but never raise anything. Worst-case reservation: about USD 0.045 (`validation-dry-run` prints the exact value).
- **No second attempt, whatever happens:**
  - No retries: a retryable 429 or 5xx, a timeout, credit exhaustion and an unclassified 429 each end after one call.
  - The attempt is reserved in the ledger before the call. A success, a failure and an interrupted request all consume it.
  - `--resume`, `--retry-failed` and `--retry-uncertain` are refused, and the CLI does not offer them.
  - The ledger is never re-initialised. A further attempt needs an approved code change.
- **Recorded:** provider-reported tokens, resolved model, response id, finish reason, HTTP status, latency and the cost from reported usage. Missing usage stays `null`, and the worst case then stays charged.

```bash
python -m src.experiments.hybrid.pilot_runner validation-dry-run          # no API calls, no ledger needed
python -m src.experiments.hybrid.pilot_runner validation-ledger-init      # once; only after approval
python -m src.experiments.hybrid.pilot_runner validation-ledger-status    # read only
# after setting the gate (approved: true, max_requests: 1, max_cost: 0.10, currency: USD,
# acknowledgement: "I approve exactly one paid validation request of at most 0.10 USD"):
python -m src.experiments.hybrid.pilot_runner validation-execute --confirm-real-run
```

Details: [milestone_7k_one_request_validation_report.md](results/experiment_design/hybrid/milestone_7k_one_request_validation_report.md).

### AI-assisted annotation (Milestone 7M, protocol `m7m-protocol-v2`)

`src/experiments/hybrid/annotation_assist.py` prepares and enforces annotation of the 180 real pilot responses. It makes no API call.

1. **Claude drafts proposals for all 180 items.** They are stored **sealed**, as `AIAnnotationProposal` with `is_ground_truth: false`. This type can never be read as a human annotation.
2. **The primary human annotates all 180 items blind.** Each saved record is **locked** by hash and never replaced.
3. **A second human annotates a seeded random 54 items (18 per task).** This person sees neither the AI proposals nor the primary labels.
4. **Human agreement** is computed from the two locked human sets only, before any adjudication.
5. **An item's AI proposal is revealed only after its primary record is locked.** AI-versus-human comparisons, agreement and adjudicated labels each live in their own folder; the original human records never change.

- **Input:** the run's verified `annotation_export.jsonl` (read only). Annotators see an anonymised `ann_…` id, the original prompt, the context and the response.
- **Batches:** 9 × 20, 6–7 per task (`m7m-batch-v1`). Output folder: `results/annotation/<run_id>/`.

```bash
python -m src.experiments.hybrid.annotation_assist dry-run --run-dir results/experiments/hybrid/real/hybrid_real_pilot_20261215T234144Z_61163c
```

Design: [milestone_7m_annotation_assistant_design.md](results/experiment_design/hybrid/milestone_7m_annotation_assistant_design.md), revised by [milestone_7m_design_revision_report.md](results/experiment_design/hybrid/milestone_7m_design_revision_report.md), which supersedes it where they differ. Instructions for the AI annotator: [ai_proposal_instructions.md](results/experiment_design/hybrid/ai_proposal_instructions.md).

## Baseline QA experiment (QASPER)

A question-answering application over full QASPER papers that records operational, quality-related and context signals for every request. It produces the answers and observability data for later failure-detection experiments. **It does not evaluate answers, inject faults or detect failures.**

### Flow per question

1. Load the processed question and its paper (`data/processed/qasper/<pilot|full>/`).
2. Build the paper context: title, abstract, sections, paragraphs, then figure/table captions, in source order.
3. Build the prompt: the required system instruction, the paper, the question, and a JSON output format.
4. Call the configured provider, retrying transient errors.
5. Parse the response (`answer`, `evidence`, `answerable`), keeping the raw response verbatim.
6. Compute signals and append one record to `qa_records.jsonl` (flushed and fsynced).

### Commands

```bash
source .venv/bin/activate
pip install -r requirements.txt   # includes openai (only used with --provider openai)

# Prerequisite: processed QASPER files (see the QASPER pipeline section)
python -m src.data.qasper_pipeline preprocess --pilot

# Mock run (no API key, no cost; output goes to results/experiments/qasper/mock/)
python -m src.experiments.run_qa --dataset qasper --split validation --pilot --provider mock

# Options
python -m src.experiments.run_qa --split validation --pilot --provider mock --num-questions 10
python -m src.experiments.run_qa --split validation --pilot --provider mock --question-id <question_id>
python -m src.experiments.run_qa --split test --full --provider mock --max-context-tokens 8000 --seed 7

# Resume an interrupted run (skips recorded questions; failed ones stay failed)
python -m src.experiments.run_qa --resume <run_id>
# ... or also retry the failed ones (old failed records are archived, not deleted)
python -m src.experiments.run_qa --resume <run_id> --retry-failed
```

### Running a real experiment with OpenAI

1. Create `.env` from the template and set `OPENAI_API_KEY` (it is git-ignored and never logged):
   ```bash
   cp .env.example .env    # then edit OPENAI_API_KEY=...
   ```
2. Choose the model id: set `model.model_name` in `configs/experiment_config.yaml`, or pass `--model <model-id>`. No model is hardcoded.
3. Optional, for cost estimates: under `model.pricing`, set `applies_to_model` (the same model id), `input_per_1k_tokens`, `output_per_1k_tokens` and `source` (the official pricing page and retrieval date). Without all four, `estimated_cost` stays `null`.
4. Start small, then scale up:
   ```bash
   python -m src.experiments.run_qa --split validation --pilot --provider openai --model <model-id> --num-questions 5
   python -m src.experiments.run_qa --split validation --pilot --provider openai --model <model-id> --yes   # 78 questions
   ```
   Runs with more than `qa_experiment.execution.confirm_paid_run_above` (25) requests refuse to start without `--yes`.
5. Results go to `results/experiments/qasper/baseline/<run_id>/`.

Notes on the parameters:
- `temperature: 0.0` and `max_output_tokens: 512` come from `model.*`. A parameter set to `null` is not sent, because some models reject `temperature`/`top_p`.
- The OpenAI Responses API is used with `store=False`.
- Even at temperature 0, outputs are not guaranteed to be identical across calls. The provider-reported resolved model version is recorded in `provider_metadata.resolved_model`.

### Output (one folder per run; never overwritten)

| File | Content |
|---|---|
| `run_metadata.json` | `ExperimentMetadata`: run ID, seed, split, model config, prompt version + template hash + system instruction, context settings, retry policy, pricing (and whether it applied), input files + SHA-256, **selected question IDs**, provider/SDK versions, Python/platform, git commit, full config snapshot |
| `qa_records.jsonl` | One `QAExperimentRecord` per question (see below) |
| `summary.json` | Status counts and descriptive statistics of the signals (latency, tokens, cost, format validity, answerability claims, evidence, truncation). **Not an accuracy evaluation.** |
| `failed_attempts.jsonl` | Failed records replaced by `--retry-failed` (only if used) |
| `qa_records.partial_line.txt` | An incomplete last line from a crash, removed on resume (only if it happened) |

Real-provider runs go to `results/experiments/qasper/baseline/`, mock runs to `results/experiments/qasper/mock/`, and every record carries `is_mock`. Mock and real results are never mixed. `results/experiments/` is git-ignored.

Each record contains:
- **Identifiers:** `experiment_id`, `paper_id`, `question_id`, `split`, `question`.
- **References:** `reference_annotations`, i.e. all original QASPER annotations, unchanged.
- **Generated output:** `generated_answer`, `supporting_evidence`, `raw_model_response`.
- **Run details:** `provider`, `model_name`, `is_mock`, `prompt_version`, `timestamp`.
- **Signals:** `operational_signals`, `quality_signals`, `context_signals`.
- **Status:** `execution_status`, plus `provider_metadata` (response ID, resolved model, finish reason).

### Signals

| Group | Signals | Notes |
|---|---|---|
| Operational (`ObservabilityRecord`) | `latency_ms` (final attempt), `total_latency_ms` (incl. retries/waits), `attempts`, `input_tokens`, `output_tokens`, `total_tokens`, `token_usage_source`, `estimated_cost`, `pricing_source`, `request_success`, `application_status`, `error_type`, `error_message`, `model_name`, `provider`, `timestamp` | Tokens come only from provider usage metadata (`token_usage_source: "provider"`); otherwise `null`. Cost only with configured, sourced prices for that exact model; otherwise `null`. |
| Quality-related (`QAQualitySignals`) | `response_format_valid`, `answer_present`, `answer_length` (chars), `answer_length_words`, `evidence_present`, `evidence_count`, `evidence_length`, `answerability_claim` (`answerable` / `not_answerable` / `unknown`), `evidence_in_context_ratio`, `format_issues` | Describe the response only. They are **not correctness labels**: evidence can be present and the answer still wrong. `evidence_in_context_ratio` is the share of quoted evidence found verbatim (whitespace-normalised) in the supplied context. It is a signal, not a hallucination detector. |
| Context (`QAContextSignals`) | `context_length` (chars), `context_estimated_tokens` + `token_estimate_method`, `max_context_tokens`, `number_of_sections`/`total_sections`, `number_of_paragraphs`/`total_paragraphs`, figure captions included/total, `context_truncated`, `truncation_strategy`, `full_text_available`, `prompt_sha256`, `paper_id`, `question_id` | Token numbers here are local **estimates** (chars/4), labelled as such. |

`execution_status` takes one of four values:
- `success`: the response was received and its format is valid.
- `invalid_output`: a response was received but couldn't be parsed or is incomplete. The raw text is kept, and no answer is invented.
- `error`: the request failed.
- `timeout`: the request timed out.

### Errors, retries and interruptions

- **Transient errors** (rate limit, timeout, connection, 5xx) are retried with exponential back-off and jitter (`max_retries: 3`, 2 s → 60 s). A `Retry-After` header is honoured and never shortened; since 7I a requested wait above the 60 s maximum is not retried early (the request is recorded as failed). The SDK's own retries are disabled, so all attempts are recorded.
- **Non-retryable request errors** (e.g. bad request, context too long) are recorded as `error`, and the run continues. After 5 consecutive failures the run stops.
- **Set-up errors** (missing/invalid key, no quota, unknown model, permission) stop the run immediately without writing a record. They describe the configuration, not the application.
- **A missing API key** is a set-up error. The mock provider is **never** substituted.
- **Ctrl-C or a crash** loses at most the question in progress. `summary.json` is refreshed on exit. Resume with `--resume <run_id>`, which continues with the stored question list and checks that the provider, model and prompt templates are unchanged.

### Context management and its limitations

Truncation strategy `head_paragraphs`:
- Title and abstract are always kept.
- Whole paragraphs are added in source order until the budget (`qa_experiment.context.max_context_tokens`, default 16,000 **estimated** tokens = 64,000 characters) is reached. Everything after that, including figure captions, is left out.
- A visible marker in the prompt says how many paragraphs and captions were omitted, and `context_truncated` is set.
- The dataset itself is never modified.

At the default budget this affects about 2% of papers: train 19/888 papers (53 questions), validation 5/281 (15), test 6/416 (14). No pilot paper is affected.

Limitations:
- Evidence late in long papers is lost when truncation happens.
- chars/4 is only a rough token estimate (the true count comes from the provider after the call).
- There is no retrieval: the model sees the whole (possibly truncated) paper, which is the baseline condition.

### Research-integrity notes

- Generation records never contain evaluation results. Answers are scored afterwards by `src.evaluation.run_evaluation` (see below), and the results are stored separately.
- Missing measurements stay `null`, and nothing is estimated without being labelled.
- The mock provider returns fixed `[MOCK]` placeholders: 65% well-formed, 20% "not available", 15% malformed, chosen deterministically from a prompt hash. It reports no token usage. Its results show only that the pipeline works, and must not be reported as model results.
- The system does **not** detect hallucinations or failures yet.
- Prompt templates are in `src/experiments/qasper_prompt.py`. Change `PROMPT_VERSION` whenever they change; resume refuses runs whose templates changed.

## QASPER answer and evidence evaluation

This step compares the generated answers of a QA run with **all** QASPER reference annotations, after generation. Generation records are read-only, and the results go to separate files with an `evaluated_at` time. Evaluation metrics were never available to the model when it answered.

### Commands

```bash
source .venv/bin/activate

# Latest mock run on validation (pipeline test only, NOT model performance)
python -m src.evaluation.run_evaluation --dataset qasper --experiment mock --split validation

# A real-model run (results/experiments/qasper/baseline/<run_id>)
python -m src.evaluation.run_evaluation --dataset qasper --experiment baseline --run-id <run_id>

# Options
#   --answer-type extractive|abstractive|yes_no|unanswerable|mixed   (annotators agree on this type)
#   --text-evidence-only     ignore figure/table evidence (official evaluator option)
#   --overwrite              replace an existing evaluation of the same run (otherwise refused)
```

- Pilot vs full and the split come from the run being evaluated: its metadata records which processed papers file it used.
- That file's SHA-256 is checked, and evaluation stops if the data has changed since generation.
- `--experiment mock` and `--experiment baseline` read different folders, and the run's `is_mock` flag must match, so mock and real results never mix.

### Output: `results/evaluations/qasper/<mock|baseline>/<run_id>/`

| File | Content |
|---|---|
| `evaluation_records.jsonl` | One `QAEvaluationRecord` per question: verbatim generated answer/evidence, the scored string, headline signals, **per-annotation scores**, evidence details, notes |
| `evaluation_summary.json` | Counts, per-question / per-type / per-annotation metrics, yes/no, unanswerable, annotator disagreement, evidence, official cross-check |
| `evaluation_report.md` | Human-readable report (with a MOCK banner for mock runs) |
| `answer_type_breakdown.csv` | Three labelled per-type views (below) |
| `evidence_evaluation_summary.json` | Evidence statistics only |
| `evaluation_results_long.jsonl` | Existing `EvaluationResult` schema, one metric per row (for later joins with observability signals) |
| `evaluation_metadata.json` | Source run, input hashes, settings, evaluator version, official evaluator source + hash |

With `--answer-type`, the files go to an `answer_type_<type>/` subfolder.

### Scoring: what is official and what is adapted

The official evaluator ([allenai/qasper-led-baseline `scripts/evaluator.py`](https://github.com/allenai/qasper-led-baseline/blob/main/scripts/evaluator.py), Apache-2.0) is vendored **verbatim** in `src/evaluation/qasper_official.py`. Its function bodies were checked to be byte-identical to the source.

| Item | Source |
|---|---|
| Reference strings and types (`"Unanswerable"`, spans joined with `", "`, free-form answer, `"Yes"`/`"No"`) | official `get_answers_and_evidence` |
| Normalisation (lower-case, no punctuation or articles, collapsed whitespace) | official `normalize_answer` (SQuAD v1.1) |
| Token F1; max over references; tie → first annotation | official `token_f1_score` / `evaluate` |
| Evidence F1 (set F1 over strings; both empty = 1.0); max over references | official `paragraph_f1_score` / `evaluate` |
| Missing prediction = 0 | official `evaluate` (reported as the "official-style" aggregate) |
| **Exact Match** | addition: SQuAD convention with the official normalisation; max over references |
| **Token precision / recall** | addition: the intermediate values of the official F1, taken from the **best-F1 reference** |
| **"Not answerable" claim → `"Unanswerable"`** | adaptation: the prompt asks the model to say the information is not available. An explicit `answerable: false` is scored as the official string. The original text is kept, and `prediction_mapping` records the mapping. |
| **Yes/no polarity agreement** | addition: first normalised token "yes"/"no" vs yes/no references. Token F1 alone penalises "Yes, because …" and rewards irrelevant text containing "no". |
| **Evidence quotes → paragraphs** | adaptation: the model quotes passages, while gold evidence consists of whole paragraphs or `FLOAT SELECTED: <caption>`. Quotes are mapped to the paragraph or caption containing them, then scored with the official function (details below). |
| **Whitespace-normalised evidence strings** | adaptation: some gold strings differ from the paper paragraph only in whitespace (77 in validation). With raw strings, even a correct paragraph scores 0. |

`summary.official_evaluator` runs the vendored `evaluate()` on the same gold and predictions, and checks that the per-question scores reproduce it (`consistent_with_per_question_scores`).

**Scorer verification (not a model result).** I used the first annotator's own answer and evidence as an oracle "prediction" for every question. Answer F1 and Exact Match came out at 1.0 on all 5,049 questions, and evidence F1 at 1.0 on validation, 0.9997 on train and 0.9996 on test. The 5 questions below 1 have gold evidence that is listed twice (the official recall counts duplicates) or that is a paragraph fragment.

### Multiple references and aggregation levels

| Level | Definition | Caveat |
|---|---|---|
| Per question, best reference | Max F1 over annotations (official). EM = max; P/R from the best-F1 reference. | **Overestimates** agreement when annotators disagree: the closest annotator is chosen after seeing the prediction. |
| Per question, mean over references | Mean F1 over all annotations of a question | Conservative counterpart |
| Per annotation | Every (question, annotation) pair, grouped by that annotation's type | Questions with more annotations weigh more |
| Official-style | Official `evaluate()`: skipped questions count as 0 | Mixes generation failures into answer quality |

There are three type views:
- **`question_answer_type`**: the type all annotators agree on, or `mixed`. This grouping doesn't depend on the prediction.
- **`best_reference_type`**: the official grouping, which depends on the prediction.
- **`per_annotation`**: grouped by each annotation's own type.

Annotator disagreement is reported per question (`annotator_disagreement`, `unanswerable_disagreement`, and the human-human `reference_pairwise_f1_mean`).

**Skipped questions are never scored as wrong** in the per-question means. They are counted by reason:
- `skipped_no_response`: the request failed.
- `skipped_invalid_response`: there was no answer and no "not answerable" claim.
- `skipped_no_reference`: the question has no annotation with answer content.

A format-valid response with an empty answer **is** scored (as 0). Means are always reported with their `n`, and a mean is `null` (not 0) when nothing could be averaged.

### Evidence evaluation and its limitations

**Locating each model quote** (whitespace-normalised, case-sensitive substring search; checked in this order):
1. `paragraph_exact`: the quote equals a full paragraph.
2. `section_heading`: the quote equals a section name.
3. `paragraph_fragment`: the quote is part of a paragraph and is mapped to that paragraph.
4. `figure_table`: the quote is (part of) a caption and is mapped to `FLOAT SELECTED: <caption>`.
5. `not_found_in_paper`: none of the above; the raw quote is kept.

**Classifying each gold evidence string:** `paragraph`, `fragment`, `section_heading`, `figure_table` or `not_found`.

**Per-question status** (precedence in this order):
1. `paper_text_unavailable`
2. `reference_evidence_unavailable`
3. `no_predicted_evidence`
4. `exact_match`: a mapped prediction equals a gold string.
5. `partial_match`: a prediction is in the same paragraph as a gold item, or the quote (at least 20 characters) is inside the gold string.
6. `no_match`

**`evidence_coverage`** is the share of a reference's gold items matched exactly or partially (max over references with evidence).

**Reliability.** `reliable: false` means the gold evidence contains a heading, a fragment or a string not in the paper, an answerable reference has no evidence, or the paper text is missing. Paragraph-level exact F1 is systematically distorted for these questions, so the summary reports `evidence_f1_all_evaluated` next to `evidence_f1_reliable_only`. The distortion is reported, not corrected.

Limitations:
- **A quote "not found in the paper" is a string-level fact, not proof of fabricated evidence.** Small edits by the model (quote characters, LaTeX placeholders such as `INLINEFORM0`, ellipses) also cause it.
- A quote spanning two paragraphs is not located.
- **The official evidence F1 rewards an empty prediction** against empty gold evidence (1.0). That covers unanswerable questions and answerable annotations without evidence.
- **Duplicate gold strings** lower the achievable recall (official formula).
- Partial matching is a heuristic, so it is reported as a count and as coverage rather than mixed into F1.
- **Token F1 and EM measure lexical overlap with human answers.** They do not measure factual correctness, and they do not detect hallucination.

## Controlled failure injection (QASPER)

`src/faults/` creates controlled experiment cases with known ground-truth failure labels and runs them through the **unchanged** QA application and evaluator. Each case gets its label from the injection process. The label never comes from whether the model's answer turned out good or bad. **Nothing here detects failures.** Detection (logistic regression, hybrid signals) is a later step.

### Failure taxonomy (`src.schemas.FailureType`)

| Label | Category | Scenario / method | Stage | Status |
|---|---|---|---|---|
| `none` | none | unmodified original case | none | ✅ |
| `retrieval_failure` | semantic | **A** `irrelevant_context_injection` | pre-generation (context) | ✅ |
| `evidence_failure` | semantic | **B** `evidence_removal` | pre-generation (context) | ✅ |
| `generation_failure` | semantic | **C** `unsupported_claim_insertion` | post-generation (copy of the answer) | ✅ |
| `summary_degradation` | semantic | **D** interface only (`summary_faults.py`) | post-generation | ⏳ SummEval pending |
| `latency_anomaly` | operational | `simulated_provider_delay` | provider call | ✅ mock only |
| `execution_error` | operational | `simulated_provider_error` (server error / timeout) | provider call | ✅ mock only |
| `token_anomaly` | operational | label only | provider call | ❌ not simulated (see limitations) |

Each case has exactly one label. Semantic failures and operational anomalies are never combined. `none` means *no injected failure*; it does not mean the answer is correct, and naturally occurring errors are possible in every case.

### Commands

```bash
# Mock provider: no API key, no cost. Output: results/experiments/qasper/fault_injection/mock/<run_id>/
python -m src.faults.run_faults --split validation --pilot --num-questions 12 --provider mock

# Options
#   --scenarios irrelevant_context,evidence_removal,unsupported_claim,latency_anomaly,execution_error
#   --seed N                fault seed (default: fault_injection.seed, else random_seed)
#   --question-id ID        explicit questions (repeatable)
#   --max-context-tokens N
pytest tests/test_fault_injection.py
```

All settings live in `fault_injection` in `configs/experiment_config.yaml`. They include the target and source paragraphs for A, figure and fragment handling for B, the claim position for C, the delay and error kinds, and `max_cases` per scenario. Operational anomalies are refused with a real provider. A real provider is otherwise possible, but only with the same paid-run confirmation as `run_qa`.

### How each scenario works

**A. Irrelevant context injection** (`retrieval_failure`). Works on a deep copy of the paper. Each paragraph that holds the question's annotated evidence (`target: evidence_paragraphs`) is replaced in place by a paragraph from another paper of the **same split** (`source: other_paper`). The replacement is drawn with the case's seed.
- Alternatives: `target: random_fraction` replaces a seeded share of all body paragraphs, and `source: same_paper_other_sections` takes non-evidence paragraphs from other sections of the same paper.
- Title and abstract are unchanged, because the context builder always includes them.
- Recorded:
  - every replaced position, with the original and injected paragraph
  - the donor paper, split, section and index
  - the number of paragraphs replaced
  - the settings

**B. Evidence removal** (`evidence_failure`). Removes, from a copy of the paper, every paragraph that holds annotated evidence (the union over annotators). For figure or table evidence it removes the matching caption. Recorded: every removed paragraph and caption, with its position and text.

Evidence is located with the evaluator's own classes (`classify_gold`). A question is **excluded** (written to `excluded_cases.jsonl` with the reason, and never labelled) when any of these hold:
- the paper has no full text
- no annotation has evidence (this includes unanswerable questions)
- any evidence string is a section heading or is not found in the paper
- a fragment matches several paragraphs
- a caption is not found or is ambiguous

The same rule applies to A in `evidence_paragraphs` mode. Missing evidence is therefore never counted as "evidence removed".

**C. Unsupported claim insertion** (`generation_failure`). Inserts one templated claim into a **copy** of the original case's answer, at the end by default. The claim uses deliberately fictional benchmark, baseline and hardware names and numbers.
- The claim is redrawn if any of its anchor strings occurs anywhere in the paper.
- The copy is a `QAExperimentRecord` with `response_origin = synthetic_post_generation_modification`, stored in `modified_responses.jsonl`. `raw_model_response` stays the model's real output, and the original record is unchanged.
- Only responses that are valid, claim the question is answerable and contain an answer are eligible; others are excluded with the reason.
- No new model call is made, so its operational signals are those of the original call (`measured_on: original_generation_call`).

**Operational anomalies.** `OperationalFaultProvider` wraps the mock provider and passes the prompt through unchanged.
- **`latency_anomaly`:** a real wall-clock delay (default 1.5 s) before the call. The unchanged pipeline then *measures* the latency; no number is edited.
- **`execution_error`:** a simulated `ProviderError` (`server_error` or `timeout`, with the message prefixed `[SIMULATED]`). The inner provider is never contacted, and the pipeline's normal retries and back-off apply. By default every attempt fails.

### Data integrity and no leakage

- The QASPER files are only read. Their SHA-256 is checked before and after every run (`input_files_unchanged`). Injectors only work on deep copies, and the tests check that the source objects are unchanged.
- Every variant keeps its source question's split, question ID, paper ID, question and annotations, and points to its original through `original_case_id`.
- Donor paragraphs come only from papers of the same split.
- `split_integrity.json` checks:
  - case split and run split match
  - questions and papers belong to the split and are absent from the other splits
  - donors come from the same split
  - case IDs are unique
  - variants are traceable to their original
  - there is one original per question and one label per case
- Seeds are deterministic: `sha256(base_seed|question_id|failure_type)` per case. Case IDs are `<question_id>::<failure_type>::s<seed>`. Rerunning with the same seed gives identical cases.

### Output: `results/experiments/qasper/fault_injection/<mock|real>/<run_id>/`

| File | Content |
|---|---|
| `injection_cases.jsonl` | `InjectionCase`: one record per case, holding the label and injection data only (no measurements). Fields:<br>- IDs: `experiment_case_id`, `original_case_id`, `original_question_id`, `paper_id`, `split`<br>- label: `failure_type`, `failure_category`, `injection_method`, `injection_stage`, `ground_truth_failure_label`, `label_source`<br>- content: `original_context`, `modified_context`, `original_answer`, `modified_answer`, `injected_content`<br>- metadata: `injection_metadata`, `fault` (`FaultInjectionMetadata`), `random_seed` |
| `excluded_cases.jsonl` | Questions a scenario could not be applied to, with the reason |
| `qa_records.jsonl` | `QAExperimentRecord` (existing format) for every case that called the pipeline: originals, A, B and operational cases. Carries `experiment_case_id`, and `operational_signals.fault_id` = case ID for injected cases |
| `modified_responses.jsonl` | Synthetic answer copies (C) |
| `evaluation_records.jsonl` | `QAEvaluationRecord` per case. Every case is scored against the **original** paper and annotations |
| `case_signals.jsonl` / `.csv` | `FaultCaseSignals` per case, in separate blocks:<br>- label<br>- operational: status, error type, latency, attempts, tokens, cost<br>- quality: answer F1/P/R/EM, evidence F1/P/R, coverage, match status, reference-evidence availability<br>- context: length, paragraphs, truncation, gold evidence in context, removed evidence passages, injected irrelevant passages (total and in context) |
| `split_integrity.json`, `injection_summary.json`, `run_metadata.json` | Checks, counts by failure type, exclusions, descriptive means, settings and hashes |

`gold_evidence_items_*` come from the annotations. They describe the controlled setting and **must not be used as detection features**, because they are not available at inference time.

### Example mock run (validation pilot, 12 questions, seed 42)

Run `qasper_faults_mock_20261213T054744Z_085b30` produced 43 cases:

| Label | Cases |
|---|---|
| `none` | 12 |
| `retrieval_failure` | 8 |
| `evidence_failure` | 8 |
| `generation_failure` | 6 |
| `latency_anomaly` | 5 |
| `execution_error` | 4 |

14 questions were excluded:
- A and B: 2 each with heading evidence and 2 each without annotated evidence
- C: 4 where the original claimed "not available" and 2 with an invalid original output

Split integrity passed, and the input files were unchanged.

**These are mock placeholder answers.** The mock's output depends on a hash of the prompt, so differences between original and injected cases in answer content or validity are artefacts of the mock, not model behaviour. The run only shows that the pipeline, labels and signals work.

### Limitations

- **The labels describe the injected condition, not the outcome.** An injected case can still be answered correctly: the model may use the abstract, other paragraphs or prior knowledge. An original case can still be wrong. Evidence removal does not guarantee the question becomes unanswerable.
- A's donor paragraphs come from other NLP papers, so they are "unrelated" only by source, not by a measured topic distance. `same_paper_other_sections` is weaker still.
- C's "unsupported" check is lexical: anchor strings must be absent from the paper. Fictional names make the claim unsupported by construction, but also easier to spot than a realistic hallucination. Inserted claims are templated, not model-generated.
- Exclusion rules are conservative: questions with heading or not-found evidence are dropped. This shifts the eligible population towards questions with clean paragraph evidence.
- `token_anomaly` is **not simulated**. Token counts must come from provider usage metadata, the mock reports none, and counts are never invented.
- Simulated latency and errors exercise the observability path, but they don't reproduce real provider latency distributions or error mixes.
- No resume: a run is short and is restarted from scratch. Each case stores its full context strings, so `injection_cases.jsonl` grows with the number of cases (about 1.6 MB for 43 pilot cases).
- SummEval (D) and RAGTruth are not processed yet.

## Comparative failure detection (QASPER)

`src/detection/` compares three detectors on the controlled cases from `src/faults/`. All three are scored against the same injection labels, which come from the injection process and never from model outputs. They answer RQ3 (hybrid vs individual signal families) and the scenario part of RQ4.

| Detector | Inputs (explicit allowlist in `src/detection/features.py`) |
|---|---|
| **quality_only** | Generation-time response signals only, with no reference comparison:<br>- `q_response_format_valid`, `q_answer_present`<br>- `q_answer_length`, `q_answer_length_words`<br>- `q_evidence_present`, `q_evidence_count`, `q_evidence_length`<br>- `q_claim_{answerable,not_answerable,unknown}`<br>- `q_evidence_in_context_ratio` (quotes vs the *supplied* context, not gold evidence)<br>- `q_format_issue_count` |
| **operational_only** | Provider-call signals:<br>- `o_latency_ms`, `o_total_latency_ms`<br>- `o_attempts` (retry_count = attempts − 1, so it is not a separate feature), `o_failed_attempts`<br>- `o_request_success`, `o_status_*`, `o_error_*`<br>- `o_input/output/total_tokens`, `o_estimated_cost` (only where measured) |
| **hybrid** | The union of both lists |

### Commands

```bash
# 1. Controlled cases on every OFFICIAL split (mock: no API key, no cost; ~1 min per split
#    because simulated errors use the real retry back-off)
python -m src.faults.run_faults --split train      --pilot --provider mock
python -m src.faults.run_faults --split validation --pilot --provider mock
python -m src.faults.run_faults --split test       --pilot --provider mock

# 2. Detection (default: the latest mock fault run of each split; or pin them explicitly)
python -m src.detection.run_detection --kind mock
python -m src.detection.run_detection --kind mock \
    --train-run <fault_run_id> --validation-run <fault_run_id> --test-run <fault_run_id>

# Compare with an earlier detection run (read only; writes comparisons/previous_run_comparison.csv)
python -m src.detection.run_detection --kind mock --compare-with <detection_run_id>

# Tests (no API key needed)
pytest tests/test_detection.py tests/test_threshold_selection.py
```

Settings are in the `detection` section of `configs/experiment_config.yaml`: seed, minimum class sizes, bootstrap size, rule fence `k`, the LR `C` grid and `threshold_selection` (below). `--kind real` uses real-provider fault runs. Mock and real runs are never mixed, and the builder refuses mixed inputs.

### Leakage prevention

- **What is never an input:**
  - labels (`failure_type`, `failure_category`, `is_injected`)
  - injection metadata (`injected_content`, removed or injected passage counts, `response_origin`, `measured_on`)
  - offline evaluation scores (`answer_f1`/P/R/EM, `evidence_f1`, coverage, evaluation and match status, reference-evidence availability)
  - annotation-derived context counts
  - identifiers, including `experiment_case_id`, which contains the failure type
  - `error_message`, which contains `[SIMULATED]`

  These columns are used only as targets, for grouping, auditing and analysis.
- **How it is enforced:**
  - Every column is registered with an availability: `runtime`, `offline_evaluation`, `injection` or `identifier`.
  - `audit_features` raises `LeakageError` for any column that is not a registered runtime feature of the detector's family on its allowlist, or that matches a forbidden name or pattern.
  - The audit runs **inside** every model fit, and `leakage_audit.json` records the result.
- **Context signals** (context length, paragraphs, truncation) are available at runtime. They are neither quality-related nor operational signals as defined for RQ2/RQ3, so no detector uses them.
- **Single-feature separability** on the training set is reported as a diagnostic, not as leakage. For example, an error status legitimately identifies execution errors.

### Tasks, models, splits

- **Task A, `binary`:** injected (1) vs normal (0).
- **Task B, failure families:** `semantic_vs_normal` and `operational_vs_normal`. Each is trained separately and excludes the other family. No multiclass model is forced, because the operational categories are tiny.
- **Per-category analysis** of every detector:
  - recall = share of a category flagged
  - precision and F1 are computed on {normal} ∪ {category}
- **Rules:**
  - Operational: O1 request failed, O2 retried, O3 latency above the fence.
  - Quality: Q1 invalid format, Q2 answerable claim with no answer, Q3 answerable claim with no evidence, Q4 a quote not found in the supplied context, Q5 answer length above the fence.
  - Hybrid uses the union of both sets.
  - Fences are Tukey upper fences, `Q3 + 3·IQR`, computed on **unlabelled** training data (`k` fixed, not tuned).
  - The score is the number of rules that fire. Only the minimum number of fired rules is tuned, on validation, with the same criterion as the LR threshold (candidates 1 … number of rules). The rules themselves are not changed.
- **Logistic regression:** `SimpleImputer(median, add_indicator) → StandardScaler → LogisticRegression(class_weight="balanced")`, fitted on train only.
  - `C` is chosen on validation by average precision (PR-AUC); the threshold on validation by the configured criterion (default: precision target, see below).
  - It is not refitted on validation. Test is scored once.
  - Features never observed in training (tokens and cost with the mock) are dropped and reported, never imputed from nothing.
- **Splits:** official QASPER train, validation and test. Every variant of a question is in its question's split. The builder refuses inputs where a question or paper appears in two splits, a run failed its split-integrity check, or the splits are mislabelled.
- **Regimes:**
  - `common`: the same cases for all three detectors, i.e. those where a response was received. Execution errors therefore drop out.
  - `full`: each detector's own eligible cases. Quality needs a response; operational and hybrid take every case, with missing quality features imputed plus indicators.
- **Metrics:**
  - Precision, recall, F1 and average precision (PR-AUC), with a confusion matrix and n, positive and negative counts.
  - A 95% CI from a bootstrap over original questions (all variants resampled together).
  - Paired, grouped bootstrap CIs for the hybrid-minus-single differences in PR-AUC (primary) and F1 (secondary), on identical test cases. This is done for both regimes; in `full`, quality-only vs hybrid is compared on the cases both detectors can score.
  - Undefined values are `null`. Absent classes get no metrics. Below `min_eval_per_class` (10) a result is marked `adequate: false`, with no interval.
  - Every result is shown next to two baselines: `random_ap` (prevalence) and the F1 of a detector that flags everything.

### Metrics and threshold selection

**PR-AUC is the primary metric.** Average precision measures how well a detector *ranks* failures above normal cases, independent of any threshold. Its reference point is the random-ranking baseline, which equals the failure prevalence. F1 is not a good primary metric here: injected cases are the majority (~70%), so flagging everything already gives F1 ≈ 0.83. Under F1-based selection, operational-only LR did exactly that and flagged 72/72 normal test cases. PR-AUC selects `C` and is the primary metric in every comparison.

**Precision-constrained thresholds** turn the ranking into decisions (`detection.threshold_selection`):

```yaml
threshold_selection:
  method: precision_target     # precision_target | f1 (legacy/secondary)
  target_precision: 0.90       # design choice, not a universal standard
  fallback: max_precision      # used if no threshold reaches the target: max_precision | f1
  rules_method: null           # null = same as method (minimum number of fired rules)
```

- **Selection:** among the candidate thresholds whose **validation** precision is ≥ `target_precision`, pick the one with the highest validation recall. Ties go to higher precision, then the higher threshold. Candidates are the distinct validation scores for LR and the counts 1 … n for rules.
- **Fallback:** if no candidate reaches the target, `max_precision` takes the candidate with the highest validation precision, i.e. as close to the target as the data allow (ties: higher recall). `f1` takes the F1-maximising candidate instead.
- **Degenerate cases:** a candidate that flags no case has undefined precision and is never chosen. If validation lacks a class, or nothing can be flagged, LR uses 0.5 and rules use a minimum of 1. The reason is recorded.
- **What is recorded:** `model_metadata.json → threshold_selection` stores the method, target, threshold, validation precision, recall and F1, `target_achieved` and `fallback_reason`. Fallbacks are also listed in the report.
- **Why 0.90:** it means that, on validation, at most about 1 in 10 flagged cases is a false alarm. This reflects an alerting use case where false alarms are costly. It is a design choice; change it in the config and report it with the results.
- **No test data:** the test split is never used. A test checks that only validation labels reach the selector, and that flipping test labels changes nothing.
- **Class defaults:** `LogRegDetector` and `RuleDetector` keep `f1` as their class default for backward compatibility; the pipeline always passes the configured method.

**F1 stays a secondary metric.** It is reported at the selected threshold, next to the flag-everything F1, to show the precision/recall trade-off. It is never used for selection, and a detector is never called better on F1 alone.

**Reading a comparison.** The report shows ranking performance (AP, random baseline, PR curves) separately from classification performance (precision, recall, F1, threshold, confusion matrix, target achieved). Each hybrid-vs-single comparison gets an `interpretation`. It reads "difference favours X" only when all three hold:
- the 95% interval excludes zero
- the sample is adequate
- X beats the relevant baseline (random ranking for AP, flag-everything for F1)

Otherwise the comparison is marked as not interpretable or as showing no difference. On mock data the interpretation always carries a "MOCK DATA" tag.

### Output: `results/detection/qasper/<mock|real>/<detection_run_id>/`

| Path | Content |
|---|---|
| `run_metadata.json` | input fault runs, settings, strategy, git commit |
| `feature_manifest.json` | registry with availability, allowlists, excluded runtime features, notes |
| `leakage_audit.json` | static and per-model audit, rejected columns, separability diagnostic |
| `dataset_summary.json` | cases by split and failure type; eligible positive/negative counts per task, regime and detector |
| `binary/<regime>/<detector>/<rules\|logreg>/` | `model_metadata.json` (thresholds, C, used and dropped features), `validation_metrics.json`, `test_metrics.json` (CM, CIs, per-category, PR curve), `predictions_{validation,test}.csv`, `errors_test.csv` (FP/FN with feature values), `coefficients.csv` |
| `failure_family/<task>/<regime>/<detector>/<model>/` | same, for Task B |
| `comparisons/` | `comparison_table.{csv,md}` (ranking and classification columns, threshold and target status), `paired_differences.json` (AP and F1, both regimes, interpretation), `previous_run_comparison.csv` (with `--compare-with`), charts (AP vs random baseline, P/R/F1 bars, PR curves, confusion matrices, per-category recall, LR coefficients) |
| `reports/detection_report.md` | full report |

### Mock verification run (pipeline check only)

Fault runs `qasper_faults_mock_20261213T055351Z_768416` (train), `…055457Z_955c3e` (validation) and `…055604Z_79d57a` (test) cover all pilot questions. Detection runs:
- `qasper_detect_mock_20261213T060419Z_85643b`: F1 thresholds, Milestone 5.
- `qasper_detect_mock_20261213T062203Z_53de2e`: precision target 0.90, Milestone 5.1, compared with the previous run.

| split | questions | none | retrieval | evidence | generation | latency | exec. error |
|---|---|---|---|---|---|---|---|
| train | 68 | 68 | 51 | 55 | 50 | 5 | 4 |
| validation | 78 | 78 | 64 | 66 | 48 | 5 | 4 |
| test | 72 | 72 | 61 | 61 | 47 | 5 | 4 |

All 36 models (3 tasks × 2 regimes × 3 detectors × 2 models) were trained, and the leakage audit passed. **The numbers say nothing about LLMs or signal families.** The mock returns fixed placeholder answers chosen by a hash of the prompt, so:
- Answer length trivially exposes the inserted claim.
- Rule Q4 fires for every mock answer, because placeholder quotes are never in the context.
- Mock latency is microseconds, except where a delay was injected.

Method-level findings that carry over to real runs:
1. **The F1 baseline is high.** Injected cases make up about 70% of each split, so flagging everything reaches F1 ≈ 0.83, and random ranking gives AP ≈ 0.71. With F1 thresholds (run `…060419Z_85643b`), operational-only LR flagged 72/72 normal test cases and hybrid LR flagged 65/72.
2. **Precision targets fix that.** With the 0.90 target (run `…062203Z_53de2e`):
   - Binary task: hybrid LR flags 3/72 normal cases, with precision 0.96 and recall 0.40 on test. Every binary-task detector reaches the target on validation.
   - PR-AUC is identical to the previous run, as expected: it doesn't depend on the threshold.
   - F1 falls well below the flag-everything F1. It is a secondary, trade-off metric.
3. **Fallbacks:** the target is unreachable for quality-only detectors on `operational_vs_normal` (best validation precision 0.06), so the `max_precision` fallback was used there and is listed in the report.
4. **Small operational families:** they have only 4–5 cases per split, so every `operational_vs_normal` result is `adequate: false` and descriptive only.

The PR-AUC interpretations read "difference favours hybrid" for several binary and semantic comparisons. They carry the MOCK DATA tag and are **not** evidence for RQ3/RQ4. The mock's placeholder answers make answer length and mock timing artificially informative.

### Limitations and missing features

- **Real runs needed:** all current data come from the mock. Answering RQ3/RQ4 needs real-model fault runs (paid; ask first) on train, validation and test.
- **Token features:** token counts and cost are unavailable with the mock. These features exist but are dropped; `token_anomaly` is not simulated.
- **Signal gaps by construction:**
  - generation_failure cases reuse the original call's operational measurements, so operational signals cannot detect them.
  - Execution errors have no response, so they never appear in the common regime.
- **Quality features are form signals:** there is no semantic check such as claim-vs-context entailment, so retrieval, evidence and claim faults are only reachable indirectly.
- **Class balance:** the class balance is a property of the injection design (one original plus up to five variants per question), not of real traffic. Precision and F1 would differ at realistic failure rates; AP should be read against prevalence.
- **Sample size:** pilot splits have 20 papers each. Results from them must not be presented as generalisation.

### QASPER
Question answering and evidence retrieval

We will measure:
- Answer correctness using answer F1.
- Evidence retrieval using Precision, Recall and F1.
- Whether generated answers are supported by retrieved evidence.


### SummEval
Summary quality

We will measure:
- Summary quality across coherence, consistency, fluency and relevance.
- Factual consistency with the source.
- Agreement between automatic evaluation and human judgements.


### RAGTruth
Hallucination detection

We will measure:
- Hallucination Precision.
- Hallucination Recall.
- Hallucination F1.
- How accurately the system identifies hallucinated tokens, spans or responses.

## Local human annotation app (Milestone 7N)

A local Streamlit app for blind human annotation of the 180 real pilot responses (protocol `m7m-protocol-v2`). It binds to `127.0.0.1` only and makes no network calls. Instructions are in [results/experiment_design/hybrid/annotation_app_README.md](results/experiment_design/hybrid/annotation_app_README.md).

```bash
pip install -r requirements-annotation.txt
python -m src.experiments.hybrid.annotation_app_launch --role primary              # http://127.0.0.1:8501
python -m src.experiments.hybrid.annotation_app_launch --role secondary --port 8502 # second annotator
```
