# Literature synthesis matrix

Only verified facts appear here; see `literature_verification.md`. "Rel." gives the research questions each source bears on.

**Status codes:**
- V: verified.
- V-abs: verified from the abstract only.
- PARTIAL: partly verified; see the caveats in `literature_verification.md`.
- Mixed: different entries in the cell carry different statuses.

## Theme 1: Long-document QA and scientific document understanding

| Source | Problem | Approach | Data | Models | Metrics | Main finding | Limitations | Rel. | Status |
|---|---|---|---|---|---|---|---|---|---|
| Dasigi et al. 2021 | Information-seeking QA over full NLP papers | Dataset plus LED baselines with an evidence scaffold | QASPER (5,049 Q / 1,585 papers) | LED-base / LED-large | Answer-F1 (token), Evidence-F1 (paragraph) | Models trail humans by ≥ 27 Answer-F1 (33.63 vs 60.92) | Pre-LLM models; lexical metric | RQ1, RQ4 | V |
| Liu et al. 2024 | Do LMs use long contexts robustly? | Controlled position experiments | Multi-document QA, key-value retrieval | Several LMs | Accuracy | Performance drops when relevant information sits mid-context | Synthetic positioning | RQ1 | V |

## Theme 2: RAG and long-context approaches

| Source | Problem | Approach | Data | Models | Metrics | Main finding | Limitations | Rel. | Status |
|---|---|---|---|---|---|---|---|---|---|
| Lewis et al. 2020 | Knowledge access for generation | Parametric + non-parametric memory | Open-domain QA etc. | BART + DPR | EM etc. | RAG improves knowledge-intensive tasks | Wikipedia-centric | Background | V |
| Jiang et al. 2024 (LongRAG) | Short retrieval units fragment context | Long retriever + long reader | QASPER (371 cases) and others | GPT-4o (main) | Token F1 | 25.9 F1 on QASPER | Internal inconsistencies; preprint | RQ4 | PARTIAL |
| Luo et al. 2025 (DTCRS) | Costly summary-tree construction | Dynamic tree, recursive summaries | QASPER test, QuALITY, NarrativeQA | GPT-4 (main) | Token F1 | 58.5 on QASPER | Baselines copied from original papers | RQ4 | V |

## Theme 3: Evidence retrieval, selection and grounding

| Source | Problem | Approach | Data | Models | Metrics | Main finding | Limitations | Rel. | Status |
|---|---|---|---|---|---|---|---|---|---|
| Chen et al. 2026 (DISRetrieval) | Chunking ignores discourse structure | RST-based hierarchical retrieval | QASPER, QuALITY, NarrativeQA | Llama-3.1-8B (node enhancement); UnifiedQA-3B / GPT-4.1-mini / DeepSeek-v3 (generation) | Retrieval token F1 / recall; answer F1-Match | Retrieval F1 30.27 (200 words, OpenAI); answer F1 46.31 (GPT-4.1-mini, 400 words) | Retrieval and answer metrics separate; version differences | RQ1 | V |
| Banerjee et al. 2026 | Retrieval rather than reading as the bottleneck | Evidence-based generation; Ans+Evid metric | QASPER-MP, MultiHop-RAG, others | 8 proprietary + 3 open-weight | Ans, Ans+Evid | Answer-only evaluation hides grounding failures | Model names not checked | RQ1, RQ2 | V-abs |
| Zhong et al. 2026 (VecTree-RAG) | Efficiency vs accuracy in retrieval | Vector + tree agentic retrieval | 300 QASPER questions | Not named in the abstract | LLM-judge correctness; evidence-page precision | 0.800 correctness; evidence precision 0.274 | LLM judge; not comparable with F1; preprint | RQ4 | V-abs |
| Zhao 2026 | When extra retrieval is worth its cost | Linear router between retrieval routes | 60 QASPER train articles, 188 Q | Qwen3-4B | Evidence Hit@10; cost | 78.70 % vs 76.92 %; no reliable utility advantage | Model-assisted answer assessment; preprint | RQ2 (cost) | V-abs |

## Theme 4: Hallucination and factual consistency

| Source | Problem | Approach | Data | Models | Metrics | Main finding | Limitations | Rel. | Status |
|---|---|---|---|---|---|---|---|---|---|
| Maynez et al. 2020 | Unfaithful abstractive summaries | Large-scale human evaluation | XSum | Several summarisers | Human judgements; correlation | Hallucination pervasive; entailment correlates better than ROUGE | Pre-LLM | RQ1 | V |
| Ji et al. 2023; Huang et al. | Hallucination taxonomy | Surveys | n/a | n/a | n/a | Intrinsic vs extrinsic; factuality vs faithfulness | Surveys | RQ1 | V-meta |
| Niu et al. 2024 (RAGTruth) | Hallucination in RAG outputs | Span-level human annotation | ≈ 18k responses, 3 tasks, 6 LLMs | GPT-3.5/4, Llama-2, Mistral | Span and response level | Rates differ by task and model | Context-support labels | RQ1, RQ3, RQ4 | V |
| Manakul et al. 2023 (SelfCheckGPT) | Black-box detection | Consistency across sampled responses | WikiBio-based | GPT-3 | AUC-PR, correlation | Sampling consistency flags non-factual sentences | Extra sampling cost | RQ2, RQ3 | V |
| Min et al. 2023 (FActScore) | Long-form factuality | Atomic-fact support | Biographies | InstructGPT, ChatGPT, … | FActScore | ChatGPT 58 %; automated estimator < 2 % error | Needs a knowledge source | RQ1 | V |
| Farquhar et al. 2024 | Confabulation detection | Semantic entropy | QA datasets | Several LLMs | AUROC etc. | Meaning-level uncertainty detects confabulations | Multiple samples needed | RQ2 | V-meta |

## Theme 5: LLM evaluation and quality-related observability

| Source | Problem | Approach | Data | Models | Metrics | Main finding | Limitations | Rel. | Status |
|---|---|---|---|---|---|---|---|---|---|
| Fabbri et al. 2021 (SummEval) | Summarisation metric validity | Re-evaluation with expert and crowd ratings | CNN/DM, 16 systems | Pre-LLM summarisers | Correlation with human ratings | Metric agreement with humans varies by dimension | 2017–2019 systems | RQ1, RQ4 | V |
| Es et al. 2024 (RAGAs) | Reference-free RAG evaluation | LLM-based metrics (faithfulness, relevance) | n/a | LLM judges | n/a | A practical evaluation suite | Judge dependence; not used here | RQ2 | V |
| Ru et al. 2024 (RAGChecker) | Fine-grained RAG diagnosis | Claim-level entailment | 10 domains | 8 RAG systems | Correlation with humans | Better human correlation than baselines | Heavy LLM use; not used here | RQ2 | V-meta |
| Liang et al. 2023 (HELM) | Holistic LM evaluation | Scenarios × metrics, incl. efficiency | 42 scenarios | 30 models | Multi-metric | Trade-offs exposed only with many metrics | Offline benchmark | RQ2 | V-meta |
| Zheng et al. 2023; Shankar et al. 2024 (validators) | LLM-as-judge validity | Agreement studies; mixed-initiative alignment | MT-Bench, Arena; EvalGen | GPT-4 etc. | Agreement | > 80 % agreement but biases; evaluators need validation | n/a | RQ2 | V-meta |

## Theme 6: Operational observability and monitoring

| Source | Problem | Approach | Data | Models | Metrics | Main finding | Limitations | Rel. | Status |
|---|---|---|---|---|---|---|---|---|---|
| Sculley et al. 2015 | Hidden costs of ML systems | Conceptual analysis | n/a | n/a | n/a | Monitoring and testing debt | Pre-LLM | RQ2 | V |
| Shankar et al. 2024 (CSCW) | How engineers operationalise ML | Interview study | 18 MLEs | n/a | Qualitative | Monitoring thresholds are hard to set | Qualitative | RQ2 | V-meta |
| OpenTelemetry GenAI conventions | Standard telemetry for GenAI calls | Spans and metrics (tokens, duration, errors) | n/a | n/a | n/a | Operational fields standardised; status "Development" | No content-quality semantics | RQ1, RQ2 | V |
| Dong et al. 2024 (AgentOps) | Agent observability | Taxonomy from a mapping study | Tools | n/a | n/a | Traces of artefacts across the lifecycle | Preprint; no detection evaluation | RQ2 | V-meta |

## Theme 7: Hybrid observability and the research gap

| Source | Problem | Approach | Data | Models | Metrics | Main finding | Limitations | Rel. | Status |
|---|---|---|---|---|---|---|---|---|---|
| Sisodia 2026 | Layers of AI observability | Structured analysis of 5 works | n/a | n/a | n/a | Integrating model-level confidence with infrastructure anomalies called the main open problem | Non-empirical preprint | RQ2, RQ3 | V-abs |
| Zhao et al. 2026 (MISO) | Online quality monitoring in serving | Internal-state probes | n/a | n/a | Overhead (TPOT) | ≤ 0.4 % median TPOT overhead | Telemetry used for overhead only; white-box; preprint | RQ2 | V-abs |

## Synthesis notes for Chapter 2 (critical comparison)

1. **QASPER results cannot be ranked together.** The workbook's QASPER results use five metric families: token answer F1, evidence F1, retrieval token F1, LLM-judge correctness and Hit@10. Splits also differ (test, 371 cases, 300 questions, train articles). Baselines are sometimes copied from earlier papers.
2. **Nearly all quality-evaluation work is offline and reference-dependent.** It relies on gold answers, gold evidence, a knowledge source or an LLM judge. Runtime detection under deployment constraints is rarer: SelfCheckGPT, semantic entropy and MISO are the exceptions, and they need sampling or model internals.
3. **Operational observability standards carry no content-quality semantics.** OpenTelemetry GenAI conventions standardise tokens, durations and errors but say nothing about content quality. Practitioner guidance mixes both, but peer-reviewed *empirical* evaluation of combined detection was not found in targeted searches; the closest preprints call integration an open problem.
4. **The defensible gap:** a leakage-controlled, multi-task empirical study of which runtime-available quality and operational signals identify which failures, and an implemented design for combining them. **The comparative hybrid evaluation remains open** (RQ3), and the thesis does not claim to close it.
