# Stage 2: literature verification

**Date and method.** Checked on 2026-12-16 against original sources: ACL Anthology pages and PDFs, arXiv abstract pages and PDFs, the NeurIPS Proceedings, publisher DOIs, and the QASPER dataset card.

**Status codes.**

| Code | Meaning |
|---|---|
| V | Verified: bibliographic data and the specific claim used were checked against the original |
| V-meta | Bibliographic data verified; detailed results not re-checked, so the source is cited only for its general contribution |
| PARTIAL | Bibliographic data verified, but a workbook claim could not be confirmed or contradicts the source |
| UNVERIFIED | Do not use as evidence |

## A. Workbook papers

| # | Paper (verified bibliographic data) | Status | Verified facts used | Discrepancies with the workbook |
|---|---|---|---|---|
| 1 | Dasigi, Lo, Beltagy, Cohan, Smith & Gardner (2021). *A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers.* NAACL-HLT 2021, 4599–4610. doi:10.18653/v1/2021.naacl-main.365 | V | 5,049 questions / 1,585 papers. Answer-F1 (test, LED-base with evidence scaffold) **33.63**. Evidence-F1 (test): LED-base **29.85**, LED-large **39.37**. Human lower bound: Answer-F1 60.92, Evidence-F1 71.62 | The workbook (from the HF card) pairs 33.63 answer F1 with 39.37 evidence F1 as one "Longformer baseline". In the paper, **39.37 is LED-large's evidence F1** and LED-base's is 29.85. Use the paper's tables, not the card |
| 2 | Jiang, Ma & Chen (2024). *LongRAG: Enhancing Retrieval-Augmented Generation with Long-context LLMs.* arXiv:2406.15319 (v3, 2024-09-01) | PARTIAL | QASPER answer F1 **25.9** (token-level), 371 QASPER cases; GPT-4o is the main reader | Retriever for QASPER is not specified; the workbook's BGE claim applies to NQ and HotpotQA only. The paper is internally inconsistent: 25.9 vs 26.3 for the best setting, and 22.5 vs 22.6 for the passage baseline. arXiv lists no venue. Cite with these caveats |
| 3 | Luo, Jian, Qiu, Wang & Wu (2025). *DTCRS: Dynamic Tree Construction for Recursive Summarization.* ACL 2025 (Long), 10948–10963. doi:10.18653/v1/2025.acl-long.536 | V | QASPER **test**, token-level F1 (max over references), DTCRS + GPT-4 **58.5** (Table 3). Baselines "reported as stated in their original papers". GPT-4o-mini and DeepSeek-V2-Lite-Chat used in ablations | The workbook's "DTCRS authors" are now identified. Baselines are not re-run, so the comparison is heterogeneous |
| 4 | Chen, Yang, Li, Zhang, Hu & Zhang (2026). *Beyond Chunking: Discourse-Aware Hierarchical Retrieval for Long Document Question Answering* (DISRetrieval). ACL 2026 (Long), 18176–18198. doi:10.18653/v1/2026.acl-long.829 | V (ACL version) | Retrieval token-F1/Recall, 200 words: SBERT 28.13/60.75, OpenAI 30.27/65.33. 400 words: SBERT 21.58/72.61, OpenAI 22.79/75.95. Answer-generation F1-Match, GPT-4.1-mini, 400 words, OpenAI: **46.31** | The workbook's retrieval figures (30.57/65.51; 28.66/61.76; 22.76/76.03) come from the earlier OpenReview version and **do not match the published ACL version**; use the ACL figures. The year cell is corrupted. The workbook's "UnifiedQA-3B, GPT-4.1-mini, DeepSeek-v3" generators are confirmed (Table 1) |
| 5 | Zhong, Shi, Wei, Shen, Zhou & Wu (2026). *VecTree-RAG: …* arXiv:2607.23006 (v1, 2026-07-25) | V (abstract) | 300 QASPER questions; **LLM-judge correctness 0.800**; evidence-page precision 0.274 vs 0.046–0.071 for baselines | Generator and judge models are not named in the abstract. Preprint. **Not comparable** with token F1 |
| 6 | Banerjee, Aijaz, Tabassum, Xie, Nakov & Stoyanov (2026). *The Bottleneck Is Retrieval, Not Reading: …* Findings of EMNLP 2026, 47578–47613 | V (abstract) | Evidence-based generation with line-level citations; joint **Ans+Evid** metric; QASPER-MP (multi-paper adaptation); answer-only evaluation misses grounding failures; 8 proprietary + 3 open-weight LLMs | The specific model names in the workbook (GPT-5.5, Claude Opus 4.6 …) are not in the abstract; check the full paper before naming them. The DOI shown on the Anthology page is `10.18653/2026.findings-emnlp.2222` (no `v1/`), so cite the Anthology URL |
| 7 | Zhao (2026). *When Is Additional Retrieval Worthwhile? …* arXiv:2610.37358 (v2, 2026-11-19) | V (abstract) | 60 QASPER **training-split** articles, 188 questions (169 evidence-evaluable); Qwen3-4B (4-bit); evidence Hit@10 78.70 % (policy) vs 76.92 % (always-keep); paper-cluster bootstrap shows no reliable advantage; answer-quality assessment model-assisted and partial | Consistent with the workbook. Preprint |
| 8 | ScholarStack (2026). arXiv:2609.23735 (v3) | **UNVERIFIED for QASPER** | n/a | The abstract does not mention QASPER or report the workbook's numbers (Ans-F1 0.8056 comes from a search-indexed table). **Do not use** |
| 9 | Jin, Sharma, Rakesh, Dou, Pan, Das & Kumar (2025). *SARA: …* arXiv:2507.05633 (v1) | **UNVERIFIED for QASPER / venue** | n/a | arXiv lists no venue ("ACL 2026" unconfirmed), and the abstract does not name QASPER. **Do not use as QASPER evidence** |

## B. Additional literature verified for themes 4–7, the datasets and method

All entries below are **V** or **V-meta** (bibliographic data verified). Cite only for the general contribution stated.

| Key | Reference | Use |
|---|---|---|
| lewis2020rag | Lewis et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. NeurIPS 33 | RAG definition |
| liu2024lost | Liu, N. F. et al. (2024). Lost in the Middle: How Language Models Use Long Contexts. TACL 12, 157–173. doi:10.1162/tacl_a_00638 | Long-context limitations |
| ji2023survey | Ji et al. (2023). Survey of Hallucination in Natural Language Generation. ACM Computing Surveys 55(12), Article 248. doi:10.1145/3571730 | Hallucination taxonomy (intrinsic / extrinsic) |
| huang2025survey | Huang et al. A Survey on Hallucination in LLMs. ACM TOIS. doi:10.1145/3703155 (online Nov 2024) | Factuality vs faithfulness taxonomy; volume and issue not verified |
| maynez2020faithfulness | Maynez, Narayan, Bohnet & McDonald (2020). ACL 2020, 1906–1919. doi:10.18653/v1/2020.acl-main.173 | Hallucination in summarisation; entailment correlates better than ROUGE |
| manakul2023selfcheckgpt | Manakul, Liusie & Gales (2023). SelfCheckGPT. EMNLP 2023, 9004–9017. doi:10.18653/v1/2023.emnlp-main.557 | Black-box sampling-based detection |
| min2023factscore | Min et al. (2023). FActScore. EMNLP 2023, 12076–12100. doi:10.18653/v1/2023.emnlp-main.741 | Atomic-fact factual precision |
| farquhar2024semantic | Farquhar, Kossen, Kuhn & Gal (2024). Nature 630, 625–630. doi:10.1038/s41586-024-07421-0 | Semantic entropy for confabulations |
| niu2024ragtruth | Niu et al. (2024). RAGTruth. ACL 2024, 10862–10878. doi:10.18653/v1/2024.acl-long.585 | Dataset |
| es2024ragas | Es, James, Espinosa Anke & Schockaert (2024). RAGAs. EACL 2024 Demos, 150–158. doi:10.18653/v1/2024.eacl-demo.16 | Reference-free RAG evaluation (**discussed, not used**) |
| ru2024ragchecker | Ru et al. (2024). RAGChecker. NeurIPS 37 Datasets & Benchmarks | Claim-level RAG diagnosis (**discussed, not used**) |
| liang2023helm | Liang et al. (2023). Holistic Evaluation of Language Models. TMLR | Multi-metric evaluation incl. efficiency |
| zheng2023judge | Zheng et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. NeurIPS 36 D&B | LLM judges and their biases |
| shankar2024validators | Shankar et al. (2024). Who Validates the Validators? UIST '24. doi:10.1145/3654777.3676450 | Evaluator alignment |
| shankar2024operationalizing | Shankar, Garcia, Hellerstein & Parameswaran (2024). PACM HCI 8(CSCW1), Art. 206. doi:10.1145/3653697 | MLOps monitoring practice |
| sculley2015debt | Sculley et al. (2015). Hidden Technical Debt in ML Systems. NeurIPS 28, 2503–2511 | ML systems maintenance and monitoring |
| otel_genai | OpenTelemetry. Semantic conventions for generative AI (status: Development). opentelemetry.io | Operational telemetry standard (tokens, durations, errors) |
| dong2024agentops | Dong, Lu & Zhu (2024). AgentOps: Enabling Observability of LLM Agents. arXiv:2411.05285 | Observability taxonomy for agents (preprint) |
| sisodia2026observability | Sisodia (2026). AI Observability for LLM Systems: A Multi-Layer Analysis … arXiv:2604.26152 | Integration of model-level and infrastructure signals framed as open problem (preprint, non-empirical) |
| zhao2026miso | Zhao, Yu, Xiong, Zhao & Liu (2026). Multi-Signal Internal-State Online Quality Monitoring for LLM Serving. arXiv:2612.03021 | Internal-state probes in serving; telemetry used for overhead only (preprint) |
| fabbri2021summeval, hermann2015cnndm, see2017pointer, grusky2018newsroom, lin2004rouge, pedregosa2011sklearn | Verified in evidence master §16 | Datasets and tools |
| saito2015prc | Saito & Rehmsmeier (2015). PLoS ONE 10(3), e0118432. doi:10.1371/journal.pone.0118432 | AP vs ROC under imbalance |
| kaufman2012leakage | Kaufman, Rosset, Perlich & Stitelman (2012). Leakage in data mining. ACM TKDD. doi:10.1145/2382577.2382579 | Leakage definition |
| field2007bootstrap | Field & Welsh (2007). Bootstrapping clustered data. JRSS-B 69(3), 369–390. doi:10.1111/j.1467-9868.2007.00593.x | Cluster bootstrap |

## C. Rules applied

- Unverified results (ScholarStack, SARA) are excluded from `references.bib`.
- Metric families are never ranked together: answer token F1, evidence F1, retrieval F1, LLM-judge correctness, Hit@k and answerability F1.
- Preprints are labelled as preprints in the text.

## D. Second workbook (`QASPER_SummEval_RAGTruth_Literature_Review.xlsx`), checked 2026-12-16

| Item | Status | Verified facts used in Chapter 2 |
|---|---|---|
| Zhong et al. 2022 (UniEval). EMNLP 2022, 2023–2038. doi:10.18653/v1/2022.emnlp-main.131 | V (abstract) | Boolean-QA evaluator; 23 % higher correlation on summarisation than the best earlier unified evaluators. The abstract does not name SummEval |
| Jain et al. 2023 (in-context evaluation). Findings of ACL 2023, 8487–8495. doi:10.18653/v1/2023.findings-acl.537 | V (abstract) | Competitive with learned evaluators; SOTA on relevance and factual consistency. The workbook's correlation values are not used (tables not checked) |
| Liu et al. 2023 (G-Eval). EMNLP 2023, 2511–2522. doi:10.18653/v1/2023.emnlp-main.153 | V | Spearman 0.514 on summarisation; possible bias towards LLM-generated text |
| Braun et al. 2022. NAACL 2022, 2425–2435. doi:10.18653/v1/2022.naacl-main.173 | V | SummEval translated to 7 languages; limited reuse potential |
| Casola et al. 2025. INLG 2025, 274–291 (no DOI on the Anthology page) | V | Reference-set variation destabilises metrics; ROUGE rankings change |
| Zhu et al. 2024 (CoUDA). NAACL 2024, 967–978. doi:10.18653/v1/2024.naacl-long.55 | V (abstract) | 233M parameters; surpasses GPT-3.5/4-based coherence metrics |
| Liu, Shi & Lipani 2024 (SummEQuAL). NLRSE @ACL 2024, 46–55 | V (abstract) | +19.7 % sample-level Pearson over QuestEval on SummEval consistency |
| Winata et al. 2025 (MetaMetrics). ICLR 2025 | V | Calibrated combination of metrics against human preferences |
| Itkin 2026. arXiv:2608.18115 (preprint) | V (abstract) | Text statistics + NLI + surprisal, 33 features per token; BiGRU AUC 0.840, about 11 points above LR; token-level |
| Song et al. 2024 (RAG-HAT). EMNLP 2024 Industry, 1548–1558. doi:10.18653/v1/2024.emnlp-industry.113 | V | Detect, rewrite with GPT-4 Turbo, then DPO |
| Multi-view attention features (2025, ResearchGate copy) | **UNVERIFIED** | Authors and venue unknown; excluded |
| RL4HS study (2026, under review) | **UNVERIFIED** | Title not confirmed; values flagged in the workbook itself; excluded |
| Verdha 2025 (master's thesis) | Not used | Not peer-reviewed; derivative German dataset |
| TPA leaderboard entry (SOTA2) | **Excluded** | Third-party leaderboard; the primary source is not identified |

The workbook's per-metric correlation values (UniEval 0.575 and others) were **not** used, because they were not checked against the papers' tables.
