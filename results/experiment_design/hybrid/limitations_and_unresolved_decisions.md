# Limitations, unresolved decisions and requirements for the first real pilot

## Limitations of the design

1. **Thin operational signal set.**
   - The provider is non-streaming and does not expose headers, so there is no TTFT and no server processing time.
   - The available operational signals are client latency, attempts and retries, provider token counts and the finish reason.
   - With a hosted API, latency is dominated by provider load and network conditions, not by the content of the answer. Operational-only detection may therefore be weak by construction. That would be a legitimate RQ3 finding, not a defect.
2. **Model identity confound.** Latency and token counts differ systematically between models. With more than one model, operational features can re-encode the model; the per-model analysis and the generator-prior diagnostic (7C) address this.
3. **Reasoning tokens.** For reasoning models, `output_tokens` include hidden reasoning tokens, so the length-based ratios do not measure visible text length.
4. **Pilot size.** 60 sources per task gives 12 test sources per task. The pilot is for pipeline validation and for estimating prevalence and agreement, not for detector conclusions.
5. **Natural failures are rare.** Retries and timeouts may not occur at all in a small pilot. They would then be constant features, and controlled scenarios would need a separate arm.
6. **No comparability with the historical RAGTruth generators.** Their models are not assumed to be available, so results are not directly comparable with RAGTruth's per-model statistics or with the 7C results.
7. **Annotation cost.** A human annotator is required; agreement depends on guideline training. The 7C finding that RAGTruth labels are hard to predict from text signals suggests that the annotation is non-trivial.

## Unresolved decisions (need the user / supervisor)

| # | Decision | Options and considerations |
|---|---|---|
| 1 | Provider and model(s) | One model (simplest; no identity confound) or several (needed for per-model RQ4, but confounded). Budget-dependent. |
| 2 | Pilot size and number of samples per source | 60/task × 1 is the default. More slots per source show within-input variation, but they are correlated samples. |
| 3 | Temperature | Provider default (null) or 0. Some reasoning models reject temperature. |
| 4 | Streaming for TTFT | It would need a streaming method in the provider layer, which is a change to `src/llm`. |
| 5 | Exposing response headers | Needed for provider processing time and rate-limit state. Also a change to `src/llm`. |
| 6 | Annotators | Who annotates, how many, the double-annotation share, and who adjudicates. |
| 7 | Controlled-failure arm (RQ4) | Which perturbations (lower `max_output_tokens`, injected delays or retries, degraded context) and how many requests. |
| 8 | Empty system prompt | `OpenAIProvider` sends `instructions=""`. Check that the chosen provider accepts it, or switch to `null` (needs an `LLMRequest` change). |
| 9 | Budget ceiling | `gate.max_cost`, `gate.max_requests` and the currency. |

## Exactly what the first real inference pilot requires

1. **User decisions** 1, 2, 3, 6 and 9 above, written into `hybrid_experiment.pilot`: `provider`, `model`, `seed`, `api_key_env` (the variable name), the generation settings, and verified `pricing` with a cited source, or null.
2. **API key.** The user provisions a key for the *API* (not a ChatGPT subscription) in `.env` under `api_key_env`.
3. **A real-run script**, deliberately not written in 7D. It must:
   1. load the spec and call `check_execution_gate` before building the provider;
   2. call `plan_pilot` and write the manifest;
   3. for each item, call `build_request` → `instrumented_call` with the real provider;
   4. store the response text, the `OperationalTelemetry` (with `data_origin: real`) and the prompt SHA-256 in a new `hybrid_real_<stamp>_<hash>/` folder;
   5. enforce `max_requests` (counting attempts) and stop on a fatal error, or when the running *provider-reported* cost reaches `max_cost`;
   6. run `scan_for_credentials`, `check_single_origin` and `check_no_invented_usage` on the outputs.
   - Tests for this script would use the mock only.
4. **Explicit approval.** The user fills in the gate (`approved`, `max_requests`, `max_cost`, `currency`, the acknowledgement phrase) and approves the execution step itself, separately.
5. **Annotation.** An annotation export (prompt, context and response; no telemetry or model) goes to the annotators. Annotations are collected as `Annotation` JSON, then adjudicated and validated (span offsets, no synthetic records).
6. **Evaluation.** Only after that: build the matrices with `build_matrix` (real only) and run the protocol in `hybrid_evaluation_protocol.md`.

## Update: annotation design of the real pilot (Amendment 01, 2026-12-16)

Decision 6 (*Annotators*) is settled for the pilot: **one human annotator** labelled all 180 responses blind. Every record is locked by hash. The record and its rules are in `annotation_protocol_amendment_01.json`. The consequences are:

- **No inter-annotator reliability.** No second annotation, no Cohen's κ and no agreement statistics exist. Label noise from a single annotator cannot be quantified, and must be stated as a limitation of every result that uses these labels.
- **Labels are `single_annotation`.** The pilot's 54-item second-annotator sample (recorded in `annotation_protocol.json`) was planned but **not performed**.
- **AI proposals are not a second annotator.** They are drafted from the blind inputs, sealed, and never ground truth. Any later AI-versus-human comparison measures the assistant's accuracy against one human. It is **not** inter-annotator agreement.
