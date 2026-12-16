# Task inputs, pilot sampling and generation settings

The implementation is in `src/experiments/hybrid/experiment_spec.py`; the template is `pilot_config_template.yaml`.

## Inputs per task

The inputs are taken from the 7A processed source records, `data/processed/ragtruth/ragtruth_sources.jsonl`, which are read only.

| Task | Request (user message) | Inputs used later by the quality signals (7B extractor) |
|---|---|---|
| QA (MARCO) | the source `prompt`, verbatim: question plus retrieved passages | `source_info.question`, `source_info.passages` |
| Summary (CNN/DM, Recent News) | the source `prompt`, verbatim: "Summarize the following news within N words: …" | `source_info` (article); the word limit is parsed from the prompt |
| Data2txt (Yelp) | the source `prompt`, verbatim: instruction plus the JSON business record | `source_info` (structured), and `flatten_structured(source_info)` as the context text |

- **Prompt version:** `ragtruth-original-prompt-v1`. The original RAGTruth prompt is sent unchanged as the user message, with no system prompt. This keeps the task definition identical to the one the historical annotations were made under, and it means the 7B extractor applies without change.
- **Responses are new.** Historical RAGTruth responses and labels are never attached to them.

## Source selection and pilot partitions

`plan_pilot(spec, sources)` makes no calls. It returns a deterministic manifest.

1. **Official-train sources only.** The 450 official test sources are never sampled (`official_test_sources_used: 0`). They stay untouched for any later comparison with the historical RAGTruth results.
2. **Grouping.** Sources with an identical context (the SHA-256 of the runtime context text) form one group, which is the same rule as in 7C. One source is kept per group, so duplicate contexts cannot appear in two partitions.
3. **Stratified quota.**
   - Each task's quota (default 60 sources per task) is allocated to task × corpus strata in proportion to their size, using largest remainders. With the defaults, Summary is split 40 CNN/DM and 20 Recent News.
   - Within a stratum, the groups are a seeded permutation: `numpy.default_rng([seed, sha256(task|corpus)[:8]])`.
4. **Pilot partitions.**
   - The chosen groups of each task are split by a seeded permutation into train / validation / test, at 0.6 / 0.2 / 0.2 (36 / 12 / 12 sources per task with the defaults).
   - The pilot test partition is a subset of official *train*. It is held out from all tuning in the pilot.
5. **Seed.** There is no default seed. It must be chosen and recorded before planning; planning refuses to run without one.
6. **Availability.** The number of official-train groups per stratum is in `source_availability.json`: QA|MARCO 839, Summary|CNN/DM 527, Summary|Recent News 265, Data2txt|Yelp 883.

The six original RAGTruth generators are **not** assumed to be available. The pilot uses whichever model is configured, and that model is recorded as provided. Comparisons with the historical per-model results are therefore not like-for-like.

## Generation settings

| Setting | Default in the template | Note |
|---|---|---|
| `provider`, `model` | null | must be set explicitly; there is no default provider |
| `temperature`, `top_p` | null | null means not sent (provider default), recorded as null; some reasoning models reject `temperature` |
| `max_output_tokens` | 1024 | a cut-off is visible through `finish_reason` (→ `op_finish_reason_length`) |
| `timeout_seconds` | 60 | per attempt |
| retry policy | 3 retries, 2 s initial back-off, 60 s cap, ±10 % jitter | the existing `RetryPolicy`; fatal kinds are never retried |
| `responses_per_source` | 1 | slots > 1 would give several samples per input; each has its own `request_id` |
| `pricing` | null | the cost stays null unless verified, cited prices for this exact model are configured |

## Run ids and reproducibility

- **Run id:** `hybrid_<mock|real>_<UTC stamp>_<sha256(spec)[:6]>`. Run folders are never overwritten.
- **Request id:** as described in `instrumentation_spec.md`.
- **Reproducibility:**
  - The sample manifest is a deterministic function of the spec and the sources file.
  - The pilot run should store the spec, the manifest, the source-file SHA-256, the prompt SHA-256 for each item, the SDK version (`provider.describe()`), and the provider-reported `resolved_model`.
  - LLM outputs themselves are not reproducible. That is why every generated text is stored once and never regenerated for analysis.
