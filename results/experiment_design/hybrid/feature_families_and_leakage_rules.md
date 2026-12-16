# Feature families, allowlists and leakage rules

The implementation is in `src/experiments/hybrid/features.py`. The full column lists are in `feature_family_allowlists.json`.

## Families

| Family | Columns | QA | Summary | Data2txt |
|---|---|---|---|---|
| `quality_only` | 7B `rq_*`: the COMMON list plus the task list, computed by the unchanged 7B extractor from (source, response text) | 42 | 38 | 47 |
| `operational_only` | `op_*` from one telemetry record (below) | 11 | 11 | 11 |
| `hybrid` | quality_only ∪ operational_only | 53 | 49 | 58 |

### Operational features (default allowlist)

| Feature | Source | Null when |
|---|---|---|
| `op_end_to_end_latency_ms` | measured | never |
| `op_final_attempt_latency_ms` | measured | never for a successful request |
| `op_backoff_wait_ms` | measured / derived | never |
| `op_attempts`, `op_failed_attempts` | measured | never |
| `op_input_tokens`* | provider-reported | no usage reported |
| `op_output_tokens` | provider-reported | no usage reported |
| `op_output_input_token_ratio` | derived | either count missing |
| `op_output_tokens_to_max_ratio` | derived (configured `max_output_tokens`) | usage missing |
| `op_output_tokens_per_second` | derived (output tokens / final-attempt seconds) | usage missing |
| `op_finish_reason_length` | provider-reported finish reason ∈ {length, max_tokens, max_output_tokens} | no finish reason |

\* Input-only: this depends only on the request, so it is identical for all slots of a source.

`op_time_to_first_token_ms` is registered but **not** on the default allowlist, because it is always unavailable without streaming.

## Excluded telemetry fields (recorded, never features)

| Field | Reason |
|---|---|
| `cost`, `cost_currency`, `pricing_source` | A price transform of token counts; it would encode the model's price tier. |
| `request_start_utc`, `request_end_utc` | Wall-clock time is confounded with run order and provider load. |
| `provider`, `model`, `resolved_model` | Identity. Used only as subgroup metadata, as in the 7C generator-prior diagnostic. |
| `data_origin`, `provider_is_mock` | Origin markers. Simulated data never enters a matrix. |
| `run_id`, `request_id`, `provider_response_id` | Identifiers. |
| `request_success`, `final_error_kind`, `http_status`, `timed_out` | Constant on annotatable responses; a failed request has no text to annotate. Failed requests are analysed separately as reliability outcomes. |
| `total_tokens`, `retry_count` | Exactly collinear with input + output and with attempts. |
| `provider_processing_ms` | Not exposed by the current provider layer. |
| `attempt_log`, `provenance`, `unavailable_reasons` | Metadata, summarised by the features above. |

## Never in any feature matrix

- Annotations, spans, decisions, flags and annotator ids.
- Adjudication fields.
- Historical RAGTruth labels or quality.
- Reference answers or summaries; gold evidence.
- Evaluation metrics (ROUGE, BERTScore, F1 and so on).
- Source ids, context groups, partitions and slots.
- Model or provider ids.
- Split and task columns. The task is handled by fitting separate models per task.

## How this is enforced

1. **Signature.**
   - `build_matrix` accepts rows with exactly `source`, `response_text`, `telemetry`, `max_output_tokens` and `partition`.
   - Any other key, such as `label`, `spans`, `quality` or `reference`, raises `HybridLeakageError`.
   - Identifiers go to a separate `meta` frame.
2. **Allowlist and forbidden names.** `audit_family` rejects any column outside its family allowlist, and any column for which `hybrid_forbidden_reason` returns a reason. That function applies:
   - the QASPER and 7B RAGTruth forbidden lists;
   - the 7B `^op_` rule (RAGTruth has no telemetry), waived **only** for the registered `op_*` features;
   - the hybrid list: cost, pricing, currency, utc, timestamp, provider, model, origin, mock, run_, request/response ids, http, status, error, success, timed_out, annotator, adjudication, decision, category names, truncated, partition, source_id, context_group and slot.
3. **Simulated data.** Simulated telemetry is refused unless `allow_simulated=True`. That option is used only by the mock software check, whose output is not an observation.
4. **Failed requests** cannot be featurised.
5. **AST check.** `integrity.check_feature_code_ignores_annotations` fails if `features.py`, `telemetry.py` or `instrumentation.py` import or name any annotation object.
