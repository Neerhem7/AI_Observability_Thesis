# Operational telemetry schema (`hybrid-telemetry-v1`)

The model is `src/experiments/hybrid/telemetry.py::OperationalTelemetry`, and its JSON schema is in `telemetry_schema.json`. There is one record per request: one logical generation, including all of its retry attempts.

## Provenance classes

Every field listed below has a provenance entry in `provenance`.

| Class | Meaning |
|---|---|
| `measured` | Measured by our client: the monotonic clock (`time.perf_counter_ns`), attempt counts and outcomes. |
| `provider_reported` | Copied unchanged from the provider response or error. |
| `derived` | Computed only from other recorded values, by a documented formula. |
| `unavailable` | The value is not exposed. The field **must** be null, and `unavailable_reasons[field]` **must** state why. |

The validator rejects four things:
- an unavailable field that has a value;
- an unavailable field without a reason;
- a provenance class that is not allowed for that field;
- any inconsistency between the counts and the attempt log.

## Fields

| Field | Allowed provenance | Null when |
|---|---|---|
| `request_start_utc`, `request_end_utc` | measured | never (wall clock, for traceability only; durations use the monotonic clock) |
| `end_to_end_latency_ms` | measured | never: first attempt start → last attempt end, including back-off waits |
| `final_attempt_latency_ms` | measured | no attempt was made |
| `backoff_wait_ms` | derived | never (end-to-end minus the sum of attempt durations) |
| `time_to_first_token_ms` | measured / unavailable | always with the current non-streaming layer |
| `provider_processing_ms` | provider_reported / unavailable | always with the current layer (headers are not exposed) |
| `input_tokens`, `output_tokens` | provider_reported / unavailable | the provider reported no usage; always for the mock |
| `total_tokens` | provider_reported / derived / unavailable | derived only as input + output when both were reported |
| `attempts`, `failed_attempts` | measured | never |
| `retry_count` | derived | never (attempts − 1) |
| `request_success`, `timed_out` | measured | never |
| `final_error_kind` | measured / unavailable | null on success (meaning no error) |
| `http_status` | provider_reported / unavailable | on success (not exposed), and on errors without a status (timeout, connection) |
| `provider_response_id`, `resolved_model`, `finish_reason` | provider_reported / unavailable | the request failed, or the provider omitted the value |
| `cost` | derived / unavailable | simulated data; no provider-reported usage; incomplete pricing; pricing for another model |

There are also non-provenance fields:
- identity and origin: `schema_version`, `data_origin`, `run_id`, `request_id`, `provider`, `model`, `provider_is_mock`;
- `attempt_log`: one entry per attempt, with `attempt`, `start_utc`, `end_utc`, `latency_ms`, `success`, `error_kind`, `http_status`, `retryable` and `provider_response_id`;
- pricing: `cost_currency` and `pricing_source`;
- `unavailable_reasons`.

## Invariants (enforced by the validator)

- `data_origin == "simulated"` ⇔ `provider_is_mock`.
- `attempts == len(attempt_log)`; `retry_count == attempts − 1`; `failed_attempts` equals the number of failed log entries; `request_success` equals the last attempt's success; a successful request has no `final_error_kind`.
- `total_tokens == input_tokens + output_tokens` when all three are present.
- A `cost` requires all of: real origin, provider-reported input and output tokens, a `pricing_source` and a `cost_currency`.
- Records of different `data_origin` cannot be combined (`assert_single_origin`).

## Never recorded

- API keys or other credentials.
- Prompt or response text. Prompts are referenced by SHA-256 in `InstrumentedResult.prompt_sha256`; the response text is stored with the generation record, not in the telemetry.
- Character-based token estimates.
- Prices that are not configured with a cited source.
