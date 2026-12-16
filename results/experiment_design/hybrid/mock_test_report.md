# Mock validation report (SIMULATED)

- **Run:** `mock_validation/hybrid_mock_20261214T195328Z_e426f6/`
- **Command:** `python -m src.experiments.hybrid.run_mock`
- **Provider:** `MockProvider` only. No language model was called.

All latencies come from a deterministic fake clock: each mock attempt advances it by a scripted delay, and back-off waits advance it by the policy's jittered wait with `Random(0)`. Timestamps start at 2000-01-01. **These numbers test the software; they are not observations.**

## Scenarios: 15/15 passed

| Scenario | Script | Verified |
|---|---|---|
| success | 1 response, 120 ms | 1 attempt; simulated; tokens and cost null with documented reasons; latency = 120 ms |
| timeout_then_success | timeout, then a response (50 ms each) | attempts 2, retries 1, failed 1; first attempt `timeout`; `timed_out` false overall; e2e = 100 ms + back-off (2137.8 ms) |
| transient_errors_then_success | 503 server_error, then 429 rate_limit (retry-after 5 s), then a response | kinds and statuses kept per attempt; back-off ≥ retry-after (7395.7 ms total) |
| fatal_error | 401 authentication | no retry; response None; `final_error_kind` authentication; status 401 |
| retry_exhaustion | 3 × timeout, `max_retries=2` | attempts 3, failed 3, `timed_out` true; HTTP status null with a reason |
| missing_usage | response without usage, finish reason or id | tokens, finish reason and response id null, each marked `unavailable` with a reason |
| scripted_provider_usage | response with scripted usage 120/30/150, `max_output_tokens`, and placeholder pricing | counts kept as `provider_reported` **but** the record stays `simulated` and the cost stays null ("simulated telemetry: no cost") |
| null_cost_without_pricing | `derive_cost` pure-function checks | null for: no pricing; partial pricing; pricing for another model; no reported usage |
| request_id_stability | — | same inputs give the same id; slot or task changes the id; generation parameters do not; format `req_` + 24 hex |
| elapsed_time_real_clock | 25 ms sleep, real `perf_counter` | latency ≥ 25 ms; final attempt ≤ e2e (the value is not stored because it is non-deterministic) |
| response_unchanged | response with unusual whitespace and Unicode | the returned object *is* the provider's object |
| mixed_origin_refused | a simulated record plus an in-memory `{"data_origin": "real"}` dict | `MixedOriginError` |
| simulated_and_labels_refused_from_matrix | — | simulated telemetry refused by `build_matrix`; a `label` key refused |
| real_execution_refused | default `PilotSpec`; a provider that is not a mock | gate refuses; runner refuses |
| feature_families_on_synthetic_sources | one synthetic source per task | all 9 task × family matrices built and audited (QA 42/11/53, Summary 38/11/49, Data2txt 47/11/58 columns) |

## Integrity checks: 5/5 passed

1. `single_data_origin`: every record is `simulated`.
2. `mock_records_marked_simulated`: `data_origin`, `provider_is_mock` and a `_mock_` run id appear in every record.
3. `no_invented_usage_or_cost`: token counts appear only with `provider_reported` provenance; no cost; no time-to-first-token or processing-time values.
4. `feature_code_does_not_reference_annotations`: the AST scan of `features.py`, `telemetry.py` and `instrumentation.py` is clean.
5. `no_credentials_in_outputs`: no key patterns, and no secret environment values, in the run folder.

## Reproducibility

Two independent runs give the same `reproducibility_digest`:
`eb905073359dae6cf9cabbfac9e35bd4b9b26785a137a62df8c3a3ca11521740`.

The digest is the SHA-256 of the canonical telemetry, excluding `run_id` and `request_id`, which contain the run stamp. It was checked both in the scratchpad and in `tests/test_hybrid_experiment.py`.

## Tests

`tests/test_hybrid_experiment.py`: 48 tests. They cover telemetry validation, every scenario, the gate, pilot planning, the annotation schema, adjudication and κ, the feature families and leakage, and the integrity checks.
