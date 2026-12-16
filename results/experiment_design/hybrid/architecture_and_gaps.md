# Existing provider architecture and its observability gaps

This is an inspection of the project before 7D. None of the code listed below was modified in 7D.

## What exists (`src/llm/`)

| Component | Behaviour relevant to telemetry |
|---|---|
| `LLMProvider` (abstract) | Has `name`, `model` and `is_mock`, plus `generate(LLMRequest) -> LLMResponse`. On failure it must raise `ProviderError`; it never returns fake output. |
| `LLMRequest` | Carries `system_prompt`, `user_prompt`, `model`, `temperature`, `top_p`, `max_output_tokens`, `timeout_seconds` and `json_mode`. |
| `LLMResponse` | Returns `text`, `usage: TokenUsage`, `model` (the requested model), `resolved_model`, `response_id`, `finish_reason` and `metadata`. |
| `TokenUsage` | Holds input, output and total counts plus `source` (`provider`/`estimated`). Every field is None when nothing is reported. |
| `ProviderError` | Carries `kind` (13 categories), `status_code` and `retry_after_seconds`. Its `retryable` and `fatal` properties are derived from `kind`. |
| `call_with_retries` | Exponential back-off with jitter, which respects `retry-after`. It retries only retryable kinds and returns `CallOutcome(response, error, attempts, latency_ms, total_latency_ms, attempt_errors)`. It uses a `perf_counter` timer. |
| `OpenAIProvider` | Uses the Responses API with `store=False`. The SDK's own retries are off (`max_retries=0`), so all retries are visible. The key comes from an environment variable; the name is logged, never the value. Usage is copied from `response.usage` with `source=provider`. The finish reason is `incomplete_details.reason` or `status`. |
| `MockProvider` | Has `is_mock=True` and produces deterministic `[MOCK]` text. It reports no usage. An optional `script` of strings, responses or errors exists for tests. |

## Gaps for operational telemetry, and what 7D does about each

| Gap | 7D handling |
|---|---|
| `CallOutcome` keeps only the last attempt's latency and a list of error kinds. There are no per-attempt timestamps, no status per attempt, and no attempt-level response id. | `InstrumentedProvider` wraps any provider and logs every `generate` call with monotonic start and end times, UTC timestamps, the error kind, the HTTP status and the response id. `call_with_retries` itself is reused unchanged. |
| No time to first token: calls are non-streaming. | `time_to_first_token_ms` stays null, marked `unavailable` with the reason. It is not part of the default operational allowlist. |
| HTTP headers (for example `openai-processing-ms` or the rate-limit headers) are not exposed. | `provider_processing_ms` stays null, marked `unavailable`. Exposing headers would mean changing the provider; this is left as an unresolved decision. |
| The HTTP status of a *successful* call is not exposed. | `http_status` is null with a reason on success. On failure it is recorded when the SDK error carries it. |
| There is no request id independent of the provider. | A deterministic client-side `request_id` is a hash of run, task, source, slot, model and the prompt hashes. |
| Simulated and real records are distinguished only by `is_mock`. | Every record carries `data_origin` (`real`/`simulated`), cross-validated against `provider_is_mock`. Run ids contain `_mock_` or `_real_`. Mixing origins raises `MixedOriginError`. |
| Cost exists only as an `ObservabilityRecord` field. | `derive_cost` gives a cost only for real data with provider-reported usage and a cited price list matching the model. Otherwise the cost is null with a reason. |
| Reasoning tokens. Responses API `output_tokens` include hidden reasoning tokens for reasoning models. | Recorded as reported. This is documented as a caveat for `op_output_tokens` and the ratios derived from it (see the limitations document). |
