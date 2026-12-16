# Instrumentation specification

The implementation is in `src/experiments/hybrid/instrumentation.py`.

## Call path

```
instrumented_call(provider, request, policy, run_id, task, source_id, slot, pricing, clock, sleep, rng)
  t0 = clock.monotonic_ns(); start_utc = clock.utc_now()
  call_with_retries(InstrumentedProvider(provider, clock), request, policy, sleep, rng)   # existing retry loop
      └─ InstrumentedProvider.generate(request)         # one attempt
            start = monotonic; provider.generate(request); end = monotonic
            log (start, end, utc, response | ProviderError); return the response / re-raise the error unchanged
  t1 = clock.monotonic_ns(); end_utc = clock.utc_now()
  build_telemetry(attempt log, final response / error, ...) -> OperationalTelemetry
return InstrumentedResult(response (the identical object), telemetry, prompt_sha256)
```

## Design rules

1. **Transparent.**
   - The wrapper copies `name`, `model` and `is_mock` from the provider it wraps.
   - It returns the provider's `LLMResponse` object itself. The mock test asserts `result.response is original`.
   - Errors are re-raised unchanged, so `call_with_retries` behaves exactly as in the QASPER runner.
2. **Monotonic durations.**
   - All latencies come from `perf_counter_ns`.
   - UTC timestamps are for traceability only.
   - The `Clock` can be injected, so tests use a deterministic `FakeClock`.
3. **Retries counted from the attempt log, not inferred.**
   - `attempts` = number of logged attempts; `failed_attempts` = attempts that raised; `retry_count` = attempts − 1.
   - `backoff_wait_ms` = end-to-end time minus the sum of attempt durations.
4. **Original error categories are preserved.**
   - Each attempt keeps its `ProviderErrorKind`, its HTTP status (when the error carries one) and its `retryable` flag.
   - An exception that is not a `ProviderError` is logged as `unknown`, exactly as `call_with_retries` classifies it.
5. **Usage only from the provider.**
   - Token counts are copied only when `TokenUsage.source == provider`.
   - Otherwise they are null with a reason: "provider returned no usage metadata", "mock provider: no real tokens exist", or "request failed: no response".
6. **Ids are kept.**
   - The provider `response_id` is kept for each attempt and for the final response.
   - The client `request_id` is deterministic: `req_` + sha256(run_id | task | source_id | slot | model | sha256(system) | sha256(user))[:24].
   - Generation parameters are not part of the id. They are recorded in the run configuration.
7. **No credentials.** No module in the package reads an API-key value. `check_execution_gate` checks only that the named variable is *present*.
8. **Mock separation.**
   - `data_origin` follows `provider.is_mock`.
   - `run_mock` refuses any provider that is not a `MockProvider`.
   - Mock run ids contain `_mock_`.
   - Mock output folders carry `SIMULATED_DATA.txt`.

## Not changed

`src/llm/*` is unchanged in 7D: the provider interface, `OpenAIProvider`, `MockProvider` and `call_with_retries`. Three possible future extensions are listed under unresolved decisions:
- exposing response headers;
- streaming for time to first token;
- an attempt-level `metadata` hook.
