# Cost and API safeguards

## What 7D guarantees

| Safeguard | Mechanism |
|---|---|
| No real or paid call in 7D | No 7D code path builds a non-mock provider. `run_mock` refuses anything that is not a `MockProvider` instance (`require_mock`). |
| No default paid path | `hybrid_experiment.pilot` in the config has `provider: null`, `model: null`, `pricing: null` and `gate.approved: false`. The real-run entry point is deliberately **not implemented**. |
| Execution gate | `check_execution_gate(spec, provider_is_mock=False)` refuses unless **all** of the conditions below hold. Mock providers pass, because they make no calls. |
| No credentials handled | Only the NAME of the key variable is configured, and only its *presence* is checked. The existing `OpenAIProvider` reads the value itself and logs only the variable name. `scan_for_credentials` checks the outputs for key patterns and for any secret-like environment value; it reports variable names, never values. |
| No ChatGPT subscription use | A ChatGPT subscription is not API access and is not used. A real run needs an API key that the user provisions for the API. |
| No invented prices | `derive_cost` returns null unless the pricing has `input_per_1k_tokens`, `output_per_1k_tokens`, `currency`, a cited `source`, and an `applies_to_model` equal to the requested or resolved model. Simulated data never gets a cost. |

The gate conditions are:
- provider, model, seed and `api_key_env` are set, and the variable is present;
- `gate.approved: true`;
- `gate.max_requests` is at least the planned request count;
- `gate.max_cost` and `gate.currency` are set;
- `gate.acknowledgement` equals `"I approve a paid inference run of at most {max_requests} requests and {max_cost} {currency}"`.

## Safe future configuration (for a later, separately approved step)

1. The user provisions an API key and puts it in `.env` under a variable name of their choice. It is never committed and never pasted into chat.
2. Set `provider`, `model`, `api_key_env` (the name only) and `seed`.
3. Add pricing only from the provider's official page, with the retrieval date in `source`.
4. Run `plan_pilot` and inspect the manifest (request count; no test sources).
5. Estimate the maximum cost. This is the only place an estimate is allowed, and it is labelled as an *estimate*, never stored as telemetry. Use (requests × (1 + max_retries)) × (max input tokens × input price + max_output_tokens × output price), with the input-token maximum taken from a provider tokenizer.
6. The user sets `gate.approved`, `max_requests`, `max_cost`, `currency` and the acknowledgement phrase.
7. A runner is still needed. It must:
   - call `check_execution_gate` first;
   - stop when `max_requests` attempts have been made, or when the running provider-reported cost reaches `max_cost`;
   - stop on the first fatal error;
   - write `hybrid_real_*` run folders only.
