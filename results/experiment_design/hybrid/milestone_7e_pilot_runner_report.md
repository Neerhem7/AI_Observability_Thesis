# Milestone 7E: Real-inference pilot runner (implemented, not executed)

**Status.** The runner is implemented and tested, and it was run in dry-run and mock modes. **No real API request has been made and no money has been spent.** A real run stays blocked until the user configures a budget and request limit, approves the run, and executes it with an explicit flag.

**Where things are.**
- Code: `src/experiments/hybrid/pilot_runner.py` and `budget.py`, which reuse the 7D modules unchanged.
- Tests: `tests/test_hybrid_pilot_runner.py`.
- Runs: `results/experiments/hybrid/{dry_run,mock,real}/`.
- Stage 1 three-request smoke test: section 12; runs in `results/experiments/hybrid/smoke_test/`. Not executed against the live API.

## 1. Model and pricing

| Item | Value | Verified how |
|---|---|---|
| Provider / API | OpenAI, Responses API, through the existing `OpenAIProvider` (SDK `openai==3.68.0`) | Model page: "Responses `v1/responses` Supported" |
| Model id | `gpt-6.2-sol`; one model; recorded as metadata, never used as a feature | Listed on the pricing and model pages (retrieved 2026-12-14) |
| Price | USD 2.00 input / 10.00 output per 1M tokens (Standard tier, short context ≤ 272K input) | Pricing page Standard row; matches the model page |
| Effective date | **none stated on the page**; `retrieved: 2026-12-14` is recorded | Prices must be re-checked before a real run |
| Model properties | Uses reasoning tokens. Max output 128K tokens. Structured outputs supported. | Model page |
| `temperature` / `top_p` | **Not documented** on the model page, so they are configured as `unknown` and **not sent**. The provider default is used for all three tasks. | The runner refuses any non-null value unless `runner.capabilities.<param>: supported` |
| Structured output | Not used: RAGTruth prompts ask for free text, and forcing JSON would change the task | — |

Pricing lives in `hybrid_experiment.pilot.pricing` as per-1M values. Each run converts them to the per-1k form that `derive_cost` (7D) expects and stores the converted copy in `config.json`.

Cost caveats:
- Cached-input pricing ($0.10/1M) is ignored, so the recorded cost is an upper bound if caching occurs.
- No data-residency surcharge is assumed.

## 2. What is reused and what changed

**Reused unchanged:**
- `telemetry.py`
- `instrumentation.py` (`instrumented_call`, request ids)
- `experiment_spec.py`: `plan_pilot`, `build_request`, `check_execution_gate` (only the wording of one gate message changed)
- `features.py` (allowlists QA 42, Summary 38, Data2txt 47, operational 11)
- `annotation_schema.py`
- `integrity.py`
- `src/llm/retry.py`
- the 7B extractor

**Minimal change in `src/llm/openai_provider.py`:**
- `instructions` is sent only when a system prompt exists. Before, an empty string was sent; this was 7D unresolved decision #8.
- The provider-reported `cached_tokens` and `reasoning_tokens` are kept in `LLMResponse.metadata["usage_details"]`.
- Existing QA tests pass unchanged.

**New:**
- `budget.py`: pricing normalisation, pre-flight upper bounds, and the spend ledger.
- `pilot_runner.py`: dry run, execute, resume, finalise, audit and the CLI.

**Config:**
- `hybrid_experiment.pilot` now has the provider, model, key-variable name, `seed: 42`, `max_output_tokens: 4096`, `timeout_seconds: 120` and pricing.
- The gate is still closed and every limit is null.
- New `hybrid_experiment.runner` section.
- `.env.example`: comment only; the key placeholder stays empty.

**Two 7D tests adjusted.** They asserted `provider is None`, which 7E deliberately changes. Each now asserts the actual safety property instead: the gate is closed, there is no budget, and a real run is refused.

## 3. Pilot design and sampling

- **Size and seed:** 60 sources per task × 1 response = **180 requests**, configurable. The seed is 42 and is recorded in `config.json` and `source_manifest.json`.
- **Sampling** uses `plan_pilot` from 7D:
  - official-train sources only (the 450 official test sources are never read into the sample);
  - identical-context groups (SHA-256 of the runtime context), one source per group;
  - quota allocated to task × corpus strata in proportion to their size (Summary: 40 CNN/DM, 20 Recent News);
  - a seeded permutation, then a group-level partition into train/validation/test of 36/12/12 per task.
- **Historical responses:** the "six responses per source" stay together trivially. The runner reads **only** `ragtruth_sources.jsonl`; historical responses, labels and spans are never loaded, and an integrity check verifies that no runner module references those files.
- **Run-time checks on every plan:**
  - test exclusion;
  - no context group spans two partitions;
  - one source per group;
  - each group hash recomputes;
  - each (source, slot) pair appears once.

## 4. Request construction

- **Template** (`request_template.json`, `template_sha256`): user message = the source's original RAGTruth `prompt`, verbatim. There is no system prompt and no `instructions` field.
- **Per request, recorded before sending** (`requests.jsonl`):
  - `prompt_sha256`;
  - `parameters_sent`: the exact body from the real `OpenAIProvider.build_kwargs` without the prompt text, i.e. `{"model": "gpt-6.2-sol", "max_output_tokens": 4096, "store": false, "timeout": 120.0}` (`timeout` is a client option);
  - `request_sha256` of the full body;
  - the pre-flight bounds.
- **Never in a request:** historical responses, hallucination labels, spans, annotations, evaluation results or test-set information. The audit recomputes every prompt hash from the source prompt and every body hash.

## 5. Telemetry

Each request goes through 7D `instrumented_call`, which produces an `OperationalTelemetry` record covering:
- monotonic per-attempt and total latency, plus timestamps;
- attempt numbers, retries and failures, with the per-attempt error kind and HTTP status;
- provider-reported input, output and total tokens;
- finish reason, response id and resolved model;
- derived cost;
- `data_origin`;
- a provenance class for every field, and a reason for every unavailable one.

`telemetry.jsonl` wraps each record with `request_id`, `round`, `source_id`, `task_type` and `pilot_partition`.

Still unavailable, and recorded as null with a reason:
- time to first token (calls are not streamed);
- provider processing time (headers are not exposed);
- HTTP status on success.

## 6. Budget and execution safeguards

| Safeguard | Implementation |
|---|---|
| Disabled by default | `gate.approved: false`; `max_requests`, `max_cost` and `currency` are null; the default CLI command is `dry-run` |
| Explicit approval | The 7D gate (approval, limit ≥ planned requests, USD ceiling, exact acknowledgement phrase, `OPENAI_API_KEY` present) **and** the CLI flag `--confirm-real-run` **and** complete pricing for exactly this model **and** gate currency = pricing currency |
| No calls in dry run or tests | The dry run never builds a network client: it uses `build_kwargs` on a client object that raises if touched. Tests use a fake in-memory client or `MockProvider`. |
| Pre-flight budget | Before each request, the number of allowed attempts is the minimum of: 1 + max retries; the attempts left under `max_requests`; and ⌊remaining budget ÷ worst-case attempt cost⌋. If that number is 0, the run stops **before** sending. Retries are cut down to the allowance, so the ceiling cannot be crossed. |
| Worst-case attempt cost | (UTF-8 bytes of the prompt + 64) × input price + `max_output_tokens` × output price. Bytes ≥ tokens for byte-level BPE, so this is an upper bound, not an estimate. It is stored only as `preflight_*`. |
| Reconciliation | `reconciled_cost` = provider-reported usage × price. Every attempt without reported usage (failed, timed out, or in flight at a crash) is charged its full worst case (`unreconciled_bound`). The budget check uses the sum of both. |
| Limits | `max_requests` caps **API attempts including retries**, across resumes |
| Stop conditions | A fatal error kind stops the run at once: authentication, permission, quota, not_found (for example, an unknown model) or configuration. The run also stops after 3 consecutive failed requests. Non-retryable errors (for example, bad_request) are not retried. Inputs above the 272K-token pricing tier are refused. |
| Duplicates on resume | An intent record is fsync'ed before each call. On resume, any request with an outcome is skipped. Any request with an intent but no outcome (crashed in flight) is **not re-sent** unless `--retry-uncertain` is given, and it is charged in full. Failed requests are re-sent only with `--retry-failed`. Resume refuses if the spec, manifest, request bodies, sources file or real/simulated kind changed. |
| Secrets | Only the variable name is configured. Provider error messages are **not stored**, because 401 messages can echo key fragments; only the error kind and status are kept. Each run is scanned for key patterns and for environment secret values. |

**Dry-run bounds for the 180-request pilot:**

| Item | Bound |
|---|---|
| Input tokens, all requests | ≤ 486,060 |
| Input tokens, largest single request | ≤ 10,775 |
| Cost, first attempts only | ≤ **USD 8.34** |
| Cost, if every request used all 4 attempts | ≤ **USD 33.38** |

These are upper bounds. Actual usage will be lower, because tokens are fewer than bytes and outputs are usually shorter than 4096 tokens.

## 7. Run outputs (`results/experiments/hybrid/<kind>/<run_id>/`)

| File | Content |
|---|---|
| `config.json` | Spec, runner settings, spec hash, normalised pricing, provider description (key variable name only), sources-file SHA-256 |
| `source_manifest.json` | Seeded sample and partitions |
| `request_template.json` | Template and its hash |
| `requests.jsonl` | Request metadata, parameters actually sent, hashes, bounds |
| `intents.jsonl` | Pre-call intent records (used by resume) |
| `telemetry.jsonl` | One 7D telemetry record per request and round |
| `responses.jsonl` | Raw generated text (unchanged), its SHA, response id, finish reason, resolved model, provider-reported cached and reasoning tokens |
| `failures.jsonl` | Error kind, HTTP status and attempt kinds (no messages) |
| `cost_report.json` | Ledger, per-task tokens and cost, pricing used |
| `annotation_export.jsonl` | Blind annotation package (§8) |
| `integrity_audit.json` | 18 checks |
| `run_summary.json` | Status, stop reason, counts |
| `file_hashes.json` | SHA-256 of every file |

Run ids follow `hybrid_<real|mock|dryrun>_pilot_<UTC stamp>_<spec hash>`. Folders are never overwritten. Resume appends to the JSONL files and regenerates the summaries.

Mock runs carry a `SIMULATED_DATA.txt` notice, no prices and `data_origin: simulated`. Real and simulated runs can never share a folder.

## 8. Annotation and leakage

- **No historical labels on new responses.** Historical RAGTruth labels belong to historical responses and are never loaded. New responses must be annotated by humans with the 7D schema (`annotation_guidelines.md`).
- **`annotation_export.jsonl` is blind.** It contains only:
  - item id (the request id);
  - task;
  - the exact instruction prompt;
  - question, context and structured data;
  - response text and its SHA;
  - the guidelines version.

  It has no model, source id, partition, telemetry, scores or labels, and it is ordered by a hash rather than by task.
- **Feature extraction is unchanged.** It is still the 7D `build_matrix`: only runtime inputs, allowlists checked, simulated data refused. The audit re-verifies the allowlist sizes.

## 9. Integrity audit (18 checks, run at the end of every execution and via `audit RUN_DIR`)

**Sample:**
1. Official test sources are excluded.
2. No context group spans two partitions.
3. One source per context group.
4. Each context-group hash recomputes.
5. Each (source, slot) item is unique.

**Origin and usage:**
6. A single data origin.
7. The origin matches the run kind and folder.
8. No invented usage or cost.

**Requests and responses:**
9. Requests are the original prompts only (prompt and body hashes recompute; no system prompt).
10. No duplicate successful requests, and no unplanned ids.
11. Responses match the successful telemetry.

**Cost:**
12. Cost reconciles with the telemetry.

**Leakage and inputs:**
13. The annotation export is blind.
14. The sources file is unchanged.
15. The feature allowlists are unchanged.
16. The runner never reads historical responses or labels.
17. Feature code does not reference annotations.

**Secrets:**
18. No credentials in the outputs.

## 10. Commands

```bash
# 1. Dry run (default; no API call): plan, exact request bodies, cost bounds, gate status
python -m src.experiments.hybrid.pilot_runner dry-run

# 2. Simulated end-to-end run (MockProvider; results/experiments/hybrid/mock/)
python -m src.experiments.hybrid.pilot_runner execute --mock

# 3. REAL run: only after the user's explicit approval:
#    a. put OPENAI_API_KEY in the local .env (never in config, logs or chat)
#    b. re-check the prices on the pricing page; update pricing.retrieved
#    c. in configs/experiment_config.yaml, hybrid_experiment.pilot.gate:
#         approved: true, max_requests: <N >= 180>, max_cost: <USD>, currency: "USD",
#         acknowledgement: <the exact phrase printed by step 1 once the limits are set>
#    d. run step 1 again and confirm "real run allowed by gate: True"
python -m src.experiments.hybrid.pilot_runner execute --confirm-real-run

# 4. Resume an interrupted or stopped run (never re-sends completed or in-flight requests)
python -m src.experiments.hybrid.pilot_runner execute --confirm-real-run --resume results/experiments/hybrid/real/<run_id>

# 5. Audit any run
python -m src.experiments.hybrid.pilot_runner audit results/experiments/hybrid/<kind>/<run_id>
```

## 11. Limitations and open issues

1. **Model availability for this account** is only verified by the first approved request. An unknown model gives `not_found`, which is fatal: the run stops after one attempt.
2. **Reasoning tokens** count toward `max_output_tokens` (4096) and `output_tokens`.
   - Output-length features therefore mix visible and hidden tokens.
   - The reasoning-token count is stored separately for analysis.
   - If outputs are cut (`finish_reason: max_output_tokens`), the limit has to be revisited before the main experiment, and that would be a new spec.
   - No reasoning-effort parameter is sent, because none is documented for this setup; the provider default applies.
3. **Temperature is not controlled.** The model's default sampling is used and recorded as "not sent".
4. **Pilot partitions are not corpus-stratified** within Summary. With the defaults, validation has 10 CNN/DM and 2 Recent News sources. This is acceptable for a pilot; it should be stratified for the main experiment.
5. **No TTFT, provider processing time or success HTTP status.** These need streaming or header access, which would mean changing `src/llm`.
6. **Cost is an upper bound** when prompt caching applies.
7. **Pilot power.** 12 test sources per task: the pilot validates the pipeline and estimates prevalence and agreement; it is not powered for detector conclusions.
8. **Annotation tooling** (collecting `Annotation` JSON from humans) is not built. The export plus the 7D schema define the interface.

## 12. Stage 1: three-request live smoke test (implemented, not executed)

**Purpose.** Send three real requests (one QA, one Summary, one Data2txt source) through the unchanged pilot code path before the 180-request pilot. This verifies the API key and model access, the exact request body, provider usage, cost reconciliation, telemetry and the audit, with at most USD 1.00 at risk. **It has not been run against the live API.**

**Implementation.** The smoke test is a mode of the same runner (`mode="smoke_test"`), not a copy.
- **Code paths:** `dry_run` and `execute` take the mode. Budget, retry, telemetry, ledger, resume and audit code is shared.
- **Mode-specific parts:** a `ModeContext` holds what differs: the selection, the gate, the acknowledgement phrase and the results root.
- **Unchanged pilot:** with `mode="pilot"`, the plan, the spec hash and the run ids are identical to before. The pilot dry run still gives `..._099beb` with 180 requests and the same cost bounds, and a regression test checks this.
- **Spec change:** `check_execution_gate` gained an optional `phrase` argument. Its default, the pilot phrase, keeps the 7D behaviour.

**Source selection (`smoke_plan`).**
1. Build the full pilot plan (`plan_pilot`, seed 42, identical-context groups, official-train only, the 180-source configuration unchanged).
2. For each of QA, Summary and Data2txt, keep the items with `pilot_partition == "train"` and slot 0.
3. Pick the item with the smallest `sha256("<selection_seed>|smoke_test|<task>|<source_id>")`, with `selection_seed` 42.
- Only ids are used: the selection cannot depend on labels, spans, historical responses or scores, and a test checks this.
- The manifest records the mode, the seed, the selection seed, the method text, `selected_from`, and the SHA-256 of the full pilot manifest.
- Current selection: QA `12202` (MARCO), Summary `15718` (CNN/DM), Data2txt `14768` (Yelp). All are official train and pilot train, in distinct context groups.
- The three sources also belong to the pilot's training partition. Their smoke responses are stored separately and are not part of the pilot dataset; the pilot generates its own responses.

**Limits and gate (`hybrid_experiment.smoke_test`).**

| Item | Value | Enforcement |
|---|---|---|
| Distinct sources | exactly 3, one per task | `max_sources: Literal[3]`. `check_smoke_plan` refuses any other plan before a run folder exists. The request loop also refuses a 4th distinct source. |
| API attempts (retries included) | 12 | `smoke_test.gate.max_requests`. The ledger trims each request's retries to the remaining attempts. The hard ceiling of 12 is in code. |
| Spending | USD 1.00 ceiling | `smoke_test.gate.max_cost`. The preflight refuses a request whose worst case exceeds the remainder. Missing usage is charged at the full bound. The hard ceiling of USD 1.00 is in code. |
| Approval | `approved: true` and the exact phrase `I approve a paid smoke test of exactly 3 sources with at most 12 requests and 1.0 USD` | Separate from `pilot.gate`, and the two phrases differ, so neither approval opens the other workflow. |
| Execution | `OPENAI_API_KEY` in the environment and the `--confirm-real-run` flag | As for the pilot. |
| No fallback | Missing `smoke_test` section leads to `SmokeConfigError` | `smoke-execute` can never run the pilot plan. Smoke and pilot folders cannot be resumed into each other. |

- **Worst case (smoke dry run):** USD 0.13214 for three first attempts, USD 0.54516 if all 12 attempts are used. Both are within the USD 1.00 ceiling.
- **Gate status:** the dry run reports the gate closed, with three problems: no API key, not approved, and no acknowledgement.

**Results.** Runs are stored under `results/experiments/hybrid/smoke_test/{dry_run,mock,real}/hybrid_smoke_<kind>_<UTC stamp>_<hash>/`, using the same files as pilot runs.
- The `config.json` additionally records `mode`, `smoke` and `effective_gate_limits`.
- The audit has 19 checks: the 18 pilot checks plus `smoke_exactly_one_train_source_per_task_reproducible`, which re-derives the manifest from the recorded configuration.
- `origin_matches_run_kind` now also checks the mode prefix and the `smoke_test/` folder.
- Existing pilot runs still pass 18/18.

**Runs made (no API calls):**

| Run | Result |
|---|---|
| `smoke_test/dry_run/hybrid_smoke_dryrun_20261214T210811Z_37df1e` | 3 planned sources, all checks OK, 0 API calls |
| `smoke_test/mock/hybrid_smoke_mock_20261214T210819Z_37df1e` | SIMULATED, 3/3 requests, 19/19 audit checks OK |
| `dry_run/hybrid_dryrun_pilot_20261214T210828Z_099beb` | pilot regression check: 180 requests, bounds unchanged |

**Commands.**

```bash
python -m src.experiments.hybrid.pilot_runner smoke-dry-run
python -m src.experiments.hybrid.pilot_runner smoke-execute --mock
python -m src.experiments.hybrid.pilot_runner audit results/experiments/hybrid/smoke_test/<kind>/<run_id>
# LIVE, only after explicit approval:
#   1. OPENAI_API_KEY in the local .env (never in config, logs or chat)
#   2. re-check prices; set hybrid_experiment.smoke_test.gate.approved: true and
#      acknowledgement: "I approve a paid smoke test of exactly 3 sources with at most 12 requests and 1.0 USD"
#   3. smoke-dry-run again -> "real run allowed by gate: True"
python -m src.experiments.hybrid.pilot_runner smoke-execute --confirm-real-run
python -m src.experiments.hybrid.pilot_runner smoke-execute --confirm-real-run --resume results/experiments/hybrid/smoke_test/real/<run_id>
```

**Check before the full pilot.**
1. `status: complete`, 3/3 succeeded, and every audit check OK.
2. `finish_reason` shows no truncation at 4096 output tokens. If any output was cut, decide on `max_output_tokens` first; that is a spec change.
3. Provider-reported tokens are present. `reconciled_cost` matches the provider's usage dashboard. The reasoning-token share is plausible, since it drives the pilot's cost bound.
4. `resolved_model` is the configured model. Latencies are well under `timeout_seconds`.
5. Responses look like task answers, with nothing malformed or empty. They stay unlabelled; human annotation follows the 7D schema.
6. The credential scan is OK. Then set the pilot's own gate (a separate decision and approval).

**Tests.** 18 smoke tests in `tests/test_hybrid_pilot_runner.py`, all with fake clients and no network:
- **Selection:** project config limits and closed gate; exactly one train source per task, deterministic and label-independent; the selection seed is used and recorded; context groups intact.
- **Plan and requests:** plan-shape refusals; original prompts only.
- **Dry run:** no calls, and the CLI output is complete.
- **Gate and limits:** gate refusals, including cross-workflow approvals; hard ceilings and no fallback; unsupported parameters refused.
- **Execution:** a fake real run; the 12-attempt cap counts retries; budget preflight and ceiling; the source limit inside the loop.
- **Separation and resume:** smoke cannot run the full pilot; mock runs are separate, and a tampered manifest is detected; resume without duplicates.
- **Regression:** full-pilot behaviour unchanged.

**Limitations.**
1. Three requests verify the pipeline, not the model's behaviour. They give no prevalence or latency estimate.
2. If the provider bills a request that times out on the client side, it is charged at its full bound in the ledger but cannot be reconciled.
3. One source per task cannot exercise Summary's two corpora; the selected Summary source is CNN/DM.

## 13. Live smoke run, error diagnostics and the cumulative ledger

**Live run (approved 2026-12-15): `smoke_test/real/hybrid_smoke_real_20261215T203344Z_37df1e`.**
- All 3 requests × 4 attempts = 12 attempts returned HTTP 429, classified `rate_limit`, with no `Retry-After`. The run stopped after 3 consecutive failed requests.
- No response and no usage came back, so each attempt was charged at its worst case: USD 0.52856 in total, with usage-derived cost USD 0.
- Requests rejected with 429 are normally not billed; the provider's usage page is the authority.
- The cause could not be determined, because the runner stored only the error kind (the message is withheld by design).
- The gate was closed again afterwards (`approved: false`, `acknowledgement: null`).
- The run's files and its stored audit (19/19) are unchanged.

**Error diagnostics (`src/llm/openai_provider.py: error_diagnostics`).**
- `ProviderError.diagnostics` → `AttemptTelemetry.error_diagnostics` → `failures.jsonl: attempt_error_diagnostics`.
- **Fields stored:** HTTP status, `error.code`, `error.type`, `Retry-After` (in seconds), the request/token rate-limit limit, remaining and reset values, and the `req_…` request id.
- **What is never read:** headers outside the allowlist.
- **Validation:** every value must match a strict pattern, and a guard rejects anything that looks like a key or bearer token. Rejected fields become null and are named in `malformed`. Missing or unreadable headers give nulls.
- **Classification:** `insufficient_quota` and billing codes are classified QUOTA (fatal, one attempt, run stops). `rate_limit_exceeded` and other 429s stay RATE_LIMIT, retried with back-off as before. Authentication and permission errors are unchanged (fatal).

**Cumulative ledger (`src/experiments/hybrid/smoke_ledger.py`).**
- **File:** `results/experiments/hybrid/smoke_test/real_budget_ledger.jsonl`.
- **Entry types:** `genesis` (version and hard ceilings), `run_open` (written before the folder is created), `reserve` (written and fsynced before the in-flight intent and the network call), and `settle` (written after the run's telemetry record).
- **Integrity:** every entry carries `seq`, `prev_sha256` and its own `sha256`. An exclusive `flock` on `real_budget_ledger.lock` is held for the whole real run.
- **Accounting:** totals are computed by feeding the entries through `budget.Ledger`. An unsettled reservation counts its full allowance.
- **Limits for a run:** a run may use only `limit − (ledger total − this folder's own view)`. A resumed run therefore never counts its own earlier attempts twice, and never gets more than the ledger leaves.
- **Initialisation:** `init_ledger` writes the ledger once: to a temporary file, fsynced, then hard-linked into place, so the file is either complete or absent. It accounts every existing real smoke folder from that folder's intents and telemetry, and refuses to run if a ledger already exists.
- **Migration result:** 8 entries. The run above is accounted with 12 attempts and a USD 0.52856 worst-case reservation, leaving 0 attempts and USD 0.47144.
- **Effect:** a new real smoke run is refused with "cumulative smoke-test attempt limit exhausted: 12/12" before any network client is created, whatever the run folder or gate state.

**Fail-closed conditions (refused before a network client exists):**
- the ledger is missing;
- the file does not end in a newline, or a line is not valid JSON;
- a line has unknown fields;
- the hash chain is broken (an edited, re-ordered or deleted line);
- genesis or ceilings are wrong;
- a run is opened twice, or a reservation or settlement is a duplicate or orphaned;
- a real smoke folder is not in the ledger;
- a folder's intent or outcome has no reservation;
- a reservation disagrees with its intent, or a settlement with its telemetry;
- reserved evidence is missing;
- another real run holds the lock.

A cut-off tail that still has a valid hash chain is caught by reconciliation with the run folders.

**Audit.** Real smoke runs gain the check `cumulative_smoke_ledger_reconciles` (20 checks). Mock and dry runs never read or write the ledger. The smoke dry run reports the ledger status and adds an exhausted or broken ledger to its gate problems.

**Tests:**
- **Error diagnostics (12 test cases):** rate-limit 429 diagnostics; 4 quota/billing 429 variants (fatal); the runner stops on a quota 429; per-attempt diagnostics recorded; missing headers and missing response; malformed values; secrets never exposed (in diagnostics and in run files); legitimate codes such as `invalid_api_key` kept; auth and permission errors still fatal.
- **Cumulative ledger (14 test cases):** the real run migrated with 12 attempts and USD 0.52856; an exhausted allowance refuses before a network client, new folders cannot reset it, and closing and reopening the gate cannot reset it; the cumulative budget includes earlier reservations; attempts span run folders; 6 corruption variants fail closed; a missing ledger or unreconcilable folders fail closed; the lock blocks concurrent runs; an unsettled reservation is charged in full and the lock is released after a crash; mock and dry runs never touch the ledger.
- **Changed tests (3), now asserting the stricter cumulative behaviour:** a second run in the same results tree is refused rather than given a fresh 12 attempts; a budget below one attempt is refused before any folder exists rather than producing a stopped run; and the no-fallback test calls `execute` directly so its "nothing written" assertion still holds.

**Remaining limitations:**
1. If the ledger **and** the run folders are both deleted, the history is lost. The ledger protects against bypassing the limits through new folders, not against deleting the evidence.
2. Billing confirmations are not integrated. Worst-case reservations stay charged until a documented manual reconciliation entry type is added.
3. The ledger covers the smoke test only. The 180-source pilot still uses its per-run ledger, and should get the same treatment before it runs.
4. With the allowance exhausted, any further live smoke test needs a new decision: for example a documented new allowance with its own approval, after the cause of the 429s is resolved on the OpenAI account.

## 14. Confirmed cause of the 2026-12-15 failure and the 429 fix (Milestone 7G)

**Cause.** OpenAI Analytics records all 12 attempts of `hybrid_smoke_real_20261215T203344Z_37df1e` as HTTP 429 "Credit balance exhausted: The organization has no prepaid API credits remaining." It was not a rate limit.
- The runner at the time recognised only `insufficient_quota` as a fatal 429, so it retried a billing stop as `rate_limit`: 12 attempts instead of 1.
- Section 13's "cause could not be determined" is superseded by this.

**Fix.** `classify_429` applies a documented decision order:
1. A billing or quota code → fatal.
2. A rate-limit code or type → retryable.
3. A billing word in the code or type → fatal.
4. A specific billing phrase in the message → fatal; this covers credit exhaustion.
5. A rate-limit phrase in the message → retryable.
6. Rate-limit headers or `Retry-After` → retryable.
7. Anything else → `unclassified_429`, fatal.

Fatal 429s stop the run after one attempt. Rate limits keep their back-off, which waits at least `Retry-After`.

**Integrity.** The run folder, its audit and the smoke ledger are unchanged; the confirmed cause is recorded in `incident_2026-12-15_smoke_test_429_credit_exhaustion.md`.
