"""Specification of the future hybrid inference pilot (Milestone 7D: design only).

Nothing here calls a provider. ``plan_pilot`` turns a ``PilotSpec`` plus the
7A processed RAGTruth sources into a deterministic sample manifest (which
source gets which pilot partition, and the exact request each would send).
``check_execution_gate`` is the single point that decides whether a real
(non-mock) run may start; with the shipped defaults it always refuses.

Design decisions encoded here
-----------------------------
* Inputs come from **official-train RAGTruth sources only**; the official test
  split is never sampled, so it stays untouched for any later comparison with
  the historical RAGTruth results.
* Pilot train / validation / test partitions are drawn at the level of
  identical-context groups (same rule as 7C), stratified by task x source
  corpus, seeded. No group straddles partitions.
* The prompt is the original RAGTruth prompt of the source, sent verbatim as
  the user message (prompt version ``ragtruth-original-prompt-v1``); no system
  prompt. This keeps the task definition identical to the dataset's.
* Provider and model have **no defaults**. The six RAGTruth generators are not
  assumed to be available; whatever model is used is recorded as provided.
* No default paid execution path: ``approved`` is False by default and the gate
  also requires an explicit cost ceiling, an explicit request count and an
  operator acknowledgement string.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field, model_validator

from src.llm.base import LLMRequest
from src.llm.retry import RetryPolicy
from src.observability.ragtruth.inputs import TASKS, build_runtime_input
from src.schemas import StrictModel

SPEC_VERSION = "hybrid-pilot-spec-v1"
PROMPT_VERSION = "ragtruth-original-prompt-v1"
SYSTEM_PROMPT = ""            # RAGTruth prompts were single user messages
APPROVAL_PHRASE = "I approve a paid inference run of at most {n} requests and {cost} {currency}"

# What each task's request is built from (documentation + used by plan_pilot).
TASK_INPUT_SPECS: dict[str, dict[str, Any]] = {
    "QA": {
        "source_fields": ["prompt", "source_info.question", "source_info.passages"],
        "user_prompt": "source.prompt verbatim (contains the question and the retrieved passages)",
        "context_for_signals": "source_info.passages",
        "question_for_signals": "source_info.question",
        "corpora": ["MARCO"],
    },
    "Summary": {
        "source_fields": ["prompt", "source_info"],
        "user_prompt": "source.prompt verbatim ('Summarize the following news within N words: ...')",
        "context_for_signals": "source_info (article text)",
        "length_instruction": "'within N words' parsed from the prompt by the 7B extractor",
        "corpora": ["CNN/DM", "Recent News"],
    },
    "Data2txt": {
        "source_fields": ["prompt", "source_info"],
        "user_prompt": "source.prompt verbatim (instruction + JSON business record)",
        "context_for_signals": "flatten_structured(source_info)",
        "structured_data": "source_info (deep copy)",
        "corpora": ["Yelp"],
    },
}


class GenerationSettings(StrictModel):
    temperature: float | None = Field(default=None, ge=0, le=2)   # None = provider default, recorded as such
    top_p: float | None = Field(default=None, gt=0, le=1)
    max_output_tokens: int = Field(default=1024, ge=16, le=8192)
    timeout_seconds: float = Field(default=60.0, gt=0, le=600)


class RetrySettings(StrictModel):
    max_retries: int = Field(default=3, ge=0, le=10)
    initial_backoff_seconds: float = Field(default=2.0, ge=0)
    max_backoff_seconds: float = Field(default=60.0, ge=0)
    jitter: float = Field(default=0.1, ge=0, le=1)

    def policy(self) -> RetryPolicy:
        return RetryPolicy(max_retries=self.max_retries, initial_backoff_seconds=self.initial_backoff_seconds,
                           max_backoff_seconds=self.max_backoff_seconds, jitter_fraction=self.jitter)


class ExecutionGate(StrictModel):
    approved: bool = False
    max_requests: int | None = Field(default=None, ge=1)
    max_cost: float | None = Field(default=None, gt=0)
    currency: str | None = None
    acknowledgement: str | None = None      # must equal APPROVAL_PHRASE filled in


class PilotSpec(StrictModel):
    spec_version: str = SPEC_VERSION
    name: str = "ragtruth_hybrid_pilot"
    provider: str | None = None             # no default: must be configured explicitly
    model: str | None = None
    api_key_env: str | None = None          # NAME of the env var only; the value is never read here
    prompt_version: str = PROMPT_VERSION
    seed: int | None = None                 # no default: chosen and recorded before the run
    sources_per_task: dict[str, int] = Field(default_factory=lambda: {"QA": 60, "Summary": 60, "Data2txt": 60})
    partition_fractions: dict[str, float] = Field(
        default_factory=lambda: {"train": 0.6, "validation": 0.2, "test": 0.2})
    responses_per_source: int = Field(default=1, ge=1, le=5)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
    retry: RetrySettings = Field(default_factory=RetrySettings)
    pricing: dict[str, Any] | None = None   # verified prices only; see telemetry.derive_cost
    gate: ExecutionGate = Field(default_factory=ExecutionGate)

    @model_validator(mode="after")
    def _check(self) -> "PilotSpec":
        if set(self.sources_per_task) - set(TASKS):
            raise ValueError(f"unknown task in sources_per_task; allowed {TASKS}")
        if set(self.partition_fractions) != {"train", "validation", "test"}:
            raise ValueError("partition_fractions needs exactly train / validation / test")
        if abs(sum(self.partition_fractions.values()) - 1) > 1e-9 or min(self.partition_fractions.values()) <= 0:
            raise ValueError("partition fractions must be positive and sum to 1")
        return self

    @property
    def n_requests(self) -> int:
        return sum(self.sources_per_task.values()) * self.responses_per_source


class GateRefused(RuntimeError):
    """A real (non-mock) run is not allowed with this configuration."""


def check_execution_gate(spec: PilotSpec, provider_is_mock: bool, env: dict[str, str] | None = None,
                         phrase: str = APPROVAL_PHRASE) -> None:
    """Raise ``GateRefused`` unless a real run is explicitly configured AND approved.

    ``phrase`` is the acknowledgement template; the smoke test (7E stage 1) uses its own,
    so an approval written for one workflow can never open the other's gate.
    Mock providers always pass (they make no calls). Only the *presence* of the
    API key variable is checked; its value is never read into memory here.
    """
    if provider_is_mock:
        return
    env = os.environ if env is None else env
    problems = []
    if not spec.provider or not spec.model:
        problems.append("provider and model must be set explicitly")
    if spec.seed is None:
        problems.append("seed must be set")
    if not spec.api_key_env:
        problems.append("api_key_env (the variable NAME) must be set")
    elif spec.api_key_env not in env:
        problems.append(f"environment variable {spec.api_key_env} is not set")
    g = spec.gate
    if not g.approved:
        problems.append("gate.approved is false (a real run needs a separate, explicit user approval)")
    if g.max_requests is None or g.max_requests < spec.n_requests:
        problems.append(f"gate.max_requests must be set and cover the planned {spec.n_requests} requests "
                        "(it caps API attempts, retries included)")
    if g.max_cost is None or not g.currency:
        problems.append("gate.max_cost and gate.currency must be set")
    elif g.acknowledgement != phrase.format(n=g.max_requests, cost=g.max_cost, currency=g.currency):
        problems.append("gate.acknowledgement does not match the required approval phrase")
    if problems:
        raise GateRefused("real inference refused: " + "; ".join(problems))


def _stable_int(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def _context_hash(source: dict[str, Any]) -> str:
    ctx = build_runtime_input(source, "").context_text
    return hashlib.sha256((ctx or f"source:{source['source_id']}").encode("utf-8")).hexdigest()


def load_sources(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def plan_pilot(spec: PilotSpec, sources: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic pilot sample + partition manifest. Makes no calls.

    1. keep official-train sources of the requested tasks;
    2. group by identical context hash; within each task x corpus stratum, permute the
       sorted group keys with ``default_rng([seed, sha256(task|corpus)])``;
    3. take groups until the task quota is met, allocated to strata proportionally to
       their size (largest-remainder);
    4. assign the chosen groups to train / validation / test by the configured fractions.
    """
    if spec.seed is None:
        raise ValueError("plan_pilot needs an explicit seed")
    train = [s for s in sources if s.get("split") == "train" and s.get("task_type") in spec.sources_per_task]
    if any(s.get("split") not in ("train", "test") for s in sources):
        raise ValueError("unexpected split value in sources")
    groups: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = {}
    for s in train:
        groups.setdefault((s["task_type"], s.get("source") or "unknown"), {}).setdefault(_context_hash(s), []).append(s)

    items, counts = [], {}
    for task, quota in sorted(spec.sources_per_task.items()):
        strata = {k: v for k, v in groups.items() if k[0] == task}
        total = sum(len(v) for v in strata.values())
        if quota > total:
            raise ValueError(f"{task}: {quota} sources requested, {total} official-train groups available")
        raw = {k: quota * len(v) / total for k, v in strata.items()}
        alloc = {k: int(np.floor(x)) for k, x in raw.items()}
        for k in sorted(raw, key=lambda k: (-(raw[k] - alloc[k]), k))[: quota - sum(alloc.values())]:
            alloc[k] += 1
        chosen: list[tuple[str, list[dict[str, Any]]]] = []
        for k in sorted(strata):
            keys = sorted(strata[k])
            order = np.random.default_rng([spec.seed, _stable_int("|".join(k))]).permutation(len(keys))
            chosen += [(keys[i], strata[k][keys[i]]) for i in order[: alloc[k]]]
        # partition at group level, deterministic order
        order = np.random.default_rng([spec.seed, _stable_int(task + "|partition")]).permutation(len(chosen))
        n_val = int(round(spec.partition_fractions["validation"] * len(chosen)))
        n_test = int(round(spec.partition_fractions["test"] * len(chosen)))
        part = {}
        for rank, i in enumerate(order):
            part[i] = "validation" if rank < n_val else "test" if rank < n_val + n_test else "train"
        counts[task] = {p: 0 for p in ("train", "validation", "test")}
        for i, (ghash, members) in enumerate(chosen):
            src = sorted(members, key=lambda s: (len(s["source_id"]), s["source_id"]))[0]   # one source per group
            counts[task][part[i]] += 1
            for slot in range(spec.responses_per_source):
                items.append({"task_type": task, "source_id": src["source_id"], "source_corpus": src.get("source"),
                              "context_group": ghash[:16], "pilot_partition": part[i], "slot": slot,
                              "official_split": "train",
                              "prompt_sha256": hashlib.sha256(src["prompt"].encode("utf-8")).hexdigest()})
    items.sort(key=lambda r: (r["task_type"], r["pilot_partition"], len(r["source_id"]), r["source_id"], r["slot"]))
    return {"spec_version": spec.spec_version, "prompt_version": spec.prompt_version, "seed": spec.seed,
            "official_test_sources_used": 0, "n_items": len(items), "partition_counts_sources": counts,
            "items": items}


# ---- execution order (Milestone 7I) ------------------------------------------------------------------------
EXECUTION_ORDER_RULE = "pilot-execution-order-v1"
EXECUTION_ORDER_DESCRIPTION = (
    "Within each task, items are sorted by sha256('<seed>|pilot-execution-order-v1|<task>|<source_id>|<slot>') "
    "(ties impossible in practice; broken by source_id, slot); the tasks are then interleaved round-robin in "
    "sorted task-name order (Data2txt, QA, Summary), so any prefix of the order differs by at most one item per "
    "task. Inputs are the seed and item identifiers only: no labels, annotations, responses or historical "
    "outcomes. The order changes only WHEN an item is sent, never WHICH items are sent or their partitions.")


def _item_key(item: dict[str, Any]) -> tuple[str, str, int]:
    return (item["task_type"], item["source_id"], int(item["slot"]))


def execution_order(plan: dict[str, Any], seed: int | None = None) -> dict[str, Any]:
    """Deterministic, task-balanced sending order for the plan's items (``EXECUTION_ORDER_DESCRIPTION``).

    Returns a record for the run manifest: the rule, the seed, the ordered ``[task, source_id, slot]`` keys and
    their sha256. The plan itself (items, partitions, groups) is not touched."""
    seed = plan.get("seed") if seed is None else seed
    if seed is None:
        raise ValueError("execution_order needs an explicit seed")
    by_task: dict[str, list[tuple[str, str, int]]] = {}
    for it in plan["items"]:
        by_task.setdefault(it["task_type"], []).append(_item_key(it))
    keys = [_item_key(i) for i in plan["items"]]
    if len(keys) != len(set(keys)):
        raise ValueError("plan items are not unique by (task, source_id, slot)")

    def rank(k: tuple[str, str, int]) -> tuple[str, str, int]:
        h = hashlib.sha256(f"{seed}|{EXECUTION_ORDER_RULE}|{k[0]}|{k[1]}|{k[2]}".encode("utf-8")).hexdigest()
        return (h, k[1], k[2])

    queues = [sorted(by_task[t], key=rank) for t in sorted(by_task)]
    order: list[list[Any]] = []
    for i in range(max((len(q) for q in queues), default=0)):
        order += [list(q[i]) for q in queues if i < len(q)]
    return {"rule": EXECUTION_ORDER_RULE, "description": EXECUTION_ORDER_DESCRIPTION, "seed": seed,
            "n_items": len(order), "keys": order,
            "keys_sha256": hashlib.sha256(json.dumps(order, separators=(",", ":")).encode("utf-8")).hexdigest()}


def order_items(items: list[Any], order: dict[str, Any] | None, key: Any = _item_key) -> list[Any]:
    """``items`` in the recorded execution order; ``order=None`` (runs created before 7I) keeps plan order.
    Refuses an order that is not exactly a permutation of the items."""
    if order is None:
        return list(items)
    pos = {tuple(k): i for i, k in enumerate(order["keys"])}
    have = [key(x) for x in items]
    if len(pos) != len(order["keys"]) or set(pos) != set(have) or len(have) != len(set(have)):
        raise ValueError("the recorded execution order is not a permutation of the planned items")
    return sorted(items, key=lambda x: pos[key(x)])


def build_request(spec: PilotSpec, source: dict[str, Any], model: str | None = None) -> LLMRequest:
    """The exact request for one source (the original RAGTruth prompt, verbatim)."""
    m = model or spec.model
    if not m:
        raise ValueError("no model configured")
    if not isinstance(source.get("prompt"), str) or not source["prompt"].strip():
        raise ValueError(f"source {source.get('source_id')} has no prompt")
    g = spec.generation
    return LLMRequest(system_prompt=SYSTEM_PROMPT, user_prompt=source["prompt"], model=m,
                      temperature=g.temperature, top_p=g.top_p, max_output_tokens=g.max_output_tokens,
                      timeout_seconds=g.timeout_seconds)


def make_run_id(spec: PilotSpec, kind: Literal["mock", "real"], stamp: str) -> str:
    """'hybrid_<kind>_<UTC stamp>_<6 hex of the spec hash>'; the kind is part of the id."""
    h = hashlib.sha256(spec.model_dump_json().encode("utf-8")).hexdigest()[:6]
    return f"hybrid_{kind}_{stamp}_{h}"


def pilot_config_template() -> dict[str, Any]:
    """The YAML/JSON template written to the design folder (all real-run fields unset)."""
    return json.loads(PilotSpec().model_dump_json())


def spec_from_config(config: dict[str, Any]) -> PilotSpec:
    """PilotSpec from ``config['hybrid_experiment']['pilot']`` (unknown keys are rejected)."""
    return PilotSpec(**(config.get("hybrid_experiment", {}).get("pilot") or {}))
