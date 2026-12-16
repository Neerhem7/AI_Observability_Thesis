"""Real-inference pilot runner for the hybrid experiment (Milestone 7E).

Safe by default:

* ``dry-run`` (the default command) plans the sample, builds every request,
  records the exact parameters that *would* be sent and the conservative cost
  bound, and writes them to ``results/experiments/hybrid/dry_run/``. It never
  constructs a network client (the OpenAI request body is built by the real
  ``OpenAIProvider.build_kwargs`` on a client object that raises if used).
* ``execute`` with a real provider requires ALL of: the 7D execution gate
  (provider, model, seed, key-variable present, ``gate.approved``, request
  limit, USD ceiling, acknowledgement phrase), complete cited pricing for the
  configured model, the ``--confirm-real-run`` flag, and supported generation
  parameters. ``execute --mock`` runs the same loop on ``MockProvider`` into a
  separate ``mock/`` folder; every record is marked simulated.

Per request: budget/limit pre-flight -> intent record (fsync) -> instrumented
call (7D) -> telemetry / response / failure records (fsync) -> ledger. The run
stops on a fatal provider error (authentication, permission, quota, unknown
model, configuration), after ``max_consecutive_failures`` failed requests, or
when the next request's worst case would exceed the remaining budget or the
attempt limit. Resume continues an existing folder without re-sending any
request that has an outcome or an unresolved in-flight intent.

Only ``ragtruth_sources.jsonl`` (prompts and source inputs) is read. Historical
responses, labels and spans are never loaded, so nothing historical can reach
a request, a stored record or the annotation export.

    python -m src.experiments.hybrid.pilot_runner dry-run
    python -m src.experiments.hybrid.pilot_runner execute --mock
    python -m src.experiments.hybrid.pilot_runner execute --confirm-real-run [--resume RUN_DIR]
    python -m src.experiments.hybrid.pilot_runner audit RUN_DIR

Stage 1 smoke test (exactly three sources, one per task, separate gate and folder):

    python -m src.experiments.hybrid.pilot_runner smoke-dry-run
    python -m src.experiments.hybrid.pilot_runner smoke-execute --mock
    python -m src.experiments.hybrid.pilot_runner smoke-execute --confirm-real-run [--resume RUN_DIR]

The smoke test reuses the same planning, request, budget, retry, telemetry and audit
code; only the selection (one pilot-train source per task), the gate
(``hybrid_experiment.smoke_test.gate`` with its own acknowledgement phrase) and the
results folder (``<results_dir>/smoke_test/``) differ. It can never fall back to the
full pilot: a missing ``smoke_test`` section is an error, a plan other than exactly
three sources is refused, and a pilot gate approval cannot open the smoke gate (or
the reverse).
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import logging
import os
import random
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Literal

from pydantic import Field

from src.llm.base import FATAL_KINDS, LLMProvider, LLMRequest
from src.llm.mock_provider import MockProvider
from src.llm.retry import RetryPolicy
from src.observability.ragtruth.inputs import build_runtime_input
from src.schemas import StrictModel

from . import cumulative_ledger as cl
from . import integrity as ig
from . import smoke_ledger as sl
from .budget import (Ledger, attempt_cost_bound, input_token_upper_bound, normalise_pricing,
                     require_complete_pricing)
from .experiment_spec import (APPROVAL_PHRASE, PROMPT_VERSION, SYSTEM_PROMPT, ExecutionGate, GateRefused, PilotSpec,
                              _context_hash, build_request, check_execution_gate, execution_order, load_sources,
                              order_items, plan_pilot, spec_from_config)
from .features import FAMILIES, audit_family, family_allowlist
from .instrumentation import Clock, instrumented_call, request_id, sha256_text
from .telemetry import DataOrigin, OperationalTelemetry

logger = logging.getLogger(__name__)

RUNNER_VERSION = "hybrid-pilot-runner-v1"
KINDS = ("real", "mock", "dry_run")
REQUEST_TEMPLATE = {"prompt_version": PROMPT_VERSION, "instructions": None,
                    "input": "{source.prompt}  (the original RAGTruth prompt of the source, verbatim)"}
TEMPLATE_SHA256 = hashlib.sha256(json.dumps(REQUEST_TEMPLATE, sort_keys=True).encode()).hexdigest()
EXPECTED_QUALITY_COUNTS = {"QA": 42, "Summary": 38, "Data2txt": 47}
EXPECTED_OPERATIONAL_COUNT = 11
ANNOTATION_EXPORT_KEYS = {"annotation_item_id", "task_type", "instruction_prompt", "question", "context_text",
                          "structured_data", "response_text", "response_sha256", "guidelines_version"}
# built by concatenation so that the file names never appear literally in this module (checked below)
HISTORICAL_FILES = tuple("ragtruth_" + x for x in ("responses.jsonl", "spans.csv", "exclusions.jsonl"))
F = {"config": "config.json", "manifest": "source_manifest.json", "template": "request_template.json",
     "requests": "requests.jsonl", "intents": "intents.jsonl", "telemetry": "telemetry.jsonl",
     "responses": "responses.jsonl", "failures": "failures.jsonl", "cost": "cost_report.json",
     "audit": "integrity_audit.json", "summary": "run_summary.json", "export": "annotation_export.jsonl",
     "preflight": "preflight.json", "hashes": "file_hashes.json"}

Support = Literal["supported", "unsupported", "unknown"]

# ---- Stage 1 smoke test. Hard ceilings: the config may lower them, never raise them (raising needs a code change).
MODES = ("pilot", "smoke_test", "validation")
SMOKE_TASKS = ("QA", "Summary", "Data2txt")
SMOKE_MAX_SOURCES = 3
SMOKE_MAX_ATTEMPTS_CEILING = 12
SMOKE_MAX_COST_CEILING = 1.00
SMOKE_HARD_CEILINGS = {"max_attempts": SMOKE_MAX_ATTEMPTS_CEILING, "max_cost": SMOKE_MAX_COST_CEILING}
SMOKE_APPROVAL_PHRASE = ("I approve a paid smoke test of exactly 3 sources with at most {n} requests "
                         "and {cost} {currency}")
# ---- Full pilot (7F). Cumulative across all real pilot runs; the config may lower these, never raise them.
PILOT_MAX_SOURCES = 180                  # 60 QA + 60 Summary + 60 Data2txt, one response each
PILOT_MAX_ATTEMPTS_CEILING = 720         # 180 sources x 4 attempts (first + 3 retries)
PILOT_MAX_COST_CEILING = 40.00           # USD; above the 33.38 worst case of all 720 attempts (7E dry run).
#                                          A safety ceiling, not a budget: gate.max_cost stays unset until the user sets it.
PILOT_HARD_CEILINGS = {"max_sources": PILOT_MAX_SOURCES, "max_attempts": PILOT_MAX_ATTEMPTS_CEILING,
                       "max_cost": PILOT_MAX_COST_CEILING}
# Fresh approval: the phrase names the current ledger head, so an acknowledgement goes stale as soon as any
# real pilot activity is recorded (including the start of the approved run itself).
PILOT_APPROVAL_PHRASE = ("I approve a paid pilot run of at most {n} requests and {cost} {currency} "
                         "from ledger state {head}")
SMOKE_SELECTION_METHOD = ("from the full pilot's deterministic plan (same seed, same context grouping), keep the "
                          "items in pilot partition 'train'; per task pick the one with the smallest "
                          "sha256('<selection_seed>|smoke_test|<task>|<source_id>'). Uses only source ids: no "
                          "label, span, historical response or score is read.")
# ---- One-request validation (Milestone 7K). Its own gate, phrase, ledger and folder; the hard ceilings are
# code constants (the config may lower the cost, never raise anything). One attempt EVER, across all runs:
# a success, a failure and an interrupted (uncertain) request all consume it; raising it needs a code change.
VALIDATION_SOURCE_ID = "15384"           # official-train QA source outside the 180-source pilot (checked at plan time)
VALIDATION_TASK = "QA"
VALIDATION_MAX_SOURCES = 1
VALIDATION_MAX_ATTEMPTS_CEILING = 1
VALIDATION_MAX_COST_CEILING = 0.10
VALIDATION_HARD_CEILINGS = {"max_sources": VALIDATION_MAX_SOURCES, "max_attempts": VALIDATION_MAX_ATTEMPTS_CEILING,
                            "max_cost": VALIDATION_MAX_COST_CEILING}
VALIDATION_APPROVAL_PHRASE = "I approve exactly one paid validation request of at most {cost:.2f} {currency}"
VALIDATION_SELECTION_METHOD = ("fixed source id (approved by the user): official-train QA source 15384; verified at "
                               "plan time to be outside the full pilot plan's sources AND context groups. Uses only "
                               "source ids and prompt-context hashes: no label, span, response or score is read.")
MODE_DIRS = {"smoke_test": "smoke_test", "validation": "validation"}   # results subfolder per non-pilot mode
RUN_PREFIX = {("pilot", "real"): "hybrid_real_pilot", ("pilot", "mock"): "hybrid_mock_pilot",
              ("pilot", "dry_run"): "hybrid_dryrun_pilot", ("smoke_test", "real"): "hybrid_smoke_real",
              ("smoke_test", "mock"): "hybrid_smoke_mock", ("smoke_test", "dry_run"): "hybrid_smoke_dryrun",
              ("validation", "real"): "hybrid_validation_real", ("validation", "mock"): "hybrid_validation_mock",
              ("validation", "dry_run"): "hybrid_validation_dryrun"}


class Capabilities(StrictModel):
    """What the configured model is documented to accept. Only 'supported' parameters may be sent."""
    temperature: Support = "unknown"
    top_p: Support = "unknown"
    source: str | None = None


class RunnerSettings(StrictModel):
    results_dir: str = "results/experiments/hybrid"
    input_overhead_tokens: int = Field(default=64, ge=0)
    max_input_tokens_for_pricing_tier: int | None = Field(default=None, ge=1)
    max_consecutive_failures: int = Field(default=3, ge=1)
    capabilities: Capabilities = Field(default_factory=Capabilities)


class SmokeSettings(StrictModel):
    """``hybrid_experiment.smoke_test``: one pilot-train source per task, its own gate."""
    selection_seed: int
    max_sources: Literal[3] = SMOKE_MAX_SOURCES
    gate: ExecutionGate = Field(default_factory=ExecutionGate)


class ValidationSettings(StrictModel):
    """``hybrid_experiment.validation``: exactly one fixed source, one attempt, its own gate (7K)."""
    source_id: Literal["15384"] = VALIDATION_SOURCE_ID
    task_type: Literal["QA"] = VALIDATION_TASK
    gate: ExecutionGate = Field(default_factory=ExecutionGate)


class ValidationConfigError(ValueError):
    """The validation section is missing, or exceeds the hard ceilings."""


class ValidationPlanError(ValueError):
    """The validation source is not an official-train QA source isolated from the full pilot."""


class ValidationRefused(GateRefused):
    """A validation option that could re-send a request (resume / retry) was requested; nothing is sent."""


class PilotConfigError(ValueError):
    """The pilot configuration exceeds the code-level ceilings."""


class SmokeConfigError(ValueError):
    """The smoke-test section is missing, or exceeds the hard ceilings."""


class SmokePlanError(ValueError):
    """The smoke plan is not exactly one official-train source per task."""


class UnsupportedParameter(ValueError):
    """A generation parameter is configured that the model is not documented to support."""


class ResumeMismatch(ValueError):
    """The configuration or sample changed since the run started."""


class RetryAfterPending(GateRefused):
    """7I: a provider's Retry-After recorded by an earlier session has not elapsed yet; nothing is sent."""


def _parse_utc(value: Any) -> datetime | None:
    try:
        dt = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return dt if dt.tzinfo is not None else None


def retry_not_before(folders: list[Path]) -> tuple[datetime, Path] | None:
    """The latest ``retry_not_before_utc`` recorded in these run folders' failures (7I), or None.

    A record whose value cannot be read fails closed: it is treated as "wait", never as "send now"."""
    latest: tuple[datetime, Path] | None = None
    for folder in folders:
        for rec in _jsonl(Path(folder) / F["failures"]):
            if rec.get("retry_not_before_utc") is None:
                continue
            when = _parse_utc(rec["retry_not_before_utc"])
            if when is None:
                raise RetryAfterPending(f"{folder}: unreadable retry_not_before_utc in failures.jsonl; refusing to "
                                        "send before the provider's requested time can be established")
            if latest is None or when > latest[0]:
                latest = (when, Path(folder))
    return latest


def check_retry_not_before(root: Path, kind: str, resume_dir: Path | None, now: datetime) -> None:
    """Refuse a session (new or resumed) before a Retry-After recorded by any run of the same kind and mode has
    elapsed: the provider's limit applies to the account, not to one request. Read only; runs before anything
    is appended to a ledger and before any network client exists."""
    base = Path(root) / kind
    folders = sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []
    if resume_dir is not None and Path(resume_dir) not in folders:
        folders.append(Path(resume_dir))
    hit = retry_not_before(folders)
    if hit is not None and now < hit[0]:
        wait = (hit[0] - now).total_seconds()
        raise RetryAfterPending(f"the provider asked not to retry before {hit[0].isoformat()} (Retry-After recorded "
                                f"in {hit[1].name}); {wait:.0f}s remain. Nothing was sent; start again after that time")


def load_settings(config: dict[str, Any]) -> tuple[PilotSpec, RunnerSettings, Path]:
    hx = config["hybrid_experiment"]
    return spec_from_config(config), RunnerSettings(**(hx.get("runner") or {})), Path(hx["sources_file"])


def load_smoke(config: dict[str, Any]) -> SmokeSettings:
    raw = (config.get("hybrid_experiment") or {}).get("smoke_test")
    if not raw:
        raise SmokeConfigError("hybrid_experiment.smoke_test is not configured (the smoke test never falls back to "
                               "the full pilot)")
    sm = SmokeSettings(**raw)
    g = sm.gate
    if g.max_requests is not None and g.max_requests > SMOKE_MAX_ATTEMPTS_CEILING:
        raise SmokeConfigError(f"smoke_test.gate.max_requests {g.max_requests} exceeds the hard ceiling "
                               f"{SMOKE_MAX_ATTEMPTS_CEILING}")
    if g.max_cost is not None and g.max_cost > SMOKE_MAX_COST_CEILING:
        raise SmokeConfigError(f"smoke_test.gate.max_cost {g.max_cost} exceeds the hard ceiling "
                               f"{SMOKE_MAX_COST_CEILING}")
    if g.currency is not None and g.currency != "USD":
        raise SmokeConfigError("smoke_test.gate.currency must be USD")
    return sm


def load_validation(config: dict[str, Any]) -> ValidationSettings:
    raw = (config.get("hybrid_experiment") or {}).get("validation")
    if not raw:
        raise ValidationConfigError("hybrid_experiment.validation is not configured (validation never falls back to "
                                    "the pilot or the smoke test)")
    v = ValidationSettings(**raw)
    g = v.gate
    if g.max_requests is not None and g.max_requests != VALIDATION_MAX_ATTEMPTS_CEILING:
        raise ValidationConfigError(f"validation.gate.max_requests must be exactly {VALIDATION_MAX_ATTEMPTS_CEILING} "
                                    f"(hard ceiling), not {g.max_requests}")
    if g.max_cost is not None and g.max_cost > VALIDATION_MAX_COST_CEILING:
        raise ValidationConfigError(f"validation.gate.max_cost {g.max_cost} exceeds the hard ceiling "
                                    f"{VALIDATION_MAX_COST_CEILING}")
    if g.currency is not None and g.currency != "USD":
        raise ValidationConfigError("validation.gate.currency must be USD")
    return v


def validation_plan(spec: PilotSpec, sources_list: list[dict[str, Any]], val: ValidationSettings) -> dict[str, Any]:
    """Exactly one item: the fixed validation source, verified to be official-train QA and isolated from the full
    pilot plan (neither its source id nor its context group is among the plan's)."""
    full = plan_pilot(spec, sources_list)
    by_id = {s["source_id"]: s for s in sources_list}
    src = by_id.get(val.source_id)
    if src is None:
        raise ValidationPlanError(f"validation source {val.source_id} is not in the sources file")
    group = _context_hash(src)[:16]
    problems = []
    if src.get("split") != "train":
        problems.append(f"source {val.source_id} is official '{src.get('split')}', not 'train'")
    if src.get("task_type") != val.task_type:
        problems.append(f"source {val.source_id} is task '{src.get('task_type')}', not '{val.task_type}'")
    if any(i["source_id"] == val.source_id for i in full["items"]):
        problems.append(f"source {val.source_id} is in the full pilot plan")
    if any(i["context_group"] == group for i in full["items"]):
        problems.append(f"source {val.source_id} shares context group {group} with the full pilot plan")
    if not isinstance(src.get("prompt"), str) or not src["prompt"].strip():
        problems.append(f"source {val.source_id} has no prompt")
    if problems:
        raise ValidationPlanError("validation plan refused: " + "; ".join(problems))
    item = {"task_type": val.task_type, "source_id": val.source_id, "source_corpus": src.get("source"),
            "context_group": group, "pilot_partition": "outside_pilot", "slot": 0, "official_split": "train",
            "prompt_sha256": hashlib.sha256(src["prompt"].encode("utf-8")).hexdigest()}
    return {"mode": "validation", "spec_version": full["spec_version"], "prompt_version": full["prompt_version"],
            "seed": full["seed"], "selection_method": VALIDATION_SELECTION_METHOD,
            "isolation": {"in_full_pilot_sources": False, "in_full_pilot_context_groups": False,
                          "full_pilot_items_checked": len(full["items"])},
            "full_pilot_manifest_sha256": canonical_sha(full), "official_test_sources_used": 0, "n_items": 1,
            "partition_counts_sources": {val.task_type: {"outside_pilot": 1}}, "items": [item]}


def check_validation_plan(plan: dict[str, Any]) -> None:
    items = plan.get("items", [])
    if (len(items) != VALIDATION_MAX_SOURCES or items[0]["source_id"] != VALIDATION_SOURCE_ID
            or items[0]["task_type"] != VALIDATION_TASK or items[0]["slot"] != 0
            or items[0]["official_split"] != "train"):
        raise ValidationPlanError(f"validation plan refused: exactly one item ({VALIDATION_TASK} "
                                  f"{VALIDATION_SOURCE_ID}, official-train, slot 0) is required")


def smoke_plan(spec: PilotSpec, sources_list: list[dict[str, Any]], smoke: SmokeSettings) -> dict[str, Any]:
    """Exactly one source per task, drawn from the full pilot plan's 'train' partition (see SMOKE_SELECTION_METHOD)."""
    full = plan_pilot(spec, sources_list)
    items = []
    for task in SMOKE_TASKS:
        cands = [i for i in full["items"] if i["task_type"] == task and i["pilot_partition"] == "train"
                 and i["slot"] == 0]
        if not cands:
            raise SmokePlanError(f"{task}: no pilot-train source available")
        items.append(min(cands, key=lambda i: hashlib.sha256(
            f"{smoke.selection_seed}|smoke_test|{task}|{i['source_id']}".encode("utf-8")).hexdigest()))
    plan = {"mode": "smoke_test", "spec_version": full["spec_version"], "prompt_version": full["prompt_version"],
            "seed": full["seed"], "selection_seed": smoke.selection_seed, "selection_method": SMOKE_SELECTION_METHOD,
            "selected_from": "full pilot plan, pilot partition 'train'", "full_pilot_manifest_sha256":
            canonical_sha(full), "official_test_sources_used": 0, "n_items": len(items),
            "partition_counts_sources": {t: {"train": 1, "validation": 0, "test": 0} for t in SMOKE_TASKS},
            "items": items}
    check_smoke_plan(plan)
    return plan


def check_smoke_plan(plan: dict[str, Any]) -> None:
    items = plan["items"]
    problems = []
    if len(items) != SMOKE_MAX_SOURCES:
        problems.append(f"{len(items)} items planned, exactly {SMOKE_MAX_SOURCES} required")
    if sorted(i["task_type"] for i in items) != sorted(SMOKE_TASKS):
        problems.append(f"tasks {[i['task_type'] for i in items]} are not one each of {list(SMOKE_TASKS)}")
    if len({i["source_id"] for i in items}) != len(items) or len({i["context_group"] for i in items}) != len(items):
        problems.append("sources / context groups are not distinct")
    if any(i["official_split"] != "train" or i["pilot_partition"] != "train" or i["slot"] != 0 for i in items):
        problems.append("every smoke source must be official-train, pilot-train, slot 0")
    if problems:
        raise SmokePlanError("smoke plan refused: " + "; ".join(problems))


@dataclass
class ModeContext:
    """Everything that differs between the full pilot and the smoke test; the loop itself is shared."""
    mode: str
    spec: PilotSpec
    settings: RunnerSettings
    sources_file: Path
    smoke: SmokeSettings | None
    validation: ValidationSettings | None = None

    @property
    def is_pilot(self) -> bool:
        return self.smoke is None and self.validation is None

    @property
    def gate(self) -> ExecutionGate:
        return self.smoke.gate if self.smoke else self.validation.gate if self.validation else self.spec.gate

    @property
    def scope(self) -> cl.Scope:
        return cl.SMOKE if self.smoke else cl.VALIDATION if self.validation else cl.PILOT

    @property
    def hard_ceilings(self) -> dict[str, Any]:
        return (SMOKE_HARD_CEILINGS if self.smoke else VALIDATION_HARD_CEILINGS if self.validation
                else PILOT_HARD_CEILINGS)

    def phrase_for(self, ledger_head: str | None) -> str:
        if self.smoke:
            return SMOKE_APPROVAL_PHRASE
        if self.validation:
            return VALIDATION_APPROVAL_PHRASE
        return PILOT_APPROVAL_PHRASE.replace("{head}", (ledger_head or "unavailable")[:16])

    @property
    def phrase(self) -> str:
        """The acknowledgement template for the CURRENT ledger state (pilot) or the fixed smoke / validation phrase."""
        return self.phrase_for(cl.head(self.results_root()) if self.is_pilot else None)

    def required_acknowledgement(self, ledger_head: str | None = None) -> str | None:
        g = self.gate
        if None in (g.max_requests, g.max_cost, g.currency):
            return None
        tmpl = self.phrase if ledger_head is None else self.phrase_for(ledger_head)
        return tmpl.format(n=g.max_requests, cost=g.max_cost, currency=g.currency)

    def limits(self) -> dict[str, Any]:
        """Cumulative limits: the configured gate values, never above the hard ceilings."""
        g, c = self.gate, self.hard_ceilings
        lim = {"max_attempts": min(g.max_requests or c["max_attempts"], c["max_attempts"]),
               "max_cost": min(g.max_cost or c["max_cost"], c["max_cost"])}
        if self.is_pilot:
            lim["max_sources"] = min(self.spec.n_requests, c["max_sources"])
        elif self.validation:
            lim["max_sources"] = c["max_sources"]
        return lim

    def gate_spec(self) -> PilotSpec:
        """The spec the gate is checked against: the smoke gate must cover 3 requests, the pilot gate all of them."""
        if self.validation:
            return self.spec.model_copy(update={"gate": self.validation.gate,
                                                "sources_per_task": {self.validation.task_type: 1},
                                                "responses_per_source": 1})
        if not self.smoke:
            return self.spec
        return self.spec.model_copy(update={"gate": self.smoke.gate,
                                            "sources_per_task": {t: 1 for t in SMOKE_TASKS},
                                            "responses_per_source": 1})

    def check_gate(self, env: dict[str, str]) -> None:
        check_execution_gate(self.gate_spec(), provider_is_mock=False, env=env, phrase=self.phrase)

    def plan(self, sources_list: list[dict[str, Any]]) -> dict[str, Any]:
        if self.validation:
            return validation_plan(self.spec, sources_list, self.validation)
        return smoke_plan(self.spec, sources_list, self.smoke) if self.smoke else plan_pilot(self.spec, sources_list)

    def check_plan(self, plan: dict[str, Any]) -> None:
        if self.smoke:
            check_smoke_plan(plan)
        elif self.validation:
            check_validation_plan(plan)

    def extra(self) -> dict[str, Any] | None:
        if self.validation:
            return {"mode": "validation", "validation": json.loads(self.validation.model_dump_json(exclude={"gate"}))}
        return ({"mode": "smoke_test", "smoke": json.loads(self.smoke.model_dump_json(exclude={"gate"}))}
                if self.smoke else None)

    @property
    def ledger_key(self) -> str:
        return {"pilot": "cumulative_pilot_ledger", "smoke_test": "cumulative_smoke_ledger",
                "validation": "cumulative_validation_ledger"}[self.mode]

    def results_root(self) -> Path:
        base = Path(self.settings.results_dir)
        return base / MODE_DIRS[self.mode] if self.mode in MODE_DIRS else base


def check_pilot_ceilings(spec: PilotSpec) -> None:
    g = spec.gate
    if spec.n_requests > PILOT_MAX_SOURCES:
        raise PilotConfigError(f"the pilot plans {spec.n_requests} source responses; the ceiling is {PILOT_MAX_SOURCES}")
    if g.max_requests is not None and g.max_requests > PILOT_MAX_ATTEMPTS_CEILING:
        raise PilotConfigError(f"pilot.gate.max_requests {g.max_requests} exceeds the hard ceiling "
                               f"{PILOT_MAX_ATTEMPTS_CEILING}")
    if g.max_cost is not None and g.max_cost > PILOT_MAX_COST_CEILING:
        raise PilotConfigError(f"pilot.gate.max_cost {g.max_cost} exceeds the hard ceiling {PILOT_MAX_COST_CEILING}")
    if g.currency is not None and g.currency != "USD":
        raise PilotConfigError("pilot.gate.currency must be USD")


def mode_context(config: dict[str, Any], mode: str = "pilot") -> ModeContext:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    spec, settings, sources_file = load_settings(config)
    if mode == "pilot":
        check_pilot_ceilings(spec)
    return ModeContext(mode, spec, settings, sources_file, load_smoke(config) if mode == "smoke_test" else None,
                       load_validation(config) if mode == "validation" else None)


def pilot_approval_phrase(n: int, cost: float, currency: str, ledger_head: str | None) -> str:
    return PILOT_APPROVAL_PHRASE.replace("{head}", (ledger_head or "unavailable")[:16]).format(
        n=n, cost=cost, currency=currency)


def check_generation_params(spec: PilotSpec, caps: Capabilities) -> None:
    for name in ("temperature", "top_p"):
        if getattr(spec.generation, name) is not None and getattr(caps, name) != "supported":
            raise UnsupportedParameter(
                f"generation.{name} is set but runner.capabilities.{name} is '{getattr(caps, name)}'; "
                f"leave it null (provider default, not sent) or document support first")


# ---------------------------------------------------------------------------------------------- requests
class _NoNetworkClient:
    """Stands in for the OpenAI client when only the request body is needed."""

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError("network client used during a dry run")


def body_builder(spec: PilotSpec, provider: LLMProvider | None) -> Callable[[LLMRequest], dict[str, Any]]:
    """Exact request body: the provider's own builder when it has one (OpenAI), else the non-null fields."""
    if provider is not None and hasattr(provider, "build_kwargs"):
        return provider.build_kwargs
    if provider is None and spec.provider == "openai":
        from src.llm.openai_provider import OpenAIProvider   # imports nothing from the SDK when a client is given
        return OpenAIProvider(spec.model, client=_NoNetworkClient()).build_kwargs

    def generic(r: LLMRequest) -> dict[str, Any]:
        d = {k: v for k, v in dataclasses.asdict(r).items() if v is not None and v is not False and v != ""}
        return {"model": d.pop("model"), "input": d.pop("user_prompt"), **({"instructions": d.pop("system_prompt")}
                if "system_prompt" in d else {}), **d}
    return generic


def canonical_sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


@dataclass
class Prepared:
    item: dict[str, Any]
    source: dict[str, Any]
    request: LLMRequest
    request_id: str
    parameters_sent: dict[str, Any]
    request_sha256: str
    prompt_sha256: str
    input_bound: int
    attempt_bound: float | None

    def metadata(self) -> dict[str, Any]:
        return {"request_id": self.request_id, "source_id": self.item["source_id"], "task_type": self.item["task_type"],
                "source_corpus": self.item["source_corpus"], "context_group": self.item["context_group"],
                "pilot_partition": self.item["pilot_partition"], "slot": self.item["slot"],
                "model": self.request.model, "prompt_version": PROMPT_VERSION, "template_sha256": TEMPLATE_SHA256,
                "prompt_sha256": self.prompt_sha256, "request_sha256": self.request_sha256,
                "parameters_sent": self.parameters_sent, "system_prompt_sent": bool(self.request.system_prompt),
                "preflight_input_token_upper_bound": self.input_bound,
                "preflight_attempt_cost_bound": self.attempt_bound}


def prepare(spec: PilotSpec, settings: RunnerSettings, plan: dict[str, Any], sources: dict[str, dict[str, Any]],
            run_id: str, model: str, builder: Callable[[LLMRequest], dict[str, Any]],
            pricing_1k: dict[str, Any] | None) -> list[Prepared]:
    out = []
    for it in plan["items"]:
        src = sources[it["source_id"]]
        req = build_request(spec, src, model=model)
        body = builder(req)
        params = {k: v for k, v in body.items() if k not in ("input", "instructions")}
        ib = input_token_upper_bound([req.system_prompt, req.user_prompt], settings.input_overhead_tokens)
        bound = (attempt_cost_bound(ib, spec.generation.max_output_tokens, pricing_1k)
                 if pricing_1k and pricing_1k.get("input_per_1k_tokens") is not None else None)
        out.append(Prepared(it, src, req, request_id(run_id, it["task_type"], it["source_id"], it["slot"], req),
                            params, canonical_sha(body), sha256_text(req.user_prompt), ib, bound))
    return out


# ---------------------------------------------------------------------------------------------- files
def _append(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True, default=str, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _write(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str, ensure_ascii=False) + "\n", encoding="utf-8")


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def spec_hash(spec: PilotSpec, settings: RunnerSettings, extra: dict[str, Any] | None = None) -> str:
    """Hash of everything that defines the sample and the requests (the gate / budget may change on resume).
    ``extra`` (smoke-test selection settings) is included only when given, so pilot hashes are unchanged."""
    obj = {"spec": json.loads(spec.model_dump_json(exclude={"gate"})),
           "runner": json.loads(settings.model_dump_json()), "runner_version": RUNNER_VERSION}
    if extra is not None:
        obj["extra"] = extra
    return canonical_sha(obj)


def new_run_dir(settings: RunnerSettings, kind: str, spec: PilotSpec, stamp: str | None = None,
                ctx: ModeContext | None = None) -> tuple[str, Path]:
    if kind not in KINDS:
        raise ValueError(kind)
    mode = ctx.mode if ctx else "pilot"
    extra = ctx.extra() if ctx else None
    root = ctx.results_root() if ctx else Path(settings.results_dir)
    run_id = f"{RUN_PREFIX[(mode, kind)]}_{stamp or _stamp()}_{spec_hash(spec, settings, extra)[:6]}"
    folder = root / kind / run_id
    if folder.exists():
        raise FileExistsError(f"{folder} exists; runs are never overwritten")
    return run_id, folder


def manifest_for(plan: dict[str, Any], ctx: ModeContext) -> dict[str, Any]:
    """The run manifest: the plan unchanged, plus (full pilot only, 7I) the recorded task-balanced execution
    order. Smoke runs (three sources, one per task) keep plan order and their pre-7I manifest format."""
    return {**plan, "execution_order": execution_order(plan)} if ctx.is_pilot else plan


def _prepared_key(p: Prepared) -> tuple[str, str, int]:
    return (p.item["task_type"], p.item["source_id"], int(p.item["slot"]))


def check_resume_manifest(stored: dict[str, Any], plan: dict[str, Any]) -> dict[str, Any] | None:
    """Resume check: the stored plan must equal today's, and a recorded execution order must be reproduced.
    Returns the order to follow (None = a run created before 7I: it keeps the plan order it started with)."""
    recorded = stored.get("execution_order")
    if {k: v for k, v in stored.items() if k != "execution_order"} != json.loads(json.dumps(plan)):
        raise ResumeMismatch("the source manifest would differ")
    if recorded is not None and recorded != json.loads(json.dumps(execution_order(plan, recorded.get("seed")))):
        raise ResumeMismatch("the recorded execution order is not reproduced from the plan")
    return recorded


def file_hashes(folder: Path) -> dict[str, str]:
    return {p.name: ig.sha256_file(p) for p in sorted(folder.iterdir()) if p.is_file() and p.name != F["hashes"]}


# ---------------------------------------------------------------------------------------------- plan checks
def plan_checks(plan: dict[str, Any], sources: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    items = plan["items"]
    not_train = sorted({i["source_id"] for i in items if sources.get(i["source_id"], {}).get("split") != "train"})
    by_group: dict[str, set] = {}
    src_by_group: dict[str, set] = {}
    for i in items:
        by_group.setdefault(i["context_group"], set()).add(i["pilot_partition"])
        src_by_group.setdefault(i["context_group"], set()).add(i["source_id"])
    straddle = sorted(g for g, s in by_group.items() if len(s) > 1)
    multi = sorted(g for g, s in src_by_group.items() if len(s) > 1)
    keys = [(i["source_id"], i["slot"]) for i in items]
    regroup = sorted(i["source_id"] for i in items
                     if _context_hash(sources[i["source_id"]])[:16] != i["context_group"])
    return [ig._r("official_test_sources_excluded", not not_train and plan.get("official_test_sources_used") == 0,
                  {"non_train_sources": not_train}),
            ig._r("context_groups_within_one_partition", not straddle, straddle),
            ig._r("one_source_per_context_group", not multi, multi),
            ig._r("context_group_hash_reproduced", not regroup, regroup),
            ig._r("unique_source_slot_items", len(keys) == len(set(keys)), len(keys))]


def feature_allowlist_check() -> dict[str, Any]:
    counts, ok = {}, True
    for task, n in EXPECTED_QUALITY_COUNTS.items():
        for fam in FAMILIES:
            cols = family_allowlist(fam, task)
            audit_family(cols, fam, task)
            counts[f"{task}/{fam}"] = len(cols)
        ok &= (counts[f"{task}/quality_only"] == n and counts[f"{task}/operational_only"] == EXPECTED_OPERATIONAL_COUNT
               and counts[f"{task}/hybrid"] == n + EXPECTED_OPERATIONAL_COUNT)
    return ig._r("feature_allowlists_unchanged", ok, counts)


def no_historical_inputs_check() -> dict[str, Any]:
    here = Path(__file__).resolve().parent
    hits = [f"{m}: {h}" for m in ("pilot_runner.py", "experiment_spec.py", "budget.py")
            for h in HISTORICAL_FILES if h in (here / m).read_text(encoding="utf-8")]
    return ig._r("runner_never_reads_historical_responses_or_labels", not hits, hits)


# ---------------------------------------------------------------------------------------------- dry run
def _base_files(folder: Path, spec: PilotSpec, settings: RunnerSettings, sources_file: Path, plan: dict[str, Any],
                prepared: list[Prepared], run_id: str, kind: str, provider_info: dict[str, Any],
                pricing_1k: dict[str, Any] | None, ctx: ModeContext) -> None:
    folder.mkdir(parents=True)
    if kind == "mock":
        (folder / "SIMULATED_DATA.txt").write_text(
            "SIMULATED DATA. MockProvider only: no language model was called; responses are placeholders and "
            "no token, latency-under-load or cost value is real. Never mix with real runs.\n", encoding="utf-8")
    _write(folder / F["config"], {
        "run_id": run_id, "kind": kind, "data_origin": {"real": "real", "mock": "simulated", "dry_run": None}[kind],
        "runner_version": RUNNER_VERSION, "spec": json.loads(spec.model_dump_json()),
        "runner": json.loads(settings.model_dump_json()), "spec_hash": spec_hash(spec, settings, ctx.extra()),
        "mode": ctx.mode, "smoke": json.loads(ctx.smoke.model_dump_json()) if ctx.smoke else None,
        **({"validation": json.loads(ctx.validation.model_dump_json())} if ctx.validation else {}),
        "effective_gate_limits": {"max_requests": ctx.gate.max_requests, "max_cost": ctx.gate.max_cost,
                                  "currency": ctx.gate.currency, "approved": ctx.gate.approved},
        "pricing_normalised": pricing_1k, "provider": provider_info,
        "sources_file": str(sources_file), "sources_file_sha256": ig.sha256_file(sources_file),
        "created_utc": datetime.now(timezone.utc).isoformat()})
    _write(folder / F["manifest"], manifest_for(plan, ctx))
    _write(folder / F["template"], {"template": REQUEST_TEMPLATE, "template_sha256": TEMPLATE_SHA256,
                                    "system_prompt": SYSTEM_PROMPT or None,
                                    "excluded_from_requests": ["historical responses", "hallucination labels",
                                                               "annotated spans", "human annotations",
                                                               "evaluation results", "official test sources"]})
    for p in prepared:
        _append(folder / F["requests"], p.metadata())


def dry_run(config: dict[str, Any], stamp: str | None = None, env: dict[str, str] | None = None,
            mode: str = "pilot") -> dict[str, Any]:
    """Plan + exact request bodies + cost bounds + gate status. Never creates a network client."""
    ctx = mode_context(config, mode)
    spec, settings, sources_file = ctx.spec, ctx.settings, ctx.sources_file
    check_generation_params(spec, settings.capabilities)
    sources_list = load_sources(sources_file)
    sources = {s["source_id"]: s for s in sources_list}
    plan = ctx.plan(sources_list)
    ctx.check_plan(plan)
    pricing = normalise_pricing(spec.pricing)
    try:
        pricing_ok, pricing_problem = require_complete_pricing(spec.pricing, spec.model or ""), None
    except ValueError as e:
        pricing_ok, pricing_problem = None, str(e)
    run_id, folder = new_run_dir(settings, "dry_run", spec, stamp, ctx)
    prepared = prepare(spec, settings, plan, sources, run_id, spec.model or "unset-model", body_builder(spec, None),
                       pricing_ok or pricing)
    try:
        ctx.check_gate(os.environ if env is None else env)
        gate = {"would_allow_real_run": True, "problems": []}
    except GateRefused as e:
        gate = {"would_allow_real_run": False, "problems": str(e).removeprefix("real inference refused: ").split("; ")}
    g = ctx.gate
    gate["gate_section"] = {"pilot": "hybrid_experiment.pilot.gate", "smoke_test": "hybrid_experiment.smoke_test.gate",
                            "validation": "hybrid_experiment.validation.gate"}[ctx.mode]
    gate["required_acknowledgement"] = (ctx.required_acknowledgement()
                                        if None not in (g.max_requests, g.max_cost, g.currency) else
                                        "set gate.max_requests, gate.max_cost and gate.currency first")
    if pricing_problem:
        gate["problems"].append(pricing_problem)
        gate["would_allow_real_run"] = False
    bounds = [p.attempt_bound for p in prepared]
    tries = VALIDATION_MAX_ATTEMPTS_CEILING if ctx.validation else 1 + spec.retry.max_retries
    preflight = {
        "planned_requests": len(prepared), "max_attempts_per_request": tries,
        "max_attempts_total": len(prepared) * tries,
        "input_token_upper_bound_total": sum(p.input_bound for p in prepared),
        "input_token_upper_bound_max": max((p.input_bound for p in prepared), default=0),
        "max_output_tokens_per_attempt": spec.generation.max_output_tokens,
        "cost_upper_bound_first_attempts": None if None in bounds else round(sum(bounds), 6),
        "cost_upper_bound_with_all_retries": None if None in bounds else round(sum(bounds) * tries, 6),
        "currency": (pricing or {}).get("currency"),
        "note": ("upper bounds (UTF-8 bytes >= tokens; full max_output_tokens every attempt), not estimates; "
                 "actual cost is reconciled from provider-reported usage after each request"),
        "pricing_tier_violations": [p.request_id for p in prepared if settings.max_input_tokens_for_pricing_tier
                                    and p.input_bound > settings.max_input_tokens_for_pricing_tier],
        "gate": gate}
    # cumulative ledger status (read only: no lock, nothing written); problems close the would-be gate
    lim = ctx.limits()
    cst = cl.status(ctx.results_root(), ctx.hard_ceilings, lim, ctx.scope)
    preflight[ctx.ledger_key] = cst
    cum_problem = cst.get("problem")
    if not cum_problem:
        entries = cl.load_entries(ctx.results_root(), ctx.hard_ceilings, ctx.scope)
        cum_problem = cumulative_allowance_problem(lim, cl.replay(entries),
                                                   min(bounds) if bounds and None not in bounds else None, ctx)
        if not cum_problem and ctx.is_pilot:
            cum_problem = pilot_source_problem(lim, cl.source_owners(entries), prepared, None)
    if cum_problem:
        gate["problems"].append(cum_problem)
        gate["would_allow_real_run"] = False
    if ctx.is_pilot:
        preflight["hard_ceilings"] = PILOT_HARD_CEILINGS
    if ctx.validation:
        b1 = preflight["cost_upper_bound_first_attempts"]
        preflight.update({
            "mode": "validation", "max_sources": VALIDATION_MAX_SOURCES, "max_attempts_ever": 1,
            "retries": 0, "max_api_attempts_configured": g.max_requests, "max_cost_configured": g.max_cost,
            "hard_ceilings": VALIDATION_HARD_CEILINGS,
            "worst_case_reservation": b1,
            "worst_case_within_hard_ceiling": None if b1 is None else b1 <= VALIDATION_MAX_COST_CEILING,
            "worst_case_within_configured_cost": None if b1 is None or g.max_cost is None else b1 <= g.max_cost})
        if b1 is not None and b1 > VALIDATION_MAX_COST_CEILING:
            gate["problems"].append(f"worst case {b1} exceeds the validation hard ceiling {VALIDATION_MAX_COST_CEILING}")
            gate["would_allow_real_run"] = False
    if ctx.smoke:
        b1 = preflight["cost_upper_bound_first_attempts"]
        preflight.update({
            "mode": "smoke_test", "max_sources": SMOKE_MAX_SOURCES, "max_api_attempts_configured": g.max_requests,
            "max_cost_configured": g.max_cost, "hard_ceilings": {"max_api_attempts": SMOKE_MAX_ATTEMPTS_CEILING,
                                                                 "max_cost_usd": SMOKE_MAX_COST_CEILING},
            # the runner sends at most min(4 per source, remaining attempts, what the remaining budget covers)
            "cost_upper_bound_within_attempt_limit": None if None in bounds or g.max_requests is None else round(
                max(bounds) * g.max_requests, 6),
            "first_attempts_fit_budget": None if b1 is None or g.max_cost is None else b1 <= g.max_cost})
    _base_files(folder, spec, settings, sources_file, plan, prepared, run_id, "dry_run",
                {"provider": spec.provider, "model": spec.model, "network_client_created": False}, pricing_ok or pricing,
                ctx)
    checks = plan_checks(plan, sources) + [feature_allowlist_check(), no_historical_inputs_check()]
    if ctx.smoke:
        checks.append(smoke_plan_check(folder, sources_file))
    if ctx.validation:
        checks.append(validation_plan_check(folder, sources_file))
    _write(folder / F["preflight"], preflight)
    checks.append(ig.scan_for_credentials([folder], env))
    summary = {"run_id": run_id, "kind": "dry_run", "mode": ctx.mode, "api_calls_made": 0,
               "planned_requests": len(prepared),
               "planned_sources": [{k: p.item[k] for k in ("task_type", "source_id", "source_corpus", "official_split",
                                                          "pilot_partition", "context_group")} for p in prepared],
               "model": spec.model, "provider": spec.provider, "generation_parameters_sent": (
                   {k: v for k, v in prepared[0].parameters_sent.items() if k != "model"} if prepared else None),
               "partition_counts_sources": plan["partition_counts_sources"], "seed": spec.seed,
               "preflight": {k: v for k, v in preflight.items() if k != "gate"}, "gate": gate,
               "checks": checks, "all_checks_passed": all(c["ok"] for c in checks)}
    _write(folder / F["summary"], summary)
    _write(folder / F["hashes"], file_hashes(folder))
    summary["folder"] = str(folder)
    return summary


# ---------------------------------------------------------------------------------------------- execution
def make_real_provider(spec: PilotSpec) -> LLMProvider:
    if spec.provider != "openai":
        raise GateRefused(f"no real provider implemented for {spec.provider!r}")
    from src.llm.openai_provider import OpenAIProvider
    return OpenAIProvider(spec.model, api_key_env=spec.api_key_env)   # reads the key itself; never logged


def _state(folder: Path) -> dict[str, Any]:
    tel = _jsonl(folder / F["telemetry"])
    intents = _jsonl(folder / F["intents"])
    outcome = {}
    for e in tel:
        outcome.setdefault(e["request_id"], []).append(e)
    done_keys = {(e["request_id"], e["round"]) for e in tel}
    uncertain = [i for i in intents if (i["request_id"], i["round"]) not in done_keys]
    return {"telemetry": tel, "outcome": outcome, "uncertain": uncertain}


def _rebuild_ledger(folder: Path, max_cost: float | None, max_requests: int | None,
                    bounds: dict[str, float | None]) -> Ledger:
    led = Ledger(max_cost, max_requests)
    st = _state(folder)
    for e in st["telemetry"]:
        t = e["telemetry"]
        led.record(e["request_id"], t["attempts"], t["failed_attempts"], t["cost"], bounds.get(e["request_id"]) or 0.0)
    for i in st["uncertain"]:
        led.record(i["request_id"], i["allowed_attempts"], i["allowed_attempts"], None,
                   bounds.get(i["request_id"]) or 0.0, note="in-flight at interruption: charged in full")
    return led


def smoke_limits(ctx: ModeContext) -> dict[str, Any]:
    """Cumulative smoke limits: the configured gate values, never above the hard ceilings."""
    return ctx.limits()


def _preflight_items(ctx: ModeContext, pricing_1k: dict[str, Any] | None) -> list[Prepared]:
    """The planned requests with their worst-case bounds, built without any network client."""
    sources_list = load_sources(ctx.sources_file)
    plan = ctx.plan(sources_list)
    ctx.check_plan(plan)
    return prepare(ctx.spec, ctx.settings, plan, {s["source_id"]: s for s in sources_list}, "preflight",
                   ctx.spec.model or "unset-model", body_builder(ctx.spec, None), pricing_1k)


def _smoke_min_bound(ctx: ModeContext, pricing_1k: dict[str, Any] | None) -> float | None:
    """Smallest worst-case attempt cost among the planned requests (no network client: dry body builder)."""
    if not pricing_1k:
        _preflight_items(ctx, None)
        return None
    bounds = [p.attempt_bound for p in _preflight_items(ctx, pricing_1k) if p.attempt_bound is not None]
    return min(bounds) if bounds else None


def cumulative_allowance_problem(limits: dict[str, Any], totals: Any, min_bound: float | None,
                                 ctx: ModeContext | None = None) -> str | None:
    what = {"pilot": "pilot", "smoke_test": "smoke-test", "validation": "validation"}[ctx.mode if ctx else "smoke_test"]
    if totals.attempts_used >= limits["max_attempts"]:
        return (f"cumulative {what} attempt limit exhausted: {totals.attempts_used}/{limits['max_attempts']} "
                f"API attempts already used across all real {what} runs")
    remaining = limits["max_cost"] - totals.committed
    if min_bound is None or remaining + 1e-12 < min_bound:
        return (f"cumulative {what} budget exhausted: {totals.committed:.6f} of {limits['max_cost']} USD "
                f"reserved; the cheapest next attempt could cost up to {min_bound}")
    return None


def pilot_source_problem(limits: dict[str, Any], owners: dict[str, str], prepared: list[Prepared],
                         resume_run_id: str | None) -> str | None:
    """A new run needs at least one planned source that no real pilot run has reserved yet, and room under the
    cumulative source cap. Sources reserved by another run are never re-sent (the loop skips them); the
    documented recovery for their failed / uncertain rounds is resuming THAT run."""
    if resume_run_id is not None:
        return None
    keys = [cl.source_key(p.item["source_id"], p.item["slot"]) for p in prepared]
    if len(owners) >= limits["max_sources"]:
        return f"cumulative pilot source limit reached ({len(owners)}/{limits['max_sources']} sources)"
    if keys and all(k in owners for k in keys):
        runs = sorted(set(owners[k] for k in keys))
        return (f"all {len(keys)} planned sources were already sent by real pilot run(s) {runs}; a new run never "
                "re-sends them. Documented recovery: resume that run (--resume RUN_DIR, optionally "
                "--retry-failed / --retry-uncertain)")
    return None


def execute(config: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """See ``_execute``. Holds the cumulative smoke ledger lock (if any) until the run ends, however it ends."""
    with contextlib.ExitStack() as stack:
        return _execute(config, stack=stack, **kwargs)


def _execute(config: dict[str, Any], *, stack: contextlib.ExitStack, provider: LLMProvider | None = None,
             use_mock: bool = False, confirm_real_run: bool = False, resume_dir: Path | None = None,
             retry_uncertain: bool = False, retry_failed: bool = False, env: dict[str, str] | None = None,
             clock: Clock | None = None, sleep: Callable[[float], None] = time.sleep, stamp: str | None = None,
             mode: str = "pilot") -> dict[str, Any]:
    ctx = mode_context(config, mode)
    spec, settings, sources_file = ctx.spec, ctx.settings, ctx.sources_file
    if ctx.validation and (resume_dir is not None or retry_uncertain or retry_failed):
        # 7K: one attempt ever. Nothing may resume, retry a failure or re-send an uncertain request
        raise ValidationRefused("validation mode refuses --resume, --retry-failed and --retry-uncertain: its single "
                                "attempt is never re-sent (a further attempt needs an approved code change)")
    env = os.environ if env is None else env
    check_generation_params(spec, settings.capabilities)
    if provider is None:
        provider = MockProvider() if use_mock else None
    is_mock = bool(provider is not None and provider.is_mock)
    if use_mock and not is_mock:
        raise GateRefused("--mock requested but the provider is not a mock")
    clock = clock or Clock()
    # 7I: never send before a provider's recorded Retry-After has elapsed (read only; before any ledger append)
    check_retry_not_before(ctx.results_root(), "mock" if is_mock else "real", resume_dir, clock.utc_now())
    # simulated runs carry no prices at all: no cost and no dollar bounds can appear in them
    pricing_1k = None if is_mock else normalise_pricing(spec.pricing)
    cum: cl.CumulativeLedger | None = None       # real runs only; mock / dry runs never touch a ledger
    if not is_mock:
        ctx.check_gate(env)
        if not confirm_real_run:
            raise GateRefused("real execution needs the explicit --confirm-real-run flag")
        pricing_1k = require_complete_pricing(spec.pricing, spec.model)
        if ctx.gate.currency != pricing_1k["currency"]:
            raise GateRefused(f"gate currency {ctx.gate.currency} differs from pricing currency {pricing_1k['currency']}")
        # lock + verify + reconcile the cumulative ledger, then refuse a stale approval, an exhausted
        # allowance or a duplicate source, all BEFORE any network client exists (fail closed)
        cum = stack.enter_context(cl.open_ledger(ctx.results_root(), ctx.hard_ceilings, ctx.scope))
        if ctx.is_pilot and ctx.gate.acknowledgement != ctx.required_acknowledgement(cum.head):
            raise cl.PilotLedgerError("the pilot acknowledgement does not name the current ledger state "
                                      f"{cum.head[:16]}: approval must be renewed after any recorded activity")
        pre = _preflight_items(ctx, pricing_1k)
        bounds_pre = [p.attempt_bound for p in pre if p.attempt_bound is not None]
        problem = cumulative_allowance_problem(ctx.limits(), cum.totals(), min(bounds_pre) if bounds_pre else None, ctx)
        if not problem and ctx.validation and cum.totals().attempts_used:
            problem = "the validation attempt has already been used; a further attempt needs an approved code change"
        if not problem and ctx.is_pilot:
            resume_id = None
            if resume_dir is not None:
                try:
                    rcfg = json.loads((Path(resume_dir) / F["config"]).read_text(encoding="utf-8"))
                    resume_id = rcfg["run_id"]
                except (OSError, ValueError, KeyError) as e:
                    raise cl.PilotLedgerError(f"cannot read the run to resume: {e}") from e
                if (rcfg.get("kind"), rcfg.get("mode", "pilot")) != ("real", ctx.mode):
                    raise ResumeMismatch(f"run is a '{rcfg.get('kind')}' '{rcfg.get('mode', 'pilot')}' run; this is "
                                         f"a real '{ctx.mode}' execution: they never share a folder")
            problem = pilot_source_problem(ctx.limits(), cum.source_owners(), pre, resume_id)
        if problem:
            raise ctx.scope.error(problem)
        if provider is None:
            provider = make_real_provider(spec)
        if provider.model != spec.model:
            raise GateRefused(f"provider model {provider.model!r} differs from configured {spec.model!r}")
    kind = "mock" if is_mock else "real"
    model = provider.model
    sources_list = load_sources(sources_file)
    sources = {s["source_id"]: s for s in sources_list}
    plan = ctx.plan(sources_list)
    ctx.check_plan(plan)                # smoke: exactly three sources, one per task; validation: exactly one

    if resume_dir is None:
        run_id, folder = new_run_dir(settings, kind, spec, stamp, ctx)
        prepared = prepare(spec, settings, plan, sources, run_id, model, body_builder(spec, provider), pricing_1k)
        order_record = manifest_for(plan, ctx).get("execution_order")
        if cum is not None:
            cum.append("run_open", run_id=run_id, migrated=False)     # before the folder exists
            cum.append("session", run_id=run_id, action="new", retry_uncertain=retry_uncertain,
                       retry_failed=retry_failed)
        _base_files(folder, spec, settings, sources_file, plan, prepared, run_id, kind, provider.describe(), pricing_1k,
                    ctx)
    else:
        folder = Path(resume_dir)
        cfg = json.loads((folder / F["config"]).read_text(encoding="utf-8"))
        if cfg["kind"] != kind:
            raise ResumeMismatch(f"run is '{cfg['kind']}', provider is '{kind}': real and simulated never mix")
        if cfg.get("mode", "pilot") != ctx.mode:
            raise ResumeMismatch(f"run is a '{cfg.get('mode', 'pilot')}' run, command is '{ctx.mode}': "
                                 "the smoke test and the full pilot never share a folder")
        if cfg["spec_hash"] != spec_hash(spec, settings, ctx.extra()):
            raise ResumeMismatch("sample / request configuration changed since the run started")
        order_record = check_resume_manifest(json.loads((folder / F["manifest"]).read_text(encoding="utf-8")), plan)
        if cfg["sources_file_sha256"] != ig.sha256_file(sources_file):
            raise ResumeMismatch("the sources file changed")
        run_id = cfg["run_id"]
        if cum is not None and not cum.has_run(run_id):
            raise ctx.scope.error(f"run {run_id} is not in the cumulative {ctx.scope.name} ledger")
        prepared = prepare(spec, settings, plan, sources, run_id, model, body_builder(spec, provider), pricing_1k)
        stored = {r["request_id"]: r["request_sha256"] for r in _jsonl(folder / F["requests"])}
        if stored != {p.request_id: p.request_sha256 for p in prepared}:
            raise ResumeMismatch("request bodies would differ from the recorded ones")
        if cum is not None:
            cum.append("session", run_id=run_id, action="resume", retry_uncertain=retry_uncertain,
                       retry_failed=retry_failed)

    bounds = {p.request_id: p.attempt_bound for p in prepared}
    ledger = _rebuild_ledger(folder, ctx.gate.max_cost, ctx.gate.max_requests, bounds)
    if cum is not None:
        # this run may only use what the cumulative ledger has left (ledger totals >= this folder's view)
        lim, tot = ctx.limits(), cum.totals()
        ledger.max_requests = lim["max_attempts"] - (tot.attempts_used - ledger.attempts_used)
        ledger.max_cost = lim["max_cost"] - (tot.committed - ledger.committed)
    st = _state(folder)
    uncertain_ids = {i["request_id"] for i in st["uncertain"]}
    base_policy = spec.retry.policy()
    pending_wait = 0.0      # 7I: a permitted Retry-After still owed from the previous request's final attempt
    stop_reason, consecutive, sent, skipped = None, 0, 0, {"done": 0, "failed_kept": 0, "uncertain_kept": 0}
    # distinct sources ever sent in this run (all sessions); the smoke test caps it at three
    max_sources = SMOKE_MAX_SOURCES if ctx.smoke else VALIDATION_MAX_SOURCES if ctx.validation else None
    touched = {e["request_id"] for e in st["telemetry"]} | uncertain_ids
    # 7I: send in the recorded task-balanced order (pre-7I runs: plan order). Which requests are skipped, resumed
    # or retried is decided per request id exactly as before, so the order never causes a duplicate.
    for p in order_items(prepared, order_record, key=_prepared_key):
        prev = st["outcome"].get(p.request_id, [])
        if any(e["telemetry"]["request_success"] for e in prev):
            skipped["done"] += 1
            continue
        if prev and not retry_failed:
            skipped["failed_kept"] += 1
            continue
        if p.request_id in uncertain_ids and not retry_uncertain:
            skipped["uncertain_kept"] += 1
            continue
        if max_sources is not None and p.request_id not in touched and len(touched) >= max_sources:
            stop_reason = f"source limit reached ({max_sources} distinct sources)"
            break
        key = cl.source_key(p.item["source_id"], p.item["slot"])
        if cum is not None and not ctx.smoke:      # defence in depth: never a second run's source, never past the cap
            owners = cum.source_owners()
            if owners.get(key, run_id) != run_id:           # sent by another run: never duplicated here
                skipped["owned_by_other_run"] = skipped.get("owned_by_other_run", 0) + 1
                continue
            if key not in owners and len(owners) >= ctx.limits()["max_sources"]:
                stop_reason = f"cumulative pilot source limit reached ({len(owners)} sources)"
                break
        if settings.max_input_tokens_for_pricing_tier and p.input_bound > settings.max_input_tokens_for_pricing_tier:
            stop_reason = f"{p.request_id}: input bound {p.input_bound} exceeds the configured pricing tier"
            break
        bound = p.attempt_bound if p.attempt_bound is not None else 0.0
        if not is_mock and p.attempt_bound is None:
            stop_reason = "no cost bound (pricing incomplete)"
            break
        allowed, why = ledger.allowed_attempts(1 + base_policy.max_retries, bound)
        if ctx.validation:       # 7K: exactly one attempt, no retries, whatever the error
            allowed = min(allowed, VALIDATION_MAX_ATTEMPTS_CEILING)
            if sent:
                stop_reason = "validation: one request only"
                break
        if allowed < 1:
            stop_reason = why
            break
        policy = dataclasses.replace(base_policy, max_retries=allowed - 1)
        if pending_wait > 0:     # 7I: the previous request's final attempt asked to wait; never send earlier
            sleep(pending_wait)
            pending_wait = 0.0
        rnd = len(prev) + sum(1 for i in st["uncertain"] if i["request_id"] == p.request_id)
        if cum is not None:      # durable reservation BEFORE the intent and the network call
            cum.append("reserve", run_id=run_id, request_id=p.request_id, round=rnd, allowed_attempts=allowed,
                       attempt_bound=p.attempt_bound, migrated=False, source_key=key,
                       request_sha256=p.request_sha256)
        _append(folder / F["intents"], {"request_id": p.request_id, "round": rnd, "allowed_attempts": allowed,
                                        "attempt_bound": p.attempt_bound,
                                        "utc": datetime.now(timezone.utc).isoformat()})
        res = instrumented_call(provider, p.request, policy, run_id=run_id, task=p.item["task_type"],
                                source_id=p.item["source_id"], slot=p.item["slot"], pricing=pricing_1k,
                                clock=clock, sleep=sleep, rng=random.Random(f"{run_id}|{p.request_id}|{rnd}"))
        sent += 1
        touched.add(p.request_id)
        t = res.telemetry
        if t.request_id != p.request_id:
            raise RuntimeError("request id mismatch")   # defensive: ids are computed identically
        _append(folder / F["telemetry"], {"request_id": p.request_id, "round": rnd, "source_id": p.item["source_id"],
                                          "task_type": p.item["task_type"],
                                          "pilot_partition": p.item["pilot_partition"],
                                          "telemetry": json.loads(t.model_dump_json())})
        if res.response is not None:
            r = res.response
            _append(folder / F["responses"], {
                "request_id": p.request_id, "round": rnd, "response_text": r.text,
                "response_sha256": sha256_text(r.text), "provider_response_id": r.response_id,
                "finish_reason": r.finish_reason, "resolved_model": r.resolved_model,
                "usage_details_provider_reported": (r.metadata or {}).get("usage_details"),
                "data_origin": t.data_origin.value})
            consecutive = 0
        else:
            # error messages are NOT stored: provider messages can echo (masked) key fragments
            _append(folder / F["failures"], {
                "request_id": p.request_id, "round": rnd, "final_error_kind": t.final_error_kind,
                "http_status": t.http_status, "attempts": t.attempts,
                "attempt_error_kinds": [a.error_kind for a in t.attempt_log],
                "attempt_error_diagnostics": [a.error_diagnostics for a in t.attempt_log],
                "retry_after_wait_exceeded_seconds": res.retry_after_exceeded_seconds,
                "retry_after_pending_seconds": res.retry_after_pending_seconds,
                "retry_not_before_utc": _not_before(clock, res),
                "data_origin": t.data_origin.value})
            pending_wait = res.retry_after_pending_seconds or 0.0
            consecutive += 1
        if cum is not None:      # after telemetry and response / failure records
            cum.append("settle", run_id=run_id, request_id=p.request_id, round=rnd, attempts=t.attempts,
                       failed_attempts=t.failed_attempts, reported_cost=t.cost, success=t.request_success,
                       migrated=False,
                       response_sha256=sha256_text(res.response.text) if res.response is not None else None)
        ledger.record(p.request_id, t.attempts, t.failed_attempts, t.cost, bound)
        if not t.request_success and t.final_error_kind in {k.value for k in FATAL_KINDS}:
            stop_reason = f"fatal provider error: {t.final_error_kind}"
            break
        if not t.request_success and res.retry_after_exceeded_seconds is not None:
            # 7I: never retry before the provider's requested time; stop the whole run (the limit is shared by
            # all requests) and leave this request as a recorded failure that a later session can resume
            stop_reason = (f"provider requested a {res.retry_after_exceeded_seconds:g}s wait (Retry-After), longer "
                           f"than the permitted {base_policy.max_backoff_seconds:g}s: request {p.request_id} is "
                           "recorded as failed; resume later with --resume RUN_DIR --retry-failed")
            break
        if consecutive >= settings.max_consecutive_failures:
            stop_reason = f"{consecutive} consecutive failed requests"
            break
    cum_summary = cl.summary(cum.entries, ctx.limits()) if cum is not None else None
    return finalise(folder, sources_file, prepared, ledger, stop_reason, sent, skipped, env, cum_summary,
                    ledger_key=ctx.ledger_key)


def _not_before(clock: Clock, res: Any) -> str | None:
    """7I: the earliest time any request may be sent again, when the provider's Retry-After was not waited."""
    owed = res.retry_after_exceeded_seconds or res.retry_after_pending_seconds
    if not owed:
        return None
    return (clock.utc_now() + timedelta(seconds=owed)).isoformat()


def write_annotation_export(folder: Path, prepared: list[Prepared]) -> int:
    """Blind package for human annotators: input + response only (no model, telemetry, source id,
    partition, historical labels or predictions). Order is a hash permutation, not task order."""
    by_id = {p.request_id: p for p in prepared}
    rows = []
    for r in _jsonl(folder / F["responses"]):
        p = by_id[r["request_id"]]
        inp = build_runtime_input(p.source, r["response_text"])
        rows.append({"annotation_item_id": r["request_id"], "task_type": inp.task_type,
                     "instruction_prompt": p.request.user_prompt, "question": inp.question,
                     "context_text": inp.context_text, "structured_data": inp.structured_data,
                     "response_text": r["response_text"], "response_sha256": r["response_sha256"],
                     "guidelines_version": "hybrid-annotation-v1"})
    rows.sort(key=lambda x: hashlib.sha256(x["annotation_item_id"].encode()).hexdigest())
    path = folder / F["export"]
    path.write_text("".join(json.dumps(x, sort_keys=True, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    return len(rows)


def finalise(folder: Path, sources_file: Path, prepared: list[Prepared], ledger: Ledger, stop_reason: str | None,
             sent: int, skipped: dict[str, int], env: dict[str, str] | None,
             cumulative: dict[str, Any] | None = None, ledger_key: str | None = None) -> dict[str, Any]:
    n_export = write_annotation_export(folder, prepared)
    tel = _jsonl(folder / F["telemetry"])
    by_task: dict[str, dict[str, Any]] = {}
    for e in tel:
        t = e["telemetry"]
        d = by_task.setdefault(e["task_type"], {"requests": 0, "succeeded": 0, "input_tokens": 0, "output_tokens": 0,
                                                "reconciled_cost": 0.0, "requests_without_usage": 0})
        d["requests"] += 1
        d["succeeded"] += int(t["request_success"])
        if t["input_tokens"] is None:
            d["requests_without_usage"] += 1
        d["input_tokens"] += t["input_tokens"] or 0
        d["output_tokens"] += t["output_tokens"] or 0
        d["reconciled_cost"] += t["cost"] or 0.0
    cfg = json.loads((folder / F["config"]).read_text(encoding="utf-8"))
    ledger_key = ledger_key or ("cumulative_smoke_ledger" if cfg.get("mode") == "smoke_test"
                                else "cumulative_pilot_ledger")
    _write(folder / F["cost"], {"ledger": ledger.summary(), "by_task": by_task, "pricing": cfg["pricing_normalised"],
                                "entries": ledger.entries,
                                ledger_key: cumulative,
                                "note": ("reconciled_cost = provider-reported usage x configured prices; "
                                         "unreconciled_bound = conservative bound charged for attempts without "
                                         "reported usage (they may or may not have been billed)")})
    audit = audit_run(folder, sources_file, env)
    _write(folder / F["audit"], audit)
    planned = {p.request_id for p in prepared}
    succeeded = {e["request_id"] for e in tel if e["telemetry"]["request_success"]}
    summary = {"run_id": cfg["run_id"], "kind": cfg["kind"], "mode": cfg.get("mode", "pilot"),
               "data_origin": cfg["data_origin"],
               "status": "complete" if succeeded >= planned else ("stopped" if stop_reason else "incomplete"),
               "stop_reason": stop_reason, "requests_sent_this_session": sent, "skipped_this_session": skipped,
               "planned": len(planned), "succeeded": len(succeeded),
               "failed_outcomes": sum(1 for e in tel if not e["telemetry"]["request_success"]),
               "unresolved_in_flight": len(_state(folder)["uncertain"]), "annotation_export_items": n_export,
               "cost": ledger.summary(), "audit_passed": audit["all_passed"],
               ledger_key: cumulative,
               "updated_utc": datetime.now(timezone.utc).isoformat()}
    _write(folder / F["summary"], summary)
    _write(folder / F["hashes"], file_hashes(folder))
    summary["folder"] = str(folder)
    return summary


# ---------------------------------------------------------------------------------------------- audit
def audit_run(folder: Path, sources_file: Path, env: dict[str, str] | None = None) -> dict[str, Any]:
    folder = Path(folder)
    cfg = json.loads((folder / F["config"]).read_text(encoding="utf-8"))
    plan = json.loads((folder / F["manifest"]).read_text(encoding="utf-8"))
    sources = {s["source_id"]: s for s in load_sources(sources_file)}
    reqs = {r["request_id"]: r for r in _jsonl(folder / F["requests"])}
    tel = _jsonl(folder / F["telemetry"])
    resp = _jsonl(folder / F["responses"])
    export = _jsonl(folder / F["export"])
    checks = plan_checks(plan, sources)
    records = [OperationalTelemetry(**e["telemetry"]) for e in tel]
    origin_expected = {"real": DataOrigin.REAL, "mock": DataOrigin.SIMULATED}.get(cfg["kind"])
    checks.append(ig.check_single_origin(records))
    mode = cfg.get("mode", "pilot")
    checks.append(ig._r("origin_matches_run_kind", all(t.data_origin == origin_expected for t in records)
                        and cfg["run_id"].startswith(RUN_PREFIX[(mode, cfg["kind"])] + "_")
                        and folder.parent.name == cfg["kind"]
                        and (folder.parent.parent.name == MODE_DIRS[mode] if mode in MODE_DIRS
                             else folder.parent.parent.name not in MODE_DIRS.values()),
                        {"kind": cfg["kind"], "mode": mode}))
    if mode == "smoke_test":
        checks.append(smoke_plan_check(folder, sources_file))
    if mode == "validation":
        checks.append(validation_plan_check(folder, sources_file))
    if cfg["kind"] == "real":
        scope, ceil, name = {"smoke_test": (cl.SMOKE, SMOKE_HARD_CEILINGS, "smoke"),
                             "validation": (cl.VALIDATION, VALIDATION_HARD_CEILINGS, "validation")}.get(
                                 mode, (cl.PILOT, PILOT_HARD_CEILINGS, "pilot"))
        st = cl.status(folder.parent.parent, ceil, {k: v for k, v in ceil.items()}, scope)
        checks.append(ig._r(f"cumulative_{name}_ledger_reconciles",
                            st["ok"] and cfg["run_id"] in st.get("runs", {}),
                            st.get("problem") or {k: st[k] for k in ("attempts_used", "committed_upper_bound",
                                                                     "entries", "head_sha256")}))
    if plan.get("execution_order") is not None:      # 7I runs only; earlier runs are audited exactly as before
        checks.append(execution_order_check(plan, reqs, _jsonl(folder / F["intents"])))
    checks.append(ig.check_no_invented_usage(records))
    # exact prompts: what was hashed is the source's original prompt, and the body hash recomputes
    bad_prompt, bad_body = [], []
    for rid, r in reqs.items():
        src_prompt = sources[r["source_id"]]["prompt"]
        if r["prompt_sha256"] != sha256_text(src_prompt) or r["template_sha256"] != TEMPLATE_SHA256:
            bad_prompt.append(rid)
        body = {**r["parameters_sent"], "input": src_prompt}
        if canonical_sha(body) != r["request_sha256"] or r["system_prompt_sent"]:
            bad_body.append(rid)
    checks.append(ig._r("requests_are_original_prompts_only", not bad_prompt and not bad_body,
                        {"prompt_mismatch": bad_prompt, "body_mismatch": bad_body}))
    unknown = sorted({e["request_id"] for e in tel} - set(reqs))
    succ = [e["request_id"] for e in tel if e["telemetry"]["request_success"]]
    checks.append(ig._r("no_duplicate_successful_requests", len(succ) == len(set(succ)) and not unknown,
                        {"duplicates": len(succ) - len(set(succ)), "unplanned": unknown}))
    checks.append(ig._r("responses_match_successful_telemetry",
                        sorted((r["request_id"], r["round"]) for r in resp)
                        == sorted((e["request_id"], e["round"]) for e in tel if e["telemetry"]["request_success"])
                        and all(r["response_sha256"] == sha256_text(r["response_text"]) for r in resp), len(resp)))
    cost_sum = sum(t.cost or 0.0 for t in records)
    rep = json.loads((folder / F["cost"]).read_text(encoding="utf-8")) if (folder / F["cost"]).exists() else None
    checks.append(ig._r("cost_reconciles_with_telemetry",
                        rep is None or abs(rep["ledger"]["reconciled_cost"] - cost_sum) < 1e-6,
                        {"telemetry_cost_sum": round(cost_sum, 8)}))
    bad_keys = sorted({k for x in export for k in x} - ANNOTATION_EXPORT_KEYS)
    checks.append(ig._r("annotation_export_is_blind", not bad_keys and len(export) == len(resp),
                        {"unexpected_keys": bad_keys, "items": len(export)}))
    checks.append(ig._r("sources_file_unchanged", cfg["sources_file_sha256"] == ig.sha256_file(sources_file),
                        cfg["sources_file"]))
    checks += [feature_allowlist_check(), no_historical_inputs_check(), ig.check_feature_code_ignores_annotations(),
               ig.scan_for_credentials([folder], env)]
    return {"run_id": cfg["run_id"], "checks": checks, "all_passed": all(c["ok"] for c in checks)}


def execution_order_check(manifest: dict[str, Any], reqs: dict[str, dict[str, Any]],
                          intents: list[dict[str, Any]]) -> dict[str, Any]:
    """The recorded execution order is reproduced from the plan and its seed, and requests were first sent in
    that order (later rounds of the same request, e.g. --retry-failed, do not count as first sends)."""
    order = manifest["execution_order"]
    base = {k: v for k, v in manifest.items() if k != "execution_order"}
    try:
        reproduced = json.loads(json.dumps(execution_order(base, order.get("seed")))) == order
    except (KeyError, TypeError, ValueError):
        reproduced = False
    rank = {tuple(k): i for i, k in enumerate(order.get("keys") or [])}
    firsts: list[int | None] = []
    seen: set[str] = set()
    for i in intents:
        rid = i.get("request_id")
        if rid in seen:
            continue
        seen.add(rid)
        r = reqs.get(rid)
        firsts.append(None if r is None else rank.get((r["task_type"], r["source_id"], int(r["slot"]))))
    followed = None not in firsts and firsts == sorted(firsts)
    return ig._r("execution_order_reproduced_and_followed", reproduced and followed,
                 {"rule": order.get("rule"), "seed": order.get("seed"), "keys_sha256": order.get("keys_sha256"),
                  "reproduced": reproduced, "first_sends_in_order": followed, "requests_sent": len(firsts)})


def smoke_plan_check(folder: Path, sources_file: Path) -> dict[str, Any]:
    """Smoke manifest = exactly one official-train source per task, and it is reproduced from the recorded config."""
    cfg = json.loads((folder / F["config"]).read_text(encoding="utf-8"))
    plan = json.loads((folder / F["manifest"]).read_text(encoding="utf-8"))
    detail: dict[str, Any] = {"sources": {i["task_type"]: i["source_id"] for i in plan.get("items", [])}}
    try:
        check_smoke_plan(plan)
        again = smoke_plan(PilotSpec(**cfg["spec"]), load_sources(sources_file), SmokeSettings(**cfg["smoke"]))
        ok = json.loads(json.dumps(again)) == plan
        if not ok:
            detail["problem"] = "manifest is not reproduced from the recorded configuration"
    except (SmokePlanError, KeyError, TypeError, ValueError) as e:
        ok, detail["problem"] = False, str(e)
    return ig._r("smoke_exactly_one_train_source_per_task_reproducible", ok, detail)


def validation_plan_check(folder: Path, sources_file: Path) -> dict[str, Any]:
    """Validation manifest = exactly the fixed source, isolated from the full pilot, reproduced from the config."""
    cfg = json.loads((folder / F["config"]).read_text(encoding="utf-8"))
    plan = json.loads((folder / F["manifest"]).read_text(encoding="utf-8"))
    detail: dict[str, Any] = {"sources": [i["source_id"] for i in plan.get("items", [])]}
    try:
        check_validation_plan(plan)
        again = validation_plan(PilotSpec(**cfg["spec"]), load_sources(sources_file),
                                ValidationSettings(**cfg["validation"]))
        ok = json.loads(json.dumps(again)) == plan
        if not ok:
            detail["problem"] = "manifest is not reproduced from the recorded configuration"
    except (ValidationPlanError, KeyError, TypeError, ValueError) as e:
        ok, detail["problem"] = False, str(e)
    return ig._r("validation_exactly_one_isolated_source_reproducible", ok, detail)


# ---------------------------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    from src.config import load_config, load_env_file
    load_env_file()   # API key from the git-ignored .env into the environment only; the value is never read here
    ap = argparse.ArgumentParser(description="Hybrid pilot runner (Milestone 7E). Default: dry run, no API calls.")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("dry-run")
    ex = sub.add_parser("execute")
    ex.add_argument("--mock", action="store_true", help="MockProvider; simulated records in mock/")
    ex.add_argument("--confirm-real-run", action="store_true", help="required for a real (paid) run")
    ex.add_argument("--resume", type=Path, default=None)
    ex.add_argument("--retry-uncertain", action="store_true", help="re-send requests interrupted in flight")
    ex.add_argument("--retry-failed", action="store_true", help="re-send requests whose last outcome failed")
    sub.add_parser("smoke-dry-run", help="plan exactly three sources (one per task); no API calls")
    sx = sub.add_parser("smoke-execute", help="three-source smoke test; uses hybrid_experiment.smoke_test.gate")
    sx.add_argument("--mock", action="store_true", help="MockProvider; simulated records in smoke_test/mock/")
    sx.add_argument("--confirm-real-run", action="store_true", help="required for a real (paid) run")
    sx.add_argument("--resume", type=Path, default=None)
    sx.add_argument("--retry-uncertain", action="store_true", help="re-send requests interrupted in flight")
    sx.add_argument("--retry-failed", action="store_true", help="re-send requests whose last outcome failed")
    sub.add_parser("smoke-ledger-init", help="create the cumulative real smoke ledger once (accounts existing runs)")
    sub.add_parser("smoke-ledger-status", help="verify and summarise the cumulative real smoke ledger (read only)")
    sub.add_parser("validation-dry-run", help="plan the one validation request; no API calls")
    vx = sub.add_parser("validation-execute", help="exactly one request, one attempt; hybrid_experiment.validation.gate")
    vx.add_argument("--mock", action="store_true", help="MockProvider; simulated records in validation/mock/")
    vx.add_argument("--confirm-real-run", action="store_true", help="required for the real (paid) request")
    sub.add_parser("validation-ledger-init", help="create the validation ledger once (one attempt, ever)")
    sub.add_parser("validation-ledger-status", help="verify and summarise the validation ledger (read only)")
    sub.add_parser("pilot-ledger-init", help="create the cumulative real pilot ledger once (accounts existing runs)")
    sub.add_parser("pilot-ledger-status", help="verify and summarise the cumulative real pilot ledger (read only)")
    au = sub.add_parser("audit")
    au.add_argument("run_dir", type=Path)
    a = ap.parse_args(argv)
    config = load_config()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if a.cmd in (None, "dry-run"):
        s = dry_run(config)
        print(json.dumps({k: s[k] for k in ("run_id", "folder", "api_calls_made", "planned_requests",
                                            "all_checks_passed")}, indent=2))
        print(json.dumps(s["preflight"], indent=2))
        print("required acknowledgement (hybrid_experiment.pilot.gate.acknowledgement; names the current ledger "
              "state, so it must be renewed after any recorded pilot activity):")
        print("  " + s["gate"]["required_acknowledgement"])
        print("real run allowed by gate:", s["gate"]["would_allow_real_run"])
        for p in s["gate"]["problems"]:
            print("  -", p)
        return 0 if s["all_checks_passed"] else 1
    if a.cmd == "smoke-dry-run":
        s = dry_run(config, mode="smoke_test")
        pf = s["preflight"]
        print(json.dumps({k: s[k] for k in ("run_id", "folder", "mode", "api_calls_made", "planned_requests",
                                            "all_checks_passed")}, indent=2))
        print("planned sources (exactly one per task):")
        for p in s["planned_sources"]:
            print(f"  {p['task_type']:9s} {p['source_id']}  ({p['source_corpus']}, official {p['official_split']}, "
                  f"pilot {p['pilot_partition']})")
        print(f"model: {s['provider']} / {s['model']}; parameters sent: {json.dumps(s['generation_parameters_sent'])}")
        print(f"max API attempts (retries included): {pf['max_api_attempts_configured']}; "
              f"max cost: {pf['max_cost_configured']} {pf['currency']}")
        print(f"worst case: first attempts {pf['cost_upper_bound_first_attempts']} {pf['currency']}; "
              f"all {pf['max_api_attempts_configured']} attempts {pf['cost_upper_bound_within_attempt_limit']} "
              f"{pf['currency']}")
        print("required acknowledgement (hybrid_experiment.smoke_test.gate.acknowledgement):")
        print("  " + s["gate"]["required_acknowledgement"])
        print("real run allowed by gate:", s["gate"]["would_allow_real_run"])
        for p in s["gate"]["problems"]:
            print("  -", p)
        print("no API calls were made (dry run; no network client was created)")
        return 0 if s["all_checks_passed"] else 1
    if a.cmd == "validation-dry-run":
        s = dry_run(config, mode="validation")
        pf = s["preflight"]
        p = s["planned_sources"][0]
        print(json.dumps({k: s[k] for k in ("run_id", "folder", "mode", "api_calls_made", "planned_requests",
                                            "all_checks_passed")}, indent=2))
        print(f"source: {p['task_type']} {p['source_id']} ({p['source_corpus']}, official {p['official_split']}, "
              f"{p['pilot_partition']}; not in the pilot's sources or context groups)")
        print(f"model: {s['provider']} / {s['model']}; parameters sent: {json.dumps(s['generation_parameters_sent'])}")
        print(f"attempts: exactly 1 (no retries); worst-case reservation: {pf['worst_case_reservation']} "
              f"{pf['currency']} (hard ceiling {VALIDATION_MAX_COST_CEILING}, configured {pf['max_cost_configured']})")
        print("required acknowledgement (hybrid_experiment.validation.gate.acknowledgement):")
        print("  " + s["gate"]["required_acknowledgement"])
        print("real run allowed by gate:", s["gate"]["would_allow_real_run"])
        for x in s["gate"]["problems"]:
            print("  -", x)
        print("no API calls were made (dry run; no network client was created)")
        return 0 if s["all_checks_passed"] else 1
    if a.cmd == "validation-execute":
        s = execute(config, use_mock=a.mock, confirm_real_run=a.confirm_real_run, mode="validation")
        print(json.dumps({k: v for k, v in s.items() if k != "cost"}, indent=2, default=str))
        print(json.dumps(s["cost"], indent=2))
        return 0 if s["audit_passed"] else 1
    if a.cmd in ("execute", "smoke-execute"):
        s = execute(config, use_mock=a.mock, confirm_real_run=a.confirm_real_run, resume_dir=a.resume,
                    retry_uncertain=a.retry_uncertain, retry_failed=a.retry_failed,
                    mode="smoke_test" if a.cmd == "smoke-execute" else "pilot")
        print(json.dumps({k: v for k, v in s.items() if k != "cost"}, indent=2, default=str))
        print(json.dumps(s["cost"], indent=2))
        return 0 if s["audit_passed"] else 1
    if a.cmd in ("smoke-ledger-init", "smoke-ledger-status", "pilot-ledger-init", "pilot-ledger-status",
                 "validation-ledger-init", "validation-ledger-status"):
        ctx = mode_context(config, {"smoke": "smoke_test", "pilot": "pilot", "validation": "validation"}[
            a.cmd.split("-")[0]])
        if a.cmd.endswith("-init"):
            print(json.dumps(cl.init_ledger(ctx.results_root(), ctx.hard_ceilings, ctx.scope), indent=2))
        st = cl.status(ctx.results_root(), ctx.hard_ceilings, ctx.limits(), ctx.scope)
        print(json.dumps(st, indent=2))
        return 0 if st["ok"] else 1
    if a.cmd == "audit":
        _, _, sources_file = load_settings(config)
        r = audit_run(a.run_dir, sources_file)
        for c in r["checks"]:
            print(f"  {'OK ' if c['ok'] else 'FAIL'} {c['check']}")
        return 0 if r["all_passed"] else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
