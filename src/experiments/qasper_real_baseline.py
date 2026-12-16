"""Gated real-model QASPER baseline: 78 validation-pilot questions, ``gpt-6.2-sol``, hard USD 5.00 budget.

A thin, isolated wrapper around the UNCHANGED baseline QA application (``run_qa``): the same data loader, question
selection, paper context, prompt, OpenAI provider (Responses API, ``store=False``), response parsing, signals,
``QAExperimentRecord`` and ``run_metadata.json`` format, so the existing official evaluator works unchanged:

    python -m src.evaluation.run_evaluation --dataset qasper --experiment baseline --run-id <run_id>

What the wrapper adds (the existing runner has none of it):

* a frozen run specification (model, parameters, verified prices, budget) and a fail-closed DRY RUN that sends no
  request, checks the selection (exactly 78 unique validation questions from 20 papers, input hashes equal to the
  preprocessing manifest, no train/test question or paper), computes every request's provable worst-case cost, and
  fingerprints the mock results and the hybrid ledgers;
* a paid-execution gate: ``--approve <sha256 of the dry-run report>`` + ``--confirm-real-run`` + the key in ``.env``;
* exactly ONE API attempt per question (no retries, ever), an fsynced INTENT record before each request, the
  reservation of that request's worst-case cost before sending, and a stop if it would exceed the remaining budget;
* a durable attempt ledger: completed questions are never resent; a request whose outcome is unknown (crash,
  timeout, connection error) is ``uncertain``: never resent and its worst case stays charged;
* fatal stop on credit exhaustion, insufficient quota, billing hard limit, unclassified 429, authentication,
  permission and model-not-found errors (the provider's 7G classification);
* cost only from provider-reported usage and the verified prices; missing usage -> cost null (worst case stays
  charged in the budget), never estimated.

The API key is read from the environment / ``.env`` by the provider only; it is never printed, stored or reported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.config import load_config, load_env_file, resolve_path
from src.experiment_tracker import generate_experiment_id, save_json
from src.experiments import run_qa
from src.experiments.qa_signals import Pricing
from src.experiments.qasper_context import ContextSettings, build_paper_context
from src.experiments.qasper_prompt import SYSTEM_INSTRUCTION, build_user_prompt, template_fingerprint
from src.llm import LLMProvider, ProviderError
from src.llm.base import ProviderErrorKind
from src.llm.retry import RetryPolicy

SPEC_VERSION = "qasper-real-baseline-v2"   # v2: output ceiling 1664 so the provable worst case fits $5
MODEL = "gpt-6.2-sol"
SPLIT = "validation"
PILOT = True
EXPECTED_QUESTIONS = 78
EXPECTED_PAPERS = 20
EXPECTED_REVISION = "06806e4608976fc2fac0a090ac425d5b2b29caf4"
BUDGET_USD = 5.00
MAX_OUTPUT_TOKENS = 1664        # reasoning included. v1 used 4096 (hybrid-pilot default) -> worst case $6.80 > $5.
# Why 1664 is enough (evidence, see OUTPUT_CEILING_EVIDENCE): 180/180 real gpt-6.2-sol hybrid-pilot responses
# completed with <= 264 output tokens and <= 94 reasoning tokens; the longest gold answer+evidence among the 78
# questions is ~1,440 tokens (~1,730 with a 20 % JSON-escaping allowance). 1664 is the largest multiple of 128
# whose provable worst case (input bytes bound + 78 x 1664 output) stays under $5 (largest possible: 1784).
OUTPUT_CEILING_EVIDENCE = {
    "hybrid_real_pilot": "results/experiments/hybrid/real/hybrid_real_pilot_20261215T234144Z_61163c: 180 responses, "
                         "all finish_reason=completed; output tokens median 140, p95 245, max 264; reasoning tokens "
                         "max 94 (non-zero in 5/180); max_output_tokens was 4096",
    "gold_length_rule": "per question: max over annotators of len(answer + evidence) chars / 4 tokens x 1.2 (JSON "
                        "escaping) + 256 reasoning allowance (2.7 x the observed maximum) vs. the ceiling",
    "truncation_handling": "a response that hits the ceiling is returned with finish_reason=max_output_tokens and "
                           "provider usage: it is costed, recorded, counted as an output-format failure if its JSON "
                           "is cut, and never resent"}
REASONING_ALLOWANCE_TOKENS = 256
TIMEOUT_SECONDS = 120.0
FRAMING_TOKENS = 64             # allowance for request framing on top of the byte bound
ABORT_AFTER_CONSECUTIVE_FAILURES = 3
# Verified 2026-12-16 on the official pages (model page + pricing page, Standard tier, short context <= 272K input).
PRICING = {"model": MODEL, "currency": "USD", "input_per_1m_tokens": 2.00, "output_per_1m_tokens": 10.00,
           "cached_input_per_1m_tokens": 0.10,
           "source": "https://developers.openai.com/api/docs/pricing and "
                     "https://developers.openai.com/api/docs/models/gpt-6.2-sol (Standard, short context; "
                     "retrieved 2026-12-16)",
           "verified_on": "2026-12-16",
           "cost_rule": "usage input_tokens x input price + usage output_tokens x output price; cached input is "
                        "charged at the full input price (upper bound); missing usage -> cost null"}
# Parameters the model rejects / that are not documented for it are NOT sent (as in the hybrid pilot).
def request_parameters() -> dict[str, Any]:
    """Read at call time (not import time) so the recorded ceiling is always the one that is sent."""
    return {"model": MODEL, "max_output_tokens": MAX_OUTPUT_TOKENS, "timeout": TIMEOUT_SECONDS,
            "store": False, "temperature": None, "top_p": None, "json_mode": False}
FATAL_KINDS = {ProviderErrorKind.QUOTA, ProviderErrorKind.UNCLASSIFIED_429, ProviderErrorKind.AUTHENTICATION,
               ProviderErrorKind.PERMISSION, ProviderErrorKind.NOT_FOUND, ProviderErrorKind.CONFIGURATION}
UNCERTAIN_KINDS = {ProviderErrorKind.TIMEOUT, ProviderErrorKind.CONNECTION, ProviderErrorKind.UNKNOWN}
LEDGER_FILE = "attempt_ledger.jsonl"
PREP_SUBDIR = "baseline_preparation"
PROTECTED_LEDGERS = ("results/experiments/hybrid/real_budget_ledger.jsonl",
                     "results/experiments/hybrid/smoke_test/real_budget_ledger.jsonl",
                     "results/experiments/hybrid/validation/real_budget_ledger.jsonl")


class BaselineError(RuntimeError):
    """Refused or stopped safely."""


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canon(o: Any) -> str:
    return json.dumps(o, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def tree_fingerprint(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {"exists": False}
    if path.is_file():
        return {"exists": True, "sha256": _sha(path.read_bytes())}
    files = {str(p.relative_to(path)): _sha(p.read_bytes()) for p in sorted(path.rglob("*")) if p.is_file()}
    return {"exists": True, "n_files": len(files), "sha256": _sha(_canon(files).encode())}


def protected_fingerprints(config: dict[str, Any]) -> dict[str, Any]:
    root = run_qa.experiments_root(config)                    # results/experiments/qasper
    fp = {"qasper_mock": tree_fingerprint(root / "mock"),
          "qasper_fault_injection_mock": tree_fingerprint(root / "fault_injection" / "mock")}
    for rel in PROTECTED_LEDGERS:
        fp[rel] = tree_fingerprint(resolve_path(rel))
    return fp


# ------------------------------------------------------------------------------------------------ settings + plan
def baseline_settings(config: dict[str, Any]) -> run_qa.RunSettings:
    s = run_qa.settings_from_config(config, split=SPLIT, pilot=PILOT, provider="openai", model=MODEL)
    return replace(s, num_questions=None, question_ids=(), temperature=None, top_p=None,
                   max_output_tokens=MAX_OUTPUT_TOKENS, timeout_seconds=TIMEOUT_SECONDS, json_mode=False,
                   retry=RetryPolicy(max_retries=0), abort_after_consecutive_failures=ABORT_AFTER_CONSECUTIVE_FAILURES,
                   confirm_paid_run_above=EXPECTED_QUESTIONS)


def pricing() -> Pricing:
    return Pricing(model=MODEL, input_per_1k_tokens=PRICING["input_per_1m_tokens"] / 1000,
                   output_per_1k_tokens=PRICING["output_per_1m_tokens"] / 1000, currency="USD",
                   source=PRICING["source"])


def worst_case_usd(system: str, user: str, max_output_tokens: int | None = None) -> float:
    """Provable bound: a token covers >= 1 UTF-8 byte (byte-level BPE), so input tokens <= bytes (+ framing);
    output tokens (reasoning included) <= max_output_tokens."""
    max_output_tokens = MAX_OUTPUT_TOKENS if max_output_tokens is None else max_output_tokens
    n_in = len(system.encode("utf-8")) + len(user.encode("utf-8")) + FRAMING_TOKENS
    return (n_in * PRICING["input_per_1m_tokens"] + max_output_tokens * PRICING["output_per_1m_tokens"]) / 1e6


def actual_usd(input_tokens: int | None, output_tokens: int | None) -> float | None:
    if input_tokens is None or output_tokens is None:
        return None
    return (input_tokens * PRICING["input_per_1m_tokens"] + output_tokens * PRICING["output_per_1m_tokens"]) / 1e6


def _gold_output_tokens(row: dict[str, Any]) -> int:
    """Longest gold answer + evidence over annotators, in estimated tokens (chars/4, x1.2 JSON escaping)."""
    best = 0
    for a in row.get("answers", []):
        n = len(a.get("free_form_answer") or "") + sum(len(x) for x in a.get("extractive_spans") or []) \
            + sum(len(x) for x in a.get("evidence") or [])
        best = max(best, n)
    return int(best / 4 * 1.2)


def _ids_in(path: Path, key: str) -> set[str]:
    return {json.loads(l)[key] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()} \
        if path.exists() else set()


def build_plan(config: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """(plan, failures). Reads only processed QASPER files; sends nothing."""
    failures: list[str] = []
    settings = baseline_settings(config)
    records, papers, inputs = run_qa.load_processed_qasper(config, SPLIT, PILOT)
    selected = run_qa.select_questions(records, None, (), settings.seed)
    base = Path(run_qa.get_dataset_config(config, "qasper")["processed_dir"])
    pilot_dir, full_dir = base / "pilot", base / "full"
    manifest = json.loads((pilot_dir / "preprocessing_manifest.json").read_text(encoding="utf-8"))
    for name, key in (("qasper_validation_questions.jsonl", "questions_sha256"),
                      ("qasper_validation_papers.jsonl", "papers_sha256")):
        actual = _sha((pilot_dir / name).read_bytes())
        if actual != inputs.get(key) or actual != manifest.get("output_files_sha256", {}).get(name):
            failures.append(f"{name} does not match the preprocessing manifest")
    if manifest.get("revision") != EXPECTED_REVISION:
        failures.append(f"dataset revision {manifest.get('revision')} != {EXPECTED_REVISION}")
    qids = [r.question_id for r in selected]
    pids = sorted({r.paper_id for r in selected})
    if len(selected) != EXPECTED_QUESTIONS or len(set(qids)) != EXPECTED_QUESTIONS:
        failures.append(f"{len(selected)} selected ({len(set(qids))} unique), expected exactly {EXPECTED_QUESTIONS}")
    if len(pids) != EXPECTED_PAPERS:
        failures.append(f"{len(pids)} papers, expected {EXPECTED_PAPERS}")
    if any(r.split != SPLIT for r in selected):
        failures.append("a selected question is not from the validation split")
    if any(r.paper_id not in papers for r in selected):
        failures.append("a selected question has no paper")
    leak = {}
    for d in (pilot_dir, full_dir):
        for sp in ("train", "test"):
            qf, pf = d / f"qasper_{sp}_questions.jsonl", d / f"qasper_{sp}_papers.jsonl"
            q_overlap = set(qids) & _ids_in(qf, "question_id")
            p_overlap = set(pids) & (_ids_in(qf, "paper_id") | _ids_in(pf, "paper_id"))
            if qf.exists() or pf.exists():
                leak[f"{d.name}/{sp}"] = {"question_overlap": len(q_overlap), "paper_overlap": len(p_overlap)}
            if q_overlap or p_overlap:
                failures.append(f"overlap with {d.name}/{sp}: {len(q_overlap)} questions, {len(p_overlap)} papers")
    full_val = full_dir / "qasper_validation_questions.jsonl"
    in_official_validation = None
    if full_val.exists():
        in_official_validation = set(qids) <= _ids_in(full_val, "question_id")
        if not in_official_validation:
            failures.append("a selected question is not in the full (official) validation split")
    raw = {json.loads(l)["question_id"]: json.loads(l) for l in
           (pilot_dir / "qasper_validation_questions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    reqs = []
    for r in selected:
        p = papers[r.paper_id]
        ctx = build_paper_context(p.title, p.abstract, p.full_text, p.figures_and_tables, settings.context)
        user = build_user_prompt(ctx.text, r.question)
        reqs.append({"question_id": r.question_id, "paper_id": r.paper_id,
                     "prompt_sha256": _sha((SYSTEM_INSTRUCTION + "\x00" + user).encode("utf-8")),
                     "input_bytes": len(SYSTEM_INSTRUCTION.encode()) + len(user.encode()),
                     "context_truncated": ctx.truncated if hasattr(ctx, "truncated") else None,
                     "worst_case_usd": round(worst_case_usd(SYSTEM_INSTRUCTION, user), 6),
                     "gold_output_tokens_est": _gold_output_tokens(raw.get(r.question_id, {}))})
    plan = {"spec_version": SPEC_VERSION, "dataset_revision": manifest.get("revision"), "split": SPLIT,
            "mode": "pilot", "inputs": inputs, "n_questions": len(selected), "n_unique_questions": len(set(qids)),
            "n_papers": len(pids), "paper_ids": pids, "question_ids": qids,
            "questions_per_paper": {pid: sum(r.paper_id == pid for r in selected) for pid in pids},
            "selected_in_official_validation": in_official_validation, "train_test_overlap": leak,
            "requests": reqs, "settings": settings.to_dict(), "request_parameters": request_parameters(),
            "prompt_template_sha256": template_fingerprint(), "system_instruction_sha256": _sha(SYSTEM_INSTRUCTION.encode())}
    return plan, failures


# ------------------------------------------------------------------------------------------------ dry run
def dry_run(config: dict[str, Any], run_id: str | None = None) -> dict[str, Any]:
    """Zero API requests. Writes results/experiments/qasper/baseline_preparation/<run_id>/dry_run_report.{json,md}.
    ``ready`` is False (fail closed) if any requirement is not met."""
    plan, failures = build_plan(config)
    run_id = run_id or generate_experiment_id("qasper_baseline")
    out_dir = run_qa.experiments_root(config) / "baseline" / run_id
    if out_dir.exists():
        failures.append(f"output directory {out_dir} already exists")
    worst_total = round(sum(r["worst_case_usd"] for r in plan["requests"]), 4)
    max_single = max((r["worst_case_usd"] for r in plan["requests"]), default=0.0)
    est_in = sum(r["input_bytes"] / 4.0 + FRAMING_TOKENS for r in plan["requests"])
    expected = {"input_tokens_est": round(est_in), "output_tokens_assumed_per_request": 400,
                "usd": round((est_in * PRICING["input_per_1m_tokens"]
                              + 400 * len(plan["requests"]) * PRICING["output_per_1m_tokens"]) / 1e6, 2)}
    if max_single > BUDGET_USD:
        failures.append("a single request's worst case exceeds the whole budget")
    if worst_total > BUDGET_USD:
        failures.append(f"worst-case total ${worst_total} exceeds the ${BUDGET_USD} budget: the run could not be "
                        "guaranteed to finish all questions")
    gold = [q["gold_output_tokens_est"] for q in plan["requests"]]
    at_risk = [q["question_id"] for q in plan["requests"]
               if q["gold_output_tokens_est"] + REASONING_ALLOWANCE_TOKENS > MAX_OUTPUT_TOKENS]
    headroom = {"max_output_tokens": MAX_OUTPUT_TOKENS, "reasoning_allowance_tokens": REASONING_ALLOWANCE_TOKENS,
                "gold_output_tokens_est_median": sorted(gold)[len(gold) // 2] if gold else None,
                "gold_output_tokens_est_max": max(gold, default=None),
                "questions_at_truncation_risk": at_risk, "evidence": OUTPUT_CEILING_EVIDENCE}
    if any(v is not None for k, v in request_parameters().items() if k in ("temperature", "top_p")):
        failures.append("temperature/top_p must not be sent to this model")
    report = {"spec_version": SPEC_VERSION, "created_at": _now(), "run_id": run_id,
              "output_directory": str(out_dir.relative_to(resolve_path("."))) if out_dir.is_relative_to(resolve_path(".")) else str(out_dir),
              "dataset": {"name": "QASPER", "revision": plan["dataset_revision"], "split": SPLIT, "mode": "pilot",
                          "questions_file": plan["inputs"].get("questions_file"),
                          "questions_sha256": plan["inputs"].get("questions_sha256"),
                          "papers_sha256": plan["inputs"].get("papers_sha256")},
              "selection": {k: plan[k] for k in ("n_questions", "n_unique_questions", "n_papers", "paper_ids",
                                                  "question_ids", "questions_per_paper",
                                                  "selected_in_official_validation", "train_test_overlap")},
              "model_and_request": {**request_parameters(), "api": "OpenAI Responses API", "max_attempts_per_question": 1,
                                    "retries": 0, "prompt_template_sha256": plan["prompt_template_sha256"],
                                    "context": plan["settings"]["context"]},
              "pricing": PRICING,
              "cost": {"worst_case_total_usd": worst_total, "worst_case_max_single_request_usd": round(max_single, 6),
                       "expected": expected, "budget_usd": BUDGET_USD,
                       "worst_case_total_within_budget": worst_total <= BUDGET_USD,
                       "bound": "input tokens <= UTF-8 bytes of instructions + input + 64; output tokens <= "
                                f"max_output_tokens ({MAX_OUTPUT_TOKENS}, reasoning included)"},
              "output_ceiling": headroom,
              "budget_policy": {
                  "before_each_request": "fsync an INTENT, reserve that request's worst case; send only if committed "
                                         "+ worst case <= budget, else stop before sending",
                  "committed": "sum of actual costs (from provider usage) of settled requests + full worst case of "
                               "every request with missing usage or unknown outcome",
                  "http_error_responses": "the provider answered with an error: no output, reservation released, "
                                          "cost null",
                  "unknown_outcome": "timeout / connection / crash: 'uncertain', never resent, worst case stays charged",
                  "fatal": "credit exhaustion, insufficient quota, billing hard limit, unclassified 429, auth, "
                           "permission, model not found: stop the run immediately",
                  "never_resent": "a question with any recorded intent is never sent again"},
              "requests": plan["requests"],
              "protected_fingerprints": protected_fingerprints(config),
              "api_calls_made": 0, "network_used": False,
              "failures": failures, "ready": not failures}
    prep = run_qa.experiments_root(config) / PREP_SUBDIR / run_id
    prep.mkdir(parents=True, exist_ok=False)
    save_json(report, prep / "dry_run_report.json")
    sha = _sha((prep / "dry_run_report.json").read_bytes())
    (prep / "dry_run_report.md").write_text(_report_md(report, sha), encoding="utf-8")
    return {**report, "report_sha256": sha, "report_path": str(prep / "dry_run_report.json")}


def _report_md(r: dict[str, Any], sha: str) -> str:
    s, c, m = r["selection"], r["cost"], r["model_and_request"]
    lines = [
        f"# QASPER real baseline: dry-run report (NO request sent)", "",
        f"- **Status: {'READY' if r['ready'] else 'NOT READY (fail closed)'}**",
        f"- Approval token (sha256 of dry_run_report.json): `{sha}`",
        f"- Run id: `{r['run_id']}`; output directory: `{r['output_directory']}`",
        f"- Dataset: QASPER revision `{r['dataset']['revision']}`, split `{r['dataset']['split']}` (pilot mode); "
        f"questions file sha256 `{r['dataset']['questions_sha256']}`",
        f"- Selection: {s['n_questions']} questions ({s['n_unique_questions']} unique) from {s['n_papers']} papers; "
        f"all in the official validation split: {s['selected_in_official_validation']}; "
        f"train/test overlap: {s['train_test_overlap']}",
        f"- Model `{m['model']}` via {m['api']}; max_output_tokens {m['max_output_tokens']} (reasoning included); "
        f"timeout {m['timeout']} s; store={m['store']}; temperature/top_p not sent; 1 attempt per question, 0 retries",
        f"- Prices: ${r['pricing']['input_per_1m_tokens']}/1M input, ${r['pricing']['output_per_1m_tokens']}/1M output "
        f"({r['pricing']['source']})",
        f"- **Worst-case total: ${c['worst_case_total_usd']}** (largest single request ${c['worst_case_max_single_request_usd']}); "
        f"expected ≈ ${c['expected']['usd']}; budget ${c['budget_usd']}; worst case within budget: "
        f"{c['worst_case_total_within_budget']}",
        f"- Budget policy: {r['budget_policy']['before_each_request']}. Unknown outcome: "
        f"{r['budget_policy']['unknown_outcome']}. Fatal: {r['budget_policy']['fatal']}.",
        f"- Output ceiling {r['output_ceiling']['max_output_tokens']} tokens: longest gold answer+evidence "
        f"≈ {r['output_ceiling']['gold_output_tokens_est_max']} tokens (median "
        f"{r['output_ceiling']['gold_output_tokens_est_median']}); questions at truncation risk (gold + "
        f"{r['output_ceiling']['reasoning_allowance_tokens']} reasoning > ceiling): "
        f"{len(r['output_ceiling']['questions_at_truncation_risk'])} {r['output_ceiling']['questions_at_truncation_risk']}",
        f"- API calls made by this dry run: **{r['api_calls_made']}**",
        f"- Protected (must stay unchanged): " + ", ".join(f"{k}" for k in r["protected_fingerprints"]), ""]
    if r["failures"]:
        lines += ["## Failures", *[f"- {f}" for f in r["failures"]], ""]
    lines += ["## Questions", "", "| # | question_id | paper_id | input bytes | worst case USD |", "|---|---|---|---|---|"]
    lines += [f"| {i + 1} | {q['question_id']} | {q['paper_id']} | {q['input_bytes']} | {q['worst_case_usd']} |"
              for i, q in enumerate(r["requests"])]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------ ledger
class Ledger:
    """Append-only, fsynced attempt ledger in the run folder."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:                      # torn last line from a crash: ignored, kept
                    pass
        return out

    def append(self, entry: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({**entry, "at": _now()}, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def state(self) -> dict[str, dict[str, Any]]:
        """question_id -> {intent, outcome}; questions with an intent but no outcome are 'uncertain'."""
        st: dict[str, dict[str, Any]] = {}
        for e in self.entries():
            if e["event"] == "intent":
                st.setdefault(e["question_id"], {})["intent"] = e
            elif e["event"] in ("settled", "uncertain_recovered"):
                st.setdefault(e["question_id"], {})["outcome"] = e
        return st

    def committed_usd(self) -> float:
        total = 0.0
        for q, s in self.state().items():
            intent, out = s.get("intent"), s.get("outcome")
            if intent is None:
                continue
            if out is None or out.get("charge_usd") is None:
                total += intent["reserved_usd"]                   # unknown: full worst case stays charged
            else:
                total += out["charge_usd"]
        return total


class _RecordingProvider(LLMProvider):
    """Forwards to the real provider and remembers the last exception (for the ledger)."""

    def __init__(self, inner: LLMProvider):
        super().__init__(inner.model)
        self.inner, self.name, self.is_mock = inner, inner.name, inner.is_mock
        self.calls = 0
        self.last_error: ProviderError | None = None

    def describe(self) -> dict[str, Any]:
        return self.inner.describe()

    def generate(self, request):                                    # noqa: ANN001
        self.calls += 1
        self.last_error = None
        try:
            return self.inner.generate(request)
        except ProviderError as e:
            self.last_error = e
            raise


# ------------------------------------------------------------------------------------------------ execute (paid)
def execute(config: dict[str, Any], run_id: str, approve: str, confirm_real_run: bool,
            provider_factory: Callable[[], LLMProvider] | None = None) -> dict[str, Any]:
    """Paid execution. Refuses unless the dry-run report for ``run_id`` is READY, its sha256 equals ``approve``,
    ``confirm_real_run`` is set, the plan and the protected files are unchanged, and the key is configured."""
    prep = run_qa.experiments_root(config) / PREP_SUBDIR / run_id
    rp = prep / "dry_run_report.json"
    if not rp.exists():
        raise BaselineError(f"no dry-run report for {run_id}")
    if _sha(rp.read_bytes()) != approve:
        raise BaselineError("--approve does not match the dry-run report's sha256")
    report = json.loads(rp.read_text(encoding="utf-8"))
    if not report.get("ready"):
        raise BaselineError("the dry-run report is NOT READY")
    if report.get("spec_version") != SPEC_VERSION or \
            report.get("model_and_request", {}).get("max_output_tokens") != MAX_OUTPUT_TOKENS:
        raise BaselineError("the dry-run report was made with another spec/output ceiling: run a new dry run")
    if report.get("cost", {}).get("worst_case_total_usd", float("inf")) > BUDGET_USD:
        raise BaselineError("the approved worst case exceeds the budget")
    if not confirm_real_run:
        raise BaselineError("--confirm-real-run is required for paid execution")
    plan, failures = build_plan(config)
    if failures:
        raise BaselineError("plan checks fail now: " + "; ".join(failures))
    if [r["prompt_sha256"] for r in plan["requests"]] != [r["prompt_sha256"] for r in report["requests"]]:
        raise BaselineError("prompts differ from the approved dry run")
    if protected_fingerprints(config) != report["protected_fingerprints"]:
        raise BaselineError("mock results or a historical ledger changed since the dry run")
    load_env_file()
    inner = provider_factory() if provider_factory else run_qa.create_provider("openai", MODEL)
    if inner.is_mock or inner.model != MODEL:
        raise BaselineError("the provider must be the real OpenAI provider for " + MODEL)
    provider = _RecordingProvider(inner)
    settings = baseline_settings(config)
    price = pricing()
    run_dir = run_qa.experiments_root(config) / "baseline" / run_id
    ledger = Ledger(run_dir / LEDGER_FILE)
    records, papers, inputs = run_qa.load_processed_qasper(config, SPLIT, PILOT)
    by_id = {r.question_id: r for r in records}
    selected = [by_id[q] for q in report["selection"]["question_ids"]]
    if not run_dir.exists():
        run_dir.mkdir(parents=True)
        meta = run_qa._build_metadata(run_id, config, settings, inner, price, selected, inputs)
        save_json(meta, run_dir / run_qa.METADATA_FILE)
        save_json({"approved_report_sha256": approve, "budget_usd": BUDGET_USD, "started_at": _now(),
                   "spec_version": SPEC_VERSION}, run_dir / "approval.json")
    meta_dict = json.loads((run_dir / run_qa.METADATA_FILE).read_text(encoding="utf-8"))
    records_path = run_dir / run_qa.RECORDS_FILE
    # recovery: a record written before a crash, without its ledger settlement
    have_records = {r["question_id"]: r for r in run_qa.load_records_safely(run_dir)}
    st = ledger.state()
    for qid, s in st.items():
        if "intent" in s and "outcome" not in s and qid in have_records:
            ops = have_records[qid]["operational_signals"]
            ledger.append({"event": "uncertain_recovered", "question_id": qid, "status": "recovered_from_record",
                           "charge_usd": actual_usd(ops.get("input_tokens"), ops.get("output_tokens"))})
    reserved = {r["question_id"]: r["worst_case_usd"] for r in report["requests"]}
    stop_reason, consecutive, sent = None, 0, 0
    try:
        for rec in selected:
            qid = rec.question_id
            st = ledger.state()
            if qid in st:                                               # done, failed or uncertain: never resent
                continue
            committed = ledger.committed_usd()
            if committed + reserved[qid] > BUDGET_USD + 1e-12:
                stop_reason = (f"budget: committed {committed:.6f} + worst case {reserved[qid]:.6f} > "
                               f"{BUDGET_USD:.2f}; stopped before sending {qid}")
                ledger.append({"event": "stop", "question_id": qid, "reason": stop_reason})
                break
            ledger.append({"event": "intent", "question_id": qid, "reserved_usd": reserved[qid],
                           "committed_before_usd": round(committed, 6)})
            sent += 1
            try:
                result = run_qa.answer_question(rec, papers[rec.paper_id], provider, settings, run_id, price)
            except run_qa.RunAborted as e:
                err = provider.last_error
                ledger.append({"event": "settled", "question_id": qid, "status": "fatal_error",
                               "error_kind": err.kind.value if err else None,
                               "diagnostics": getattr(err, "diagnostics", None) if err else None,
                               "charge_usd": 0.0 if (err and err.status_code) else None})
                stop_reason = f"fatal provider error: {err.kind.value if err else e}"
                break
            run_qa.append_record_durable(records_path, result)
            ops = result.operational_signals
            err = provider.last_error
            if result.execution_status.value in run_qa.FAILED_STATUSES:
                unknown = err is None or err.kind in UNCERTAIN_KINDS or not err.status_code
                ledger.append({"event": "settled", "question_id": qid, "status": "failed_uncertain" if unknown
                               else "failed_http_error", "error_kind": err.kind.value if err else None,
                               "diagnostics": getattr(err, "diagnostics", None) if err else None,
                               "charge_usd": None if unknown else 0.0})
                consecutive += 1
                if consecutive >= ABORT_AFTER_CONSECUTIVE_FAILURES:
                    stop_reason = f"{consecutive} consecutive failed requests"
                    break
            else:
                consecutive = 0
                ledger.append({"event": "settled", "question_id": qid, "status": result.execution_status.value,
                               "input_tokens": ops.input_tokens, "output_tokens": ops.output_tokens,
                               "charge_usd": actual_usd(ops.input_tokens, ops.output_tokens),
                               "response_id": result.provider_metadata.get("response_id"),
                               "resolved_model": result.provider_metadata.get("resolved_model")})
    finally:
        rows = run_qa.load_records_safely(run_dir)
        save_json(run_qa.summarize_run(rows, meta_dict), run_dir / run_qa.SUMMARY_FILE)
        st = ledger.state()
        budget = {"budget_usd": BUDGET_USD, "committed_usd": round(ledger.committed_usd(), 6),
                  "requests_sent_this_session": sent, "provider_calls_this_session": provider.calls,
                  "questions_with_intent": sum("intent" in s for s in st.values()),
                  "uncertain": sorted(q for q, s in st.items() if "intent" in s and "outcome" not in s),
                  "stop_reason": stop_reason, "updated_at": _now(),
                  "usage_cost_usd": round(sum(s["outcome"]["charge_usd"] for s in st.values()
                                              if s.get("outcome", {}).get("charge_usd") is not None), 6)}
        save_json(budget, run_dir / "budget_summary.json")
    return budget


# ------------------------------------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gated real-model QASPER baseline (78 validation-pilot questions).")
    ap.add_argument("command", choices=["dry-run", "execute"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--approve", default=None, help="sha256 of the dry-run report you approved")
    ap.add_argument("--confirm-real-run", action="store_true")
    a = ap.parse_args(argv)
    config = load_config(a.config)
    try:
        if a.command == "dry-run":
            r = dry_run(config, a.run_id)
            print(Path(r["report_path"]).with_suffix(".md").read_text(encoding="utf-8").split("## Questions")[0])
            print(f"report: {r['report_path']}\napproval token: {r['report_sha256']}")
            return 0 if r["ready"] else 2
        if not a.run_id or not a.approve:
            ap.error("execute needs --run-id and --approve")
        print(json.dumps(execute(config, a.run_id, a.approve, a.confirm_real_run), indent=2))
    except BaselineError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
