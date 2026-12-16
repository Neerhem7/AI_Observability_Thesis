"""Controlled failure injection experiment for QASPER (CLI + runner).

Example (mock provider; no API call is made)::

    python -m src.faults.run_faults --split validation --pilot --num-questions 10 --provider mock

Phases (all cases of one run share the split of their source questions):

1. **original** cases: the unchanged QA application on the unmodified paper.
2. **A / B** (pre-generation): a modified COPY of the paper goes through the same
   ``answer_question`` -> same prompt template, context builder and signals.
3. **C** (post-generation): an unsupported claim is inserted into a COPY of the
   original case's answer; no new model call (operational measurements are
   those of the original call and are labelled as such).
4. **operational**: the unmodified paper, with the provider wrapped by
   ``OperationalFaultProvider`` (simulated delay / simulated error).

Then every QA record (model-generated or synthetic) is scored with the
existing QASPER evaluator (``evaluate_record``) against the ORIGINAL paper and
annotations, and one ``FaultCaseSignals`` row per case is written.

Output (never overwritten)::

    results/experiments/qasper/fault_injection/<mock|real>/<run_id>/
        run_metadata.json          settings, inputs (+ hashes before/after), scenario specs
        injection_cases.jsonl      InjectionCase (label + injection metadata; no measurements)
        excluded_cases.jsonl       ExcludedCase (scenario not applicable, with reason)
        qa_records.jsonl           QAExperimentRecord of every case that called the pipeline
        modified_responses.jsonl   QAExperimentRecord copies with synthetic modifications (C)
        evaluation_records.jsonl   QAEvaluationRecord per case
        case_signals.jsonl / .csv  FaultCaseSignals per case (label | operational | quality | context)
        split_integrity.json       split / traceability checks
        injection_summary.json     counts by failure type, exclusions, descriptive means

Labels come from the injection process only. Nothing here detects failures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from src.config import get_dataset_config, load_config, load_env_file, resolve_path
from src.evaluation.qasper_evaluation import EVALUATOR_VERSION, evaluate_record
from src.evaluation.qasper_evidence_eval import norm_ws
from src.experiment_tracker import generate_experiment_id, get_git_commit, save_json
from src.experiments.qa_signals import Pricing, quality_signals
from src.experiments.qasper_context import TRUNCATION_STRATEGY, build_paper_context
from src.experiments.qasper_prompt import PROMPT_VERSION, parse_response, template_fingerprint
from src.experiments.run_qa import (
    RunAborted,
    RunSettings,
    _check_paid_run_size,
    _environment,
    answer_question,
    append_record_durable,
    experiments_root,
    load_processed_qasper,
    select_questions,
    settings_from_config,
)
from src.faults.common import (
    INJECTOR_VERSION,
    SCENARIOS,
    Excluded,
    case_id,
    case_rng,
    derive_seed,
    fault_metadata,
)
from src.faults.context_faults import (
    EvidenceRemovalSettings,
    IrrelevantContextSettings,
    inject_evidence_removal,
    inject_irrelevant_context,
)
from src.faults.evidence import evidence_in_context, identify_evidence
from src.faults.operational import TOKEN_ANOMALY_NOT_SIMULATED, OperationalFaultProvider
from src.faults.response_faults import ClaimInsertionSettings, inject_unsupported_claim
from src.faults.split_integrity import verify_split_integrity
from src.llm import LLMProvider, create_provider
from src.observability import setup_logging
from src.schemas import (
    FAILURE_CATEGORY,
    ApplicationStatus,
    CaseContextSignals,
    CaseOperationalSignals,
    CaseQualitySignals,
    ExcludedCase,
    FailureType,
    FaultCaseSignals,
    InjectionCase,
    InjectionStage,
    QAEvaluationRecord,
    QAExperimentRecord,
    QasperPaper,
    QasperRecord,
    ResponseOrigin,
)

logger = logging.getLogger("src.faults.run_faults")

METADATA_FILE = "run_metadata.json"
CASES_FILE = "injection_cases.jsonl"
EXCLUDED_FILE = "excluded_cases.jsonl"
QA_FILE = "qa_records.jsonl"
MODIFIED_FILE = "modified_responses.jsonl"
EVAL_FILE = "evaluation_records.jsonl"
SIGNALS_FILE = "case_signals.jsonl"
SIGNALS_CSV = "case_signals.csv"
SPLIT_FILE = "split_integrity.json"
SUMMARY_FILE = "injection_summary.json"

SEMANTIC_KEYS = {
    FailureType.RETRIEVAL_FAILURE: "irrelevant_context",
    FailureType.EVIDENCE_FAILURE: "evidence_removal",
    FailureType.GENERATION_FAILURE: "unsupported_claim",
}
OPERATIONAL_KEYS = {
    FailureType.LATENCY_ANOMALY: "latency_anomaly",
    FailureType.EXECUTION_ERROR: "execution_error",
    FailureType.TOKEN_ANOMALY: "token_anomaly",
}
TYPE_ORDER = [FailureType.NONE, FailureType.RETRIEVAL_FAILURE, FailureType.EVIDENCE_FAILURE,
              FailureType.GENERATION_FAILURE, FailureType.LATENCY_ANOMALY, FailureType.EXECUTION_ERROR]


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FaultRunSettings:
    qa: RunSettings
    seed: int
    scenarios: dict[str, dict[str, Any]] = field(default_factory=dict)

    def scenario(self, key: str) -> dict[str, Any]:
        return self.scenarios.get(key) or {}

    def enabled(self, key: str) -> bool:
        return bool(self.scenario(key).get("enabled", False))

    def max_cases(self, key: str) -> int | None:
        v = self.scenario(key).get("max_cases")
        return None if v is None else int(v)

    def to_dict(self) -> dict[str, Any]:
        qa = self.qa.to_dict()
        return {"qa": qa, "seed": self.seed, "scenarios": self.scenarios}


def fault_settings_from_config(
    config: dict[str, Any], *, only: list[str] | None = None, seed: int | None = None, **qa_overrides: Any
) -> FaultRunSettings:
    """Settings from ``fault_injection`` in the YAML config; ``only`` limits the scenarios."""
    fi = config.get("fault_injection") or {}
    qa = settings_from_config(config, **qa_overrides)
    scenarios = {**(fi.get("scenarios") or {}), **(fi.get("operational") or {})}
    scenarios = {k: dict(v or {}) for k, v in scenarios.items()}
    if only is not None:
        unknown = set(only) - set(scenarios)
        if unknown:
            raise ValueError(f"Unknown scenarios {sorted(unknown)}; known: {sorted(scenarios)}")
        for k, v in scenarios.items():
            v["enabled"] = k in only
    base_seed = seed if seed is not None else fi.get("seed")
    return FaultRunSettings(qa=qa, seed=int(base_seed if base_seed is not None else qa.seed),
                            scenarios=scenarios)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scenario_order(selected: list[QasperRecord], seed: int, failure_type: FailureType) -> list[QasperRecord]:
    """Deterministic per-scenario order (so ``max_cases`` picks a seeded subset)."""
    return sorted(selected, key=lambda r: derive_seed(seed, "order", failure_type.value, r.question_id))


def _ids_of_other_splits(config: dict[str, Any], split: str, pilot: bool) -> tuple[set[str], set[str]]:
    base = get_dataset_config(config, "qasper")["processed_dir"] / ("pilot" if pilot else "full")
    q_ids: set[str] = set()
    p_ids: set[str] = set()
    for other in ("train", "validation", "test"):
        if other == split:
            continue
        for name, key, target in ((f"qasper_{other}_questions.jsonl", "question_id", q_ids),
                                  (f"qasper_{other}_papers.jsonl", "paper_id", p_ids)):
            path = base / name
            if path.exists():
                with path.open(encoding="utf-8") as f:
                    target.update(json.loads(line)[key] for line in f if line.strip())
    return q_ids, p_ids


def _attach_case(record: QAExperimentRecord, cid: str, injected: bool) -> QAExperimentRecord:
    ops = record.operational_signals.model_copy(update={"fault_id": cid if injected else None})
    return record.model_copy(update={"experiment_case_id": cid, "operational_signals": ops})


def _context_text(paper: QasperPaper, settings: RunSettings) -> str:
    return build_paper_context(paper.title, paper.abstract, paper.full_text,
                               paper.figures_and_tables, settings.context).text


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
@dataclass
class _State:
    run_id: str
    run_dir: Path
    cases: list[InjectionCase] = field(default_factory=list)
    excluded: list[ExcludedCase] = field(default_factory=list)
    qa: dict[str, QAExperimentRecord] = field(default_factory=dict)  # case id -> record
    contexts_sent: dict[str, str] = field(default_factory=dict)       # case id -> context text sent


def run_fault_experiment(
    config: dict[str, Any],
    settings: FaultRunSettings,
    *,
    provider: LLMProvider | None = None,
    confirmed: bool = False,
    sleep: Callable[[float], None] = time.sleep,
    fault_sleep: Callable[[float], None] = time.sleep,
) -> tuple[Path, dict[str, Any]]:
    """Run one controlled failure-injection experiment. Returns (run dir, summary).

    ``sleep`` is used for retry back-off, ``fault_sleep`` for simulated latency
    (both real ``time.sleep`` by default; tests may pass fakes).
    """
    qa_settings = settings.qa
    if settings.enabled("token_anomaly"):
        raise NotImplementedError(TOKEN_ANOMALY_NOT_SIMULATED)
    if settings.enabled("summary_degradation"):
        raise NotImplementedError("summary_degradation is an interface only (SummEval not processed yet).")
    provider = provider or create_provider(qa_settings.provider, qa_settings.model)
    if not provider.is_mock and (settings.enabled("latency_anomaly") or settings.enabled("execution_error")):
        raise ValueError("Operational anomalies are simulated with the mock provider only; "
                         "disable latency_anomaly/execution_error for real providers.")
    pricing = Pricing.from_config(config.get("model") or {})

    records, papers, inputs = load_processed_qasper(config, qa_settings.split, qa_settings.pilot)
    input_paths = [resolve_path(inputs["questions_file"]), resolve_path(inputs["papers_file"])]
    hashes_before = {str(p.name): sha256_file(p) for p in input_paths}
    selected = select_questions(records, qa_settings.num_questions, qa_settings.question_ids, qa_settings.seed)
    if not selected:
        raise ValueError("No questions selected")
    max_calls = len(selected) * (1 + sum(settings.enabled(k) for k in ("irrelevant_context", "evidence_removal")))
    _check_paid_run_size(provider, max_calls, qa_settings, confirmed)

    kind = "mock" if provider.is_mock else "real"
    run_id = generate_experiment_id(f"qasper_faults_{kind}")
    run_dir = experiments_root(config) / "fault_injection" / kind / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    st = _State(run_id, run_dir)
    split_papers = {pid: p for pid, p in papers.items() if p.split == qa_settings.split}
    metadata = _metadata(config, settings, provider, pricing, selected, inputs, hashes_before, run_id)
    save_json(metadata, run_dir / METADATA_FILE)
    logger.info("Fault run %s -> %s (%d questions)", run_id, run_dir, len(selected))

    def run_qa(rec: QasperRecord, paper: QasperPaper, prov: LLMProvider, cid: str, injected: bool) -> QAExperimentRecord:
        result = answer_question(rec, paper, prov, qa_settings, run_id, pricing, sleep)
        result = _attach_case(result, cid, injected)
        append_record_durable(run_dir / QA_FILE, result)
        return result

    def add_case(rec: QasperRecord, ft: FailureType, seed: int, *, original_context: str,
                 modified_context: str | None = None, modified_answer: str | None = None,
                 modified_origin: ResponseOrigin | None = None, injected_content: list[str] | None = None,
                 injection_metadata: dict[str, Any] | None = None, parameters: dict[str, Any] | None = None) -> str:
        spec = SCENARIOS.get(ft)
        cid = case_id(rec.question_id, ft, settings.seed)
        oid = case_id(rec.question_id, FailureType.NONE, settings.seed)
        orig_qa = st.qa.get(oid)
        st.cases.append(InjectionCase(
            experiment_case_id=cid, original_case_id=oid, fault_run_id=run_id, split=rec.split or qa_settings.split,
            original_question_id=rec.question_id, paper_id=rec.paper_id, question=rec.question,
            reference_annotations=rec.answers, is_injected=ft != FailureType.NONE, failure_type=ft,
            failure_category=FAILURE_CATEGORY[ft],
            injection_method=spec.injection_method if spec else "none",
            injection_stage=spec.stage if spec else InjectionStage.NONE,
            ground_truth_failure_label=ft,
            original_context=original_context, modified_context=modified_context,
            original_answer=orig_qa.generated_answer if orig_qa else None,
            modified_answer=modified_answer, modified_answer_origin=modified_origin,
            injected_content=injected_content or [], injection_metadata=injection_metadata or {},
            fault=fault_metadata(cid, spec, parameters or {}) if spec else None,
            random_seed=seed, injector_version=INJECTOR_VERSION,
        ))
        return cid

    def exclude(rec: QasperRecord, ft: FailureType, ex: Excluded) -> None:
        st.excluded.append(ExcludedCase(
            fault_run_id=run_id, split=rec.split or qa_settings.split, original_question_id=rec.question_id,
            paper_id=rec.paper_id, failure_type=ft, injection_method=SCENARIOS[ft].injection_method,
            reason=ex.reason, details=ex.details))

    original_contexts: dict[str, str] = {}
    try:
        # 1. Originals -------------------------------------------------------
        for rec in selected:
            paper = papers[rec.paper_id]
            ctx = _context_text(paper, qa_settings)
            original_contexts[rec.question_id] = ctx
            seed, _ = case_rng(settings.seed, rec.question_id, FailureType.NONE)
            cid = case_id(rec.question_id, FailureType.NONE, settings.seed)
            st.qa[cid] = run_qa(rec, paper, provider, cid, injected=False)
            st.contexts_sent[cid] = ctx
            add_case(rec, FailureType.NONE, seed, original_context=ctx)
        logger.info("Originals done: %d", len(selected))

        # 2. Pre-generation context faults (A, B) -----------------------------
        for ft in (FailureType.RETRIEVAL_FAILURE, FailureType.EVIDENCE_FAILURE):
            key = SEMANTIC_KEYS[ft]
            if not settings.enabled(key):
                continue
            params = {k: v for k, v in settings.scenario(key).items() if k not in ("enabled", "max_cases")}
            done = 0
            for rec in scenario_order(selected, settings.seed, ft):
                if settings.max_cases(key) is not None and done >= settings.max_cases(key):
                    break
                paper = papers[rec.paper_id]
                seed, rng = case_rng(settings.seed, rec.question_id, ft)
                if ft == FailureType.RETRIEVAL_FAILURE:
                    out = inject_irrelevant_context(paper, rec.answers, split_papers,
                                                    IrrelevantContextSettings(**params), rng)
                else:
                    out = inject_evidence_removal(paper, rec.answers, EvidenceRemovalSettings(**params))
                if isinstance(out, Excluded):
                    exclude(rec, ft, out)
                    continue
                modified_paper: QasperPaper = out.payload
                mctx = _context_text(modified_paper, qa_settings)
                cid = case_id(rec.question_id, ft, settings.seed)
                result = run_qa(rec, modified_paper, provider, cid, injected=True)
                st.qa[cid] = result
                st.contexts_sent[cid] = mctx
                add_case(rec, ft, seed, original_context=original_contexts[rec.question_id],
                         modified_context=mctx, modified_answer=result.generated_answer,
                         modified_origin=ResponseOrigin.MODEL_GENERATED,
                         injected_content=out.injected_content, injection_metadata=out.metadata,
                         parameters=params)
                done += 1
            logger.info("%s: %d cases", ft.value, done)

        # 3. Post-generation response fault (C) --------------------------------
        if settings.enabled("unsupported_claim"):
            ft = FailureType.GENERATION_FAILURE
            params = {k: v for k, v in settings.scenario("unsupported_claim").items() if k not in ("enabled", "max_cases")}
            done = 0
            for rec in scenario_order(selected, settings.seed, ft):
                if settings.max_cases("unsupported_claim") is not None and done >= settings.max_cases("unsupported_claim"):
                    break
                seed, rng = case_rng(settings.seed, rec.question_id, ft)
                original_qa = st.qa[case_id(rec.question_id, FailureType.NONE, settings.seed)]
                out = inject_unsupported_claim(original_qa, papers[rec.paper_id], ClaimInsertionSettings(**params), rng)
                if isinstance(out, Excluded):
                    exclude(rec, ft, out)
                    continue
                cid = case_id(rec.question_id, ft, settings.seed)
                modified_record = _synthetic_copy(original_qa, out.payload, cid, original_contexts[rec.question_id])
                append_record_durable(run_dir / MODIFIED_FILE, modified_record)
                st.qa[cid] = modified_record
                st.contexts_sent[cid] = original_contexts[rec.question_id]
                add_case(rec, ft, seed, original_context=original_contexts[rec.question_id],
                         modified_answer=out.payload,
                         modified_origin=ResponseOrigin.SYNTHETIC_POST_GENERATION_MODIFICATION,
                         injected_content=out.injected_content,
                         injection_metadata={**out.metadata, "source_qa_case_id": original_qa.experiment_case_id},
                         parameters=params)
                done += 1
            logger.info("%s: %d cases", ft.value, done)

        # 4. Operational anomalies ---------------------------------------------
        for ft in (FailureType.LATENCY_ANOMALY, FailureType.EXECUTION_ERROR):
            key = OPERATIONAL_KEYS[ft]
            if not settings.enabled(key):
                continue
            conf = settings.scenario(key)
            done = 0
            for rec in scenario_order(selected, settings.seed, ft):
                if settings.max_cases(key) is not None and done >= settings.max_cases(key):
                    break
                seed, rng = case_rng(settings.seed, rec.question_id, ft)
                if ft == FailureType.LATENCY_ANOMALY:
                    wrapper = OperationalFaultProvider(
                        provider, ft, added_latency_seconds=float(conf.get("added_latency_seconds", 1.5)),
                        sleep=fault_sleep)
                else:
                    wrapper = OperationalFaultProvider(
                        provider, ft, error_kind=rng.choice(list(conf.get("error_kinds") or ["server_error"])),
                        failing_attempts=conf.get("failing_attempts"),
                        delay_before_error_seconds=float(conf.get("delay_before_error_seconds", 0.0)),
                        sleep=fault_sleep)
                cid = case_id(rec.question_id, ft, settings.seed)
                result = run_qa(rec, papers[rec.paper_id], wrapper, cid, injected=True)
                st.qa[cid] = result
                st.contexts_sent[cid] = original_contexts[rec.question_id]
                add_case(rec, ft, seed, original_context=original_contexts[rec.question_id],
                         modified_answer=result.generated_answer, modified_origin=ResponseOrigin.MODEL_GENERATED,
                         injection_metadata={"simulation": wrapper.parameters(),
                                             "provider_attempts_seen_by_wrapper": wrapper.attempts,
                                             "content_unchanged": True},
                         parameters=wrapper.parameters())
                done += 1
            logger.info("%s: %d cases", ft.value, done)
    except RunAborted:
        logger.error("Fault run aborted; partial QA records are kept in %s", run_dir)
        raise

    return _finalise(config, settings, st, records, papers, selected, input_paths, hashes_before, metadata)


def _synthetic_copy(original: QAExperimentRecord, modified_answer: str, cid: str, context_text: str) -> QAExperimentRecord:
    """Copy of the original record with the modified answer; marked synthetic.
    ``raw_model_response`` stays the model's real output; operational signals are
    those of the original call (no new call was made)."""
    parsed = parse_response(original.raw_model_response)
    parsed.answer = modified_answer
    ops = original.operational_signals.model_copy(update={"fault_id": cid})
    return original.model_copy(update={
        "experiment_case_id": cid,
        "generated_answer": modified_answer,
        "quality_signals": quality_signals(parsed, context_text),
        "operational_signals": ops,
        "response_origin": ResponseOrigin.SYNTHETIC_POST_GENERATION_MODIFICATION,
    })


# ---------------------------------------------------------------------------
# Signals, evaluation, outputs
# ---------------------------------------------------------------------------
def case_signals(
    case: InjectionCase, qa: QAExperimentRecord, ev: QAEvaluationRecord, paper: QasperPaper,
    annotations: list, context_sent: str,
) -> FaultCaseSignals:
    ops = qa.operational_signals
    sig = ev.signals
    ident = identify_evidence(annotations, paper)
    located = sum(1 for it in ident.items if not it.problem)
    meta = case.injection_metadata
    injected_in_ctx = sum(1 for t in case.injected_content if norm_ws(t) and norm_ws(t) in norm_ws(context_sent)) \
        if case.failure_type == FailureType.RETRIEVAL_FAILURE else 0
    return FaultCaseSignals(
        experiment_case_id=case.experiment_case_id, original_case_id=case.original_case_id,
        fault_run_id=case.fault_run_id, original_question_id=case.original_question_id,
        paper_id=case.paper_id, split=case.split, provider=qa.provider, model_name=qa.model_name,
        is_mock=qa.is_mock, failure_type=case.failure_type, failure_category=case.failure_category,
        is_injected=case.is_injected, response_origin=qa.response_origin,
        operational=CaseOperationalSignals(
            execution_status=qa.execution_status, error_type=ops.error_type, latency_ms=ops.latency_ms,
            total_latency_ms=ops.total_latency_ms, attempts=ops.attempts, input_tokens=ops.input_tokens,
            output_tokens=ops.output_tokens, total_tokens=ops.total_tokens, estimated_cost=ops.estimated_cost,
            measured_on="original_generation_call"
            if qa.response_origin == ResponseOrigin.SYNTHETIC_POST_GENERATION_MODIFICATION else "this_case_call",
        ),
        quality=CaseQualitySignals(
            evaluation_status=sig.evaluation_status, answer_f1=sig.answer_f1,
            answer_precision=sig.answer_precision, answer_recall=sig.answer_recall,
            answer_exact_match=sig.answer_exact_match, evidence_f1=sig.evidence_f1,
            evidence_precision=sig.evidence_precision, evidence_recall=sig.evidence_recall,
            evidence_coverage=sig.evidence_coverage, evidence_match_status=sig.evidence_match_status,
            reference_evidence_available=ev.evidence.reference_evidence_available if ev.evidence else None,
            evidence_evaluation_reliable=sig.evidence_evaluation_reliable,
        ),
        context=CaseContextSignals(
            context_length=qa.context_signals.context_length,
            context_estimated_tokens=qa.context_signals.context_estimated_tokens,
            number_of_paragraphs=qa.context_signals.number_of_paragraphs,
            total_paragraphs=qa.context_signals.total_paragraphs,
            context_truncated=qa.context_signals.context_truncated,
            gold_evidence_items_identified=located if ident.items else None,
            gold_evidence_items_in_context=evidence_in_context(ident, context_sent, paper) if ident.items else None,
            removed_evidence_passages=int(meta.get("paragraphs_removed", 0)) + int(meta.get("captions_removed", 0)),
            injected_irrelevant_passages=int(meta.get("paragraphs_replaced", 0)),
            injected_irrelevant_passages_in_context=injected_in_ctx,
        ),
    )


def flatten_signals(rows: list[FaultCaseSignals]) -> pd.DataFrame:
    flat = []
    for r in rows:
        d = r.model_dump(mode="json")
        out = {k: v for k, v in d.items() if not isinstance(v, dict)}
        for block in ("operational", "quality", "context"):
            out.update({f"{block}__{k}": v for k, v in d[block].items()})
        flat.append(out)
    return pd.DataFrame(flat)


def _mean(values: list[Any]) -> dict[str, Any]:
    vals = [float(v) for v in values if v is not None]
    return {"n": len(vals), "mean": round(statistics.fmean(vals), 4) if vals else None}


def summarize_cases(
    cases: list[InjectionCase], excluded: list[ExcludedCase], signals: list[FaultCaseSignals],
    selected: int, is_mock: bool,
) -> dict[str, Any]:
    by_type: dict[str, list[FaultCaseSignals]] = defaultdict(list)
    for s in signals:
        by_type[s.failure_type.value].append(s)
    excl: dict[str, Counter] = defaultdict(Counter)
    for e in excluded:
        excl[e.failure_type.value][e.reason] += 1
    per_type = {}
    for ft, rows in by_type.items():
        per_type[ft] = {
            "cases": len(rows),
            "category": rows[0].failure_category.value,
            "execution_status": dict(Counter(r.operational.execution_status.value for r in rows)),
            "evaluation_status": dict(Counter(r.quality.evaluation_status for r in rows)),
            "latency_ms": _mean([r.operational.latency_ms for r in rows]),
            "total_latency_ms": _mean([r.operational.total_latency_ms for r in rows]),
            "attempts": _mean([r.operational.attempts for r in rows]),
            "input_tokens": _mean([r.operational.input_tokens for r in rows]),
            "answer_f1": _mean([r.quality.answer_f1 for r in rows]),
            "evidence_f1": _mean([r.quality.evidence_f1 for r in rows]),
            "evidence_coverage": _mean([r.quality.evidence_coverage for r in rows]),
            "context_length": _mean([r.context.context_length for r in rows]),
            "gold_evidence_items_in_context": _mean([r.context.gold_evidence_items_in_context for r in rows]),
            "removed_evidence_passages": _mean([r.context.removed_evidence_passages for r in rows]),
            "injected_irrelevant_passages": _mean([r.context.injected_irrelevant_passages for r in rows]),
        }
    return {
        "questions_selected": selected,
        "cases_total": len(cases),
        "cases_by_failure_type": dict(Counter(c.failure_type.value for c in cases)),
        "cases_by_category": dict(Counter(c.failure_category.value for c in cases)),
        "excluded_total": len(excluded),
        "excluded_by_failure_type_and_reason": {k: dict(v) for k, v in excl.items()},
        "descriptive_by_failure_type": per_type,
        "is_mock": is_mock,
        "caveats": [
            "Descriptive statistics only; no detection or significance testing is performed.",
            "failure_type 'none' means no injected failure, not a correct answer.",
            "An injected case is not necessarily answered worse: the model may be unaffected.",
            "Mock provider: answers are placeholders, so quality metrics say nothing about a real model."
            if is_mock else "Real provider outputs.",
            "gold_evidence_items_* are annotation-derived and must not be used as detection features.",
        ],
    }


def _finalise(config, settings, st: _State, records, papers, selected, input_paths, hashes_before, metadata):
    run_dir = st.run_dir
    rec_by_q = {r.question_id: r for r in records}
    # Fill the answers of each case's original (known only after phase 1).
    originals = {c.original_question_id: st.qa[c.experiment_case_id] for c in st.cases if not c.is_injected}
    for c in st.cases:
        c.original_answer = originals[c.original_question_id].generated_answer
        if not c.is_injected:
            c.modified_answer = None
    rank = {ft: i for i, ft in enumerate(TYPE_ORDER)}
    qpos = {r.question_id: i for i, r in enumerate(selected)}
    st.cases.sort(key=lambda c: (qpos[c.original_question_id], rank.get(c.failure_type, 99)))

    evaluations: dict[str, QAEvaluationRecord] = {}
    for c in st.cases:
        ev = evaluate_record(st.qa[c.experiment_case_id], papers.get(c.paper_id), st.run_id)
        evaluations[c.experiment_case_id] = ev.model_copy(update={"experiment_case_id": c.experiment_case_id})
    signals = [case_signals(c, st.qa[c.experiment_case_id], evaluations[c.experiment_case_id],
                            papers[c.paper_id], rec_by_q[c.original_question_id].answers,
                            st.contexts_sent[c.experiment_case_id]) for c in st.cases]

    def write_jsonl(name: str, rows: list) -> None:
        with (run_dir / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r.model_dump(mode="json"), ensure_ascii=False) + "\n")

    write_jsonl(CASES_FILE, st.cases)
    write_jsonl(EXCLUDED_FILE, st.excluded)
    write_jsonl(EVAL_FILE, [evaluations[c.experiment_case_id] for c in st.cases])
    write_jsonl(SIGNALS_FILE, signals)
    flatten_signals(signals).to_csv(run_dir / SIGNALS_CSV, index=False)

    split = settings.qa.split
    other_q, other_p = _ids_of_other_splits(config, split, settings.qa.pilot)
    integrity = verify_split_integrity(
        st.cases, split, [r.question_id for r in records if r.split == split],
        [pid for pid, p in papers.items() if p.split == split], other_q, other_p)
    hashes_after = {str(p.name): sha256_file(p) for p in input_paths}
    integrity["input_files_unchanged"] = hashes_after == hashes_before
    integrity["input_sha256_before"] = hashes_before
    integrity["input_sha256_after"] = hashes_after
    save_json(integrity, run_dir / SPLIT_FILE)

    is_mock = bool(metadata["provider"]["is_mock"])
    summary = summarize_cases(st.cases, st.excluded, signals, len(selected), is_mock)
    summary.update({"fault_run_id": st.run_id, "split": split,
                    "split_integrity_passed": integrity["passed"],
                    "input_files_unchanged": integrity["input_files_unchanged"]})
    save_json(summary, run_dir / SUMMARY_FILE)
    if not integrity["input_files_unchanged"]:
        logger.error("Input dataset files changed during the run!")
    logger.info("Fault run %s: %d cases (%s), %d excluded; split integrity %s",
                st.run_id, len(st.cases), summary["cases_by_failure_type"], len(st.excluded),
                "passed" if integrity["passed"] else "FAILED")
    return run_dir, summary


def _metadata(config, settings: FaultRunSettings, provider, pricing, selected, inputs, hashes_before, run_id):
    from datetime import datetime, timezone

    return {
        "fault_run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": "qasper",
        "split": settings.qa.split,
        "injector_version": INJECTOR_VERSION,
        "evaluator_version": EVALUATOR_VERSION,
        "base_seed": settings.seed,
        "seed_derivation": "sha256(base_seed|question_id|failure_type)[:8] as int (per case)",
        "settings": settings.to_dict(),
        "selected_question_ids": [r.question_id for r in selected],
        "inputs": inputs,
        "input_sha256_before": hashes_before,
        "provider": provider.describe(),
        "pricing": {**asdict(pricing), "applied": pricing.model == provider.model and bool(pricing.source)},
        "prompt": {"version": PROMPT_VERSION, "template_sha256": template_fingerprint()},
        "context": {"truncation_strategy": TRUNCATION_STRATEGY, **asdict(settings.qa.context)},
        "scenario_specs": {ft.value: {**asdict(s), "category": s.category.value} for ft, s in SCENARIOS.items()},
        "git_commit": get_git_commit(),
        "environment": _environment(),
        "notes": [
            "Ground-truth labels come from the injection process, never from model outputs.",
            "Semantic faults and operational anomalies are never combined in one case.",
            "generation_failure answers are synthetic post-generation modifications, not model output.",
            "Every case is evaluated against the ORIGINAL paper and annotations.",
        ],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m src.faults.run_faults", description=__doc__.split("\n\n")[0])
    p.add_argument("--config", default=None)
    p.add_argument("--dataset", choices=["qasper"], default="qasper")
    p.add_argument("--split", choices=["train", "validation", "test"], default=None)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--pilot", dest="pilot", action="store_true", default=None)
    mode.add_argument("--full", dest="pilot", action="store_false")
    p.add_argument("--num-questions", type=int, default=None)
    p.add_argument("--question-id", action="append", default=None, dest="question_ids")
    p.add_argument("--provider", default=None, help="mock (default from config) | openai")
    p.add_argument("--model", default=None)
    p.add_argument("--seed", type=int, default=None, help="Fault seed (default: fault_injection.seed or random_seed)")
    p.add_argument("--scenarios", default=None,
                   help="Comma-separated subset, e.g. irrelevant_context,evidence_removal (default: config)")
    p.add_argument("--max-context-tokens", type=int, default=None)
    p.add_argument("--yes", action="store_true", help="Confirm paid requests above the configured limit")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    load_env_file()
    config = load_config(args.config)
    setup_logging(config)
    try:
        settings = fault_settings_from_config(
            config,
            only=args.scenarios.split(",") if args.scenarios else None,
            seed=args.seed,
            split=args.split, pilot=args.pilot, num_questions=args.num_questions,
            question_ids=tuple(args.question_ids) if args.question_ids else None,
            provider=args.provider, model=args.model, max_context_tokens=args.max_context_tokens,
        )
        run_dir, summary = run_fault_experiment(config, settings, confirmed=args.yes)
    except (RunAborted, ValueError, FileNotFoundError, NotImplementedError) as exc:
        logger.error("%s", exc)
        return 1
    print(json.dumps({k: summary[k] for k in ("fault_run_id", "cases_total", "cases_by_failure_type",
                                              "excluded_total", "split_integrity_passed",
                                              "input_files_unchanged")}, indent=2))
    print(f"Outputs: {run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
