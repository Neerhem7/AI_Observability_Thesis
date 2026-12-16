"""Per-question QASPER evaluation and aggregate summaries.

Aggregation levels (always labelled in the outputs)
---------------------------------------------------
* **Per question (best reference)**: the official convention. Each question
  gets the maximum F1 over its references. This *overestimates* agreement
  with humans when references differ, because the closest annotator is chosen
  after seeing the prediction.
* **Per question (mean over references)**: average F1 over all references of
  a question; a more conservative number, reported next to it.
* **Per annotation**: every (question, annotation) pair is one observation,
  grouped by that annotation's type (prediction-independent grouping).
* **Official-style aggregate**: the vendored official ``evaluate()``, in which
  questions without a usable prediction count as 0. Our per-question best-reference
  numbers are checked against it.

Skipped questions (never scored as wrong in the per-question means)
-------------------------------------------------------------------
* ``skipped_no_response``: the generation request failed (error/timeout).
* ``skipped_invalid_response``: a response arrived but contained neither an
  answer nor an explicit "not answerable" claim (e.g. not JSON).
* ``skipped_no_reference``: no reference annotation with answer content.
They are counted separately; only the official-style aggregate scores them as 0.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from typing import Any, Iterable

from src.evaluation.qasper_answer_eval import (
    UNANSWERABLE_REFERENCE,
    best_reference_index,
    build_references,
    reference_agreement,
    score_answer,
    yes_no_polarity,
)
from src.evaluation.qasper_evidence_eval import evaluate_evidence, scoring_gold, scoring_prediction
from src.evaluation.qasper_official import evaluate as official_evaluate
from src.schemas import (
    ApplicationStatus,
    QAEvaluationRecord,
    QAEvaluationSignals,
    QAExperimentRecord,
    QAReferenceScore,
    QasperPaper,
)

EVALUATOR_VERSION = "qasper-eval-v1"
ANSWER_TYPES = ("extractive", "abstractive", "yes_no", "unanswerable")
NOT_ANSWERABLE_MAPPING = "not_answerable_claim->Unanswerable"


# ---------------------------------------------------------------------------
# Per question
# ---------------------------------------------------------------------------
def prediction_for_scoring(record: QAExperimentRecord) -> tuple[str | None, str | None]:
    """Return (string to score, mapping applied) or (None, None) if there is no usable prediction.

    Adaptation: our prompt asks the model to say "The information is not available
    in the paper." and set ``answerable: false``. The official reference string for
    unanswerable questions is "Unanswerable", so an explicit not-answerable claim is
    scored as "Unanswerable" (as official QASPER baselines output). The original
    text stays in ``generated_answer``.
    """
    claim = record.quality_signals.answerability_claim if record.quality_signals else None
    if claim == "not_answerable":
        return UNANSWERABLE_REFERENCE, NOT_ANSWERABLE_MAPPING
    if record.generated_answer is not None:
        return record.generated_answer, None
    if claim == "answerable" and record.quality_signals and record.quality_signals.response_format_valid:
        return "", None  # valid response that claims an answer but gives an empty one
    return None, None


def evaluate_record(
    record: QAExperimentRecord,
    paper: QasperPaper | None,
    evaluation_id: str,
    text_evidence_only: bool = False,
) -> QAEvaluationRecord:
    references, skipped_refs = build_references(record.reference_annotations, text_evidence_only)
    agreement = reference_agreement(references)
    notes: list[str] = []
    if skipped_refs:
        notes.append(f"{skipped_refs} reference annotation(s) without answer content skipped")

    base = dict(
        evaluation_id=evaluation_id,
        experiment_id=record.experiment_id,
        question_id=record.question_id,
        paper_id=record.paper_id,
        split=record.split,
        provider=record.provider,
        model_name=record.model_name,
        is_mock=record.is_mock,
        evaluator_version=EVALUATOR_VERSION,
        generation_execution_status=record.execution_status,
        generation_format_valid=record.quality_signals.response_format_valid if record.quality_signals else None,
        generated_answer=record.generated_answer,
        supporting_evidence=record.supporting_evidence,
    )
    signal_base = dict(
        reference_count=len(references),
        answer_type=agreement["question_answer_type"],
        annotator_disagreement=agreement["annotator_disagreement"],
        unanswerable_disagreement=agreement["unanswerable_disagreement"],
        reference_pairwise_f1_mean=agreement["reference_pairwise_f1_mean"],
    )

    prediction, mapping = prediction_for_scoring(record)
    status = None
    if record.execution_status in (ApplicationStatus.ERROR, ApplicationStatus.TIMEOUT):
        status = "skipped_no_response"
    elif not references:
        status = "skipped_no_reference"
    elif prediction is None:
        status = "skipped_invalid_response"
    if status is not None:
        return QAEvaluationRecord(**base, notes=notes,
                                  signals=QAEvaluationSignals(evaluation_status=status, **signal_base))

    if prediction == "":
        notes.append("empty prediction (scored 0, official convention)")
    if mapping:
        notes.append(f"prediction mapped for scoring: {mapping}")
    if record.quality_signals and not record.quality_signals.response_format_valid:
        notes.append("response format was invalid; partially parsed answer scored")

    scores = [score_answer(prediction, r.answer) for r in references]
    best = best_reference_index([s.f1 for s in scores])
    polarity = yes_no_polarity(prediction)
    evidence, ev_scores = evaluate_evidence(record.supporting_evidence, references, paper)

    ref_scores = [
        QAReferenceScore(
            annotation_id=r.annotation_id,
            answer_type=r.answer_type,
            reference_answer=r.answer,
            exact_match=s.exact_match,
            precision=s.precision,
            recall=s.recall,
            f1=s.f1,
            yes_no_agreement=(polarity == (r.answer == "Yes")) if r.official_type == "boolean" and polarity is not None else None,
            reference_evidence_count=len(r.evidence),
            evidence_precision=e.precision,
            evidence_recall=e.recall,
            evidence_f1=e.f1,
            evidence_coverage=e.coverage,
        )
        for r, s, e in zip(references, scores, ev_scores)
    ]
    yes_no_refs = [rs for rs in ref_scores if rs.answer_type == "yes_no"]
    if yes_no_refs and polarity is None:
        notes.append("yes/no reference present but prediction polarity not parseable")
    yes_no_values = [rs.yes_no_agreement for rs in yes_no_refs if rs.yes_no_agreement is not None]

    signals = QAEvaluationSignals(
        evaluation_status="evaluated",
        **signal_base,
        best_reference_type=references[best].answer_type,
        answer_exact_match=any(s.exact_match for s in scores),
        answer_precision=scores[best].precision,
        answer_recall=scores[best].recall,
        answer_f1=scores[best].f1,
        answer_f1_mean_over_references=statistics.fmean(s.f1 for s in scores),
        prediction_claims_unanswerable=mapping == NOT_ANSWERABLE_MAPPING,
        yes_no_agreement=any(yes_no_values) if yes_no_values else None,
        evidence_precision=evidence.evidence_precision,
        evidence_recall=evidence.evidence_recall,
        evidence_f1=evidence.evidence_f1,
        evidence_coverage=evidence.evidence_coverage,
        evidence_match_status=evidence.status,
        evidence_evaluation_reliable=evidence.reliable,
    )
    return QAEvaluationRecord(
        **base, prediction_for_scoring=prediction, prediction_mapping=mapping,
        signals=signals, reference_scores=ref_scores, evidence=evidence, notes=notes,
    )


# ---------------------------------------------------------------------------
# Official cross-check
# ---------------------------------------------------------------------------
def official_aggregate(
    qa_records: list[QAExperimentRecord], evaluations: list[QAEvaluationRecord], text_evidence_only: bool
) -> dict[str, Any]:
    """Run the vendored official ``evaluate()`` on the same gold and predictions.

    Gold: every question with at least one reference. Predictions: evaluated
    questions only (others count as missing = 0, the official convention).
    Evidence strings are whitespace-normalised on both sides (documented adaptation,
    see qasper_evidence_eval), so this checks our aggregation against the official code.
    """
    gold: dict[str, Any] = {}
    for r in qa_records:
        refs, _ = build_references(r.reference_annotations, text_evidence_only)
        if refs:
            gold[r.question_id] = [
                {"answer": x.answer, "evidence": scoring_gold(x.evidence), "type": x.official_type} for x in refs
            ]
    predicted = {
        e.question_id: {
            "answer": e.prediction_for_scoring,
            "evidence": scoring_prediction(e.evidence.predicted_items) if e.evidence else [],
        }
        for e in evaluations
        if e.signals.evaluation_status == "evaluated"
    }
    if not gold:
        return {"questions_in_gold": 0}
    result = official_evaluate(gold, predicted)
    return {"questions_in_gold": len(gold), **result}


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def _mean(values: Iterable[float | bool | None]) -> dict[str, Any]:
    """Mean with its n; None when there is nothing to average (never a misleading 0)."""
    vals = [float(v) for v in values if v is not None]
    return {"n": len(vals), "mean": round(statistics.fmean(vals), 4) if vals else None}


def _answer_block(evals: list[QAEvaluationRecord]) -> dict[str, Any]:
    s = [e.signals for e in evals]
    return {
        "questions": len(evals),
        "exact_match": _mean(x.answer_exact_match for x in s),
        "precision": _mean(x.answer_precision for x in s),
        "recall": _mean(x.answer_recall for x in s),
        "f1_best_reference": _mean(x.answer_f1 for x in s),
        "f1_mean_over_references": _mean(x.answer_f1_mean_over_references for x in s),
    }


def _counts(values: Iterable[Any]) -> dict[str, int]:
    return dict(sorted(Counter("null" if v is None else str(v) for v in values).items()))


def summarize(
    qa_records: list[QAExperimentRecord],
    evaluations: list[QAEvaluationRecord],
    context: dict[str, Any],
    text_evidence_only: bool = False,
) -> dict[str, Any]:
    evaluated = [e for e in evaluations if e.signals.evaluation_status == "evaluated"]
    is_mock = any(e.is_mock for e in evaluations)

    by_qtype: dict[str, list[QAEvaluationRecord]] = defaultdict(list)
    by_best: dict[str, list[QAEvaluationRecord]] = defaultdict(list)
    for e in evaluated:
        by_qtype[e.signals.answer_type or "null"].append(e)
        by_best[e.signals.best_reference_type or "null"].append(e)

    ann_rows = [(e, rs) for e in evaluated for rs in e.reference_scores]
    by_ann: dict[str, list[QAReferenceScore]] = defaultdict(list)
    for _, rs in ann_rows:
        by_ann[rs.answer_type].append(rs)

    def ann_block(rows: list[QAReferenceScore]) -> dict[str, Any]:
        return {
            "annotations": len(rows),
            "exact_match": _mean(r.exact_match for r in rows),
            "precision": _mean(r.precision for r in rows),
            "recall": _mean(r.recall for r in rows),
            "f1": _mean(r.f1 for r in rows),
        }

    # Unanswerable: per annotation, model claim vs annotation.
    unans_table = Counter()
    for e, rs in ann_rows:
        ref_unans = rs.answer_type == "unanswerable"
        claim = bool(e.signals.prediction_claims_unanswerable)
        unans_table[f"reference_{'unanswerable' if ref_unans else 'answerable'}__model_claims_{'unanswerable' if claim else 'answerable'}"] += 1

    yes_no_q = [e for e in evaluated if any(rs.answer_type == "yes_no" for rs in e.reference_scores)]
    ev = [e.evidence for e in evaluated if e.evidence is not None]
    reliable = [e for e in evaluated if e.evidence and e.evidence.reliable]
    all_refs_counts = [len(r.reference_annotations) for r in qa_records]
    status_counts = _counts(e.signals.evaluation_status for e in evaluations)

    official = official_aggregate(qa_records, evaluations, text_evidence_only)
    # Consistency check: our per-question best-reference F1 must reproduce the official numbers.
    gold_n = official.get("questions_in_gold", 0)
    ours_answer = sum(e.signals.answer_f1 or 0.0 for e in evaluated) / gold_n if gold_n else None
    ours_evidence = sum(e.signals.evidence_f1 or 0.0 for e in evaluated) / gold_n if gold_n else None
    consistent = (
        gold_n == 0
        or (abs(ours_answer - official["Answer F1"]) < 1e-9 and abs(ours_evidence - official["Evidence F1"]) < 1e-9)
    )

    return {
        **context,
        "is_mock": is_mock,
        "WARNING": "MOCK PROVIDER RUN: placeholder outputs, NOT model performance. Pipeline test only."
        if is_mock else None,
        "interpretation_note": "Token F1/EM measure lexical overlap with human answers. They do not "
        "measure factual correctness or hallucination. Best-reference scores overestimate "
        "agreement when annotators disagree; see f1_mean_over_references and per_annotation.",
        "counts": {
            "questions_in_run": len(qa_records),
            "questions_evaluated": len(evaluated),
            "questions_skipped": len(evaluations) - len(evaluated),
            "evaluation_status": status_counts,
            "generation_status_of_evaluated": _counts(e.generation_execution_status.value for e in evaluated),
            "evaluated_with_unanswerable_mapping": sum(1 for e in evaluated if e.prediction_mapping),
        },
        "answer_per_question_best_reference": _answer_block(evaluated),
        "answer_by_question_answer_type": {
            t: _answer_block(by_qtype[t]) for t in [*ANSWER_TYPES, "mixed"] if t in by_qtype
        },
        "answer_by_best_reference_type_official_convention": {
            t: _answer_block(by_best[t]) for t in ANSWER_TYPES if t in by_best
        },
        "answer_per_annotation": {
            "all": ann_block([rs for _, rs in ann_rows]),
            **{t: ann_block(by_ann[t]) for t in ANSWER_TYPES if t in by_ann},
        },
        "yes_no": {
            "questions_with_yes_no_reference": len(yes_no_q),
            "polarity_agreement": _mean(e.signals.yes_no_agreement for e in yes_no_q),
            "polarity_unparseable": sum(1 for e in yes_no_q if e.signals.yes_no_agreement is None),
        },
        "unanswerable_per_annotation": dict(sorted(unans_table.items())),
        "annotations": {
            "questions_with_multiple_annotations": sum(1 for n in all_refs_counts if n > 1),
            "questions_with_answer_type_disagreement": sum(1 for e in evaluations if e.signals.annotator_disagreement),
            "questions_with_unanswerable_disagreement": sum(1 for e in evaluations if e.signals.unanswerable_disagreement),
            "reference_pairwise_f1_mean (human-human)": _mean(e.signals.reference_pairwise_f1_mean for e in evaluations),
            "questions_without_references": sum(1 for n in all_refs_counts if n == 0),
            "questions_skipped_no_usable_reference": status_counts.get("skipped_no_reference", 0),
        },
        "evidence": {
            "questions_with_reference_evidence": sum(1 for x in ev if x.reference_evidence_available),
            "questions_without_reference_evidence": sum(1 for x in ev if not x.reference_evidence_available),
            "match_status": _counts(x.status for x in ev),
            "predicted_quote_locations": _counts(it.location for x in ev for it in x.predicted_items),
            "gold_evidence_classes": dict(sum((Counter(x.reference_evidence_types) for x in ev), Counter())),
            "reliability_issues": _counts(i for x in ev for i in x.reliability_issues),
            "evidence_f1_all_evaluated": _mean(e.signals.evidence_f1 for e in evaluated),
            "evidence_f1_reliable_only": _mean(e.signals.evidence_f1 for e in reliable),
            "evidence_f1_with_reference_evidence_and_reliable": _mean(
                e.signals.evidence_f1 for e in reliable if e.evidence.reference_evidence_available),
            "evidence_precision_all_evaluated": _mean(e.signals.evidence_precision for e in evaluated),
            "evidence_recall_all_evaluated": _mean(e.signals.evidence_recall for e in evaluated),
            "evidence_coverage": _mean(e.signals.evidence_coverage for e in evaluated),
        },
        "official_evaluator": {
            **official,
            "note": "Vendored official evaluate(); questions without a usable prediction count as 0.",
            "consistent_with_per_question_scores": consistent,
        },
    }


def breakdown_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Flat rows for answer_type_breakdown.csv (three labelled views)."""
    rows: list[dict[str, Any]] = []
    for view, key, count_key in (
        ("question_answer_type", "answer_by_question_answer_type", "questions"),
        ("best_reference_type (official)", "answer_by_best_reference_type_official_convention", "questions"),
        ("per_annotation", "answer_per_annotation", "annotations"),
    ):
        for t, b in summary[key].items():
            rows.append({
                "view": view, "answer_type": t, "n": b[count_key],
                "exact_match": b["exact_match"]["mean"], "precision": b["precision"]["mean"],
                "recall": b["recall"]["mean"],
                "f1": (b.get("f1_best_reference") or b.get("f1"))["mean"],
                "f1_mean_over_references": (b.get("f1_mean_over_references") or {}).get("mean"),
            })
    return rows


def report_markdown(summary: dict[str, Any]) -> str:
    def fmt(m: dict[str, Any] | None) -> str:
        return "n/a" if not m or m["mean"] is None else f"{m['mean']:.4f} (n={m['n']})"

    c = summary["counts"]
    a = summary["answer_per_question_best_reference"]
    lines = [f"# QASPER evaluation report: {summary.get('experiment_id')}", ""]
    if summary.get("WARNING"):
        lines += [f"> **{summary['WARNING']}**", ""]
    lines += [
        f"- Provider / model: {summary.get('provider')} / {summary.get('model_name')}",
        f"- Split: {summary.get('split')} · Evaluated at: {summary.get('evaluated_at')} · Evaluator: {summary.get('evaluator_version')}",
        f"- Text-evidence-only: {summary.get('text_evidence_only')}",
        "", f"_{summary['interpretation_note']}_", "",
        "## Coverage", "",
        "| item | value |", "|---|---|",
        f"| questions in run | {c['questions_in_run']} |",
        f"| evaluated | {c['questions_evaluated']} |",
        f"| skipped | {c['questions_skipped']} |",
        *[f"| status: {k} | {v} |" for k, v in c["evaluation_status"].items()],
        f"| scored via not-answerable → \"Unanswerable\" mapping | {c['evaluated_with_unanswerable_mapping']} |",
        "", "## Answer metrics (per question, evaluated questions only)", "",
        "| metric | value |", "|---|---|",
        f"| Exact Match (max over references) | {fmt(a['exact_match'])} |",
        f"| Precision (best-F1 reference) | {fmt(a['precision'])} |",
        f"| Recall (best-F1 reference) | {fmt(a['recall'])} |",
        f"| F1 (best reference, official convention) | {fmt(a['f1_best_reference'])} |",
        f"| F1 (mean over references, conservative) | {fmt(a['f1_mean_over_references'])} |",
        "", "## By answer type", "",
        "| view | type | n | EM | P | R | F1 |", "|---|---|---|---|---|---|---|",
    ]
    for r in breakdown_rows(summary):
        cells = [r["view"], r["answer_type"], r["n"]] + [
            "n/a" if r[k] is None else f"{r[k]:.4f}" for k in ("exact_match", "precision", "recall", "f1")]
        lines.append("| " + " | ".join(str(x) for x in cells) + " |")
    yn, ann, evd, off = summary["yes_no"], summary["annotations"], summary["evidence"], summary["official_evaluator"]
    lines += [
        "", "Views: *question_answer_type* = type all annotators agree on (or `mixed`); "
        "*best_reference_type* = type of the best-matching reference (official evaluator's grouping, "
        "depends on the prediction); *per_annotation* = every (question, annotation) pair.",
        "", "## Yes/no and unanswerable", "",
        f"- Questions with a yes/no reference: {yn['questions_with_yes_no_reference']}; "
        f"polarity agreement: {fmt(yn['polarity_agreement'])}; unparseable polarity: {yn['polarity_unparseable']}",
        *[f"- {k}: {v}" for k, v in summary["unanswerable_per_annotation"].items()],
        "", "## Annotations", "",
        *[f"- {k}: {fmt(v) if isinstance(v, dict) else v}" for k, v in ann.items()],
        "", "## Evidence", "",
        *[f"- {k}: {fmt(v) if isinstance(v, dict) and 'mean' in v else v}" for k, v in evd.items()],
        "", "## Official evaluator (missing predictions = 0)", "",
        f"- Answer F1: {off.get('Answer F1')}", f"- Evidence F1: {off.get('Evidence F1')}",
        f"- Answer F1 by type: {off.get('Answer F1 by type')}",
        f"- Missing predictions: {off.get('Missing predictions')}",
        f"- Consistent with per-question scores: {off.get('consistent_with_per_question_scores')}",
        "", "## Limitations", "",
        "- Token F1/EM measure lexical overlap with human answers, not factual correctness or hallucination.",
        "- Best-reference scoring overestimates agreement when annotators disagree.",
        "- Evidence: model quotes are mapped to paragraphs/captions by exact (whitespace-normalised) "
        "substring search; edited quotes count as not found. Gold evidence that is a heading, a fragment "
        "or not in the paper cannot be matched exactly. Such questions are flagged unreliable and reported separately.",
        "- Answerable references without evidence get evidence F1 = 1 for an empty prediction (official convention).",
        "",
    ]
    return "\n".join(lines)
