"""Split-integrity and traceability checks for a set of controlled cases.

No leakage across splits: every case (original or variant) stays in the split
of its source question, donor paragraphs (Scenario A) come from papers of the
same split only, and every variant points to an original case of the same
question/paper/split.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable

from src.schemas import InjectionCase


def _check(violations: list[Any]) -> dict[str, Any]:
    return {"passed": not violations, "violations": violations[:50], "violation_count": len(violations)}


def verify_split_integrity(
    cases: list[InjectionCase],
    split: str,
    split_question_ids: Iterable[str],
    split_paper_ids: Iterable[str],
    other_split_question_ids: Iterable[str] = (),
    other_split_paper_ids: Iterable[str] = (),
) -> dict[str, Any]:
    qids, pids = set(split_question_ids), set(split_paper_ids)
    other_q, other_p = set(other_split_question_ids), set(other_split_paper_ids)
    by_id = {c.experiment_case_id: c for c in cases}
    checks: dict[str, dict[str, Any]] = {}

    checks["case_split_matches_run_split"] = _check(
        [c.experiment_case_id for c in cases if c.split != split])
    checks["questions_belong_to_split"] = _check(
        [c.original_question_id for c in cases if c.original_question_id not in qids])
    checks["papers_belong_to_split"] = _check(
        [c.paper_id for c in cases if c.paper_id not in pids])
    checks["no_question_in_other_splits"] = _check(
        sorted({c.original_question_id for c in cases} & other_q))
    checks["no_paper_in_other_splits"] = _check(sorted({c.paper_id for c in cases} & other_p))

    donor_problems = []
    for c in cases:
        for r in c.injection_metadata.get("replacements", []):
            if r.get("donor_split") != split or r.get("donor_paper_id") not in pids or r.get("donor_paper_id") in other_p:
                donor_problems.append({"case": c.experiment_case_id, "donor": r.get("donor_paper_id"),
                                       "donor_split": r.get("donor_split")})
    checks["donor_paragraphs_from_same_split"] = _check(donor_problems)

    dup = [k for k, n in Counter(c.experiment_case_id for c in cases).items() if n > 1]
    checks["unique_case_ids"] = _check(dup)

    trace = []
    for c in cases:
        o = by_id.get(c.original_case_id)
        if o is None or o.is_injected or (o.original_question_id, o.paper_id, o.split) != (
            c.original_question_id, c.paper_id, c.split):
            trace.append(c.experiment_case_id)
    checks["variants_traceable_to_original"] = _check(trace)

    originals = Counter(c.original_question_id for c in cases if not c.is_injected)
    checks["one_original_per_question"] = _check(
        sorted({c.original_question_id for c in cases if originals[c.original_question_id] != 1}))

    one_label = [c.experiment_case_id for c in cases if c.ground_truth_failure_label != c.failure_type]
    checks["single_label_per_case"] = _check(one_label)
    return {"split": split, "passed": all(v["passed"] for v in checks.values()),
            "cases_checked": len(cases), "checks": checks}
