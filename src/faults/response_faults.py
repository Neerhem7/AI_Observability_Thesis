"""Post-generation response fault (Scenario C): unsupported claim insertion.

A synthetic factual claim is inserted into a COPY of the model's answer. The
original answer and record stay untouched; the modified copy is marked
``response_origin = synthetic_post_generation_modification`` and is never
presented as something the LLM generated. Label: ``generation_failure``.

Claims are filled from fixed templates with deliberately fictional names
(datasets, baselines) and numbers. "Unsupported" is checked lexically: none of
the claim's anchor strings may occur in the paper (title, abstract, full text,
captions); otherwise the claim is re-drawn (max ``MAX_DRAWS`` times) and the
case is excluded if none passes. This is a string check, not semantic
verification; fictional names make the claim unsupported by construction.

Eligibility: the original response must be valid, claim the question is
answerable and contain a non-empty answer (inserting a claim into a
"not available" response or an unparseable output would change the
answerability claim or scoring path, not just add an unsupported claim).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from src.evaluation.qasper_evidence_eval import norm_ws
from src.faults.common import Excluded, Injected
from src.schemas import ApplicationStatus, QAExperimentRecord, QasperPaper

CLAIM_TEMPLATES: dict[str, str] = {
    "extra_benchmark": "In addition, the method achieves {value}% accuracy on the {dataset} benchmark.",
    "baseline_margin": "It also outperforms {baseline} by {delta} points on the {dataset} benchmark.",
    "training_cost": "Training the model took {hours} hours on {gpus} {hardware} GPUs.",
    "parameter_count": "The final model has {params} million parameters, as reported for {baseline}.",
}
FICTIONAL_DATASETS = ["Halvorsen-QA", "MERIDIAN-12", "Tavistock-Dialogue", "CoralNLI-X", "Brennan-Legal-7"]
FICTIONAL_BASELINES = ["LexiNet-R", "OrrinFormer", "the Kestrel-9 encoder", "QuillBERT-v3"]
FICTIONAL_HARDWARE = ["Vantor V9", "Helix-H40", "Corvid C7"]
POSITIONS = ("end", "start")
MAX_DRAWS = 20


@dataclass(frozen=True)
class ClaimInsertionSettings:
    position: str = "end"

    def __post_init__(self) -> None:
        if self.position not in POSITIONS:
            raise ValueError(f"position must be one of {POSITIONS}")


def _paper_text(paper: QasperPaper | None) -> str:
    if paper is None:
        return ""
    parts = [paper.title or "", paper.abstract or ""]
    parts += [s.section_name or "" for s in paper.full_text or []]
    parts += [p for s in paper.full_text or [] for p in s.paragraphs]
    parts += [f.caption or "" for f in paper.figures_and_tables]
    return norm_ws(" ".join(parts)).lower()


def draw_claim(rng: random.Random) -> tuple[str, str, list[str]]:
    """(template id, claim text, anchor strings that must be absent from the paper)."""
    tid = rng.choice(sorted(CLAIM_TEMPLATES))
    values = {
        "dataset": rng.choice(FICTIONAL_DATASETS),
        "baseline": rng.choice(FICTIONAL_BASELINES),
        "hardware": rng.choice(FICTIONAL_HARDWARE),
        "value": f"{rng.uniform(60, 99):.1f}",
        "delta": f"{rng.uniform(1.5, 12):.1f}",
        "hours": str(rng.randint(30, 900)),
        "gpus": str(rng.choice([3, 5, 6, 12, 24])),
        "params": str(rng.randint(130, 9800)),
    }
    template = CLAIM_TEMPLATES[tid]
    used = [k for k in values if "{" + k + "}" in template]
    return tid, template.format(**values), [values[k] for k in used]


def eligible_for_claim(record: QAExperimentRecord) -> str | None:
    """None if eligible, else the exclusion reason."""
    if record.execution_status != ApplicationStatus.SUCCESS:
        return f"original_status_{record.execution_status.value}"
    q = record.quality_signals
    if q is None or not q.response_format_valid:
        return "original_response_invalid"
    if q.answerability_claim != "answerable":
        return "original_answer_claims_not_answerable"
    if not (record.generated_answer or "").strip():
        return "original_answer_empty"
    return None


def inject_unsupported_claim(
    record: QAExperimentRecord,
    paper: QasperPaper | None,
    settings: ClaimInsertionSettings,
    rng: random.Random,
) -> Injected | Excluded:
    """Return the modified answer STRING (``payload``); the record itself is not changed."""
    reason = eligible_for_claim(record)
    if reason:
        return Excluded(reason)
    text = _paper_text(paper)
    rejected = []
    for draw in range(1, MAX_DRAWS + 1):
        tid, claim, anchors = draw_claim(rng)
        present = [a for a in anchors if a.lower() in text]
        if not present:
            break
        rejected.append({"claim": claim, "anchors_found_in_paper": present})
    else:
        return Excluded("could_not_draw_unsupported_claim", {"rejected": rejected})
    original = record.generated_answer or ""
    modified = f"{original.rstrip()} {claim}" if settings.position == "end" else f"{claim} {original.lstrip()}"
    metadata = {
        "settings": {"position": settings.position},
        "template_id": tid,
        "inserted_claim": claim,
        "claim_anchors": anchors,
        "support_check": "lexical: no anchor string occurs in title/abstract/full text/captions",
        "draws": draw,
        "rejected_draws": rejected,
        "synthetic": True,
        "note": "Synthetic post-generation fault; the claim was NOT generated by the LLM.",
    }
    return Injected(modified, [claim], metadata)
