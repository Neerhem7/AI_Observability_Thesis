"""Human-supervised AI annotation assistant for the real hybrid pilot (Milestone 7M, protocol v2).

Reuses the 7D annotation schema (``annotation_schema``) unchanged. Protocol v2 (approved revision):

* AI output is an ``AIAnnotationProposal`` (7D decision, span categories, flags; advisory ``supported_spans``),
  a different record type that can never be parsed as a 7D ``Annotation``, with ``is_ground_truth = False``.
  Proposals for all 180 items are stored SEALED until the item's primary human record is locked.
* The primary human annotates all 180 items blind (``HumanAnnotationRecord`` wrapping a 7D ``Annotation``);
  every saved record is locked by hash and never replaced. A second human annotates a seeded random sample
  of 54 items blind to the AI proposals and to the primary labels.
* AI-vs-human comparisons (``comparisons/``), human agreement (``agreement/``, two human sets only, computed
  before any adjudication) and adjudicated labels (``adjudication/``) are stored separately; the original
  human records are never changed. Final labels come only from humans (7D ``adjudicate``).

Inputs come only from a verified pilot ``annotation_export.jsonl`` (already blind). Annotators see a further
anonymised ``annotation_id``; the mapping to the pipeline's ``request_id`` is a separate file.

This module makes no network calls and imports no provider SDK.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Literal

from pydantic import Field, model_validator

from src.schemas import StrictModel

from .annotation_schema import (ANNOTATION_SCHEMA_VERSION, AdjudicatedLabel, AnnotatedSpan, Annotation,
                                AnnotatorType, Decision, SpanCategory, adjudicate)

ASSIST_VERSION = "hybrid-annotation-assist-v1"
PROPOSAL_SCHEMA_VERSION = "hybrid-ai-proposal-v1"
REVIEW_SCHEMA_VERSION = "hybrid-human-review-v1"   # recorded in batch_manifest.json (v1); superseded by
#                                                    protocol v2 human records (hybrid-human-annotation-v1)
PROPOSAL_PROMPT_VERSION = "m7m-proposal-instructions-v1"
GUIDELINES_VERSION = ANNOTATION_SCHEMA_VERSION            # "hybrid-annotation-v1" (7D guidelines)
BATCH_RULE = "m7m-batch-v1"
ID_SCHEME = "ann_ + sha256('hybrid-annotation-m7m-v1|<request_id>')[:16]"
N_BATCHES, BATCH_SIZE, N_ITEMS = 9, 20, 180
TASKS = ("Data2txt", "QA", "Summary")

EXPORT_FIELDS = frozenset({"annotation_item_id", "context_text", "guidelines_version", "instruction_prompt",
                           "question", "response_sha256", "response_text", "structured_data", "task_type"})
# What an annotator (human or AI) is shown: the generator's own input and its response, nothing else.
BLIND_FIELDS = ("annotation_id", "task_type", "instruction_prompt", "question", "context_text", "structured_data",
                "response_text", "response_sha256", "guidelines_version")
FORBIDDEN_KEYS = frozenset({"request_id", "annotation_item_id", "source_id", "model", "resolved_model", "provider",
                            "pilot_partition", "split", "official_split", "context_group", "source_corpus",
                            "telemetry", "latency", "cost", "labels", "label", "spans", "hallucination",
                            "hallucinated", "features", "injection", "fault", "historical"})


class AssistError(ValueError):
    """The export, a batch, a proposal or a review failed verification."""


# ------------------------------------------------------------------------------------------------ helpers
def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canonical_sha(obj: Any) -> str:
    return _sha_bytes(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def annotation_id(request_id: str) -> str:
    return "ann_" + _sha_bytes(f"hybrid-annotation-m7m-v1|{request_id}".encode("utf-8"))[:16]


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not Path(path).exists():
        return []
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def _write_once(path: Path, text: str) -> None:
    path = Path(path)
    if path.exists():
        raise AssistError(f"{path} exists; annotation files are never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        f.write(text)


# ------------------------------------------------------------------------------------------------ export + batches
def load_export(run_dir: Path) -> tuple[list[dict[str, Any]], str]:
    """Read and verify the run's blind export (read only). Returns (rows, export sha256)."""
    run_dir = Path(run_dir)
    path = run_dir / "annotation_export.jsonl"
    raw = path.read_bytes()
    sha = _sha_bytes(raw)
    recorded = json.loads((run_dir / "file_hashes.json").read_text(encoding="utf-8")).get(path.name)
    if recorded != sha:
        raise AssistError("annotation_export.jsonl does not match the run's file_hashes.json")
    audit = json.loads((run_dir / "integrity_audit.json").read_text(encoding="utf-8"))
    if not audit.get("all_passed") or not any(c["check"] == "annotation_export_is_blind" and c["ok"]
                                              for c in audit["checks"]):
        raise AssistError("the run's integrity audit did not pass (or did not confirm a blind export)")
    rows = [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]
    problems = []
    if len(rows) != N_ITEMS:
        problems.append(f"{len(rows)} rows, {N_ITEMS} expected")
    if any(set(r) != EXPORT_FIELDS for r in rows):
        problems.append("unexpected export fields (possible leakage)")
    if len({r["annotation_item_id"] for r in rows}) != len(rows):
        problems.append("duplicate item ids")
    if any(_sha_bytes(r["response_text"].encode("utf-8")) != r["response_sha256"] for r in rows):
        problems.append("response_sha256 mismatch")
    counts = {t: sum(r["task_type"] == t for r in rows) for t in TASKS}
    if counts != {t: N_ITEMS // len(TASKS) for t in TASKS}:
        problems.append(f"task counts {counts}")
    if any(r["guidelines_version"] != GUIDELINES_VERSION for r in rows):
        problems.append("guidelines version differs")
    if problems:
        raise AssistError("export refused: " + "; ".join(problems))
    return rows, sha


def plan_batches(rows: list[dict[str, Any]], seed: int = 42) -> list[list[str]]:
    """Nine batches of twenty annotation ids. Within each task, ids are ordered by
    sha256('<seed>|m7m-batch-v1|<task>|<annotation_id>'); tasks are interleaved round-robin (Data2txt, QA,
    Summary) and the sequence is cut into consecutive blocks of 20, so every batch has 6-7 items per task.
    Uses only the seed, the task and the anonymised id: no label, split, model, response or outcome."""
    queues = []
    for t in TASKS:
        ids = [annotation_id(r["annotation_item_id"]) for r in rows if r["task_type"] == t]
        queues.append(sorted(ids, key=lambda i: _sha_bytes(f"{seed}|{BATCH_RULE}|{t}|{i}".encode("utf-8"))))
    order = [q[i] for i in range(max(len(q) for q in queues)) for q in queues if i < len(q)]
    if len(order) != N_ITEMS or len(set(order)) != N_ITEMS:
        raise AssistError("annotation ids are not unique")
    return [order[k * BATCH_SIZE:(k + 1) * BATCH_SIZE] for k in range(N_BATCHES)]


def blind_item(row: dict[str, Any]) -> dict[str, Any]:
    item = {"annotation_id": annotation_id(row["annotation_item_id"]),
            **{k: row[k] for k in BLIND_FIELDS if k != "annotation_id"}}
    leaked = FORBIDDEN_KEYS & set(item)
    if leaked:
        raise AssistError(f"blind item would expose {sorted(leaked)}")
    return item


def build_plan(run_dir: Path, seed: int = 42) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict]]:
    """(manifest, id map rows, blind items by annotation id). Writes nothing."""
    run_dir = Path(run_dir)
    rows, export_sha = load_export(run_dir)
    items = {i["annotation_id"]: i for i in map(blind_item, rows)}
    batches = plan_batches(rows, seed)
    manifest = {
        "assist_version": ASSIST_VERSION, "guidelines_version": GUIDELINES_VERSION,
        "proposal_schema_version": PROPOSAL_SCHEMA_VERSION, "review_schema_version": REVIEW_SCHEMA_VERSION,
        "run_id": run_dir.name, "export_file": str(run_dir / "annotation_export.jsonl"),
        "export_sha256": export_sha, "n_items": N_ITEMS, "n_batches": N_BATCHES, "batch_size": BATCH_SIZE,
        "batch_rule": BATCH_RULE, "batch_rule_description": plan_batches.__doc__.split("\n", 1)[1].strip(),
        "seed": seed, "id_scheme": ID_SCHEME, "blind_fields": list(BLIND_FIELDS),
        "batches": [{"batch_id": f"batch_{k + 1:02d}", "annotation_ids": ids,
                     "task_counts": {t: sum(items[i]["task_type"] == t for i in ids) for t in TASKS},
                     "blind_items_sha256": canonical_sha([items[i] for i in ids])}
                    for k, ids in enumerate(batches)]}
    manifest["manifest_sha256"] = canonical_sha(manifest)
    id_map = sorted(({"annotation_id": annotation_id(r["annotation_item_id"]), "request_id": r["annotation_item_id"],
                      "response_sha256": r["response_sha256"]} for r in rows), key=lambda x: x["annotation_id"])
    return manifest, id_map, items


def batch_items(manifest: dict[str, Any], items: dict[str, dict], batch_id: str) -> list[dict[str, Any]]:
    b = {x["batch_id"]: x for x in manifest["batches"]}.get(batch_id)
    if b is None:
        raise AssistError(f"unknown batch {batch_id}")
    out = [items[i] for i in b["annotation_ids"]]
    if canonical_sha(out) != b["blind_items_sha256"]:
        raise AssistError(f"{batch_id}: blind items differ from the manifest")
    return out


# ------------------------------------------------------------------------------------------------ formats
class SupportedSpan(StrictModel):
    """Advisory only: a response claim the AI found supported, with the verbatim supporting context."""
    start: int = Field(ge=0)
    end: int = Field(ge=1)
    text: str = Field(min_length=1)
    context_evidence: str = Field(min_length=1)
    context_evidence_location: str | None = None

    @model_validator(mode="after")
    def _check(self) -> "SupportedSpan":
        if self.end <= self.start:
            raise ValueError("span end must be after start")
        return self


class AIAnnotationProposal(StrictModel):
    """One AI-generated PROPOSAL for one response. Not human annotation; not ground truth."""
    schema_version: Literal["hybrid-ai-proposal-v1"] = PROPOSAL_SCHEMA_VERSION
    base_schema_version: Literal["hybrid-annotation-v1"] = ANNOTATION_SCHEMA_VERSION
    annotation_method: Literal["ai_assisted_proposal"] = "ai_assisted_proposal"
    is_ground_truth: Literal[False] = False
    annotation_id: str = Field(pattern=r"^ann_[0-9a-f]{16}$")
    batch_id: str = Field(pattern=r"^batch_0[1-9]$")
    response_sha256: str = Field(min_length=64, max_length=64)
    model_provider: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    instructions_version: Literal["m7m-proposal-instructions-v1"] = PROPOSAL_PROMPT_VERSION
    guidelines_version: Literal["hybrid-annotation-v1"] = GUIDELINES_VERSION
    created_at: datetime
    decision: Decision
    spans: list[AnnotatedSpan] = Field(default_factory=list)         # 7D categories, unchanged
    supported_spans: list[SupportedSpan] = Field(default_factory=list)
    incorrect_refusal: bool = False
    truncated: bool = False
    confidence: int = Field(ge=1, le=3)
    rationale: str = Field(min_length=1, max_length=2000)
    is_synthetic: bool

    @model_validator(mode="after")
    def _check(self) -> "AIAnnotationProposal":
        if self.decision == Decision.HALLUCINATED and not self.spans:
            raise ValueError("'hallucinated' needs at least one span")
        if self.decision != Decision.HALLUCINATED and self.spans:
            raise ValueError("spans are only allowed with decision 'hallucinated'")
        if self.created_at.tzinfo is None:
            raise ValueError("created_at must be timezone-aware")
        return self


def proposal_sha256(p: AIAnnotationProposal) -> str:
    return canonical_sha(json.loads(p.model_dump_json()))


def judgement_key(x: AIAnnotationProposal | Annotation) -> tuple:
    """Decision, exact span offsets + categories, and flags."""
    return (x.decision, tuple(sorted((s.start, s.end, s.category.value) for s in x.spans)),
            x.incorrect_refusal, x.truncated)


# ------------------------------------------------------------------------------------------------ validation
def _haystack(item: dict[str, Any]) -> str:
    sd = item.get("structured_data")
    return "\n".join(x for x in (item.get("instruction_prompt"), item.get("context_text"),
                                  json.dumps(sd, ensure_ascii=False) if sd is not None else None) if x)


def validate_proposal(raw: dict[str, Any], item: dict[str, Any], batch_id: str) -> AIAnnotationProposal:
    """Parse + check one proposal against the blind item it is about. Raises AssistError with all problems."""
    try:
        p = AIAnnotationProposal(**raw)
    except ValueError as e:
        raise AssistError(f"invalid proposal: {e}") from e
    problems = []
    resp, hay = item["response_text"], _haystack(item)
    if p.annotation_id != item["annotation_id"] or p.response_sha256 != item["response_sha256"]:
        problems.append("annotation_id / response_sha256 do not match the item")
    if p.batch_id != batch_id:
        problems.append(f"batch_id {p.batch_id} != {batch_id}")
    ranges = []
    for s in [*p.spans, *p.supported_spans]:
        if s.end > len(resp) or resp[s.start:s.end] != s.text:
            problems.append(f"span {s.start}-{s.end} text does not match the response")
        if s.context_evidence and s.context_evidence not in hay:
            problems.append(f"span {s.start}-{s.end}: context_evidence is not verbatim from the input")
        ranges.append((s.start, s.end))
    ranges.sort()
    if any(b[0] < a[1] for a, b in zip(ranges, ranges[1:])):
        problems.append("spans overlap (a claim is either supported or labelled, once)")
    if problems:
        raise AssistError(f"{p.annotation_id}: " + "; ".join(problems))
    return p




# ================================================================================================ protocol v2
# Independence protocol (7M revision, approved 2026-12-16):
#   1. AI proposals for all 180 items are stored SEALED (never shown to a human before reveal).
#   2. The primary human annotates all 180 items blind; each saved record is LOCKED (hash in locks.jsonl).
#   3. An item's AI proposal is REVEALED only after that item's primary record is locked.
#   4. AI-vs-human comparisons are stored separately (comparisons/); they are never labels.
#   5. A second human annotates a seeded random sample of 54 items (18 per task) blind to the AI and to the
#      primary labels; agreement uses ONLY the two locked human sets and must be computed before any
#      adjudication exists.
#   6. Adjudicated labels are stored separately (adjudication/); original records are never changed.
PROTOCOL_VERSION = "m7m-protocol-v2"
HUMAN_RECORD_SCHEMA_VERSION = "hybrid-human-annotation-v1"
ADJUDICATION_SCHEMA_VERSION = "hybrid-adjudication-v1"
SECOND_SAMPLE_RULE = "m7m-second-annotator-v1"
SECOND_PER_TASK = 18                                     # 54 items = 30 % (within the approved 45-60)
ROLES = ("primary", "secondary")

# Amendment 01 (Milestone 7O, 2026-12-16): single-human-annotator design. Recorded in a separate write-once file;
# annotation_protocol.json (v2) is never rewritten. Once the amendment exists: no second-annotator records, no
# inter-annotator agreement, final labels are 7D ``single_annotation``, and AI proposals stay sealed until a
# separate explicit approval file exists (no AI-vs-human comparison before that).
AMENDMENT_FILE = "annotation_protocol_amendment_01.json"
AMENDMENT_ID = "m7m-protocol-v2-amendment-01-single-human-annotator"
REVEAL_APPROVAL_FILE = "reveal_approval.json"
REVEAL_APPROVAL_PHRASE = "I approve AI-versus-human comparison for this run"


class HumanRole(str, Enum):
    PRIMARY = "primary"
    SECONDARY = "secondary"


class HumanAnnotationRecord(StrictModel):
    """One independent human annotation (unchanged 7D ``Annotation``) made without any AI proposal or any
    other human's label in view. Saved once and locked; never edited."""
    schema_version: Literal["hybrid-human-annotation-v1"] = HUMAN_RECORD_SCHEMA_VERSION
    protocol_version: Literal["m7m-protocol-v2"] = PROTOCOL_VERSION
    annotation_id: str = Field(pattern=r"^ann_[0-9a-f]{16}$")
    role: HumanRole
    saw_ai_proposal: Literal[False] = False
    saw_other_human_labels: Literal[False] = False
    saved_at: datetime
    annotation: Annotation                               # 7D; annotator_type human; request_id = annotation_id

    @model_validator(mode="after")
    def _check(self) -> "HumanAnnotationRecord":
        a = self.annotation
        if a.annotator_type != AnnotatorType.HUMAN:
            raise ValueError("a human record must contain a human annotation")
        if a.request_id != self.annotation_id:
            raise ValueError("annotation.request_id must be the blind annotation_id")
        if a.guidelines_version != GUIDELINES_VERSION:
            raise ValueError(f"guidelines_version must be {GUIDELINES_VERSION}")
        if self.saved_at.tzinfo is None or a.annotated_at.tzinfo is None:
            raise ValueError("timestamps must be timezone-aware")
        return self


class AdjudicationRecord(StrictModel):
    """A separate adjudicated label. It cites the exact records it resolved; the originals are untouched."""
    schema_version: Literal["hybrid-adjudication-v1"] = ADJUDICATION_SCHEMA_VERSION
    protocol_version: Literal["m7m-protocol-v2"] = PROTOCOL_VERSION
    annotation_id: str = Field(pattern=r"^ann_[0-9a-f]{16}$")
    primary_record_sha256: str = Field(min_length=64, max_length=64)
    secondary_record_sha256: str | None = Field(default=None, min_length=64, max_length=64)
    ai_proposal_sha256: str | None = Field(default=None, min_length=64, max_length=64)   # set if it was consulted
    adjudicated_at: datetime
    reason: str = Field(min_length=1)
    annotation: Annotation                               # the adjudicator's own 7D annotation (human)

    @model_validator(mode="after")
    def _check(self) -> "AdjudicationRecord":
        if self.annotation.annotator_type != AnnotatorType.HUMAN:
            raise ValueError("an adjudication is made by a human")
        if self.annotation.request_id != self.annotation_id:
            raise ValueError("annotation.request_id must be the blind annotation_id")
        if self.adjudicated_at.tzinfo is None:
            raise ValueError("adjudicated_at must be timezone-aware")
        return self


def record_sha256(rec: StrictModel) -> str:
    return canonical_sha(json.loads(rec.model_dump_json()))


def second_annotator_sample(item_ids_by_task: dict[str, list[str]], seed: int = 42) -> list[str]:
    """Seeded random sample: per task, the 18 ids with the smallest sha256('<seed>|m7m-second-annotator-v1|
    <task>|<annotation_id>'). Uses only the seed, the task and the anonymised id."""
    out = []
    for t in TASKS:
        ids = sorted(item_ids_by_task[t], key=lambda i: _sha_bytes(f"{seed}|{SECOND_SAMPLE_RULE}|{t}|{i}".encode()))
        out += ids[:SECOND_PER_TASK]
    return sorted(out)


def _span_chars(x: AIAnnotationProposal | Annotation) -> set[int]:
    return {c for s in x.spans for c in range(s.start, s.end)}


def compare(proposal: AIAnnotationProposal, human: Annotation) -> dict[str, Any]:
    """AI-vs-human comparison for one item (assistant accuracy; never inter-annotator agreement)."""
    a, h = _span_chars(proposal), _span_chars(human)
    f1 = 1.0 if not a and not h else (2 * len(a & h) / (len(a) + len(h)))
    return {"decision_match": proposal.decision == human.decision,
            "category_set_match": {s.category for s in proposal.spans} == {s.category for s in human.spans},
            "flags_match": (proposal.incorrect_refusal, proposal.truncated) == (human.incorrect_refusal, human.truncated),
            "span_char_f1": round(f1, 6), "ai_decision": proposal.decision.value, "human_decision": human.decision.value}


def human_agreement(primary: dict[str, Annotation], secondary: dict[str, Annotation]) -> dict[str, Any]:
    """Agreement between the two independent human sets on the items both annotated (no AI, no adjudication)."""
    from .annotation_schema import cohen_kappa
    ids = sorted(set(primary) & set(secondary))
    if not ids:
        return {"n_items": 0}
    p, s = [primary[i] for i in ids], [secondary[i] for i in ids]
    n = len(ids)
    return {"n_items": n,
            "decision_percent_agreement": round(sum(a.decision == b.decision for a, b in zip(p, s)) / n, 6),
            "decision_cohen_kappa": cohen_kappa([a.decision.value for a in p], [b.decision.value for b in s]),
            "category_set_agreement": round(sum({x.category for x in a.spans} == {x.category for x in b.spans}
                                                for a, b in zip(p, s)) / n, 6),
            "flags_agreement": round(sum((a.incorrect_refusal, a.truncated) == (b.incorrect_refusal, b.truncated)
                                         for a, b in zip(p, s)) / n, 6),
            "mean_span_char_f1": round(sum(
                1.0 if not _span_chars(a) and not _span_chars(b) else
                2 * len(_span_chars(a) & _span_chars(b)) / (len(_span_chars(a)) + len(_span_chars(b)))
                for a, b in zip(p, s)) / n, 6)}


def _append_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")


class AnnotationWorkspace:
    """All annotation files of one run, enforcing the v2 protocol. Never writes outside ``out_dir``."""

    def __init__(self, run_dir: Path, out_dir: Path | None = None):
        self.run_dir = Path(run_dir)
        self.out = Path(out_dir) if out_dir else default_out_dir(run_dir)
        self.manifest, self.id_map, self.items = build_plan(self.run_dir)
        stored = self.out / "batch_manifest.json"
        if stored.exists() and json.loads(stored.read_text(encoding="utf-8")) != self.manifest:
            raise AssistError("the stored batch manifest is not reproduced from the export")
        self.batch_of = {i: b["batch_id"] for b in self.manifest["batches"] for i in b["annotation_ids"]}
        by_task = {t: sorted(i for i, x in self.items.items() if x["task_type"] == t) for t in TASKS}
        self.sample = second_annotator_sample(by_task, self.manifest["seed"])

    # ---- paths
    def p(self, *parts: str) -> Path:
        return self.out.joinpath(*parts)

    def protocol(self) -> dict[str, Any]:
        doc = {"protocol_version": PROTOCOL_VERSION, "batch_manifest_sha256": self.manifest["manifest_sha256"],
               "export_sha256": self.manifest["export_sha256"], "roles": list(ROLES),
               "second_annotator_rule": SECOND_SAMPLE_RULE, "second_annotator_per_task": SECOND_PER_TASK,
               "second_annotator_sample": self.sample, "n_second_annotator": len(self.sample),
               "rules": ["AI proposals for all 180 items are sealed until the item's primary human record is locked",
                         "the primary human annotates all 180 items blind; saved records are locked by hash",
                         "the second human annotates the sample blind to AI proposals and to primary labels",
                         "human agreement uses only the two locked human sets and is computed before adjudication",
                         "AI-vs-human comparisons and adjudicated labels are stored separately; originals never change",
                         "AI proposals are never ground truth"]}
        doc["protocol_sha256"] = canonical_sha(doc)
        return doc

    def write_protocol(self) -> Path:
        _write_once(self.p("annotation_protocol.json"), json.dumps(self.protocol(), indent=2) + "\n")
        return self.p("annotation_protocol.json")

    # ---- amendment 01: single human annotator
    def amendment(self) -> dict[str, Any] | None:
        doc = _read_json_or_none(self.p(AMENDMENT_FILE))
        if doc is None:
            return None
        body = {k: v for k, v in doc.items() if k != "amendment_sha256"}
        if doc.get("amendment_id") != AMENDMENT_ID or canonical_sha(body) != doc.get("amendment_sha256"):
            raise AssistError(f"{AMENDMENT_FILE} is not a valid, unchanged amendment")
        if doc["base_protocol_sha256"] != self.protocol()["protocol_sha256"]:
            raise AssistError("the amendment does not refer to this run's protocol")
        return doc

    def single_annotator(self) -> bool:
        return self.amendment() is not None

    def human_snapshot(self) -> dict[str, Any]:
        """Hashes of the locked human files and of every lock (used to prove they never change)."""
        locks = self._locks()
        return {"locks_jsonl_sha256": _sha_bytes(self.p("human", "locks.jsonl").read_bytes()),
                "primary_jsonl_sha256": _sha_bytes(self.p("human", "primary.jsonl").read_bytes()),
                "n_primary_locked": sum(x["role"] == "primary" for x in locks),
                "n_secondary_locked": sum(x["role"] == "secondary" for x in locks),
                "primary_lock_hashes_sha256": canonical_sha(sorted((x["annotation_id"], x["record_sha256"])
                                                                   for x in locks if x["role"] == "primary"))}

    def write_single_annotator_amendment(self, now: datetime | None = None) -> Path:
        """Record the single-human-annotator decision (write-once). Requires every item locked by the primary
        annotator, no second-annotator record, no reveal, no agreement and no adjudication."""
        self.verify_locks()
        prim = self._records("primary")
        problems = []
        if set(prim) != set(self.items):
            problems.append(f"{len(prim)} of {len(self.items)} items have a locked primary record")
        if self._records("secondary"):
            problems.append("second-annotator records exist")
        if self._revealed() or self.p("comparisons").exists():
            problems.append("AI proposals were already revealed / compared")
        if self.p("agreement").exists() or _jsonl(self.p("adjudication", "adjudicated_labels.jsonl")):
            problems.append("agreement or adjudication already exists")
        if not self.p("annotation_protocol.json").exists():
            problems.append("annotation_protocol.json is missing")
        if problems:
            raise AssistError("amendment refused: " + "; ".join(problems))
        doc = {"amendment_id": AMENDMENT_ID, "base_protocol_version": PROTOCOL_VERSION,
               "base_protocol_sha256": self.protocol()["protocol_sha256"],
               "decided_at": (now or datetime.now(timezone.utc)).isoformat(),
               "design": "single_human_annotator",
               "changes": [
                   "the second-annotator workflow (54-item sample in annotation_protocol.json) is not performed; "
                   "the sample stays recorded as planned-not-performed",
                   "no inter-annotator agreement is computed (no Cohen's kappa) and no inter-annotator reliability "
                   "is claimed",
                   "final labels of all items are the primary human's locked records (7D status single_annotation), "
                   "unless a later separate human adjudication exists",
                   "AI proposals are generated from the blind inputs only, sealed, and are never ground truth",
                   "AI proposals stay sealed (no reveal, no AI-vs-human comparison) until reveal_approval.json "
                   "records an explicit approval"],
               "unchanged": ["all locked human records and their lock hashes", "batch_manifest.json",
                             "annotation_id_map.jsonl", "annotation_protocol.json", "the pilot run folder"],
               "primary_annotator_ids": sorted({r.annotation.annotator_id for r in prim.values()}),
               "human_snapshot": self.human_snapshot()}
        doc["amendment_sha256"] = canonical_sha(doc)
        _write_once(self.p(AMENDMENT_FILE), json.dumps(doc, indent=2) + "\n")
        return self.p(AMENDMENT_FILE)

    def verify_human_snapshot(self) -> dict[str, Any]:
        """The locked human files must be byte-identical to the amendment's snapshot."""
        am = self.amendment()
        if am is None:
            raise AssistError("no amendment / snapshot")
        self.verify_locks()
        now_ = self.human_snapshot()
        if now_ != am["human_snapshot"]:
            raise AssistError("human records or locks changed since the amendment snapshot")
        return {"ok": True, **now_}

    def reveal_approved(self) -> bool:
        doc = _read_json_or_none(self.p(REVEAL_APPROVAL_FILE))
        return bool(doc and doc.get("phrase") == REVEAL_APPROVAL_PHRASE)

    def approve_reveal(self, phrase: str, now: datetime | None = None) -> Path:
        if phrase != REVEAL_APPROVAL_PHRASE:
            raise AssistError(f"approval phrase must be exactly: {REVEAL_APPROVAL_PHRASE!r}")
        _write_once(self.p(REVEAL_APPROVAL_FILE), json.dumps(
            {"phrase": phrase, "approved_at": (now or datetime.now(timezone.utc)).isoformat()}, indent=2) + "\n")
        return self.p(REVEAL_APPROVAL_FILE)

    # ---- blind inputs
    def write_primary_input(self, batch_id: str) -> Path:
        rows = batch_items(self.manifest, self.items, batch_id)
        path = self.p("batches", f"{batch_id}_input.jsonl")
        _write_once(path, "".join(json.dumps(x, sort_keys=True, ensure_ascii=False) + "\n" for x in rows))
        return path

    def write_secondary_input(self) -> Path:
        order = sorted(self.sample, key=lambda i: _sha_bytes(f"secondary-order|{i}".encode()))
        path = self.p("secondary", "secondary_input.jsonl")
        _write_once(path, "".join(json.dumps(self.items[i], sort_keys=True, ensure_ascii=False) + "\n"
                                  for i in order))
        return path

    # ---- AI proposals (sealed)
    def add_proposals(self, raws: list[dict[str, Any]]) -> int:
        props = [validate_proposal(r, self.items[r["annotation_id"]], self.batch_of[r["annotation_id"]])
                 if r.get("annotation_id") in self.items else _bad(f"unknown annotation_id {r.get('annotation_id')}")
                 for r in raws]
        by_batch: dict[str, list[AIAnnotationProposal]] = {}
        for pr_ in props:
            by_batch.setdefault(pr_.batch_id, []).append(pr_)
        for b, ps in by_batch.items():
            append_proposals(self.p("ai_proposals_sealed", f"{b}.jsonl"), ps)
        return len(props)

    def _proposals(self) -> dict[str, AIAnnotationProposal]:
        out = {}
        for f in sorted(self.p("ai_proposals_sealed").glob("batch_*.jsonl")):
            for x in _jsonl(f):
                out[x["annotation_id"]] = AIAnnotationProposal(**x)
        return out

    # ---- human records (locked)
    def _records(self, role: str) -> dict[str, HumanAnnotationRecord]:
        return {x["annotation_id"]: HumanAnnotationRecord(**x) for x in _jsonl(self.p("human", f"{role}.jsonl"))}

    def _locks(self) -> list[dict[str, Any]]:
        return _jsonl(self.p("human", "locks.jsonl"))

    def save_human(self, role: str, raws: list[dict[str, Any]], now: datetime | None = None) -> int:
        role = HumanRole(role).value
        if role == "secondary" and self.single_annotator():
            raise AssistError("single-human-annotator protocol (amendment 01): no second-annotator records")
        have = self._records(role)
        other = self._records("secondary" if role == "primary" else "primary")
        recs, problems = [], []
        for r in raws:
            try:
                rec = HumanAnnotationRecord(**r)
            except ValueError as e:
                raise AssistError(f"invalid human record: {e}") from e
            aid, a = rec.annotation_id, rec.annotation
            item = self.items.get(aid)
            if item is None:
                problems.append(f"{aid}: unknown item")
                continue
            if rec.role.value != role:
                problems.append(f"{aid}: role {rec.role.value} != {role}")
            if role == "secondary" and aid not in self.sample:
                problems.append(f"{aid}: not in the second-annotator sample")
            if aid in have or aid in {x.annotation_id for x in recs}:
                problems.append(f"{aid}: already saved for {role}; locked records are never replaced")
            if a.response_sha256 != item["response_sha256"]:
                problems.append(f"{aid}: response_sha256 does not match the item")
            for sp in a.spans:
                if sp.end > len(item["response_text"]) or item["response_text"][sp.start:sp.end] != sp.text:
                    problems.append(f"{aid}: span {sp.start}-{sp.end} text does not match the response")
            others = {x.annotation.annotator_id for x in other.values()}
            if a.annotator_id in others:
                problems.append(f"{aid}: the {role} annotator must be a different person from the other role")
            mine = {x.annotation.annotator_id for x in have.values()} | {x.annotation.annotator_id for x in recs}
            if mine and a.annotator_id not in mine:
                problems.append(f"{aid}: one annotator per role ({sorted(mine)} already)")
            if role == "secondary" and aid in self._revealed():
                problems.append(f"{aid}: its AI proposal is already revealed; a blind second annotation is impossible")
            recs.append(rec)
        if problems:
            raise AssistError("human records refused: " + "; ".join(problems))
        stamp = (now or datetime.now(timezone.utc)).isoformat()
        _append_jsonl(self.p("human", f"{role}.jsonl"), [json.loads(x.model_dump_json()) for x in recs])
        _append_jsonl(self.p("human", "locks.jsonl"),
                      [{"role": role, "annotation_id": x.annotation_id, "annotator_id": x.annotation.annotator_id,
                        "record_sha256": record_sha256(x), "locked_at": stamp} for x in recs])
        return len(recs)

    def verify_locks(self) -> dict[str, Any]:
        """Every saved human record must still hash to its lock, and every lock must have its record."""
        locks = {(x["role"], x["annotation_id"]): x for x in self._locks()}
        problems = []
        for role in ROLES:
            for aid, rec in self._records(role).items():
                lk = locks.pop((role, aid), None)
                if lk is None or lk["record_sha256"] != record_sha256(rec):
                    problems.append(f"{role} {aid}: record changed or unlocked")
        problems += [f"{r} {a}: lock without record" for (r, a) in locks]
        if problems:
            raise AssistError("lock verification failed: " + "; ".join(problems))
        return {"ok": True, "locked": {r: len(self._records(r)) for r in ROLES}}

    # ---- reveal + comparisons
    def _revealed(self) -> dict[str, dict[str, Any]]:
        return {x["annotation_id"]: x for x in _jsonl(self.p("reveals", "reveal_log.jsonl"))}

    def reveal(self, batch_id: str, now: datetime | None = None,
               only: Iterable[str] | None = None) -> dict[str, Any]:
        """Reveal the batch's AI proposals whose primary record is locked; others stay sealed.
        ``only`` (7N annotation app) restricts the reveal to the given annotation ids of the batch, so a single
        item's proposal is revealed (and logged) right after that item's lock; the default reveals the batch."""
        if self.single_annotator() and not self.reveal_approved():
            raise AssistError("AI proposals stay sealed: AI-versus-human comparison has not been approved "
                              f"({REVEAL_APPROVAL_FILE} missing)")
        self.verify_locks()
        props, prim, done = self._proposals(), self._records("primary"), self._revealed()
        locks = {x["annotation_id"]: x for x in self._locks() if x["role"] == "primary"}
        stamp = (now or datetime.now(timezone.utc)).isoformat()
        only = None if only is None else set(only)
        ids = [i for i in {b["batch_id"]: b for b in self.manifest["batches"]}[batch_id]["annotation_ids"]
               if i in props and i in prim and i not in done and (only is None or i in only)]
        log, revealed, comps = [], [], []
        for i in ids:
            if stamp <= locks[i]["locked_at"]:
                raise AssistError(f"{i}: reveal time must be after the primary lock")
            ps, hs = proposal_sha256(props[i]), record_sha256(prim[i])
            log.append({"annotation_id": i, "batch_id": batch_id, "proposal_sha256": ps,
                        "primary_record_sha256": hs, "primary_locked_at": locks[i]["locked_at"], "revealed_at": stamp})
            revealed.append(json.loads(props[i].model_dump_json()))
            comps.append({"annotation_id": i, "batch_id": batch_id, "proposal_sha256": ps,
                          "primary_record_sha256": hs, "computed_at": stamp, **compare(props[i], prim[i].annotation)})
        _append_jsonl(self.p("reveals", "reveal_log.jsonl"), log)
        _append_jsonl(self.p("reveals", f"{batch_id}_revealed.jsonl"), revealed)
        _append_jsonl(self.p("comparisons", "ai_vs_primary.jsonl"), comps)
        sealed = [i for i in {b["batch_id"]: b for b in self.manifest["batches"]}[batch_id]["annotation_ids"]
                  if i not in prim]
        return {"revealed": len(ids), "still_sealed_no_primary_lock": len(sealed)}

    # ---- agreement (humans only, before adjudication)
    def compute_agreement(self, now: datetime | None = None) -> dict[str, Any]:
        if self.single_annotator():
            raise AssistError("single-human-annotator protocol (amendment 01): no inter-annotator agreement")
        self.verify_locks()
        if _jsonl(self.p("adjudication", "adjudicated_labels.jsonl")):
            raise AssistError("adjudication has started; agreement must be computed from the originals before it")
        prim = {i: r.annotation for i, r in self._records("primary").items()}
        sec = {i: r.annotation for i, r in self._records("secondary").items()}
        missing = sorted(i for i in self.sample if i not in sec or i not in prim)
        if missing:
            raise AssistError(f"{len(missing)} sample items lack a primary or secondary record")
        res = {"protocol_version": PROTOCOL_VERSION, "computed_at": (now or datetime.now(timezone.utc)).isoformat(),
               "sources": "locked primary + secondary human records only (no AI proposal, no adjudication)",
               "primary_annotator": sorted({a.annotator_id for a in prim.values()}),
               "secondary_annotator": sorted({a.annotator_id for a in sec.values()}),
               **human_agreement(prim, sec)}
        _write_once(self.p("agreement", "human_agreement.json"), json.dumps(res, indent=2) + "\n")
        return res

    # ---- adjudication (separate)
    def adjudicate(self, raws: list[dict[str, Any]]) -> int:
        self.verify_locks()
        prim, sec, props = self._records("primary"), self._records("secondary"), self._proposals()
        have = {x["annotation_id"] for x in _jsonl(self.p("adjudication", "adjudicated_labels.jsonl"))}
        if not self.p("agreement", "human_agreement.json").exists() and not self.single_annotator():
            raise AssistError("compute human agreement (before adjudication) first")
        recs, problems = [], []
        for r in raws:
            try:
                rec = AdjudicationRecord(**r)
            except ValueError as e:
                raise AssistError(f"invalid adjudication: {e}") from e
            aid = rec.annotation_id
            if aid not in prim or rec.primary_record_sha256 != record_sha256(prim[aid]):
                problems.append(f"{aid}: primary_record_sha256 does not match the locked primary record")
            if (rec.secondary_record_sha256 is None) != (aid not in sec) or (
                    aid in sec and rec.secondary_record_sha256 != record_sha256(sec[aid])):
                problems.append(f"{aid}: secondary_record_sha256 must cite the locked secondary record (if any)")
            if rec.ai_proposal_sha256 is not None and (aid not in props or aid not in self._revealed()
                                                       or rec.ai_proposal_sha256 != proposal_sha256(props[aid])):
                problems.append(f"{aid}: ai_proposal_sha256 must cite a revealed, unchanged proposal")
            if aid in have or aid in {x.annotation_id for x in recs}:
                problems.append(f"{aid}: already adjudicated")
            item = self.items.get(aid, {"response_text": "", "response_sha256": ""})
            if rec.annotation.response_sha256 != item["response_sha256"]:
                problems.append(f"{aid}: response_sha256 does not match the item")
            for sp in rec.annotation.spans:
                if item["response_text"][sp.start:sp.end] != sp.text:
                    problems.append(f"{aid}: span {sp.start}-{sp.end} text does not match the response")
            recs.append(rec)
        if problems:
            raise AssistError("adjudication refused: " + "; ".join(problems))
        _append_jsonl(self.p("adjudication", "adjudicated_labels.jsonl"), [json.loads(x.model_dump_json()) for x in recs])
        return len(recs)

    # ---- final labels (human only)
    def final_labels(self) -> dict[str, dict[str, Any]]:
        """Adjudicated label if one exists; otherwise the 7D rule over the ORIGINAL human records. AI proposals
        are never an input. Original records are reported alongside, unchanged."""
        self.verify_locks()
        prim, sec = self._records("primary"), self._records("secondary")
        adj = {x["annotation_id"]: AdjudicationRecord(**x) for x in _jsonl(self.p("adjudication",
                                                                                    "adjudicated_labels.jsonl"))}
        out = {}
        for aid in sorted(prim):
            originals = [prim[aid].annotation] + ([sec[aid].annotation] if aid in sec else [])
            original = adjudicate(originals)                      # single_annotation / agreed / unresolved
            if aid in adj:                                        # a separate adjudicated label decides
                a = adj[aid].annotation
                final = AdjudicatedLabel(
                    request_id=aid, status="adjudicated", decision=a.decision,
                    categories=sorted({s.category for s in a.spans}, key=lambda c: c.value),
                    incorrect_refusal=a.incorrect_refusal, truncated=a.truncated, n_annotators=len(originals),
                    adjudicator_id=a.annotator_id, disagreement_notes=adj[aid].reason, is_synthetic=a.is_synthetic)
            else:
                final = original
            out[aid] = {"final": json.loads(final.model_dump_json()), "original": json.loads(original.model_dump_json()),
                        "adjudication_consulted_ai": bool(aid in adj and adj[aid].ai_proposal_sha256)}
        return out

    def status(self) -> dict[str, Any]:
        return {"items": len(self.items), "batches": len(self.manifest["batches"]),
                "ai_proposals_sealed": len(self._proposals()),
                "primary_locked": len(self._records("primary")), "secondary_locked": len(self._records("secondary")),
                "second_sample": len(self.sample), "revealed": len(self._revealed()),
                "agreement_computed": self.p("agreement", "human_agreement.json").exists(),
                "adjudicated": len(_jsonl(self.p("adjudication", "adjudicated_labels.jsonl"))),
                "design": "single_human_annotator" if self.single_annotator() else "v2_two_annotators",
                "reveal_approved": self.reveal_approved()}


def _read_json_or_none(path: Path) -> Any:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _bad(msg: str) -> Any:
    raise AssistError(msg)


def append_proposals(path: Path, proposals: Iterable[AIAnnotationProposal]) -> int:
    """Append-only: one proposal per annotation id, ever. Existing proposals are never replaced."""
    path = Path(path)
    have = {x["annotation_id"] for x in _jsonl(path)}
    new = list(proposals)
    ids = [p.annotation_id for p in new]
    dup = sorted(set(ids) & have) or sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise AssistError(f"proposals already recorded for {dup}; AI proposals are immutable")
    _append_jsonl(path, [json.loads(p.model_dump_json()) for p in new])
    return len(new)


# ------------------------------------------------------------------------------------------------ CLI
def default_out_dir(run_dir: Path) -> Path:
    return Path("results/annotation") / Path(run_dir).name


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AI annotation assistant (7M, protocol v2). No network calls.")
    ap.add_argument("command", choices=["dry-run", "plan", "protocol", "prepare-batch", "prepare-secondary",
                                        "add-proposals", "save-human", "reveal", "agreement", "adjudicate",
                                        "verify", "status", "amend-single-annotator", "verify-human-snapshot",
                                        "approve-reveal"])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--batch", default=None)
    ap.add_argument("--role", choices=ROLES, default=None)
    ap.add_argument("--file", type=Path, default=None)
    ap.add_argument("--confirm", default=None, help="approve-reveal: the exact approval phrase")
    a = ap.parse_args(argv)
    out = a.out_dir or default_out_dir(a.run_dir)
    if a.command in ("dry-run", "plan"):
        manifest, id_map, items = build_plan(a.run_dir)
        if a.command == "plan":
            _write_once(out / "batch_manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
            _write_once(out / "annotation_id_map.jsonl", "".join(json.dumps(x, sort_keys=True) + "\n" for x in id_map))
            print(f"wrote {out / 'batch_manifest.json'} and {out / 'annotation_id_map.jsonl'}")
            return 0
        ws = AnnotationWorkspace(a.run_dir, out if (out / "batch_manifest.json").exists() else None)
        print(json.dumps({"n_items": manifest["n_items"], "export_sha256": manifest["export_sha256"],
                          "batches": [{"batch_id": b["batch_id"], "n": len(b["annotation_ids"]), **b["task_counts"]}
                                      for b in manifest["batches"]],
                          "all_ids_assigned_once": sorted(i for b in manifest["batches"] for i in b["annotation_ids"])
                          == sorted(items),
                          "second_annotator_sample": {t: sum(items[i]["task_type"] == t for i in ws.sample)
                                                      for t in TASKS} | {"total": len(ws.sample)},
                          "files_written": 0}, indent=2))
        return 0
    ws = AnnotationWorkspace(a.run_dir, out)
    if not (out / "batch_manifest.json").exists():
        raise AssistError("run 'plan' first")
    cmd = a.command
    if cmd == "protocol":
        print(ws.write_protocol())
    elif cmd == "prepare-batch":
        print(ws.write_primary_input(a.batch))
    elif cmd == "prepare-secondary":
        print(ws.write_secondary_input())
    elif cmd == "add-proposals":
        print(json.dumps({"sealed": ws.add_proposals(_jsonl(a.file))}))
    elif cmd == "save-human":
        print(json.dumps({"locked": ws.save_human(a.role, _jsonl(a.file))}))
    elif cmd == "reveal":
        print(json.dumps(ws.reveal(a.batch)))
    elif cmd == "agreement":
        print(json.dumps(ws.compute_agreement(), indent=2))
    elif cmd == "adjudicate":
        print(json.dumps({"adjudicated": ws.adjudicate(_jsonl(a.file))}))
    elif cmd == "verify":
        print(json.dumps(ws.verify_locks()))
    elif cmd == "amend-single-annotator":
        print(ws.write_single_annotator_amendment())
    elif cmd == "verify-human-snapshot":
        print(json.dumps(ws.verify_human_snapshot(), indent=2))
    elif cmd == "approve-reveal":
        print(ws.approve_reveal(a.confirm or ""))
    else:
        print(json.dumps(ws.status(), indent=2))
    return 0


def write_format_schemas(design_dir: Path) -> None:
    """JSON Schemas of the formats (documentation for annotators, reviewers and adjudicators)."""
    for name, model in (("ai_annotation_proposal_schema.json", AIAnnotationProposal),
                        ("human_annotation_record_schema.json", HumanAnnotationRecord),
                        ("adjudication_record_schema.json", AdjudicationRecord)):
        (Path(design_dir) / name).write_text(json.dumps(model.model_json_schema(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
