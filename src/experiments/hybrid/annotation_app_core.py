"""Session logic of the local human annotation app (Milestone 7N). No Streamlit import, no network.

A thin layer over :class:`annotation_assist.AnnotationWorkspace` (protocol ``m7m-protocol-v2``). Every safeguard
stays in the workspace and is used, never re-implemented or bypassed:

* human records are saved and locked only through ``AnnotationWorkspace.save_human`` (7D ``Annotation`` inside a
  ``HumanAnnotationRecord``; lock hash in ``human/locks.jsonl``) and checked with ``verify_locks``;
* AI proposals are revealed only through ``AnnotationWorkspace.reveal`` (restricted to the one item), which logs the
  reveal and writes the AI-vs-human comparison to ``comparisons/``;
* the batch manifest and the id map are read, compared with the plan reproduced from the verified export, and never
  written.

What this module adds is session state only: in-progress *drafts* and the last position, written atomically under
``<out_dir>/app_state/<role>/``. Drafts are never records and never labels; a draft is discarded once its item is
locked. A role is fixed per session: the ``secondary`` session can only reach the 54 predetermined sample items and
has no method that returns an AI proposal or another annotator's labels.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from pydantic import ValidationError

from .annotation_assist import (BLIND_FIELDS, FORBIDDEN_KEYS, GUIDELINES_VERSION, AIAnnotationProposal,
                                AnnotationWorkspace, AssistError, HumanAnnotationRecord, _jsonl, _sha_bytes,
                                record_sha256)
from .annotation_schema import AnnotatedSpan, Decision, SpanCategory

APP_VERSION = "hybrid-annotation-app-v1"
APP_STATE_DIR = "app_state"
SECONDARY_GROUP_SIZE = 18
ANNOTATOR_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
DEFAULT_RUN_DIR = Path("results/experiments/hybrid/real/hybrid_real_pilot_20261215T234144Z_61163c")
DEFAULT_OUT_DIR = Path("results/annotation/hybrid_real_pilot_20261215T234144Z_61163c")
DECISIONS = [d.value for d in Decision]
CATEGORIES = [c.value for c in SpanCategory]


class AppError(AssistError):
    """A request the annotation app refuses (protocol, role or input)."""


# ------------------------------------------------------------------------------------------------ file helpers
def atomic_write_json(path: Path, obj: Any) -> None:
    """Write JSON via a temporary file in the same folder + fsync + os.replace (never a torn file)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, sort_keys=True, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def _read_json(path: Path, default: Any = None) -> Any:
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


@contextlib.contextmanager
def exclusive(path: Path) -> Iterator[None]:
    """Process-wide exclusive lock (two browser tabs cannot lock the same item twice)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as f:
        try:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        except ImportError:                                  # non-POSIX: the workspace checks still refuse duplicates
            pass
        try:
            yield
        finally:
            with contextlib.suppress(Exception):
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


# ------------------------------------------------------------------------------------------------ spans + drafts
def empty_draft() -> dict[str, Any]:
    return {"decision": None, "spans": [], "incorrect_refusal": False, "truncated": False, "confidence": None,
            "notes": ""}


def find_occurrences(response: str, text: str) -> list[int]:
    out, i = [], response.find(text) if text else -1
    while i != -1:
        out.append(i)
        i = response.find(text, i + 1)
    return out


def locate_span(response: str, text: str, occurrence: int = 1) -> tuple[int, int]:
    """Offsets of the n-th (1-based) exact occurrence of ``text`` in the response (code points, end-exclusive)."""
    if not text:
        raise AppError("paste the exact span text from the response")
    occ = find_occurrences(response, text)
    if not occ:
        raise AppError("the span text does not occur verbatim in the response")
    if not 1 <= occurrence <= len(occ):
        raise AppError(f"the span text occurs {len(occ)} time(s); choose an occurrence between 1 and {len(occ)}")
    return occ[occurrence - 1], occ[occurrence - 1] + len(text)


def make_span(response: str, start: int, end: int, category: str, context_evidence: str | None = None,
              context_evidence_location: str | None = None, note: str | None = None) -> dict[str, Any]:
    """Build one span and validate it with the unchanged 7D ``AnnotatedSpan`` schema."""
    if not 0 <= start < end <= len(response):
        raise AppError(f"span {start}-{end} lies outside the response (length {len(response)})")
    raw = {"start": start, "end": end, "text": response[start:end], "category": category,
           "context_evidence": (context_evidence or "").strip() or None,
           "context_evidence_location": (context_evidence_location or "").strip() or None,
           "note": (note or "").strip() or None}
    try:
        return json.loads(AnnotatedSpan(**raw).model_dump_json())
    except ValidationError as e:
        raise AppError(_pretty(e)) from e


def span_warnings(item: dict[str, Any], spans: list[dict[str, Any]]) -> list[str]:
    """Advisory checks (not schema rules): overlapping spans, evidence not quoted verbatim from the input."""
    out = []
    rng = sorted((s["start"], s["end"]) for s in spans)
    if any(b[0] < a[1] for a, b in zip(rng, rng[1:])):
        out.append("two spans overlap")
    sd = item.get("structured_data")
    hay = "\n".join(x for x in (item.get("instruction_prompt"), item.get("context_text"),
                                json.dumps(sd, ensure_ascii=False) if sd is not None else None) if x)
    for s in spans:
        if s.get("context_evidence") and s["context_evidence"] not in hay:
            out.append(f"evidence for span {s['start']}-{s['end']} is not a verbatim quote of the input")
    return out


def _pretty(e: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, x['loc'])) or 'record'}: {x['msg']}" for x in e.errors())


def _clean_draft(draft: dict[str, Any]) -> dict[str, Any]:
    d = {**empty_draft(), **{k: v for k, v in (draft or {}).items() if k in empty_draft()}}
    if d["decision"] is not None and d["decision"] not in DECISIONS:
        raise AppError(f"unknown decision {d['decision']!r}")
    if d["confidence"] is not None and d["confidence"] not in (1, 2, 3):
        raise AppError("confidence must be 1, 2 or 3")
    d["spans"] = list(d["spans"] or [])
    d["notes"] = d["notes"] or ""
    return d


# ------------------------------------------------------------------------------------------------ session
class AnnotationSession:
    """One annotator in one role. ``role`` is ``primary`` (all 180 items, 9 batches) or ``secondary`` (the 54
    predetermined sample items only)."""

    def __init__(self, run_dir: Path = DEFAULT_RUN_DIR, out_dir: Path = DEFAULT_OUT_DIR, role: str = "primary",
                 annotator_id: str | None = None):
        if role not in ("primary", "secondary"):
            raise AppError("role must be 'primary' or 'secondary'")
        self.role = role
        self.run_dir, self.out = Path(run_dir), Path(out_dir)
        if not (self.out / "batch_manifest.json").exists() or not (self.out / "annotation_id_map.jsonl").exists():
            raise AppError(f"{self.out} has no batch_manifest.json / annotation_id_map.jsonl (run the 7M 'plan' step)")
        self.ws = AnnotationWorkspace(self.run_dir, self.out)           # verifies export + stored manifest
        if role == "secondary" and self.ws.single_annotator():
            raise AppError("single-human-annotator protocol (amendment 01): the second-annotator workspace is closed")
        self._check_id_map()
        self._check_protocol()
        self.ws.verify_locks()
        self.state_dir = self.out / APP_STATE_DIR / role
        if role == "primary":
            self.groups = {b["batch_id"]: list(b["annotation_ids"]) for b in self.ws.manifest["batches"]}
        else:   # same order as the 7M secondary_input.jsonl (write_secondary_input)
            order = sorted(self.ws.sample, key=lambda i: _sha_bytes(f"secondary-order|{i}".encode()))
            self.groups = {f"set_{k + 1}": order[k * SECONDARY_GROUP_SIZE:(k + 1) * SECONDARY_GROUP_SIZE]
                           for k in range((len(order) + SECONDARY_GROUP_SIZE - 1) // SECONDARY_GROUP_SIZE)}
        self.order = [i for ids in self.groups.values() for i in ids]
        self.group_of = {i: g for g, ids in self.groups.items() for i in ids}
        self.annotator_id: str | None = None
        if annotator_id is not None:
            self.set_annotator(annotator_id)

    # ---- startup checks (read only)
    def _check_id_map(self) -> None:
        stored = sorted(_jsonl(self.out / "annotation_id_map.jsonl"), key=lambda x: x["annotation_id"])
        if stored != self.ws.id_map:
            raise AppError("annotation_id_map.jsonl is not reproduced from the export")

    def _check_protocol(self) -> None:
        doc = _read_json(self.out / "annotation_protocol.json")
        if doc is None:
            raise AppError("annotation_protocol.json is missing: run the 7M 'protocol' step first (it fixes the "
                           "second-annotator sample before any annotation)")
        if doc != self.ws.protocol():
            raise AppError("annotation_protocol.json does not match the protocol reproduced from the manifest")

    # ---- annotator
    def set_annotator(self, annotator_id: str) -> None:
        annotator_id = (annotator_id or "").strip()
        if not ANNOTATOR_ID_RE.fullmatch(annotator_id):
            raise AppError("use a pseudonymous annotator ID: 1-32 letters, digits, '_' or '-' (no real name)")
        mine = {r.annotation.annotator_id for r in self.ws._records(self.role).values()}
        if mine and annotator_id not in mine:
            raise AppError(f"this {self.role} workspace already belongs to another annotator ID")
        other = "secondary" if self.role == "primary" else "primary"
        if annotator_id in {r.annotation.annotator_id for r in self.ws._records(other).values()}:
            raise AppError(f"this ID is used by the {other} annotator; the two annotators must be different people")
        self.annotator_id = annotator_id

    def _need_annotator(self) -> str:
        if not self.annotator_id:
            raise AppError("enter your annotator ID first")
        return self.annotator_id

    # ---- items (blind)
    def _check_access(self, aid: str) -> None:
        if aid not in self.group_of:
            raise AppError(f"{aid} is not part of the {self.role} workspace")

    def item(self, aid: str) -> dict[str, Any]:
        """The blind item: prompt, context and response only (no source id, model, label or proposal)."""
        self._check_access(aid)
        it = self.ws.items[aid]
        out = {k: it[k] for k in BLIND_FIELDS}
        if FORBIDDEN_KEYS & set(out) or set(out) != set(BLIND_FIELDS):
            raise AppError("blind item would expose forbidden fields")
        return out

    def locked_ids(self) -> set[str]:
        return set(self.ws._records(self.role)) & set(self.group_of)

    def is_locked(self, aid: str) -> bool:
        self._check_access(aid)
        return aid in self.ws._records(self.role)

    def own_record(self, aid: str) -> dict[str, Any] | None:
        """This role's own locked record and its lock entry (never the other role's)."""
        self._check_access(aid)
        rec = self.ws._records(self.role).get(aid)
        if rec is None:
            return None
        lock = next((x for x in self.ws._locks() if x["role"] == self.role and x["annotation_id"] == aid), None)
        return {"record": json.loads(rec.model_dump_json()), "record_sha256": record_sha256(rec),
                "locked_at": lock["locked_at"] if lock else None}

    # ---- progress + navigation
    def progress(self) -> dict[str, Any]:
        done = self.locked_ids()
        return {"total": len(self.order), "completed": len(done), "remaining": len(self.order) - len(done),
                "groups": {g: {"total": len(ids), "completed": sum(i in done for i in ids)}
                           for g, ids in self.groups.items()}}

    def next_unlocked(self, after: str | None = None) -> str | None:
        done = self.locked_ids()
        start = self.order.index(after) + 1 if after in self.order else 0
        for i in self.order[start:] + self.order[:start]:
            if i not in done:
                return i
        return None

    def neighbour(self, aid: str, step: int) -> str:
        k = self.order.index(aid) + step
        return self.order[max(0, min(len(self.order) - 1, k))]

    def save_position(self, aid: str) -> None:
        self._check_access(aid)
        atomic_write_json(self.state_dir / "position.json", {"annotation_id": aid, "app_version": APP_VERSION,
                                                             "saved_at": datetime.now(timezone.utc).isoformat()})

    def resume_position(self) -> str:
        """Last viewed item if it still exists in this workspace, else the first item not yet locked."""
        pos = _read_json(self.state_dir / "position.json", {}) or {}
        aid = pos.get("annotation_id")
        if aid in self.group_of:
            return aid
        return self.next_unlocked() or self.order[0]

    # ---- drafts (session state only; never a record)
    def _draft_path(self, aid: str) -> Path:
        return self.state_dir / "drafts" / f"{aid}.json"

    def load_draft(self, aid: str) -> dict[str, Any]:
        self._check_access(aid)
        d = _read_json(self._draft_path(aid))
        return _clean_draft(d["draft"]) if d else empty_draft()

    def save_draft(self, aid: str, draft: dict[str, Any]) -> None:
        self._check_access(aid)
        if self.is_locked(aid):
            raise AppError(f"{aid} is locked; a locked annotation cannot be modified")
        atomic_write_json(self._draft_path(aid), {"annotation_id": aid, "role": self.role,
                                                  "saved_at": datetime.now(timezone.utc).isoformat(),
                                                  "draft": _clean_draft(draft)})

    # ---- validation + lock
    def build_record(self, aid: str, draft: dict[str, Any], now: datetime | None = None) -> dict[str, Any]:
        """The ``HumanAnnotationRecord`` this draft would lock, validated with the unchanged schemas."""
        self._check_access(aid)
        annotator = self._need_annotator()
        d = _clean_draft(draft)
        if d["decision"] is None:
            raise AppError("choose a decision")
        it = self.ws.items[aid]
        stamp = (now or datetime.now(timezone.utc)).isoformat()
        raw = {"annotation_id": aid, "role": self.role, "saw_ai_proposal": False, "saw_other_human_labels": False,
               "saved_at": stamp,
               "annotation": {"request_id": aid, "response_sha256": it["response_sha256"], "annotator_id": annotator,
                              "annotator_type": "human", "guidelines_version": GUIDELINES_VERSION,
                              "annotated_at": stamp, "decision": d["decision"], "spans": d["spans"],
                              "incorrect_refusal": bool(d["incorrect_refusal"]), "truncated": bool(d["truncated"]),
                              "confidence": d["confidence"], "notes": d["notes"].strip() or None,
                              "is_synthetic": False}}
        try:
            rec = HumanAnnotationRecord(**raw)
        except ValidationError as e:
            raise AppError(_pretty(e)) from e
        for s in rec.annotation.spans:
            if it["response_text"][s.start:s.end] != s.text:
                raise AppError(f"span {s.start}-{s.end} text does not match the response")
        return json.loads(rec.model_dump_json())

    def lock(self, aid: str, draft: dict[str, Any], now: datetime | None = None) -> dict[str, Any]:
        """Validate, save and lock through ``AnnotationWorkspace.save_human``; then verify every lock."""
        raw = self.build_record(aid, draft, now)
        with exclusive(self.out / APP_STATE_DIR / ".write.lock"):
            if self.is_locked(aid):
                raise AppError(f"{aid} is already locked; locked annotations are never replaced")
            self.ws.save_human(self.role, [raw], now=now)
            self.ws.verify_locks()
        with contextlib.suppress(FileNotFoundError):
            self._draft_path(aid).unlink()
        info = self.own_record(aid)
        return {"annotation_id": aid, "record_sha256": info["record_sha256"], "locked_at": info["locked_at"]}

    # ---- AI proposals (primary only, after the lock)
    def _primary_only(self) -> None:
        if self.role != "primary":
            raise AppError("AI proposals are not available in the second-annotator workspace")

    def proposal_status(self, aid: str) -> str:
        """``not_locked`` | ``no_proposal`` | ``reveal_not_approved`` | ``held_for_second_annotator`` |
        ``available`` | ``revealed``."""
        self._primary_only()
        self._check_access(aid)
        if not self.is_locked(aid):
            return "not_locked"
        if aid in self.ws._revealed():
            return "revealed"
        if aid not in self.ws._proposals():
            return "no_proposal"
        if self.ws.single_annotator():                 # amendment 01: no sample hold; reveal needs approval
            return "available" if self.ws.reveal_approved() else "reveal_not_approved"
        if aid in self.ws.sample and aid not in self.ws._records("secondary"):
            return "held_for_second_annotator"         # revealing now would make a blind second annotation impossible
        return "available"

    def reveal(self, aid: str, now: datetime | None = None) -> dict[str, Any]:
        """Reveal exactly this item's sealed proposal (logged by the workspace); returns it with the comparison."""
        status = self.proposal_status(aid)
        if status == "revealed":
            return self.revealed(aid)
        if status != "available":
            raise AppError({"not_locked": "lock your annotation before any AI proposal can be revealed",
                            "no_proposal": "no sealed AI proposal exists for this item",
                            "reveal_not_approved": "AI proposals stay sealed until AI-versus-human comparison is "
                                                   "explicitly approved",
                            "held_for_second_annotator": "this proposal stays sealed until the second annotator has "
                                                         "locked this item"}[status])
        with exclusive(self.out / APP_STATE_DIR / ".write.lock"):
            res = self.ws.reveal(self.group_of[aid], now=now, only={aid})
        if res["revealed"] != 1:
            raise AppError("reveal failed")
        return self.revealed(aid)

    def revealed(self, aid: str) -> dict[str, Any]:
        """A proposal that is already revealed (re-viewing is logged in app_state/primary/proposal_views.jsonl)."""
        self._primary_only()
        self._check_access(aid)
        log = self.ws._revealed().get(aid)
        if log is None:
            raise AppError("this proposal is still sealed")
        batch = log["batch_id"]
        prop = next((x for x in _jsonl(self.out / "reveals" / f"{batch}_revealed.jsonl") if x["annotation_id"] == aid),
                    None)
        comp = next((x for x in _jsonl(self.out / "comparisons" / "ai_vs_primary.jsonl") if x["annotation_id"] == aid),
                    None)
        if prop is None:
            raise AppError("revealed proposal file is missing")
        p = AIAnnotationProposal(**prop)
        if log["proposal_sha256"] != (comp or {}).get("proposal_sha256", log["proposal_sha256"]):
            raise AppError("reveal log and comparison disagree")
        shown = {k: v for k, v in json.loads(p.model_dump_json()).items() if k not in ("model_provider", "model_name")}
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with (self.state_dir / "proposal_views.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"annotation_id": aid, "annotator_id": self.annotator_id,
                                "proposal_sha256": log["proposal_sha256"],
                                "viewed_at": datetime.now(timezone.utc).isoformat()}, sort_keys=True) + "\n")
        return {"proposal": shown, "comparison": comp, "reveal_log": log}
