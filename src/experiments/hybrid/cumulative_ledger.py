"""Cumulative, durable budget ledger for REAL runs (smoke test 7E, full pilot 7F). One implementation, two scopes.

Each scope keeps one ledger next to its run folders:

``<root>/real_budget_ledger.jsonl``  append-only, one JSON entry per line, hash-chained
``<root>/real_budget_ledger.lock``   exclusive ``flock`` held for a whole real execution

with ``<root>`` = ``results/experiments/hybrid/smoke_test`` (smoke) or ``results/experiments/hybrid`` (pilot)
and the scope's real run folders in ``<root>/real/``.

Entries (each carries ``seq``, ``type``, ``utc``, ``prev_sha256`` and its own ``sha256``):

* ``genesis``  ledger version and hard ceilings (written once by ``init_ledger``);
* ``run_open`` a real run id, written BEFORE its folder is created;
* ``session``  (pilot) every execution session of a run: ``new`` or ``resume`` and the recovery flags;
* ``reserve``  ``allowed_attempts`` x ``attempt_bound`` for one request round, fsynced BEFORE the in-flight
  intent and the network call; the pilot scope also binds the ``source_key`` (``source_id|slot``) and the
  ``request_sha256``;
* ``settle``   the round's outcome (attempts incl. retries, failed attempts, cost derived from provider-reported
  usage or null, success) written after the run's telemetry record; the pilot scope also binds the
  ``response_sha256``.

Accounting (``replay`` / ``summary``), conservative:

1. ``confirmed_usage_cost``   sum of costs derived from provider-reported usage (settled rounds). This is
   usage x configured price, not an invoice; ``billing_confirmed_cost`` stays null (no billing data);
2. ``outstanding_reservations`` full ``allowed_attempts x attempt_bound`` of every unsettled reservation
   (in flight or interrupted: possibly sent, possibly billed);
3. ``worst_case_total``       1 + 2 + the worst-case bound of every settled attempt without reported usage
   (failed attempts, or successes without usage). Missing usage is never treated as zero cost.

Fail closed (``CumulativeLedgerError``, a ``GateRefused``, before any network client exists): a missing,
unparsable, cut-off, edited, re-ordered or emptied ledger; wrong version or ceilings; a run opened twice; a
duplicate or orphaned reservation / settlement; (pilot) one source reserved by two runs; a real folder the
ledger does not know; a sent round in a folder without a reservation; a reservation or settlement that
disagrees with the folder's intent, request, telemetry or response records; missing evidence; a held lock.
Mock and dry-run executions never touch a ledger. A ledger is never re-initialised or reset by code.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .budget import Ledger
from .experiment_spec import GateRefused

LEDGER_FILE = "real_budget_ledger.jsonl"
LOCK_FILE = "real_budget_ledger.lock"
BASE_FIELDS = frozenset({"seq", "type", "utc", "prev_sha256", "sha256"})


class CumulativeLedgerError(GateRefused):
    """A cumulative ledger is missing, corrupt, unreconcilable, locked or exhausted."""


class SmokeLedgerError(CumulativeLedgerError):
    """Smoke-test scope."""


class PilotLedgerError(CumulativeLedgerError):
    """Full-pilot scope."""


class ValidationLedgerError(CumulativeLedgerError):
    """One-request validation scope (Milestone 7K): at most one API attempt, ever."""


@dataclass(frozen=True)
class Scope:
    name: str
    mode: str                        # the run folders' config.json "mode"
    ledger_version: str
    description: str
    fields: dict[str, frozenset]
    error: type

    def has(self, entry_type: str, field: str | None = None) -> bool:
        return entry_type in self.fields and (field is None or field in self.fields[entry_type])


_GENESIS = frozenset({"ledger_version", "scope", "hard_ceilings", "migrated_runs"})
_RUN_OPEN = frozenset({"run_id", "migrated"})
_RESERVE = frozenset({"run_id", "request_id", "round", "allowed_attempts", "attempt_bound", "migrated"})
_SETTLE = frozenset({"run_id", "request_id", "round", "attempts", "failed_attempts", "reported_cost", "success",
                     "migrated"})

# The smoke schema is frozen: the existing smoke ledger (written in 7E) must keep verifying byte for byte.
SMOKE = Scope("smoke_test", "smoke_test", "smoke-budget-ledger-v1",
              "real smoke-test API attempts and worst-case reservations, cumulative across all runs",
              {"genesis": _GENESIS, "run_open": _RUN_OPEN, "reserve": _RESERVE, "settle": _SETTLE},
              SmokeLedgerError)
PILOT = Scope("pilot", "pilot", "pilot-budget-ledger-v1",
              "real full-pilot API attempts, sources and worst-case reservations, cumulative across all runs",
              {"genesis": _GENESIS, "run_open": _RUN_OPEN,
               "session": frozenset({"run_id", "action", "retry_uncertain", "retry_failed"}),
               "reserve": _RESERVE | {"source_key", "request_sha256"},
               "settle": _SETTLE | {"response_sha256"}},
              PilotLedgerError)
VALIDATION = Scope("validation", "validation", "validation-budget-ledger-v1",
                   "real one-request validation API attempts and worst-case reservations (hard ceiling: one attempt, "
                   "one source), cumulative across all runs",
                   {"genesis": _GENESIS, "run_open": _RUN_OPEN,
                    "session": frozenset({"run_id", "action", "retry_uncertain", "retry_failed"}),
                    "reserve": _RESERVE | {"source_key", "request_sha256"},
                    "settle": _SETTLE | {"response_sha256"}},
                   ValidationLedgerError)
SCOPES = {s.name: s for s in (SMOKE, PILOT, VALIDATION)}


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _seal(entry: dict[str, Any]) -> dict[str, Any]:
    entry = {k: v for k, v in entry.items() if k != "sha256"}
    entry["sha256"] = _sha(entry)
    return entry


def _fsync_dir(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def source_key(source_id: str, slot: int) -> str:
    return f"{source_id}|{slot}"


# ------------------------------------------------------------------------------------------------ verify
def load_entries(root: Path, hard_ceilings: dict[str, Any], scope: Scope = SMOKE) -> list[dict[str, Any]]:
    """Parse and verify the hash chain and the entry-level invariants. Raises the scope's error on any defect."""
    err = scope.error
    path = Path(root) / LEDGER_FILE
    if not path.exists():
        raise err(f"cumulative {scope.name} ledger {path} is missing: real runs are refused (initialise it "
                  f"once with `{'smoke' if scope is SMOKE else 'validation' if scope is VALIDATION else 'pilot'}-ledger-init`, which also accounts "
                  "existing runs)")
    raw = path.read_text(encoding="utf-8")
    if not raw.endswith("\n"):
        raise err(f"{path}: last entry is incomplete (no line terminator)")
    entries, prev = [], None
    reserved: set[tuple[str, str, int]] = set()
    settled: set[tuple[str, str, int]] = set()
    runs: set[str] = set()
    source_owner: dict[str, str] = {}
    for n, line in enumerate(raw.splitlines()):
        try:
            e = json.loads(line)
        except json.JSONDecodeError as exc:
            raise err(f"{path}: line {n + 1} is not valid JSON") from exc
        t = e.get("type") if isinstance(e, dict) else None
        if t not in scope.fields or set(e) != BASE_FIELDS | scope.fields[t]:
            raise err(f"{path}: line {n + 1} has an unknown type or unexpected fields")
        if e["seq"] != n or e["prev_sha256"] != prev or e["sha256"] != _seal(e)["sha256"]:
            raise err(f"{path}: hash chain broken at line {n + 1} (edited, re-ordered or truncated)")
        if (n == 0) != (t == "genesis"):
            raise err(f"{path}: the genesis entry must be first and unique")
        if t == "genesis" and (e["ledger_version"] != scope.ledger_version or e["hard_ceilings"] != hard_ceilings):
            raise err(f"{path}: ledger version or recorded hard ceilings differ from the code")
        if t == "run_open":
            if e["run_id"] in runs:
                raise err(f"{path}: run {e['run_id']} opened twice")
            runs.add(e["run_id"])
        if t in ("reserve", "settle", "session") and e["run_id"] not in runs:
            raise err(f"{path}: line {n + 1} refers to a run that was never opened")
        if t == "reserve":
            key = (e["run_id"], e["request_id"], e["round"])
            if key in reserved or not isinstance(e["allowed_attempts"], int) or e["allowed_attempts"] < 1 \
                    or not isinstance(e["attempt_bound"], (int, float)) or e["attempt_bound"] < 0:
                raise err(f"{path}: invalid or duplicate reservation at line {n + 1}")
            reserved.add(key)
            if scope.has("reserve", "source_key"):
                owner = source_owner.setdefault(e["source_key"], e["run_id"])
                if owner != e["run_id"]:
                    raise err(f"{path}: source {e['source_key']} reserved by two runs ({owner}, {e['run_id']})")
        if t == "settle":
            key = (e["run_id"], e["request_id"], e["round"])
            if key not in reserved or key in settled:
                raise err(f"{path}: settlement without reservation (or twice) at line {n + 1}")
            settled.add(key)
        prev = e["sha256"]
        entries.append(e)
    if not entries:
        raise err(f"{path}: empty ledger")
    return entries


def head(root: Path) -> str | None:
    """sha256 of the last ledger line (unverified, read only); None if missing or unreadable."""
    try:
        lines = (Path(root) / LEDGER_FILE).read_text(encoding="utf-8").splitlines()
        return json.loads(lines[-1])["sha256"] if lines else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


# ------------------------------------------------------------------------------------------------ accounting
def _rounds(entries: list[dict[str, Any]], run_id: str | None):
    settles = {(e["run_id"], e["request_id"], e["round"]): e for e in entries if e["type"] == "settle"}
    for r in (e for e in entries if e["type"] == "reserve"):
        if run_id is None or r["run_id"] == run_id:
            yield r, settles.get((r["run_id"], r["request_id"], r["round"]))


def replay(entries: list[dict[str, Any]], run_id: str | None = None) -> Ledger:
    """Totals through ``budget.Ledger`` (no limits); unsettled reservations count in full."""
    led = Ledger(None, None)
    for r, s in _rounds(entries, run_id):
        if s is None:
            led.record(r["request_id"], r["allowed_attempts"], r["allowed_attempts"], None, r["attempt_bound"],
                       note="reservation without settlement: charged in full")
        else:
            led.record(r["request_id"], s["attempts"], s["failed_attempts"], s["reported_cost"], r["attempt_bound"])
    return led


def outstanding(entries: list[dict[str, Any]], run_id: str | None = None) -> float:
    return sum(r["allowed_attempts"] * r["attempt_bound"] for r, s in _rounds(entries, run_id) if s is None)


def source_owners(entries: list[dict[str, Any]]) -> dict[str, str]:
    return {e["source_key"]: e["run_id"] for e in entries if e["type"] == "reserve" and "source_key" in e}


def summary(entries: list[dict[str, Any]], limits: dict[str, Any]) -> dict[str, Any]:
    led = replay(entries)
    out = outstanding(entries)
    runs = [e["run_id"] for e in entries if e["type"] == "run_open"]
    d = {"ledger_version": entries[0]["ledger_version"], "limits": limits, "attempts_used": led.attempts_used,
         "confirmed_usage_cost": round(led.reconciled_cost, 8),
         "outstanding_reservations": round(out, 8),
         "settled_without_usage_bound": round(led.unreconciled_bound - out, 8),
         "worst_case_total": round(led.committed, 8),
         # kept for the 7E reports / tests: usage-derived cost and all worst-case charges
         "usage_derived_cost": round(led.reconciled_cost, 8),
         "worst_case_reservation": round(led.unreconciled_bound, 8),
         "committed_upper_bound": round(led.committed, 8),
         "billing_confirmed_cost": None,
         "billing_note": ("no billing data is available to the runner; worst-case amounts stay charged until a "
                          "documented billing reconciliation replaces them"),
         "remaining_attempts": limits["max_attempts"] - led.attempts_used,
         "remaining_budget": round(limits["max_cost"] - led.committed, 8),
         "runs": {r: {"attempts_used": replay(entries, r).attempts_used,
                      "committed_upper_bound": round(replay(entries, r).committed, 8)} for r in runs},
         "entries": len(entries), "head_sha256": entries[-1]["sha256"]}
    owners = source_owners(entries)
    if owners or "max_sources" in limits:
        succeeded = {source_key_of(r) for r, s in _rounds(entries, None) if s is not None and s["success"]
                     and "source_key" in r}
        d.update({"unique_sources_reserved": len(owners), "unique_sources_succeeded": len(succeeded),
                  "remaining_sources": None if "max_sources" not in limits else limits["max_sources"] - len(owners)})
    return d


def source_key_of(reserve: dict[str, Any]) -> str:
    return reserve["source_key"]


# ------------------------------------------------------------------------------------------------ reconcile
def _folder(folder: Path) -> dict[str, Any]:
    return {"intents": {(i["request_id"], i["round"]): i for i in _jsonl(folder / "intents.jsonl")},
            "telemetry": {(t["request_id"], t["round"]): t for t in _jsonl(folder / "telemetry.jsonl")},
            "responses": {(r["request_id"], r["round"]): r for r in _jsonl(folder / "responses.jsonl")},
            "requests": {r["request_id"]: r for r in _jsonl(folder / "requests.jsonl")}}


def reconcile(entries: list[dict[str, Any]], real_dir: Path, scope: Scope = SMOKE) -> None:
    """Every real folder is in the ledger, and every sent round there is reserved and settled consistently."""
    err = scope.error
    real_dir = Path(real_dir)
    folders = {d.name: d for d in real_dir.iterdir() if d.is_dir()} if real_dir.exists() else {}
    opened = {e["run_id"] for e in entries if e["type"] == "run_open"}
    reserves = {(e["run_id"], e["request_id"], e["round"]): e for e in entries if e["type"] == "reserve"}
    settles = {(e["run_id"], e["request_id"], e["round"]): e for e in entries if e["type"] == "settle"}
    unknown = sorted(set(folders) - opened)
    if unknown:
        raise err(f"real {scope.name} run folder(s) not in the cumulative ledger: {unknown}")
    for run in sorted(opened):
        has_rounds = any(k[0] == run for k in reserves)
        if run not in folders:
            if has_rounds:
                raise err(f"run {run}: reserved attempts but its folder (evidence) is missing")
            continue          # opened, then stopped before the folder existed: nothing was sent
        folder = folders[run]
        cfg_path = folder / "config.json"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            if (cfg.get("run_id"), cfg.get("kind"), cfg.get("mode", "pilot")) != (run, "real", scope.mode):
                raise err(f"{folder}: config.json does not describe real {scope.name} run {run}")
        elif has_rounds:
            raise err(f"{folder}: config.json missing")
        fs = _folder(folder)
        for (rid, rnd), i in fs["intents"].items():
            r = reserves.get((run, rid, rnd))
            if r is None:
                raise err(f"run {run}: request {rid} round {rnd} was in flight without a reservation")
            if r["allowed_attempts"] != i["allowed_attempts"] or abs(r["attempt_bound"] - (i["attempt_bound"] or 0)) > 1e-12:
                raise err(f"run {run}: reservation for {rid} round {rnd} differs from the intent")
        for (rid, rnd) in fs["telemetry"]:
            if (rid, rnd) not in fs["intents"] or (run, rid, rnd) not in reserves:
                raise err(f"run {run}: outcome for {rid} round {rnd} has no intent / reservation")
        if scope.has("reserve", "request_sha256"):
            for (r_run, rid, rnd), r in reserves.items():
                if r_run != run:
                    continue
                req = fs["requests"].get(rid)
                if req is None or req["request_sha256"] != r["request_sha256"] \
                        or source_key(req["source_id"], req["slot"]) != r["source_key"]:
                    raise err(f"run {run}: request record for {rid} is missing or altered")
        for (r_run, rid, rnd), s in settles.items():
            if r_run != run:
                continue
            t = fs["telemetry"].get((rid, rnd))
            if t is None:
                raise err(f"run {run}: settlement for {rid} round {rnd} has no telemetry record")
            tt = t["telemetry"]
            same_cost = (s["reported_cost"] is None and tt["cost"] is None) or (
                s["reported_cost"] is not None and tt["cost"] is not None and abs(s["reported_cost"] - tt["cost"]) < 1e-12)
            if (s["attempts"], s["failed_attempts"], s["success"]) != (tt["attempts"], tt["failed_attempts"],
                                                                         tt["request_success"]) or not same_cost:
                raise err(f"run {run}: settlement for {rid} round {rnd} differs from telemetry")
            if scope.has("settle", "response_sha256"):
                resp = fs["responses"].get((rid, rnd))
                if s["success"]:
                    if resp is None or resp["response_sha256"] != s["response_sha256"] \
                            or _text_sha(resp["response_text"]) != s["response_sha256"]:
                        raise err(f"run {run}: response for {rid} round {rnd} is missing or altered")
                elif resp is not None or s["response_sha256"] is not None:
                    raise err(f"run {run}: a failed round {rid}/{rnd} has a response record")


# ------------------------------------------------------------------------------------------------ open / append
class CumulativeLedger:
    """Open (locked, verified, reconciled) ledger for the duration of one real execution."""

    def __init__(self, root: Path, hard_ceilings: dict[str, Any], lock_fh: Any, scope: Scope = SMOKE) -> None:
        self.root = Path(root)
        self.path = self.root / LEDGER_FILE
        self.hard_ceilings = hard_ceilings
        self.scope = scope
        self._lock_fh = lock_fh
        self.entries = load_entries(self.root, hard_ceilings, scope)
        reconcile(self.entries, self.root / "real", scope)

    def append(self, type_: str, **fields: Any) -> dict[str, Any] | None:
        """Append one entry. Fields the scope's schema does not define are dropped (the smoke schema is
        frozen); an entry type the scope does not define is skipped."""
        if self._lock_fh is None:
            raise self.scope.error("ledger is not locked")
        if type_ not in self.scope.fields:
            return None
        want = self.scope.fields[type_]
        fields = {k: v for k, v in fields.items() if k in want}
        if set(fields) != want:
            raise ValueError(f"{type_}: fields {sorted(fields)} != {sorted(want)}")
        e = _seal({"seq": len(self.entries), "type": type_, "utc": datetime.now(timezone.utc).isoformat(),
                   "prev_sha256": self.entries[-1]["sha256"], **fields})
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(e, sort_keys=True, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.entries.append(e)
        return e

    def totals(self, run_id: str | None = None) -> Ledger:
        return replay(self.entries, run_id)

    def has_run(self, run_id: str) -> bool:
        return any(e["type"] == "run_open" and e["run_id"] == run_id for e in self.entries)

    def source_owners(self) -> dict[str, str]:
        return source_owners(self.entries)

    @property
    def head(self) -> str:
        return self.entries[-1]["sha256"]


@contextlib.contextmanager
def _lock(root: Path, scope: Scope = SMOKE) -> Iterator[Any]:
    fh = (Path(root) / LOCK_FILE).open("a")
    try:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise scope.error(f"another real {scope.name} execution holds the ledger lock") from exc
        yield fh
    finally:
        fh.close()          # closing the descriptor releases the flock


@contextlib.contextmanager
def open_ledger(root: Path, hard_ceilings: dict[str, Any], scope: Scope = SMOKE) -> Iterator[CumulativeLedger]:
    root = Path(root)
    if not (root / LEDGER_FILE).exists():   # fail closed without creating anything
        load_entries(root, hard_ceilings, scope)
    with _lock(root, scope) as fh:
        led = CumulativeLedger(root, hard_ceilings, fh, scope)
        try:
            yield led
        finally:
            led._lock_fh = None


def status(root: Path, hard_ceilings: dict[str, Any], limits: dict[str, Any], scope: Scope = SMOKE) -> dict[str, Any]:
    """Read-only summary (dry runs, CLI, audit); never raises, reports problems instead."""
    try:
        entries = load_entries(root, hard_ceilings, scope)
        reconcile(entries, Path(root) / "real", scope)
    except CumulativeLedgerError as e:
        return {"ok": False, "problem": str(e)}
    return {"ok": True, **summary(entries, limits)}


# ------------------------------------------------------------------------------------------------ init
def init_ledger(root: Path, hard_ceilings: dict[str, Any], scope: Scope = SMOKE) -> dict[str, Any]:
    """Create the ledger once, accounting every existing real folder of the scope from its own records.

    Refuses if a ledger exists (never re-initialised). Written to a temporary name, fsynced and hard-linked
    into place, so a ledger is either complete or absent.
    """
    err = scope.error
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    path = root / LEDGER_FILE
    with _lock(root, scope):
        if path.exists():
            raise err(f"{path} already exists; it is never re-initialised")
        real = root / "real"
        folders = sorted(d for d in real.iterdir() if d.is_dir()) if real.exists() else []
        entries: list[dict[str, Any]] = []

        def add(type_: str, **fields: Any) -> None:
            if type_ not in scope.fields:
                return
            fields = {k: v for k, v in fields.items() if k in scope.fields[type_]}
            entries.append(_seal({"seq": len(entries), "type": type_, "utc": datetime.now(timezone.utc).isoformat(),
                                  "prev_sha256": entries[-1]["sha256"] if entries else None, **fields}))

        add("genesis", ledger_version=scope.ledger_version, hard_ceilings=hard_ceilings, scope=scope.description,
            migrated_runs=[d.name for d in folders])
        for d in folders:
            cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
            if (cfg.get("run_id"), cfg.get("kind"), cfg.get("mode", "pilot")) != (d.name, "real", scope.mode):
                raise err(f"{d}: not a real {scope.name} run; refusing to migrate")
            add("run_open", run_id=d.name, migrated=True)
            add("session", run_id=d.name, action="migrated", retry_uncertain=False, retry_failed=False)
            fs = _folder(d)
            for key in fs["telemetry"]:
                if key not in fs["intents"]:
                    raise err(f"{d}: outcome {key} has no intent record; refusing to migrate")
            for (rid, rnd), i in sorted(fs["intents"].items(), key=lambda kv: (kv[0][1], kv[0][0])):
                req = fs["requests"].get(rid) or {}
                add("reserve", run_id=d.name, request_id=rid, round=rnd, allowed_attempts=i["allowed_attempts"],
                    attempt_bound=i["attempt_bound"], migrated=True,
                    source_key=source_key(req.get("source_id"), req.get("slot")), request_sha256=req.get("request_sha256"))
                t = fs["telemetry"].get((rid, rnd))
                if t is not None:
                    tt = t["telemetry"]
                    resp = fs["responses"].get((rid, rnd))
                    add("settle", run_id=d.name, request_id=rid, round=rnd, attempts=tt["attempts"],
                        failed_attempts=tt["failed_attempts"], reported_cost=tt["cost"],
                        success=tt["request_success"], migrated=True,
                        response_sha256=None if resp is None else resp["response_sha256"])
        tmp = root / (LEDGER_FILE + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            f.write("".join(json.dumps(e, sort_keys=True, ensure_ascii=False) + "\n" for e in entries))
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)        # atomic create-if-absent
        finally:
            tmp.unlink()
        _fsync_dir(root)
        reconcile(load_entries(root, hard_ceilings, scope), real, scope)
        return {"scope": scope.name, "entries": len(entries), "migrated_runs": [d.name for d in folders]}
