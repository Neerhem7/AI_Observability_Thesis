"""AI proposal generation for the real pilot: blind inputs → validated proposals → sealed (Milestone 7O).

The proposals are drafted by an AI model in fresh sessions that receive only the blind generation folder written
by ``prepare``. This module never reads human annotation data: every file it opens goes through
:func:`guarded_path`, which refuses the human, app-state, reveal, comparison, agreement, adjudication and import
areas (and the known human file names) wherever they are. It makes no network call and imports no provider SDK.

Steps (run from the project root):

* ``prepare --gen-dir D``: verifies the export and the stored manifest, writes ``D/inputs/batch_NN_input.jsonl``
  (byte-identical to 7M ``prepare-batch``: the nine blind fields only), copies the proposal instructions, the
  guidelines and the proposal schema to ``D/docs/``, and writes ``D/GENERATION_MANIFEST.json``.
* ``validate --gen-dir D --batch batch_NN --model-name M``: converts the model's drafts in ``D/drafts/batch_NN.jsonl``
  into ``AIAnnotationProposal`` records (span offsets computed from the exact span text) and checks each with the
  unchanged 7M ``validate_proposal`` (schema, exact span text, 7D categories, verbatim evidence, no overlaps). Valid
  batches go to ``D/proposals/batch_NN.jsonl``; errors to ``D/reports/batch_NN_errors.json``.
* ``seal --gen-dir D``: re-validates all 180, requires one model for all, then seals through the unchanged
  ``AnnotationWorkspace.add_proposals`` (append-only, one per item, never replaced) and writes a write-once
  ``ai_proposal_generation/generation_record.json``. Nothing is revealed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .annotation_assist import (BLIND_FIELDS, FORBIDDEN_KEYS, N_ITEMS, PROPOSAL_PROMPT_VERSION, AIAnnotationProposal,
                                AnnotationWorkspace, AssistError, _sha_bytes, _write_once, batch_items, build_plan,
                                proposal_sha256, validate_proposal)

GENERATOR_VERSION = "m7o-proposal-generation-v1"
DEFAULT_RUN_DIR = Path("results/experiments/hybrid/real/hybrid_real_pilot_20261215T234144Z_61163c")
DEFAULT_OUT_DIR = Path("results/annotation/hybrid_real_pilot_20261215T234144Z_61163c")
DESIGN_DIR = Path("results/experiment_design/hybrid")
DOCS = ("ai_proposal_instructions.md", "annotation_guidelines.md", "ai_annotation_proposal_schema.json")
FORBIDDEN_DIRS = frozenset({"human", "app_state", "reveals", "comparisons", "agreement", "adjudication", "imports",
                            "secondary", "uploads"})
FORBIDDEN_NAMES = frozenset({"primary.jsonl", "secondary.jsonl", "locks.jsonl", "reveal_log.jsonl",
                             "ai_vs_primary.jsonl", "adjudicated_labels.jsonl", "human_agreement.json",
                             "annotation_protocol_amendment_01.json", "reveal_approval.json", "position.json"})
DRAFT_KEYS = frozenset({"annotation_id", "decision", "spans", "supported_spans", "incorrect_refusal", "truncated",
                        "confidence", "rationale", "created_at"})
SPAN_KEYS = frozenset({"text", "occurrence", "category", "context_evidence", "context_evidence_location", "note"})
SUPPORTED_KEYS = frozenset({"text", "occurrence", "context_evidence", "context_evidence_location"})


class BlindnessError(AssistError):
    """The generator tried to open human annotation data (or another forbidden area)."""


# ------------------------------------------------------------------------------------------------ guarded file access
def guarded_path(path: Path) -> Path:
    p = Path(path)
    parts = set(Path(os.path.abspath(p)).parts)
    if parts & FORBIDDEN_DIRS or p.name in FORBIDDEN_NAMES:
        raise BlindnessError(f"proposal generation may not read {p}")
    return p


def _read_text(path: Path) -> str:
    return guarded_path(path).read_text(encoding="utf-8")


def _read_bytes(path: Path) -> bytes:
    return guarded_path(path).read_bytes()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in _read_text(path).splitlines() if x.strip()]


def _atomic_write(path: Path, text: str) -> None:
    path = guarded_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ------------------------------------------------------------------------------------------------ blind items
def blind_batches(run_dir: Path = DEFAULT_RUN_DIR, out_dir: Path = DEFAULT_OUT_DIR) -> tuple[dict, dict[str, list]]:
    """(manifest, {batch_id: [blind item, …]}) from the verified export; the stored manifest must match."""
    manifest, _id_map, items = build_plan(Path(run_dir))
    stored = json.loads(_read_text(Path(out_dir) / "batch_manifest.json"))
    if stored != manifest:
        raise AssistError("the stored batch manifest is not reproduced from the export")
    out = {}
    for b in manifest["batches"]:
        rows = batch_items(manifest, items, b["batch_id"])
        for r in rows:
            if tuple(r) != BLIND_FIELDS or FORBIDDEN_KEYS & set(r):
                raise AssistError("blind item has unexpected fields")
        out[b["batch_id"]] = rows
    return manifest, out


def _batch_text(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(x, sort_keys=True, ensure_ascii=False) + "\n" for x in rows)


def prepare(gen_dir: Path, run_dir: Path = DEFAULT_RUN_DIR, out_dir: Path = DEFAULT_OUT_DIR,
            design_dir: Path = DESIGN_DIR) -> dict[str, Any]:
    gen_dir = Path(gen_dir)
    if guarded_path(gen_dir / "inputs").exists():
        raise AssistError(f"{gen_dir}/inputs exists; a generation folder is prepared once")
    manifest, batches = blind_batches(run_dir, out_dir)
    files = {}
    for bid, rows in batches.items():
        rel = f"inputs/{bid}_input.jsonl"
        _atomic_write(gen_dir / rel, _batch_text(rows))
        files[rel] = _sha_bytes(_batch_text(rows).encode("utf-8"))
    for d in DOCS:
        data = _read_bytes(Path(design_dir) / d)
        guarded_path(gen_dir / "docs").mkdir(parents=True, exist_ok=True)
        (gen_dir / "docs" / d).write_bytes(data)
        files[f"docs/{d}"] = _sha_bytes(data)
    doc = {"generator_version": GENERATOR_VERSION, "run_id": Path(run_dir).name, "prepared_at": _now(),
           "export_sha256": manifest["export_sha256"], "batch_manifest_sha256": manifest["manifest_sha256"],
           "instructions_version": PROPOSAL_PROMPT_VERSION, "blind_fields": list(BLIND_FIELDS),
           "n_items": sum(len(v) for v in batches.values()), "files": files,
           "reads": "verified export + stored batch_manifest.json + design docs only; never human annotation data"}
    _atomic_write(gen_dir / "GENERATION_MANIFEST.json", json.dumps(doc, indent=2) + "\n")
    return doc


def _inputs(gen_dir: Path, batch_id: str) -> list[dict[str, Any]]:
    gen_dir = Path(gen_dir)
    man = json.loads(_read_text(gen_dir / "GENERATION_MANIFEST.json"))
    rel = f"inputs/{batch_id}_input.jsonl"
    data = _read_bytes(gen_dir / rel)
    if man["files"].get(rel) != _sha_bytes(data):
        raise AssistError(f"{rel} differs from the generation manifest")
    return [json.loads(x) for x in data.decode("utf-8").splitlines() if x.strip()]


# ------------------------------------------------------------------------------------------------ drafts → proposals
def _locate(resp: str, text: str, occurrence: int) -> tuple[int, int]:
    if not isinstance(text, str) or not text:
        raise AssistError("span text is empty")
    pos, found = -1, []
    while True:
        pos = resp.find(text, pos + 1)
        if pos == -1:
            break
        found.append(pos)
    if not found:
        raise AssistError(f"span text not found verbatim in the response: {text[:60]!r}")
    if not isinstance(occurrence, int) or not 1 <= occurrence <= len(found):
        raise AssistError(f"span text occurs {len(found)} time(s); occurrence {occurrence!r} is invalid: {text[:60]!r}")
    return found[occurrence - 1], found[occurrence - 1] + len(text)


def draft_to_raw(draft: dict[str, Any], item: dict[str, Any], batch_id: str, model_provider: str,
                 model_name: str, created_at: str | None = None) -> dict[str, Any]:
    extra = set(draft) - DRAFT_KEYS
    if extra:
        raise AssistError(f"unexpected draft fields {sorted(extra)}")
    resp = item["response_text"]

    def conv(spans, keys, supported):
        out = []
        for s in spans or []:
            bad = set(s) - keys
            if bad:
                raise AssistError(f"unexpected span fields {sorted(bad)}")
            st, en = _locate(resp, s.get("text"), s.get("occurrence", 1))
            x = {"start": st, "end": en, "text": resp[st:en],
                 "context_evidence": s.get("context_evidence") or (None if not supported else ""),
                 "context_evidence_location": s.get("context_evidence_location")}
            if not supported:
                x["category"] = s.get("category")
                x["note"] = s.get("note")
            out.append(x)
        return out

    return {"annotation_id": draft.get("annotation_id"), "batch_id": batch_id,
            "response_sha256": item["response_sha256"], "model_provider": model_provider, "model_name": model_name,
            "created_at": draft.get("created_at") or created_at or _now(), "decision": draft.get("decision"),
            "spans": conv(draft.get("spans"), SPAN_KEYS, False),
            "supported_spans": conv(draft.get("supported_spans"), SUPPORTED_KEYS, True),
            "incorrect_refusal": bool(draft.get("incorrect_refusal", False)),
            "truncated": bool(draft.get("truncated", False)), "confidence": draft.get("confidence"),
            "rationale": draft.get("rationale"), "is_synthetic": False}


def validate(gen_dir: Path, batch_id: str, model_name: str, model_provider: str = "anthropic") -> dict[str, Any]:
    gen_dir = Path(gen_dir)
    items = _inputs(gen_dir, batch_id)
    by_id = {x["annotation_id"]: x for x in items}
    drafts = _read_jsonl(gen_dir / "drafts" / f"{batch_id}.jsonl")
    errors: dict[str, str] = {}
    ids = [d.get("annotation_id") for d in drafts]
    for i in sorted(set(by_id) - set(ids)):
        errors[i] = "missing draft"
    for i in sorted({i for i in ids if ids.count(i) > 1} | (set(ids) - set(by_id))):
        errors[str(i)] = "duplicate or unknown annotation_id"
    proposals = []
    for d in drafts:
        aid = d.get("annotation_id")
        if aid not in by_id or str(aid) in errors:
            continue
        try:
            raw = draft_to_raw(d, by_id[aid], batch_id, model_provider, model_name)
            p = validate_proposal(raw, by_id[aid], batch_id)
            if p.is_ground_truth or p.annotation_method != "ai_assisted_proposal" or p.is_synthetic:
                raise AssistError("a proposal must be AI-generated, not ground truth, not synthetic")
            proposals.append(json.loads(p.model_dump_json()))
        except (AssistError, ValueError, TypeError) as e:
            errors[aid] = str(e)
    report = {"batch_id": batch_id, "n_items": len(items), "n_valid": len(proposals), "n_invalid": len(errors),
              "errors": errors, "model_provider": model_provider, "model_name": model_name, "validated_at": _now()}
    if errors:
        _atomic_write(gen_dir / "reports" / f"{batch_id}_errors.json", json.dumps(report, indent=2) + "\n")
    else:
        order = {x["annotation_id"]: k for k, x in enumerate(items)}
        proposals.sort(key=lambda x: order[x["annotation_id"]])
        _atomic_write(gen_dir / "proposals" / f"{batch_id}.jsonl",
                      "".join(json.dumps(x, sort_keys=True, ensure_ascii=False) + "\n" for x in proposals))
        _atomic_write(gen_dir / "reports" / f"{batch_id}_ok.json", json.dumps(report, indent=2) + "\n")
        err = gen_dir / "reports" / f"{batch_id}_errors.json"
        if err.exists():
            err.unlink()
    return report


# ------------------------------------------------------------------------------------------------ seal
def seal(gen_dir: Path, run_dir: Path = DEFAULT_RUN_DIR, out_dir: Path = DEFAULT_OUT_DIR,
         now: datetime | None = None) -> dict[str, Any]:
    """Re-validate all proposals against the blind export and seal them via ``add_proposals``."""
    gen_dir, out_dir = Path(gen_dir), Path(out_dir)
    manifest, batches = blind_batches(run_dir, out_dir)
    gen_man = json.loads(_read_text(gen_dir / "GENERATION_MANIFEST.json"))
    if gen_man["export_sha256"] != manifest["export_sha256"]:
        raise AssistError("the generation folder was prepared from another export")
    raws, problems = [], []
    for bid, rows in batches.items():
        if _batch_text(rows) != _read_text(gen_dir / "inputs" / f"{bid}_input.jsonl"):
            problems.append(f"{bid}: generation input differs from the blind export")
        f = gen_dir / "proposals" / f"{bid}.jsonl"
        if not f.exists():
            problems.append(f"{bid}: no validated proposals")
            continue
        by_id = {x["annotation_id"]: x for x in rows}
        got = _read_jsonl(f)
        if sorted(x.get("annotation_id") for x in got) != sorted(by_id):
            problems.append(f"{bid}: proposals do not cover exactly the batch's items")
            continue
        for r in got:
            try:
                validate_proposal(r, by_id[r["annotation_id"]], bid)
            except AssistError as e:
                problems.append(str(e))
            raws.append(r)
    models = {(r.get("model_provider"), r.get("model_name")) for r in raws}
    if len(models) != 1:
        problems.append(f"proposals come from {len(models)} model identities: {sorted(map(str, models))}")
    if len(raws) != N_ITEMS or len({r["annotation_id"] for r in raws}) != N_ITEMS:
        problems.append(f"{len(raws)} proposals for {N_ITEMS} items")
    if any(r.get("is_ground_truth") or r.get("is_synthetic") for r in raws):
        problems.append("a proposal is marked ground truth or synthetic")
    if problems:
        raise AssistError("seal refused: " + "; ".join(problems))
    ws = AnnotationWorkspace(Path(run_dir), out_dir)
    if any(guarded_path(out_dir / "ai_proposals_sealed").glob("batch_*.jsonl")):
        raise AssistError("sealed proposals already exist; proposals are immutable")
    n = ws.add_proposals(raws)
    sealed_files = {f.name: _sha_bytes(f.read_bytes())
                    for f in sorted(guarded_path(out_dir / "ai_proposals_sealed").glob("batch_*.jsonl"))}
    record = {"generator_version": GENERATOR_VERSION, "sealed_at": (now or datetime.now(timezone.utc)).isoformat(),
              "n_sealed": n, "model_provider": next(iter(models))[0], "model_name": next(iter(models))[1],
              "instructions_version": PROPOSAL_PROMPT_VERSION, "export_sha256": manifest["export_sha256"],
              "batch_manifest_sha256": manifest["manifest_sha256"],
              "generation_manifest_sha256": _sha_bytes(_read_bytes(gen_dir / "GENERATION_MANIFEST.json")),
              "sealed_files_sha256": sealed_files,
              "proposal_sha256": {r["annotation_id"]: proposal_sha256(AIAnnotationProposal(**r)) for r in raws},
              "is_ground_truth": False, "annotation_method": "ai_assisted_proposal", "revealed": False,
              "inputs": "blind batch inputs only (annotation_id, task_type, instruction_prompt, question, "
                        "context_text, structured_data, response_text, response_sha256, guidelines_version)"}
    _write_once(guarded_path(out_dir / "ai_proposal_generation" / "generation_record.json"),
                json.dumps(record, indent=2) + "\n")
    return {k: record[k] for k in ("n_sealed", "model_provider", "model_name", "sealed_files_sha256")}


def copy_generation_folder(src: Path, dest: Path) -> None:
    """Copy a generation folder (inputs, docs, drafts, proposals, reports) for provenance; never overwrites."""
    dest = guarded_path(Path(dest))
    if dest.exists():
        raise AssistError(f"{dest} exists")
    shutil.copytree(guarded_path(Path(src)), dest)


# ------------------------------------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AI proposal generation (blind inputs only; no network use).")
    ap.add_argument("command", choices=["prepare", "validate", "seal"])
    ap.add_argument("--gen-dir", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--batch", default=None)
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--model-provider", default="anthropic")
    a = ap.parse_args(argv)
    try:
        if a.command == "prepare":
            doc = prepare(a.gen_dir, a.run_dir, a.out_dir)
            print(json.dumps({"n_items": doc["n_items"], "files": len(doc["files"])}, indent=2))
        elif a.command == "validate":
            if not a.batch or not a.model_name:
                ap.error("--batch and --model-name are required")
            r = validate(a.gen_dir, a.batch, a.model_name, a.model_provider)
            print(json.dumps(r, indent=2))
            return 0 if not r["errors"] else 1
        else:
            print(json.dumps(seal(a.gen_dir, a.run_dir, a.out_dir), indent=2))
    except AssistError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
