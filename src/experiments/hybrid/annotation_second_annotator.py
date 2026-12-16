"""Second annotator on another computer (Milestone 7N): blind package, return file, verified import.

Three commands, run from the project root (no network use, no API call):

* ``build-package`` (you): writes a self-contained folder + zip with ONLY an allowlist of files: the annotation app
  code, the blind export with its hash/audit files, and ``batch_manifest.json`` / ``annotation_id_map.jsonl`` /
  ``annotation_protocol.json``. Never any human record, AI proposal, reveal, comparison, adjudication, backup,
  config, ledger, credential or pilot output other than the blind export. A ``PACKAGE_MANIFEST.json`` lists the
  sha256 of every file.
* ``export-return`` (your friend, inside the package): zips exactly ``human/secondary.jsonl`` and
  ``human/locks.jsonl`` into ``second_annotator_return_<id>.zip``.
* ``import-records`` (you): verifies the returned records and imports them through
  ``AnnotationWorkspace.save_human('secondary', …)``, so every 7M rule applies (54-item sample, different annotator,
  item not yet revealed, matching response hash, exact spans, one record per item, never replaced). Before that it
  checks that every returned record still matches its lock hash, that the file holds secondary records only and a
  single annotator, and that nothing is synthetic. Records already imported with the identical hash are skipped;
  a different record for an imported item is refused. Each import writes a provenance log (source file hashes and
  the friend's original lock times) under ``imports/``. ``--dry-run`` runs every check on a temporary copy and
  writes nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import stat
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .annotation_assist import (AnnotationWorkspace, AssistError, HumanAnnotationRecord, _jsonl, _write_once,
                                record_sha256)
from .annotation_app_core import DEFAULT_OUT_DIR, DEFAULT_RUN_DIR, AnnotationSession

PACKAGE_VERSION = "m7n-second-annotator-package-v1"
ROOT = Path(__file__).resolve().parents[3]
CODE_FILES = ("src/__init__.py", "src/schemas.py", "src/experiments/__init__.py", "src/experiments/hybrid/__init__.py",
              "src/experiments/hybrid/annotation_schema.py", "src/experiments/hybrid/annotation_assist.py",
              "src/experiments/hybrid/annotation_app.py", "src/experiments/hybrid/annotation_app_core.py",
              "src/experiments/hybrid/annotation_app_launch.py",
              "src/experiments/hybrid/annotation_second_annotator.py", ".streamlit/config.toml")
RUN_FILES = ("annotation_export.jsonl", "file_hashes.json", "integrity_audit.json")
OUT_FILES = ("batch_manifest.json", "annotation_id_map.jsonl", "annotation_protocol.json")
RETURN_FILES = ("human/secondary.jsonl", "human/locks.jsonl")
REQUIREMENTS = "pydantic==2.14.4\nstreamlit>=1.40,<2\n"   # pydantic pinned as in requirements-lock.txt (hashes)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ------------------------------------------------------------------------------------------------ friend instructions
FRIEND_README = """# Second annotator: instructions

Thank you for helping! You will label **54 short AI-generated texts**: for each one, does the text say anything
that its source does not support? Everything runs **on your own computer only** (address 127.0.0.1). Nothing is
uploaded and no account is needed.

## 1. Start the app

You need **Python 3.10, 3.11 or 3.12** (not 3.13), from https://www.python.org/downloads/ if you do not have it.

* **Mac:** double-click `start_mac.command` (first time: right-click → Open → Open). Or in Terminal, inside this
  folder: `bash start_mac.command`
* **Windows:** double-click `start_windows.bat`

The first start installs two packages into a local folder `.venv` (about one minute). Then open
**http://127.0.0.1:8501** in your browser. Stop the app with Ctrl+C in the terminal window.

## 2. Annotate

1. Enter the annotator ID you were given (for example `B2`). Use the same ID every time; not your real name.
2. Read the **source context** (left) and the **generated response** (right). Check every claim of the response
   against the source. For Data2txt items use the **Structured data** JSON for exact values.
3. Choose the decision:
   * **Not hallucinated**: every claim is supported (paraphrase is fine).
   * **Hallucinated**: something is not supported. For each problem open **Add a span**, paste the exact words
     from the response, choose the category, and add a short quote from the source as evidence
     (required for *contradicts_context*):
     * *contradicts_context*: the source says something different;
     * *unsupported*: not in the source and cannot be inferred;
     * *potentially_true_unsupported*: not in the source but plausibly true world knowledge.
   * **Not assessable**: only if the text or source is unusable.
4. Tick *Incorrect refusal* / *Truncated* only if they apply; confidence (1-3) is optional.
5. Write a one-line explanation, tick the confirmation box and press **Save & Next**. A saved item is **locked**
   and cannot be changed, so take your time. You can stop at any point; unfinished items keep their draft.

The full guidelines are in `annotation_guidelines.md`.

**Please work independently:** do not discuss items with anyone, and do not look at other files in this folder.

## 3. Send your results back

When all 54 are locked (the sidebar shows 54 locked, 0 remaining), stop the app and run, inside this folder:

* Mac: `bash return_results.command`  Windows: double-click `return_results.bat`

This creates `second_annotator_return_<your ID>.zip` in this folder, containing only your labels. Send that one
file back.
"""

START_MAC = """#!/bin/bash
# Second-annotator annotation app (local only: http://127.0.0.1:8501)
cd "$(dirname "$0")" || exit 1
PY=""
for c in python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] < (3,13) else 1)'; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then echo "Please install Python 3.12 from https://www.python.org/downloads/ and try again."; read -r _; exit 1; fi
if [ ! -x .venv/bin/python ]; then
  "$PY" -m venv .venv && .venv/bin/python -m pip install --quiet -r requirements.txt || { echo "Installation failed."; read -r _; exit 1; }
fi
.venv/bin/python -m src.experiments.hybrid.annotation_app_launch --role secondary --port 8501
"""

RETURN_MAC = """#!/bin/bash
cd "$(dirname "$0")" || exit 1
.venv/bin/python -m src.experiments.hybrid.annotation_second_annotator export-return
read -r -p "Press Enter to close" _
"""

START_WIN = """@echo off
REM Second-annotator annotation app (local only: http://127.0.0.1:8501)
cd /d "%~dp0"
set PY=
for %%v in (3.12 3.11 3.10) do (
  if not defined PY ( py -%%v -c "import sys" >nul 2>&1 && set PY=py -%%v )
)
if not defined PY (
  echo Please install Python 3.12 from https://www.python.org/downloads/ and try again.
  pause
  exit /b 1
)
if not exist .venv\\Scripts\\python.exe (
  %PY% -m venv .venv
  .venv\\Scripts\\python.exe -m pip install --quiet -r requirements.txt || ( echo Installation failed. & pause & exit /b 1 )
)
.venv\\Scripts\\python.exe -m src.experiments.hybrid.annotation_app_launch --role secondary --port 8501
pause
"""

RETURN_WIN = """@echo off
cd /d "%~dp0"
.venv\\Scripts\\python.exe -m src.experiments.hybrid.annotation_second_annotator export-return
pause
"""


# ------------------------------------------------------------------------------------------------ build (you)
def build_package(run_dir: Path = DEFAULT_RUN_DIR, out_dir: Path = DEFAULT_OUT_DIR,
                  dest: Path = Path("results/annotation_packages"),
                  guidelines: Path | None = Path("results/experiment_design/hybrid/annotation_guidelines.md")) -> Path:
    """Write ``<dest>/second_annotator_<run>/`` and ``….zip``. ``run_dir``/``out_dir`` are kept at the same relative
    paths inside the package (the manifest records the export path). Run from the project root. Never overwrites."""
    root = Path.cwd()
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    if run_dir.is_absolute() or out_dir.is_absolute():
        raise AssistError("run_dir and out_dir must be relative to the project root")
    # The source workspace must be consistent and the protocol fixed; the second annotator must not have started
    # here (their records come only from the package).
    ws = AnnotationWorkspace(run_dir, out_dir)
    if ws.single_annotator():
        raise AssistError("single-human-annotator protocol (amendment 01): no second-annotator package")
    AnnotationSession(run_dir, out_dir, "secondary")
    if ws._records("secondary"):
        raise AssistError("secondary records already exist in this workspace")
    name = f"second_annotator_{run_dir.name}"
    pkg, zpath = Path(dest) / name, Path(dest) / f"{name}.zip"
    if pkg.exists() or zpath.exists():
        raise AssistError(f"{pkg} or {zpath} exists; packages are never overwritten")
    files: dict[str, bytes] = {}
    for f in CODE_FILES:
        files[f] = (ROOT / f).read_bytes()
    for f in RUN_FILES:
        files[(run_dir / f).as_posix()] = (root / run_dir / f).read_bytes()
    for f in OUT_FILES:
        files[(out_dir / f).as_posix()] = (root / out_dir / f).read_bytes()
    if guidelines and (root / guidelines).exists():
        files["annotation_guidelines.md"] = (root / guidelines).read_bytes()
    files["README_SECOND_ANNOTATOR.md"] = FRIEND_README.encode()
    files["requirements.txt"] = REQUIREMENTS.encode()
    files["start_mac.command"] = START_MAC.encode()
    files["return_results.command"] = RETURN_MAC.encode()
    files["start_windows.bat"] = START_WIN.replace("\n", "\r\n").encode()
    files["return_results.bat"] = RETURN_WIN.replace("\n", "\r\n").encode()
    manifest = {"package_version": PACKAGE_VERSION, "run_id": run_dir.name, "role": "secondary",
                "created_at": _now(), "export_sha256": ws.manifest["export_sha256"],
                "batch_manifest_sha256": ws.manifest["manifest_sha256"],
                "protocol_sha256": ws.protocol()["protocol_sha256"], "n_items": len(ws.sample),
                "files": {k: _sha(v) for k, v in sorted(files.items())}}
    check_package_contents(list(files))
    files["PACKAGE_MANIFEST.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    executable = {"start_mac.command", "return_results.command"}
    pkg.mkdir(parents=True)
    for rel, data in files.items():
        p = pkg / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        if rel in executable:
            p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for rel, data in sorted(files.items()):
            info = zipfile.ZipInfo(f"{name}/{rel}", date_time=(2026, 12, 16, 0, 0, 0))
            info.external_attr = ((0o755 if rel in executable else 0o644) | stat.S_IFREG) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
    tmp = zpath.with_suffix(".zip.tmp")
    tmp.write_bytes(buf.getvalue())
    os.replace(tmp, zpath)
    return zpath


FORBIDDEN_PARTS = ("human/", "ai_proposals", "reveals/", "comparisons/", "adjudication/", "agreement/", "app_state/",
                   "imports/", "backups/", ".env", "configs/", "ledger", "telemetry", "responses.jsonl",
                   "requests.jsonl", "config.json", "cost_report", "source_manifest", "intents", "data/")


def check_package_contents(paths: list[str]) -> None:
    bad = [p for p in paths if any(x in p for x in FORBIDDEN_PARTS)]
    if bad:
        raise AssistError(f"package would contain forbidden files: {bad}")


# ------------------------------------------------------------------------------------------------ return (friend)
def export_return(out_dir: Path = DEFAULT_OUT_DIR, dest: Path = Path(".")) -> Path:
    """Zip exactly the friend's secondary records and their locks (after verifying them)."""
    out_dir = Path(out_dir)
    ws = AnnotationWorkspace(_run_dir_for(out_dir), out_dir)
    ws.verify_locks()
    recs = ws._records("secondary")
    if ws._records("primary"):
        raise AssistError("this copy contains primary records; it is not a second-annotator package")
    if not recs:
        raise AssistError("no locked annotations yet")
    who = sorted({r.annotation.annotator_id for r in recs.values()})[0]
    z = Path(dest) / f"second_annotator_return_{who}.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in RETURN_FILES:
            zf.writestr(rel, (out_dir / rel).read_bytes())
        zf.writestr("RETURN_INFO.json", json.dumps({"package_version": PACKAGE_VERSION, "annotator_id": who,
                                                    "n_records": len(recs), "sample_size": len(ws.sample),
                                                    "created_at": _now()}, indent=2) + "\n")
    tmp = z.with_suffix(".zip.tmp")
    tmp.write_bytes(buf.getvalue())
    os.replace(tmp, z)
    print(f"{len(recs)} of {len(ws.sample)} annotations saved to {z.resolve()}")
    if len(recs) < len(ws.sample):
        print("Note: not all items are locked yet; you can send this now and a complete one later.")
    return z


def _run_dir_for(out_dir: Path) -> Path:
    m = json.loads((Path(out_dir) / "batch_manifest.json").read_text(encoding="utf-8"))
    return Path(m["export_file"]).parent


# ------------------------------------------------------------------------------------------------ import (you)
def _read_return(src: Path) -> dict[str, bytes]:
    src = Path(src)
    if src.is_file() and zipfile.is_zipfile(src):
        with zipfile.ZipFile(src) as z:
            out = {}
            for rel in RETURN_FILES:
                n = next((x for x in z.namelist() if x == rel or x.endswith("/" + rel)), None)
                if n is None:
                    raise AssistError(f"{rel} missing from {src}")
                out[rel] = z.read(n)
            return out
    base = src / "human" if (src / "human").is_dir() else src
    out = {}
    for rel in RETURN_FILES:
        p = base / Path(rel).name
        if not p.exists():
            raise AssistError(f"{p} missing")
        out[rel] = p.read_bytes()
    return out


def _parse(raw: bytes) -> list[dict[str, Any]]:
    return [json.loads(x) for x in raw.decode("utf-8").splitlines() if x.strip()]


def import_records(src: Path, run_dir: Path = DEFAULT_RUN_DIR, out_dir: Path = DEFAULT_OUT_DIR,
                   dry_run: bool = False, now: datetime | None = None) -> dict[str, Any]:
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    data = _read_return(src)
    recs_raw, locks = _parse(data["human/secondary.jsonl"]), _parse(data["human/locks.jsonl"])
    problems = []
    if any(x.get("role") != "secondary" for x in locks):
        problems.append("the returned locks contain non-secondary entries")
    lock_by_id = {}
    for x in locks:
        if x.get("annotation_id") in lock_by_id:
            problems.append(f"{x.get('annotation_id')}: more than one lock")
        lock_by_id[x.get("annotation_id")] = x
    recs: dict[str, HumanAnnotationRecord] = {}
    for r in recs_raw:
        try:
            rec = HumanAnnotationRecord(**r)
        except ValueError as e:
            raise AssistError(f"invalid returned record: {e}") from e
        aid = rec.annotation_id
        if rec.role.value != "secondary":
            problems.append(f"{aid}: role {rec.role.value}")
        if aid in recs:
            problems.append(f"{aid}: duplicate record")
        if rec.annotation.is_synthetic:
            problems.append(f"{aid}: synthetic record")
        lk = lock_by_id.get(aid)
        if lk is None or lk.get("record_sha256") != record_sha256(rec):
            problems.append(f"{aid}: record does not match its lock (changed after locking, or unlocked)")
        elif lk.get("annotator_id") != rec.annotation.annotator_id:
            problems.append(f"{aid}: lock names a different annotator")
        recs[aid] = rec
    problems += [f"{a}: lock without record" for a in set(lock_by_id) - set(recs)]
    if len({r.annotation.annotator_id for r in recs.values()}) > 1:
        problems.append("records from more than one annotator")
    if problems:
        raise AssistError("import refused: " + "; ".join(problems))

    target = out_dir
    tmpdir = None
    if dry_run:                                     # same checks on a throw-away copy
        tmpdir = Path(tempfile.mkdtemp(prefix="m7n_import_dry_"))
        target = tmpdir / out_dir.name
        shutil.copytree(out_dir, target, ignore=shutil.ignore_patterns("app_state", "*.zip"))
    try:
        ws = AnnotationWorkspace(run_dir, target)
        ws.verify_locks()
        have = ws._records("secondary")
        skipped, conflicts, new = [], [], []
        for aid, rec in sorted(recs.items()):
            if aid in have:
                (skipped if record_sha256(have[aid]) == record_sha256(rec) else conflicts).append(aid)
            else:
                new.append(aid)
        if conflicts:
            raise AssistError(f"import refused: already imported with a different record: {conflicts}")
        if new:
            ws.save_human("secondary", [json.loads(recs[a].model_dump_json()) for a in new], now=now)
        ws.verify_locks()
        local = {x["annotation_id"]: x for x in ws._locks() if x["role"] == "secondary"}
        log = {"package_version": PACKAGE_VERSION, "imported_at": (now or datetime.now(timezone.utc)).isoformat(),
               "dry_run": dry_run, "source": str(src),
               "source_sha256": {k: _sha(v) for k, v in data.items()},
               "annotator_id": next(iter({r.annotation.annotator_id for r in recs.values()}), None),
               "imported": new, "skipped_identical": skipped,
               "original_locks": {a: {"locked_at": lock_by_id[a]["locked_at"],
                                      "record_sha256": lock_by_id[a]["record_sha256"]} for a in new},
               "local_lock_times": {a: local[a]["locked_at"] for a in new},
               "secondary_locked_total": len(ws._records("secondary")), "sample_size": len(ws.sample)}
        if not dry_run and new:
            stamp = log["imported_at"].replace(":", "").replace("-", "").split(".")[0]
            _write_once(out_dir / "imports" / f"secondary_import_{stamp}.json", json.dumps(log, indent=2) + "\n")
        return log
    finally:
        if tmpdir:
            shutil.rmtree(tmpdir, ignore_errors=True)


# ------------------------------------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Second annotator: package, return, import (no network use).")
    ap.add_argument("command", choices=["build-package", "export-return", "import-records"])
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--dest", type=Path, default=None)
    ap.add_argument("--from", dest="src", type=Path, default=None, help="returned zip or folder")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.command == "build-package":
            z = build_package(a.run_dir, a.out_dir, a.dest or Path("results/annotation_packages"))
            print(f"package: {z}\n(folder next to it: {z.with_suffix('')})")
        elif a.command == "export-return":
            export_return(a.out_dir, a.dest or Path("."))
        else:
            if a.src is None:
                ap.error("--from is required")
            print(json.dumps(import_records(a.src, a.run_dir, a.out_dir, a.dry_run), indent=2))
    except AssistError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
