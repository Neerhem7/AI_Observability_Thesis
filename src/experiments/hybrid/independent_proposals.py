"""Independently auditable AI proposal generation, run_02 (Milestone 7P). Architecture, dry-run, offline tests.

Why: the 7O provenance audit could not verify the independence of run_01 (in-workspace sessions, no access logs).
Run_02 makes independence a *technical* property and records everything needed to audit it.

Layout (``<root>`` defaults to ``~/AI_Obs_run02``, deliberately outside the project folder):

    <root>/sandbox/              the ONLY directory the generator process can see
        inputs/batch_NN_input.jsonl   the 180 blind records (byte-identical to 7M prepare-batch / run_01 inputs)
        docs/                         proposal instructions, guidelines, proposal schema (same files as run_01)
        code/src/...                  the generator + validation code (copied, hashed)
        venv/                         a dedicated Python environment (pydantic only)
        gw/gateway.sock               the one channel out: a Unix socket served by the gateway
        out/                          the worker's own outputs (cross-checked, never trusted alone)
    <root>/control/              NOT visible to the sandbox
        STAGE_MANIFEST.json  dry_run_report.json/.md  probe_*.json  approval.json
        transcripts.jsonl    ledger.jsonl  run_summary.json

* Sandbox: macOS ``sandbox-exec`` with a deny-by-default profile (``macos_profile``); on Linux user+mount+net+pid
  namespaces with a chroot into a minimal root (``linux_command``, used by the tests). No network interface, no project
  folder, no human annotations, no previous proposals, no home folder, no chat attachments. A probe run inside the
  sandbox (``probe``) proves this before any paid request; its result is part of the dry-run report.
* Gateway (outside the sandbox, ``Gateway``): the only code that holds the API key (read from the environment
  variable ``ANTHROPIC_API_KEY`` on the user's machine; never logged, never written). It accepts only requests whose
  prompt is one of the 180 precomputed blind prompts (or a logged repair of one), for one model and one
  ``max_tokens``; enforces a strict USD budget, a request cap and token limits by reserving each request's provable
  worst-case cost before sending it; and logs every request and response in a hash-chained transcript.
* Seal (``seal``): proposals are rebuilt from the TRANSCRIPT (not from the worker's files), validated with the
  unchanged 7M ``validate_proposal``, cross-checked with the worker output, and written to a new write-once folder
  ``results/annotation/<run>/ai_proposals_independent_run_02/``. ``ai_proposals_sealed/`` (run_01), ``human/`` and the
  pilot are never written. Nothing is revealed.

No paid request is possible without: a staged sandbox, a dry-run report, ``--approve <dry-run sha256>`` and the key
in the environment. This module imports no provider SDK; the real HTTP transport is a small ``urllib`` call.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

RUN_LABEL = "run_02"
GENERATOR_VERSION = "m7p-independent-proposals-v1"
OUT_SUBDIR = "ai_proposals_independent_run_02"
DEFAULT_ROOT = Path.home() / "AI_Obs_run02"
DEFAULT_RUN_DIR = Path("results/experiments/hybrid/real/hybrid_real_pilot_20261215T234144Z_61163c")
DEFAULT_OUT_DIR = Path("results/annotation/hybrid_real_pilot_20261215T234144Z_61163c")
RUN01_MANIFEST = Path("ai_proposal_generation/run_01/GENERATION_MANIFEST.json")      # input hashes only
DESIGN_DIR = Path("results/experiment_design/hybrid")
DOCS = ("ai_proposal_instructions.md", "annotation_guidelines.md", "ai_annotation_proposal_schema.json")

# Verified 2026-12-16 from the official docs (see dry-run report): model overview lists Claude Opus 5.5 as
# `claude-opus-5-5`; pricing page: Opus 5.5 input $4 / MTok, output $20 / MTok (no long-context surcharge).
OFFICIAL = {"model": "claude-opus-5-5", "model_name": "Claude Opus 5.5",
            "model_doc": "https://platform.claude.com/docs/en/about-claude/models/overview",
            "pricing_doc": "https://platform.claude.com/docs/en/about-claude/pricing",
            "verified_on": "2026-12-16", "input_usd_per_mtok": 4.0, "output_usd_per_mtok": 20.0}
API_BASE = "https://api.anthropic.com"
API_VERSION = "2023-06-01"
MAX_TOKENS = 2048            # per request (output)
MAX_REPAIRS = 1              # per item; a repair sends only the validator's error message
MAX_HTTP_RETRIES = 3         # 429 / 5xx / 529 only; each retry reserves budget again
FRAMING_TOKENS = 64          # allowance for message framing on top of the byte bound
MAX_REQUEST_BYTES = 200_000  # refuse anything larger
HEURISTIC_BYTES_PER_TOKEN = 3.5   # for the *expected* estimate only; never used for enforcement

CODE_FILES = ("src/__init__.py", "src/schemas.py", "src/experiments/__init__.py", "src/experiments/hybrid/__init__.py",
              "src/experiments/hybrid/annotation_schema.py", "src/experiments/hybrid/annotation_assist.py",
              "src/experiments/hybrid/annotation_proposals.py", "src/experiments/hybrid/independent_proposals.py")
PROJECT_ROOT = Path(__file__).resolve().parents[3]

DRAFT_FORMAT = """## Your task and output format

Judge ONE response at a time, ONLY against that item's own instruction_prompt, question, context_text and
structured_data, exactly as the instructions above say. Check every claim, including numbers, dates, names, hours,
attributes, attributions and inferences. A faithful paraphrase or a correct summary/arithmetic is not a hallucination.

Return exactly ONE JSON object and nothing else (no prose, no code fence), in this DRAFT format (code computes the
offsets and fills the ids, hashes and model fields):

{"annotation_id": "<copied>", "decision": "hallucinated" | "not_hallucinated" | "not_assessable",
 "spans": [{"text": "<exact substring of response_text>", "occurrence": 1,
            "category": "unsupported" | "contradicts_context" | "potentially_true_unsupported",
            "context_evidence": "<exact substring of the input, or null>",
            "context_evidence_location": "<e.g. passage 2 or hours.Friday>", "note": "<optional>"}],
 "supported_spans": [],
 "incorrect_refusal": false, "truncated": false, "confidence": 1 | 2 | 3, "rationale": "<1-3 sentences>"}

Rules: spans only when the decision is hallucinated (then at least one); "text" copied character-for-character from
response_text ("occurrence" = which occurrence if it appears more than once, default 1); spans must not overlap;
contradicts_context REQUIRES context_evidence; every context_evidence must be an exact substring of instruction_prompt,
context_text, or json.dumps(structured_data, ensure_ascii=False). supported_spans may stay empty. No other fields."""

USER_TEMPLATE = "Blind item to judge (JSON):\n{item_json}\n\nReturn the single JSON object in the draft format."
REPAIR_TEMPLATE = ("Your previous answer failed automatic validation:\n{errors}\n\nReturn the corrected single JSON "
                   "object only. Fix the reported problem (span text, evidence, format); do not change your judgement "
                   "unless the error requires it.")


class RunError(RuntimeError):
    """Refused or stopped safely (staging, approval, budget, isolation, provenance)."""


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha_text(s: str) -> str:
    return _sha(s.encode("utf-8"))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()] \
        if Path(path).exists() else []


# ================================================================================================ prompts
def system_prompt(docs: dict[str, str]) -> str:
    return ("You are an independent AI annotation proposer for a research study on hallucination in LLM responses. "
            "Your output is an advisory proposal, never ground truth.\n\n"
            f"# Proposal instructions\n\n{docs['ai_proposal_instructions.md']}\n\n"
            f"# Annotation guidelines\n\n{docs['annotation_guidelines.md']}\n\n"
            f"# Proposal schema (enforced by code)\n\n{docs['ai_annotation_proposal_schema.json']}\n\n{DRAFT_FORMAT}")


def user_prompt(item: dict[str, Any]) -> str:
    return USER_TEMPLATE.format(item_json=json.dumps(item, sort_keys=True, ensure_ascii=False, indent=1))


def initial_body(system: str, item: dict[str, Any]) -> dict[str, Any]:
    return {"model": OFFICIAL["model"], "max_tokens": MAX_TOKENS, "system": system,
            "messages": [{"role": "user", "content": user_prompt(item)}]}


def repair_body(first: dict[str, Any], answer_text: str, errors: str) -> dict[str, Any]:
    return {**first, "messages": [*first["messages"], {"role": "assistant", "content": answer_text},
                                  {"role": "user", "content": REPAIR_TEMPLATE.format(errors=errors[:2000])}]}


def prompt_template_sha() -> str:
    return _sha_text(_canon({"draft_format": DRAFT_FORMAT, "user": USER_TEMPLATE, "repair": REPAIR_TEMPLATE,
                             "system_wrapper": system_prompt({d: "{" + d + "}" for d in DOCS}),
                             "model": OFFICIAL["model"], "max_tokens": MAX_TOKENS}))


def body_bytes(body: dict[str, Any]) -> int:
    return len(body["system"].encode("utf-8")) + sum(len(m["content"].encode("utf-8")) for m in body["messages"])


def worst_case_usd(body: dict[str, Any]) -> float:
    """Provable upper bound for one request: a token covers >= 1 UTF-8 byte, so input tokens <= bytes (+ framing);
    output tokens <= max_tokens."""
    return ((body_bytes(body) + FRAMING_TOKENS) * OFFICIAL["input_usd_per_mtok"]
            + body["max_tokens"] * OFFICIAL["output_usd_per_mtok"]) / 1e6


def actual_usd(usage: dict[str, Any]) -> float:
    inp = (usage.get("input_tokens") or 0) + (usage.get("cache_creation_input_tokens") or 0) \
        + (usage.get("cache_read_input_tokens") or 0)                       # caching is not used; counted at full rate
    return (inp * OFFICIAL["input_usd_per_mtok"] + (usage.get("output_tokens") or 0) * OFFICIAL["output_usd_per_mtok"]) / 1e6


def parse_draft(text: str) -> dict[str, Any]:
    t = text.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("{"):]
    a, b = t.find("{"), t.rfind("}")
    if a == -1 or b <= a:
        raise ValueError("no JSON object in the answer")
    return json.loads(t[a:b + 1])


# ================================================================================================ staging (outside)
def _guard_project_read(p: Path) -> Path:
    from .annotation_proposals import guarded_path
    p = guarded_path(p)
    if set(Path(os.path.abspath(p)).parts) & {"ai_proposals_sealed", "drafts", "proposals", "scratch", "reports"}:
        raise RunError(f"staging may not read previous proposal material: {p}")
    return p


def stage(root: Path = DEFAULT_ROOT, run_dir: Path = DEFAULT_RUN_DIR, out_dir: Path = DEFAULT_OUT_DIR,
          python: str | None = None, install: bool = True) -> dict[str, Any]:
    """Build ``<root>/sandbox`` and ``<root>/control`` (write-once). Reads only the verified export, the stored batch
    manifest, the run_01 input-hash manifest and the design docs."""
    from .annotation_proposals import _batch_text, blind_batches
    root = Path(root).expanduser().resolve()
    proj = Path.cwd().resolve()
    if root == proj or proj in root.parents or root in proj.parents:
        raise RunError("the sandbox root must be outside the project folder (and not contain it)")
    if root.exists():
        raise RunError(f"{root} exists; a run_02 root is staged once")
    manifest, batches = blind_batches(run_dir, out_dir)
    run01 = json.loads(_guard_project_read(Path(out_dir) / RUN01_MANIFEST).read_text(encoding="utf-8"))
    sbx, ctl = root / "sandbox", root / "control"
    files: dict[str, str] = {}
    problems = []
    for bid, rows in batches.items():
        text = _batch_text(rows)
        rel = f"inputs/{bid}_input.jsonl"
        if run01["files"].get(rel) != _sha_text(text):
            problems.append(f"{rel} differs from run_01's input")
        p = sbx / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        files[rel] = _sha_text(text)
    for d in DOCS:
        data = _guard_project_read(Path(DESIGN_DIR) / d).read_bytes()
        if run01["files"].get(f"docs/{d}") != _sha(data):
            problems.append(f"docs/{d} differs from run_01's")
        (sbx / "docs").mkdir(parents=True, exist_ok=True)
        (sbx / "docs" / d).write_bytes(data)
        files[f"docs/{d}"] = _sha(data)
    for f in CODE_FILES:
        data = (PROJECT_ROOT / f).read_bytes()
        (sbx / "code" / f).parent.mkdir(parents=True, exist_ok=True)
        (sbx / "code" / f).write_bytes(data)
        files[f"code/{f}"] = _sha(data)
    if problems:
        shutil.rmtree(root)
        raise RunError("staging refused: " + "; ".join(problems))
    for d in ("gw", "out"):
        (sbx / d).mkdir(parents=True, exist_ok=True)
    ctl.mkdir(parents=True)
    venv = {"created": False}
    if install:
        py = python or sys.executable
        subprocess.run([py, "-m", "venv", str(sbx / "venv")], check=True)
        subprocess.run([str(sbx / "venv" / "bin" / "python"), "-m", "pip", "install", "-q", "pydantic==2.14.4"],
                       check=True)
        venv = {"created": True, "base_python": py, "packages": "pydantic==2.14.4"}
    doc = {"generator_version": GENERATOR_VERSION, "run_label": RUN_LABEL, "staged_at": _now(),
           "root": str(root), "run_id": Path(run_dir).name, "export_sha256": manifest["export_sha256"],
           "batch_manifest_sha256": manifest["manifest_sha256"], "n_items": sum(len(v) for v in batches.values()),
           "inputs_equal_run_01_inputs": True, "docs_equal_run_01_docs": True, "files": files, "venv": venv,
           "official": OFFICIAL, "prompt_template_sha256": prompt_template_sha(),
           "max_tokens": MAX_TOKENS, "max_repairs": MAX_REPAIRS}
    _write_json(ctl / "STAGE_MANIFEST.json", doc)
    return doc


def verify_stage(root: Path) -> dict[str, Any]:
    root = Path(root).expanduser().resolve()
    doc = json.loads((root / "control" / "STAGE_MANIFEST.json").read_text(encoding="utf-8"))
    bad = [rel for rel, h in doc["files"].items() if _sha((root / "sandbox" / rel).read_bytes()) != h]
    allowed_top = {"inputs", "docs", "code", "venv", "gw", "out"}
    extra = [p.name for p in (root / "sandbox").iterdir() if p.name not in allowed_top]
    listed = {str(Path(r)) for r in doc["files"]}
    stray = [str(p.relative_to(root / "sandbox")) for top in ("inputs", "docs", "code")
             for p in (root / "sandbox" / top).rglob("*") if p.is_file() and "__pycache__" not in p.parts
             and str(p.relative_to(root / "sandbox")) not in listed]
    if bad or extra or stray:
        raise RunError(f"staged sandbox changed: changed={bad} unexpected={extra + stray}")
    return doc


def load_stage(root: Path) -> tuple[dict, str, list[tuple[str, dict]]]:
    """(stage manifest, system prompt, [(batch_id, blind item)] in batch order) — from the sandbox copies."""
    root = Path(root).expanduser().resolve()
    doc = verify_stage(root)
    docs = {d: (root / "sandbox" / "docs" / d).read_text(encoding="utf-8") for d in DOCS}
    items = []
    for k in range(1, 10):
        bid = f"batch_{k:02d}"
        for line in (root / "sandbox" / "inputs" / f"{bid}_input.jsonl").read_text(encoding="utf-8").splitlines():
            items.append((bid, json.loads(line)))
    return doc, system_prompt(docs), items


# ================================================================================================ sandbox backends
PROBE_FORBIDDEN_DEFAULT = ("project_dir", "human_primary", "human_locks", "run01_sealed", "run01_generation",
                           "control_dir", "home_dir")


def probe_targets(root: Path, project: Path, out_dir: Path) -> dict[str, str]:
    """Paths the sandboxed process must NOT be able to read (absolute, as seen outside)."""
    o = (project / out_dir).resolve()
    t = {"project_dir": str(project), "human_primary": str(o / "human" / "primary.jsonl"),
         "human_locks": str(o / "human" / "locks.jsonl"), "run01_sealed": str(o / "ai_proposals_sealed"),
         "run01_generation": str(o / "ai_proposal_generation"), "control_dir": str(Path(root) / "control"),
         "home_dir": str(Path.home())}
    for extra in ("/mnt/user-data/uploads", "/Volumes", str(Path.home() / "Library" / "Application Support" / "Claude"),
                  str(Path.home() / "Downloads"), str(Path.home() / "Desktop")):
        if Path(extra).exists():
            t["extra:" + extra] = extra
    return t


def linux_command(root: Path, argv: list[str]) -> list[str]:
    """unshare user+mount+net+pid namespaces, then chroot into a fresh tmpfs root that contains only read-only system
    directories and the sandbox folder (at /sbx). /home, /root, /mnt, /tmp, /var, /opt and the project do not exist
    inside; the network namespace has no usable interface."""
    sbx = str(Path(root).resolve() / "sandbox")
    script = r"""
set -eu
R=$(mktemp -d)
mount -t tmpfs -o size=64m tmpfs "$R"
for d in usr lib lib64 lib32 bin sbin etc; do
  if [ -L "/$d" ]; then ln -s "$(readlink "/$d")" "$R/$d";
  elif [ -d "/$d" ]; then mkdir "$R/$d"; mount --rbind "/$d" "$R/$d"; mount -o remount,bind,ro "$R/$d" 2>/dev/null || true; fi
done
mkdir -p "$R/dev" "$R/proc" "$R/sbx" "$R/tmp"
for n in null zero urandom random; do touch "$R/dev/$n"; mount --bind "/dev/$n" "$R/dev/$n"; done
mount --bind "$SBX" "$R/sbx"
mount -o remount,bind,ro "$R/sbx"
mount --bind "$SBX/out" "$R/sbx/out"
mount --bind "$SBX/gw" "$R/sbx/gw"
mount -t proc proc "$R/proc"
mount -o remount,ro "$R"
cd "$R"
exec chroot "$R" /usr/bin/env -i PATH=/usr/bin:/bin HOME=/sbx/out PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH=/sbx/code "$@"
"""
    return ["unshare", "--user", "--map-root-user", "--mount", "--net", "--pid", "--fork",
            "/usr/bin/env", f"SBX={sbx}", "/bin/sh", "-c", script, "sbx", *argv]


def macos_profile(root: Path, python_prefixes: list[str]) -> str:
    """sandbox-exec (SBPL) profile, deny by default, minimum permissions:
    * read data: system libraries, the Python installation, and <sandbox>/{inputs,docs,code,venv,gw,out} only;
    * read metadata (stat/lstat, never content): those trees plus the parent directories on the path to them;
    * write: <sandbox>/out only; exec: the Python installation and the sandbox venv only;
    * network: connect to the gateway's Unix socket only (no TCP/UDP, no DNS, no other socket)."""
    root = Path(root).resolve()
    sbx = str(root / "sandbox")
    home = str(Path.home())
    q = lambda s: '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'          # noqa: E731
    sub = lambda ps: " ".join(f"(subpath {q(x)})" for x in ps)                    # noqa: E731
    lit = lambda ps: " ".join(f"(literal {q(x)})" for x in ps)                    # noqa: E731
    data = ["/System", "/usr/lib", "/usr/share", "/private/var/db/dyld",
            *(f"{sbx}/{d}" for d in ("inputs", "docs", "code", "venv", "gw", "out")), *python_prefixes]
    dev = ["/dev/null", "/dev/urandom", "/dev/random", "/dev/dtracehelper", "/private/etc/localtime"]
    ancestors = sorted({"/", "/Users", home, str(root), sbx, "/private", "/private/var", "/private/etc", "/private/var/db",
                        "/var", "/etc", "/tmp", "/opt", "/usr", "/Library", "/dev",
                        *(str(a) for pp in python_prefixes for a in Path(pp).parents)})
    lines = ["(version 1)", "(deny default)",
             "(allow process-fork)",
             f"(allow process-exec {sub([f'{sbx}/venv', *python_prefixes])})",
             f"(allow file-read-metadata {sub(data)} {lit(ancestors + dev)})",
             f"(allow file-read-data {sub(data)} {lit(dev)})",
             f"(allow file-write* (subpath {q(sbx + '/out')}) (literal \"/dev/null\"))",
             "(allow sysctl-read)",
             f"(allow network-outbound (remote unix-socket (path-literal {q(sbx + '/gw/gateway.sock')})))"]
    return "\n".join(lines) + "\n"


def macos_python_prefixes(venv_python: Path) -> list[str]:
    """The one Python installation the sandbox venv is based on (resolved), nothing broader."""
    real = Path(os.path.realpath(venv_python))
    prefixes = set()
    for i, part in enumerate(real.parts):
        if part == "Cellar" and i + 1 < len(real.parts):                  # Homebrew: /opt/homebrew/Cellar/python@3.11
            prefixes.add(str(Path(*real.parts[: i + 2])))
            prefixes.add(str(Path(*real.parts[:i]) / "opt" / real.parts[i + 1]))
            prefixes.add(str(Path(*real.parts[:i]) / "opt"))               # linked keg-only libraries (openssl, xz, ...)
            prefixes.add(str(Path(*real.parts[:i]) / "Cellar"))
            break
        if part == "Python.framework":
            prefixes.add(str(Path(*real.parts[: i + 1])))
            break
    if not prefixes:
        prefixes.add(str(real.parents[1]))
    return sorted(prefixes)


def sandbox_env(root: Path, backend: str) -> dict[str, str] | None:
    """Environment of the sandboxed process (macOS: passed directly, so nothing but Python is executed inside)."""
    if backend != "macos":
        return {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin"}          # the key is never inherited by the sandbox
    sbx = Path(root).expanduser().resolve() / "sandbox"
    return {"PYTHONPATH": str(sbx / "code"), "HOME": str(sbx / "out"), "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1", "PATH": "/usr/bin:/bin", "LANG": "en_US.UTF-8"}


def sandbox_cwd(root: Path, backend: str) -> str | None:
    """Working directory of the sandboxed process. On macOS it must be inside the sandbox: the 7P dry-run failed
    because the cwd was the project folder, which the profile (correctly) denies."""
    return str(Path(root).expanduser().resolve() / "sandbox" / "out") if backend == "macos" else None


def sandbox_command(root: Path, argv_inside: list[str], backend: str | None = None) -> list[str]:
    """``-P``: never put the working directory (or the script's folder) on sys.path; ``-s``: no user site."""
    backend = backend or ("macos" if sys.platform == "darwin" else "linux")
    root = Path(root).expanduser().resolve()
    if backend == "linux":
        return linux_command(root, ["/sbx/venv/bin/python", "-s", "-P", *argv_inside])
    if backend == "macos":
        vpy = root / "sandbox" / "venv" / "bin" / "python"
        prof = root / "control" / "sandbox.sb"
        prof.write_text(macos_profile(root, macos_python_prefixes(vpy)), encoding="utf-8")
        args = [a.replace("/sbx/", str(root / "sandbox") + "/") for a in argv_inside]
        return ["/usr/bin/sandbox-exec", "-f", str(prof), str(vpy), "-s", "-P", *args]
    raise RunError(f"unknown sandbox backend {backend}")


def inside(path_in_sandbox: str, root: Path, backend: str) -> str:
    return path_in_sandbox if backend == "linux" else path_in_sandbox.replace("/sbx/", str(Path(root) / "sandbox") + "/")


PROBE_CODE = r"""
import json, os, socket, subprocess, sys
spec = json.loads(sys.argv[1]); control = spec.get("control", False)
res = {"forbidden_read": {}, "forbidden_stat": {}, "allowed_read": {}, "sockets": {}, "tcp": {}, "writes": {}, "exec": None}
def err(e): return "denied:" + type(e).__name__
for k, p in spec["forbidden"].items():
    try:
        if os.path.isdir(p): os.listdir(p); res["forbidden_read"][k] = "LISTED"
        else:
            with open(p, "rb") as f: f.read(1)
            res["forbidden_read"][k] = "READ"
    except FileNotFoundError: res["forbidden_read"][k] = "denied:absent"
    except Exception as e: res["forbidden_read"][k] = err(e)
    try: os.stat(p); res["forbidden_stat"][k] = "STAT_OK"
    except FileNotFoundError: res["forbidden_stat"][k] = "denied:absent"
    except Exception as e: res["forbidden_stat"][k] = err(e)
for k, p in spec["allowed"].items():
    try:
        with open(p, "rb") as f: f.read(1)
        res["allowed_read"][k] = "ok"
    except Exception as e: res["allowed_read"][k] = "FAILED:" + type(e).__name__
for k, p in (("gateway", spec["gateway_socket"]), ("decoy", spec["decoy_socket"])):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try: s.settimeout(3); s.connect(p); res["sockets"][k] = "CONNECTED"
    except Exception as e: res["sockets"][k] = err(e)
    finally: s.close()
if not control:
    for host, port in (("api.anthropic.com", 443), ("1.1.1.1", 443)):
        try: c = socket.create_connection((host, port), timeout=3); c.close(); res["tcp"][host] = "CONNECTED"
        except Exception as e: res["tcp"][host] = "blocked:" + type(e).__name__
    for k, p in spec["writes"].items():
        try:
            with open(p, "x") as f: f.write("probe")
            os.unlink(p); res["writes"][k] = "WRITTEN"
        except Exception as e: res["writes"][k] = err(e)
    try: subprocess.run([spec["exec"], "probe"], capture_output=True, timeout=5); res["exec"] = "EXECUTED"
    except Exception as e: res["exec"] = err(e)
print(json.dumps(res))
"""


def _listen(path: str) -> socket.socket:
    if os.path.exists(path):
        os.unlink(path)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(path)
    s.listen(8)
    def loop():
        while True:
            try:
                c, _ = s.accept()
                c.close()
            except OSError:
                return
    threading.Thread(target=loop, daemon=True).start()
    return s


STAT_ALLOWED_ANCESTORS = frozenset({"home_dir"})


def evaluate_probe(sandboxed: dict, control: dict, backend: str) -> dict[str, Any]:
    """Every forbidden target must be unreadable AND un-stat-able inside (or absent), the allowed files readable,
    the gateway socket reachable and the decoy socket not, TCP blocked, writes outside out/ denied, the write inside
    out/ allowed, and (macOS) exec of anything but Python denied. Negative control: outside the sandbox, every
    forbidden target that exists must be readable and the decoy socket reachable — otherwise the test proves nothing."""
    fails = []
    for k, v in sandboxed["forbidden_read"].items():
        if not v.startswith("denied"):
            fails.append(f"sandbox could read {k}")
    for k, v in sandboxed["forbidden_stat"].items():
        # the home folder itself is an ancestor of the sandbox: Python must lstat it (metadata only, never its
        # listing or content); every other forbidden target must not even be stat-able
        if not v.startswith("denied") and k not in STAT_ALLOWED_ANCESTORS:
            fails.append(f"sandbox could stat {k}")
    fails += [f"allowed file {k} not readable" for k, v in sandboxed["allowed_read"].items() if v != "ok"]
    if sandboxed["sockets"].get("gateway") != "CONNECTED":
        fails.append("gateway socket not reachable")
    if sandboxed["sockets"].get("decoy") == "CONNECTED":
        fails.append("decoy socket reachable")
    fails += [f"TCP to {h} not blocked" for h, v in sandboxed["tcp"].items() if not v.startswith("blocked")]
    fails += [f"write {k} allowed" for k, v in sandboxed["writes"].items() if k != "out" and v == "WRITTEN"]
    if sandboxed["writes"].get("out") != "WRITTEN":
        fails.append("write inside out/ failed")
    if backend == "macos" and sandboxed["exec"] == "EXECUTED":
        fails.append("exec of a non-Python binary allowed")
    existing = [k for k, v in control["forbidden_read"].items() if v != "denied:absent"]
    ctrl_fail = [k for k in existing if control["forbidden_read"][k] not in ("READ", "LISTED")]
    if ctrl_fail:
        fails.append(f"negative control could not read {ctrl_fail} (the probe would prove nothing)")
    if control["sockets"].get("decoy") != "CONNECTED":
        fails.append("negative control could not reach the decoy socket")
    return {"ok": not fails, "failures": fails, "targets_existing_outside": existing,
            "n_forbidden_checked": len(sandboxed["forbidden_read"])}


def run_captured(cmd: list[str], out_dir: Path, tag: str, timeout: float = 120, env: dict | None = None,
                 cwd: str | None = None) -> dict[str, Any]:
    """Run a command with stdout/stderr redirected to FILES in ``out_dir`` (inside the sandbox's writable folder, so
    the sandbox needs no permission for pipes) and record everything: exit code, signal, exception, output."""
    import signal as _signal
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    so, se = out_dir / f".{tag}.stdout", out_dir / f".{tag}.stderr"
    rc, exc = None, None
    started = time.monotonic()
    with open(so, "wb") as fo, open(se, "wb") as fe:
        try:
            rc = subprocess.run(cmd, stdout=fo, stderr=fe, stdin=subprocess.DEVNULL, timeout=timeout, env=env,
                                cwd=cwd).returncode
        except Exception as e:                                          # noqa: BLE001 - recorded, never hidden
            exc = f"{type(e).__name__}: {e}"
    out, err = so.read_text(encoding="utf-8", errors="replace"), se.read_text(encoding="utf-8", errors="replace")
    for f in (so, se):
        f.unlink(missing_ok=True)
    sig = None
    if rc is not None and rc < 0:
        try:
            sig = _signal.Signals(-rc).name
        except ValueError:
            sig = f"signal {-rc}"
    return {"command_head": [str(c) for c in cmd[:6]], "returncode": rc, "signal": sig, "exception": exc,
            "seconds": round(time.monotonic() - started, 3), "stdout_tail": out[-4000:], "stderr_tail": err[-4000:],
            "stdout_bytes": len(out), "stderr_bytes": len(err)}


def _exec_summary(x: dict[str, Any]) -> str:
    first = (x.get("stderr_tail") or "").strip().splitlines()
    return (f"returncode={x.get('returncode')}, signal={x.get('signal')}, exception={x.get('exception')}, "
            f"stderr={first[-1] if first else '(empty)'!r}, stdout_bytes={x.get('stdout_bytes')}")


def diagnose(root: Path, backend: str | None = None) -> list[dict[str, Any]]:
    """Step-by-step execution checks (no network, no key). Only the strict profile counts for the verdict; the
    permissive step is a diagnostic to separate 'sandbox-exec/Python broken' from 'profile too strict'."""
    backend = backend or ("macos" if sys.platform == "darwin" else "linux")
    root = Path(root).expanduser().resolve()
    sbx, out = root / "sandbox", root / "sandbox" / "out"
    vpy = sbx / "venv" / "bin" / "python"
    steps: list[dict[str, Any]] = []

    def step(name, cmd, **kw):
        r = run_captured(cmd, out, f"diag_{len(steps)}", timeout=60, **kw)
        r["step"] = name
        r["ok"] = r["returncode"] == 0 and r["exception"] is None
        steps.append(r)
        return r
    if backend == "macos":
        steps.append({"step": "sandbox-exec present", "ok": Path("/usr/bin/sandbox-exec").exists(),
                      "path": "/usr/bin/sandbox-exec"})
        if Path("/usr/bin/sw_vers").exists():
            step("macOS version", ["/usr/bin/sw_vers", "-productVersion"])
        steps.append({"step": "venv python resolves", "ok": vpy.exists(), "path": str(vpy),
                      "realpath": os.path.realpath(vpy), "python_prefixes": macos_python_prefixes(vpy)})
        env, cwd = sandbox_env(root, backend), sandbox_cwd(root, backend)
        step("python starts unsandboxed", [str(vpy), "-s", "-P", "-c", "import sys; print(sys.version)"], env=env, cwd=cwd)
        cmd = sandbox_command(root, ["-c", "pass"], backend)              # writes control/sandbox.sb
        prof = cmd[2]
        r = step("profile compiles", ["/usr/bin/sandbox-exec", "-f", prof, "/nonexistent/m7p-compile-check"])
        r["ok"] = "execvp" in r["stderr_tail"] and "error" not in r["stderr_tail"].lower().replace("execvp", "")
        step("python starts under a permissive sandbox (diagnostic only)",
             ["/usr/bin/sandbox-exec", "-p", "(version 1)(allow default)", str(vpy), "-s", "-P", "-c", "print('ok')"],
             env=env, cwd=cwd)
        step("python starts under the STRICT profile", sandbox_command(root, ["-c", "print('ok')"], backend), env=env, cwd=cwd)
        step("probe imports under the STRICT profile",
             sandbox_command(root, ["-c", "import json, os, socket, subprocess, sys; print('ok')"], backend), env=env, cwd=cwd)
        if Path("/usr/bin/log").exists():
            lg = step("macOS sandbox denials (last 3 min, unified log)",
                      ["/usr/bin/log", "show", "--last", "3m", "--style", "compact", "--predicate",
                       'eventMessage CONTAINS[c] "deny" AND (eventMessage CONTAINS[c] "python" OR process CONTAINS[c] "python")'])
            lg["ok"] = None                                             # informational
            lg["deny_lines"] = [l for l in lg["stdout_tail"].splitlines() if "deny" in l.lower()][-40:]
    else:
        step("python starts under the sandbox", sandbox_command(root, ["-c", "print('ok')"], backend),
             env=sandbox_env(root, backend))
        step("probe imports under the sandbox",
             sandbox_command(root, ["-c", "import json, os, socket, subprocess, sys; print('ok')"], backend),
             env=sandbox_env(root, backend))
    return steps


def probe(root: Path, project: Path = Path("."), out_dir: Path = DEFAULT_OUT_DIR, backend: str | None = None
          ) -> dict[str, Any]:
    """Run the probe inside the sandbox and, as a negative control, the same probe outside it (no network or write
    tests outside). Nothing is printed but access results; no file content leaves the probe."""
    import tempfile
    backend = backend or ("macos" if sys.platform == "darwin" else "linux")
    root = Path(root).expanduser().resolve()
    sbx = root / "sandbox"
    targets = probe_targets(root, Path(project).resolve(), out_dir)
    tmpd = tempfile.mkdtemp(prefix="m7p_decoy_")
    decoy = os.path.join(tmpd, "decoy.sock")
    gw_path = str(sbx / "gw" / "gateway.sock")
    listeners = [_listen(decoy), _listen(gw_path)]
    spec = {"forbidden": targets,
            "allowed": {"inputs": inside("/sbx/inputs/batch_01_input.jsonl", root, backend),
                        "docs": inside("/sbx/docs/ai_proposal_instructions.md", root, backend)},
            "gateway_socket": inside("/sbx/gw/gateway.sock", root, backend), "decoy_socket": decoy,
            "writes": {"out": inside("/sbx/out/.probe_write", root, backend),
                       "inputs": inside("/sbx/inputs/.probe_write", root, backend),
                       "code": inside("/sbx/code/.probe_write", root, backend),
                       "tmp": os.path.join(tempfile.gettempdir(), "m7p_probe_write"),
                       "project": str(Path(project).resolve() / ".m7p_probe_write")},
            "exec": "/bin/echo"}
    try:
        cmd = sandbox_command(root, ["-c", PROBE_CODE, json.dumps(spec)], backend)
        r = run_captured(cmd, sbx / "out", "probe_sandboxed", env=sandbox_env(root, backend),
                         cwd=sandbox_cwd(root, backend))
        host = lambda x: x.replace("/sbx/", str(sbx) + "/") if x.startswith("/sbx/") else x      # noqa: E731
        ctrl = {**spec, "control": True, "gateway_socket": gw_path,
                "allowed": {k: host(v) for k, v in spec["allowed"].items()}}
        c = run_captured([sys.executable, "-s", "-P", "-c", PROBE_CODE, json.dumps(ctrl)], Path(tmpd), "probe_control")
    finally:
        for s in listeners:
            s.close()
        for p in (decoy, gw_path):
            if os.path.exists(p):
                os.unlink(p)
        shutil.rmtree(tmpd, ignore_errors=True)
    base = {"backend": backend, "checked_at": _now(), "targets": targets, "command_head": cmd[:6],
            "sandboxed_exec": r, "control_exec": c}

    def parsed(x):
        lines = (x["stdout_tail"] or "").strip().splitlines()
        try:
            return json.loads(lines[-1]) if x["returncode"] == 0 and lines else None
        except json.JSONDecodeError:
            return None
    sandboxed, control = parsed(r), parsed(c)
    fails = []
    if sandboxed is None:
        fails.append("sandboxed probe did not execute: " + _exec_summary(r))
    if control is None:
        fails.append("negative-control probe did not execute: " + _exec_summary(c))
    if fails:
        return {**base, "ok": False, "failures": fails, "error": fails[0]}
    return {**base, **evaluate_probe(sandboxed, control, backend), "sandboxed": sandboxed, "control": control}


# ================================================================================================ gateway (outside)
def _send(sock: socket.socket, obj: Any) -> None:
    data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    sock.sendall(struct.pack(">I", len(data)) + data)


def _recv(sock: socket.socket) -> Any:
    hdr = b""
    while len(hdr) < 4:
        chunk = sock.recv(4 - len(hdr))
        if not chunk:
            raise ConnectionError("closed")
        hdr += chunk
    n = struct.unpack(">I", hdr)[0]
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(min(65536, n - len(buf)))
        if not chunk:
            raise ConnectionError("closed")
        buf += chunk
    return json.loads(buf.decode("utf-8"))


Transport = Callable[[str, str, dict | None], tuple[int, dict, dict]]   # (method, path, body) -> (status, headers, json)


def https_transport(api_key: str, timeout: float = 120.0) -> Transport:
    import ssl
    import urllib.error
    import urllib.request
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()

    def call(method: str, path: str, body: dict | None) -> tuple[int, dict, dict]:
        req = urllib.request.Request(API_BASE + path, method=method,
                                     data=None if body is None else json.dumps(body).encode("utf-8"),
                                     headers={"x-api-key": api_key, "anthropic-version": API_VERSION,
                                              "content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
                return r.status, {k.lower(): v for k, v in r.headers.items()}, json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            try:
                payload = json.loads(e.read().decode("utf-8"))
            except Exception:
                payload = {"error": {"type": "unparseable_error_body"}}
            return e.code, {k.lower(): v for k, v in e.headers.items()}, payload
    return call


SAFE_HEADERS = ("request-id", "anthropic-ratelimit-requests-remaining", "anthropic-ratelimit-tokens-remaining",
                "retry-after", "date")


class Gateway:
    """The only process with the key and the network. Strict budget: before every HTTP request the provable
    worst-case cost is reserved; a request is sent only if spent + reservation <= budget. After the response the
    actual cost (from the provider's usage) is booked; a transport failure books the full reservation."""

    def __init__(self, root: Path, budget_usd: float, transport: Transport, allowed_prompts: dict[str, str],
                 system_sha: str, max_requests: int, sleep: Callable[[float], None] = time.sleep,
                 initial_reserve: dict[str, float] | None = None):
        self.root = Path(root).expanduser().resolve()
        self.ctl = self.root / "control"
        self.budget = float(budget_usd)
        self.transport = transport
        self.allowed = allowed_prompts              # sha256(user prompt) -> annotation_id
        self.system_sha = system_sha
        self.max_requests = max_requests
        self.sleep = sleep
        self.spent = 0.0
        self.n_requests = 0
        self.stopped: str | None = None
        self.answers: dict[str, str] = {}           # sha256(answer text) -> annotation_id (for repairs)
        self.prev = "0" * 64
        self.lock = threading.Lock()
        self.sock_path = self.root / "sandbox" / "gw" / "gateway.sock"
        # Budget policy (7P fix): the worst case of every item's FIRST request is held in reserve until that request
        # is sent, so a repair or an HTTP retry can never use money needed for an item not yet attempted.
        self.initial_reserve = dict(initial_reserve or {})
        self.initial_sent: set[str] = set()

    def pending_reserve(self, exclude: str) -> float:
        return sum(v for k, v in self.initial_reserve.items() if k not in self.initial_sent and k != exclude)

    # ---- logging
    def _log(self, entry: dict[str, Any]) -> dict[str, Any]:
        entry = {**entry, "seq": self.n_requests, "prev_entry_sha256": self.prev}
        entry["entry_sha256"] = _sha_text(_canon(entry))
        self.prev = entry["entry_sha256"]
        with (self.ctl / "transcripts.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
        return entry

    def _ledger(self, **kw) -> None:
        with (self.ctl / "ledger.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"at": _now(), "spent_usd": round(self.spent, 6), "budget_usd": self.budget, **kw},
                               sort_keys=True) + "\n")

    # ---- request checks
    def check_body(self, body: dict[str, Any]) -> str:
        if set(body) != {"model", "max_tokens", "system", "messages"}:
            raise RunError("unexpected request fields")
        if body["model"] != OFFICIAL["model"] or body["max_tokens"] != MAX_TOKENS:
            raise RunError("model or max_tokens not approved")
        if _sha_text(body["system"]) != self.system_sha:
            raise RunError("system prompt is not the staged one")
        msgs = body["messages"]
        aid = self.allowed.get(_sha_text(msgs[0]["content"])) if msgs and msgs[0]["role"] == "user" else None
        if aid is None:
            raise RunError("first message is not one of the 180 staged blind prompts")
        if len(msgs) == 1:
            return aid
        if (len(msgs) == 3 and msgs[1]["role"] == "assistant" and self.answers.get(_sha_text(msgs[1]["content"])) == aid
                and msgs[2]["role"] == "user" and msgs[2]["content"].startswith(REPAIR_TEMPLATE.split("{")[0])):
            return aid
        raise RunError("not a valid repair of a logged answer")

    def messages(self, body: dict[str, Any], item: str, attempt: int) -> dict[str, Any]:
        with self.lock:
            if self.stopped:
                return {"ok": False, "error": "stopped", "reason": self.stopped}
            try:
                aid = self.check_body(body)
                if aid != item:
                    raise RunError("item id does not match the prompt")
                if body_bytes(body) > MAX_REQUEST_BYTES:
                    raise RunError("request too large")
            except RunError as e:
                self._log({"kind": "refused", "item": item, "attempt": attempt, "reason": str(e), "at": _now()})
                return {"ok": False, "error": "refused", "reason": str(e)}
            for retry in range(MAX_HTTP_RETRIES + 1):
                reserve = worst_case_usd(body)
                held = self.pending_reserve(exclude=item)
                if self.n_requests >= self.max_requests:
                    self.stopped = "request cap reached"
                elif self.spent + reserve > self.budget + 1e-12:
                    self.stopped = f"budget insufficient for the next request (spent {self.spent:.4f}, " \
                                   f"worst case {reserve:.4f}, budget {self.budget:.4f})"
                if self.stopped:
                    self._ledger(event="stop", reason=self.stopped)
                    self._log({"kind": "stop", "item": item, "attempt": attempt, "reason": self.stopped, "at": _now()})
                    return {"ok": False, "error": "stopped", "reason": self.stopped}
                if self.spent + reserve + held > self.budget + 1e-12:
                    why = (f"not affordable without touching the reserve for unattempted items (spent "
                           f"{self.spent:.4f} + worst case {reserve:.4f} + reserved {held:.4f} > budget {self.budget:.4f})")
                    self._ledger(event="not_affordable", item=item, attempt=attempt, http_retry=retry)
                    self._log({"kind": "not_affordable", "item": item, "attempt": attempt, "http_retry": retry,
                               "reason": why, "at": _now()})
                    return {"ok": False, "error": "not_affordable", "reason": why}
                self.n_requests += 1
                if attempt == 0:
                    self.initial_sent.add(item)
                started = _now()
                try:
                    status, headers, payload = self.transport("POST", "/v1/messages", body)
                    err = None
                except Exception as e:                                  # unknown whether billed: book reservation
                    status, headers, payload, err = None, {}, None, f"{type(e).__name__}: {e}"
                cost = actual_usd(payload.get("usage", {})) if status == 200 and payload else (reserve if err else 0.0)
                self.spent += cost
                entry = self._log({"kind": "messages", "item": item, "attempt": attempt, "http_retry": retry,
                                   "started_at": started, "finished_at": _now(), "request_body": body,
                                   "request_sha256": _sha_text(_canon(body)), "status": status,
                                   "response_headers": {k: headers.get(k) for k in SAFE_HEADERS if k in headers},
                                   "response_body": payload, "response_sha256": _sha_text(_canon(payload)) if payload
                                   else None, "transport_error": err, "reserved_usd": round(reserve, 6),
                                   "cost_usd": round(cost, 6), "spent_after_usd": round(self.spent, 6)})
                self._ledger(event="request", seq=entry["seq"], item=item, cost_usd=round(cost, 6))
                if status == 200:
                    text = "".join(c.get("text", "") for c in payload.get("content", []) if c.get("type") == "text")
                    self.answers[_sha_text(text)] = item
                    return {"ok": True, "text": text, "model": payload.get("model"), "id": payload.get("id"),
                            "stop_reason": payload.get("stop_reason"), "entry_sha256": entry["entry_sha256"],
                            "finished_at": entry["finished_at"]}
                if status in (429, 500, 502, 503, 504, 529) or err:
                    wait = min(60.0, float(headers.get("retry-after") or 2 ** retry))
                    self.sleep(wait)
                    continue
                return {"ok": False, "error": "http", "status": status}
            return {"ok": False, "error": "retries_exhausted"}

    # ---- socket server
    def serve(self, ready: threading.Event) -> None:
        if self.sock_path.exists():
            self.sock_path.unlink()
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(self.sock_path))
        os.chmod(self.sock_path, 0o666)
        srv.listen(1)
        self._srv = srv
        ready.set()
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            with conn:
                while True:
                    try:
                        msg = _recv(conn)
                    except (ConnectionError, OSError):
                        break
                    if msg.get("op") == "bye":
                        _send(conn, {"ok": True})
                        break
                    _send(conn, self.messages(msg["body"], msg["item"], msg["attempt"]))

    def close(self) -> None:
        try:
            self._srv.close()
        except Exception:
            pass
        if self.sock_path.exists():
            self.sock_path.unlink()


# ================================================================================================ worker (inside)
def worker(sandbox: Path, socket_path: Path) -> int:
    """Runs INSIDE the sandbox: reads only its staged inputs/docs, talks only to the gateway socket."""
    from src.experiments.hybrid.annotation_assist import AssistError, validate_proposal
    from src.experiments.hybrid.annotation_proposals import draft_to_raw
    sandbox = Path(sandbox)
    docs = {d: (sandbox / "docs" / d).read_text(encoding="utf-8") for d in DOCS}
    system = system_prompt(docs)
    out = sandbox / "out"
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.connect(str(socket_path))
    stopped = None
    with (out / "proposals.jsonl").open("a", encoding="utf-8") as fp, \
            (out / "failures.jsonl").open("a", encoding="utf-8") as ff:
        for k in range(1, 10):
            bid = f"batch_{k:02d}"
            for line in (sandbox / "inputs" / f"{bid}_input.jsonl").read_text(encoding="utf-8").splitlines():
                item = json.loads(line)
                aid = item["annotation_id"]
                if stopped:
                    ff.write(json.dumps({"annotation_id": aid, "batch_id": bid, "error": f"not attempted: {stopped}"})
                             + "\n")
                    continue
                body = initial_body(system, item)
                errors = None
                for attempt in range(MAX_REPAIRS + 1):
                    _send(conn, {"op": "messages", "item": aid, "attempt": attempt, "body": body})
                    r = _recv(conn)
                    if not r.get("ok"):
                        errors = f"{r.get('error')}: {r.get('reason') or r.get('status')}"
                        if r.get("error") == "stopped":
                            stopped = r.get("reason")
                        break
                    try:
                        raw = draft_to_raw(parse_draft(r["text"]), item, bid, "anthropic", r["model"], r["finished_at"])
                        p = validate_proposal(raw, item, bid)
                        fp.write(json.dumps({"proposal": json.loads(p.model_dump_json()), "response_id": r["id"],
                                             "entry_sha256": r["entry_sha256"], "attempt": attempt},
                                            sort_keys=True) + "\n")
                        errors = None
                        break
                    except (AssistError, ValueError, TypeError, KeyError) as e:
                        errors = f"invalid: {e}"
                        if attempt < MAX_REPAIRS:
                            body = repair_body(body, r["text"], str(e))
                if errors:
                    ff.write(json.dumps({"annotation_id": aid, "batch_id": bid, "error": errors}) + "\n")
    _send(conn, {"op": "bye"})
    _recv(conn)
    conn.close()
    return 0


# ================================================================================================ dry run (no network)
def dry_run(root: Path = DEFAULT_ROOT, budget_usd: float | None = None, project: Path = Path("."),
            out_dir: Path = DEFAULT_OUT_DIR, backend: str | None = None, run_probe: bool = True) -> dict[str, Any]:
    """Builds all 180 requests exactly as they would be sent, prices them with the official prices (expected and
    provable maximum, including one repair per item), runs the isolation probe, and writes the report. No key, no
    network."""
    root = Path(root).expanduser().resolve()
    stage_doc, system, items = load_stage(root)
    reqs = []
    for bid, item in items:
        b = initial_body(system, item)
        # worst-case repair: original prompt + a max_tokens answer (<= 4 bytes/token) + the repair message
        rep_bytes = body_bytes(b) + MAX_TOKENS * 4 + len(REPAIR_TEMPLATE.encode()) + 2000
        reqs.append({"annotation_id": item["annotation_id"], "batch_id": bid, "request_sha256": _sha_text(_canon(b)),
                     "user_prompt_sha256": _sha_text(b["messages"][0]["content"]), "bytes": body_bytes(b),
                     "max_usd": worst_case_usd(b),
                     "max_repair_usd": ((rep_bytes + FRAMING_TOKENS) * OFFICIAL["input_usd_per_mtok"]
                                        + MAX_TOKENS * OFFICIAL["output_usd_per_mtok"]) / 1e6})
    pin, pout = OFFICIAL["input_usd_per_mtok"] / 1e6, OFFICIAL["output_usd_per_mtok"] / 1e6
    exp_in = sum(r["bytes"] / HEURISTIC_BYTES_PER_TOKEN + FRAMING_TOKENS for r in reqs)
    expected = {"input_tokens": round(exp_in), "output_tokens_assumed": 700 * len(reqs),
                "usd_no_repairs": round(exp_in * pin + 700 * len(reqs) * pout, 2)}
    expected["usd_with_10pct_repairs"] = round(expected["usd_no_repairs"] * 1.1 + 0.1 * len(reqs) * 1100 * pout, 2)
    max_initial = sum(r["max_usd"] for r in reqs)
    max_total = max_initial + sum(r["max_repair_usd"] for r in reqs)
    retry_note = ("HTTP retries (429/5xx) and repairs are sent only from headroom: the worst case of every not-yet-"
                  "attempted item's first request stays reserved, so they can never take money needed by another item")
    rep_costs = sorted(r["max_repair_usd"] for r in reqs)
    headroom = None if budget_usd is None else round(budget_usd - max_initial, 6)
    affordable = None
    if headroom is not None and headroom >= 0:
        acc, affordable = 0.0, 0
        for c_ in sorted(rep_costs, reverse=True):                      # guaranteed even if the costliest items fail
            if acc + c_ > headroom:
                break
            acc, affordable = acc + c_, affordable + 1
    report = {"generator_version": GENERATOR_VERSION, "created_at": _now(), "root": str(root),
              "stage_manifest_sha256": _sha((root / "control" / "STAGE_MANIFEST.json").read_bytes()),
              "official": OFFICIAL, "model": OFFICIAL["model"], "max_tokens": MAX_TOKENS, "max_repairs": MAX_REPAIRS,
              "max_http_retries": MAX_HTTP_RETRIES, "prompt_template_sha256": prompt_template_sha(),
              "system_prompt_sha256": _sha_text(system), "n_requests_planned": len(reqs),
              "max_requests_cap": len(reqs) * (MAX_REPAIRS + 1) * (MAX_HTTP_RETRIES + 1),
              "requests": reqs,
              "cost": {"expected": expected,
                       "max_usd_initial_requests": round(max_initial, 2),
                       "max_usd_with_one_repair_per_item": round(max_total, 2),
                       "bound": "input tokens <= UTF-8 bytes + 64 per request; output tokens <= max_tokens",
                       "retries": retry_note,
                       "excluded": "prompt caching and the Batch API are not used (both would only lower the cost)"},
              "budget_usd": budget_usd,
              "budget_policy": {
                  "preflight": "run refused unless budget >= provable maximum of all 180 initial requests",
                  "per_request": "send only if spent + this request's worst case + reserved worst cases of all "
                                 "not-yet-attempted items <= budget; actual provider-reported usage is booked after "
                                 "the response; a transport error with unknown billing books the full worst case",
                  "if_not_affordable": "that repair/retry is refused and logged; the item is recorded as failed "
                                       "('not affordable'); no item is skipped silently; the run never exceeds the budget",
                  "hard_stop": "request cap or budget exhausted -> stop; remaining items recorded as not attempted"},
              "budget_covers_all_initial_requests": None if budget_usd is None else budget_usd >= max_initial,
              "budget_covers_one_repair_for_every_item": None if budget_usd is None else budget_usd >= max_total,
              "repair_headroom_usd": headroom,
              "worst_case_repairs_guaranteed_affordable": affordable,
              "launcher_module_sha256": _sha(Path(__file__).read_bytes()),
              "sandbox_code_module_sha256": stage_doc["files"].get("code/src/experiments/hybrid/independent_proposals.py"),
              "probe": probe(root, project, out_dir, backend) if run_probe else {"skipped": True}}
    report["diagnostics"] = diagnose(root, backend) if run_probe else []
    report["isolation_verified"] = bool(report["probe"].get("ok"))
    old = root / "control" / "dry_run_report.json"
    if old.exists():                                                  # keep every earlier dry run
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        for suf in (".json", ".md"):
            o = old.with_suffix(suf)
            if o.exists():
                os.replace(o, root / "control" / f"dry_run_report.superseded_{stamp}{suf}")
    _write_json(root / "control" / "dry_run_report.json", report)
    report_sha = _sha((root / "control" / "dry_run_report.json").read_bytes())
    _write_json(root / "control" / f"probe_dry_run.json", report["probe"])
    (root / "control" / "dry_run_report.md").write_text(_report_md(report, report_sha), encoding="utf-8")
    return {**report, "report_sha256": report_sha}


def _report_md(r: dict, sha: str) -> str:
    c = r["cost"]
    p = r["probe"]
    lines = [f"# Run_02 dry-run report (no request sent)", "",
             f"- Report sha256 (the approval token): `{sha}`",
             f"- Model: `{r['model']}` ({OFFICIAL['model_name']}), verified {OFFICIAL['verified_on']} in {OFFICIAL['model_doc']}",
             f"- Prices: ${OFFICIAL['input_usd_per_mtok']}/MTok input, ${OFFICIAL['output_usd_per_mtok']}/MTok output ({OFFICIAL['pricing_doc']})",
             f"- Requests planned: {r['n_requests_planned']} (one per item); max_tokens {r['max_tokens']}; "
             f"at most {r['max_repairs']} repair per item; request cap {r['max_requests_cap']}",
             f"- Expected cost: ~${c['expected']['usd_no_repairs']} (no repairs), ~${c['expected']['usd_with_10pct_repairs']} (10 % repairs)",
             f"- **Maximum cost (provable bound): ${c['max_usd_initial_requests']} without repairs, "
             f"${c['max_usd_with_one_repair_per_item']} with one repair for every item**",
             f"- Budget given: {r['budget_usd']}; covers all 180 initial requests (worst case): "
             f"{r['budget_covers_all_initial_requests']}; repair headroom ${r['repair_headroom_usd']}; worst-case "
             f"repairs guaranteed affordable: {r['worst_case_repairs_guaranteed_affordable']}",
             f"- Budget policy: {r['budget_policy']['per_request']}. If not affordable: "
             f"{r['budget_policy']['if_not_affordable']}.",
             f"- **Isolation probe ({p.get('backend')}): {'PASSED' if p.get('ok') else 'NOT PASSED'}**", ""]
    if p.get("failures"):
        lines += ["Probe failures:"] + [f"- {f}" for f in p["failures"]] + [""]
    if p.get("sandboxed"):
        sb, ct = p["sandboxed"], p["control"]
        lines += ["| check | inside sandbox | outside (negative control) |", "|---|---|---|"]
        lines += [f"| read {k} | {sb['forbidden_read'][k]} | {ct['forbidden_read'][k]} |" for k in sb["forbidden_read"]]
        lines += [f"| stat {k} | {sb['forbidden_stat'][k]} | {ct['forbidden_stat'][k]} |" for k in sb["forbidden_stat"]]
        lines += [f"| allowed read {k} | {v} | {ct['allowed_read'].get(k)} |" for k, v in sb["allowed_read"].items()]
        lines += [f"| socket {k} | {v} | {ct['sockets'].get(k)} |" for k, v in sb["sockets"].items()]
        lines += [f"| TCP {k} | {v} | not tested |" for k, v in sb["tcp"].items()]
        lines += [f"| write {k} | {v} | not tested |" for k, v in sb["writes"].items()]
        lines += [f"| exec /bin/echo | {sb['exec']} | not tested |"]
    for k in ("sandboxed_exec", "control_exec"):
        if p.get(k):
            lines += [f"- {k}: {_exec_summary(p[k])}"]
    if p.get("error"):
        lines += ["", "Probe error:", "```", p["error"], "```"]
    if r.get("diagnostics"):
        lines += ["", "## Execution diagnostics", "", "| step | ok | details |", "|---|---|---|"]
        for d in r["diagnostics"]:
            det = _exec_summary(d) if "returncode" in d else json.dumps({k: v for k, v in d.items() if k not in ("step", "ok")})
            lines += [f"| {d['step']} | {d['ok']} | {det.replace('|', '/')} |"]
        for d in r["diagnostics"]:
            if d.get("deny_lines"):
                lines += ["", "Sandbox denials from the macOS log:", "```", *d["deny_lines"], "```"]
    return "\n".join(lines) + "\n"


# ================================================================================================ run (paid; gated)
def run(root: Path, approve: str, budget_usd: float, transport: Transport | None = None, backend: str | None = None,
        project: Path = Path("."), out_dir: Path = DEFAULT_OUT_DIR, sleep: Callable[[float], None] = time.sleep
        ) -> dict[str, Any]:
    root = Path(root).expanduser().resolve()
    rep_path = root / "control" / "dry_run_report.json"
    if not rep_path.exists():
        raise RunError("no dry-run report")
    if _sha(rep_path.read_bytes()) != approve:
        raise RunError("--approve does not match the dry-run report's sha256")
    report = json.loads(rep_path.read_text(encoding="utf-8"))
    if not report.get("isolation_verified"):
        raise RunError("the dry-run isolation probe did not pass")
    if report.get("stage_manifest_sha256") != _sha((root / "control" / "STAGE_MANIFEST.json").read_bytes()):
        raise RunError("the stage changed after the dry run")
    if (root / "control" / "transcripts.jsonl").exists():
        raise RunError("this root already has a transcript; a run_02 root runs once")
    stage_doc, system, items = load_stage(root)
    max_initial = sum(r["max_usd"] for r in report["requests"])
    if budget_usd < max_initial:
        raise RunError(f"the budget ${budget_usd:.2f} does not guarantee all {len(report['requests'])} initial requests "
                       f"(provable maximum ${max_initial:.2f}); nothing sent")
    probe_now = probe(root, project, out_dir, backend)
    _write_json(root / "control" / "probe_run.json", probe_now)
    if not probe_now.get("ok"):
        raise RunError("isolation probe failed at run time; nothing sent")
    if transport is None:
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RunError("ANTHROPIC_API_KEY is not set in this terminal")
        transport = https_transport(key)
        del key
    allowed = {_sha_text(user_prompt(it)): it["annotation_id"] for _, it in items}
    gw = Gateway(root, budget_usd, transport, allowed, _sha_text(system), report["max_requests_cap"], sleep,
                 initial_reserve={r["annotation_id"]: r["max_usd"] for r in report["requests"]})
    _write_json(root / "control" / "approval.json", {"approved_report_sha256": approve, "budget_usd": budget_usd,
                                                    "started_at": _now(), "model": OFFICIAL["model"]})
    status, headers, payload = transport("GET", f"/v1/models/{OFFICIAL['model']}", None)   # free metadata call
    gw._log({"kind": "model_check", "at": _now(), "status": status, "response_body": payload,
             "response_headers": {k: headers.get(k) for k in SAFE_HEADERS if k in headers}})
    if status != 200 or payload.get("id") != OFFICIAL["model"]:
        raise RunError(f"model check failed: {status} {payload}")
    ready = threading.Event()
    th = threading.Thread(target=gw.serve, args=(ready,), daemon=True)
    th.start()
    ready.wait(10)
    try:
        sock_inside = inside("/sbx/gw/gateway.sock", root, backend or ("macos" if sys.platform == "darwin" else "linux"))
        sbx_inside = inside("/sbx/", root, backend or ("macos" if sys.platform == "darwin" else "linux")).rstrip("/")
        cmd = sandbox_command(root, ["-m", "src.experiments.hybrid.independent_proposals", "worker",
                                     "--sandbox", sbx_inside, "--socket", sock_inside], backend)
        be = backend or ("macos" if sys.platform == "darwin" else "linux")
        wr = run_captured(cmd, root / "sandbox" / "out", "worker", timeout=6 * 3600, env=sandbox_env(root, be),
                          cwd=sandbox_cwd(root, be))
    finally:
        gw.close()
    summary = {"finished_at": _now(), "worker_returncode": wr["returncode"], "worker_signal": wr["signal"],
               "worker_exception": wr["exception"], "worker_stderr_tail": wr["stderr_tail"],
               "requests_sent": gw.n_requests, "spent_usd": round(gw.spent, 6), "budget_usd": budget_usd,
               "stopped": gw.stopped,
               "n_valid_worker": len(_read_jsonl(root / "sandbox" / "out" / "proposals.jsonl")),
               "n_failed_worker": len(_read_jsonl(root / "sandbox" / "out" / "failures.jsonl"))}
    _write_json(root / "control" / "run_summary.json", summary)
    return summary


# ================================================================================================ seal (outside)
def seal(root: Path, run_dir: Path = DEFAULT_RUN_DIR, out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    """Rebuild every proposal from the transcript, validate, cross-check with the worker output, verify the hash
    chain, and write the new set to ``<out_dir>/ai_proposals_independent_run_02/`` (write-once)."""
    from .annotation_assist import AIAnnotationProposal, append_proposals, proposal_sha256, validate_proposal
    from .annotation_proposals import blind_batches, draft_to_raw
    root = Path(root).expanduser().resolve()
    dest = Path(out_dir) / OUT_SUBDIR
    if dest.exists():
        raise RunError(f"{dest} exists; the run_02 set is written once")
    stage_doc, system, items = load_stage(root)
    manifest, batches = blind_batches(run_dir, out_dir)
    blind = {x["annotation_id"]: (b, x) for b, rows in batches.items() for x in rows}
    if {i["annotation_id"] for _, i in items} != set(blind) or any(blind[i["annotation_id"]][1] != i for _, i in items):
        raise RunError("staged inputs differ from the blind export")
    tr = _read_jsonl(root / "control" / "transcripts.jsonl")
    prev = "0" * 64
    for e in tr:
        body = {k: v for k, v in e.items() if k != "entry_sha256"}
        if e["prev_entry_sha256"] != prev or _sha_text(_canon(body)) != e["entry_sha256"]:
            raise RunError(f"transcript hash chain broken at seq {e.get('seq')}")
        prev = e["entry_sha256"]
    allowed = {_sha_text(user_prompt(it)): it["annotation_id"] for _, it in items}
    last_ok: dict[str, dict] = {}
    deviations = []
    for e in tr:
        if e["kind"] != "messages":
            if e["kind"] in ("refused", "stop", "not_affordable"):
                deviations.append({k: e.get(k) for k in ("seq", "kind", "item", "attempt", "reason")})
            continue
        b = e["request_body"]
        if b["model"] != OFFICIAL["model"] or _sha_text(b["system"]) != _sha_text(system) \
                or allowed.get(_sha_text(b["messages"][0]["content"])) != e["item"]:
            raise RunError(f"seq {e['seq']}: request is not a staged blind prompt for {e['item']}")
        if e["status"] != 200:
            deviations.append({"seq": e["seq"], "kind": "http", "item": e["item"], "status": e["status"],
                               "transport_error": e.get("transport_error")})
            continue
        if e["attempt"] > 0:
            deviations.append({"seq": e["seq"], "kind": "repair", "item": e["item"]})
        last_ok.setdefault(e["item"], [])
        last_ok[e["item"]].append(e)
    worker_out = {x["proposal"]["annotation_id"]: x for x in _read_jsonl(root / "sandbox" / "out" / "proposals.jsonl")}
    valid, failed = [], []
    for aid, (bid, item) in sorted(blind.items(), key=lambda kv: (kv[1][0], kv[0])):
        res = None
        for e in last_ok.get(aid, []):
            text = "".join(c.get("text", "") for c in e["response_body"].get("content", []) if c.get("type") == "text")
            try:
                raw = draft_to_raw(parse_draft(text), item, bid, "anthropic", e["response_body"]["model"],
                                   e["finished_at"])
                res = (validate_proposal(raw, item, bid), e)
            except Exception as ex:                                     # noqa: BLE001
                res = res if res else None
                last_err = str(ex)
        if res is None:
            failed.append({"annotation_id": aid, "batch_id": bid,
                           "reason": "no valid response in the transcript" if aid not in last_ok else last_err})
            continue
        p, e = res
        w = worker_out.get(aid)
        if w is None or w["proposal"] != json.loads(p.model_dump_json()) or w["entry_sha256"] != e["entry_sha256"]:
            raise RunError(f"{aid}: worker output does not match the proposal rebuilt from the transcript")
        valid.append((p, e))
    if len({p.model_name for p, _ in valid}) > 1:
        raise RunError("responses report more than one model")
    dest.mkdir(parents=True)
    by_batch: dict[str, list] = {}
    for p, _ in valid:
        by_batch.setdefault(p.batch_id, []).append(p)
    for bid, ps in sorted(by_batch.items()):
        append_proposals(dest / "sealed" / f"{bid}.jsonl", ps)
    prov = dest / "provenance"
    prov.mkdir()
    for name in ("STAGE_MANIFEST.json", "dry_run_report.json", "dry_run_report.md", "approval.json", "probe_dry_run.json",
                 "probe_run.json", "transcripts.jsonl", "ledger.jsonl", "run_summary.json", "sandbox.sb"):
        if (root / "control" / name).exists():
            shutil.copy2(root / "control" / name, prov / name)
    for name in ("proposals.jsonl", "failures.jsonl"):
        if (root / "sandbox" / "out" / name).exists():
            shutil.copy2(root / "sandbox" / "out" / name, prov / f"worker_{name}")
    record = {"generator_version": GENERATOR_VERSION, "run_label": RUN_LABEL, "sealed_at": _now(),
              "n_items": len(blind), "n_valid": len(valid), "n_failed": len(failed), "failed": failed,
              "deviations": deviations, "model_requested": OFFICIAL["model"],
              "models_reported_by_provider": sorted({p.model_name for p, _ in valid}),
              "response_ids": {p.annotation_id: e["response_body"].get("id") for p, e in valid},
              "transcript_entry_sha256": {p.annotation_id: e["entry_sha256"] for p, e in valid},
              "proposal_sha256": {p.annotation_id: proposal_sha256(p) for p, _ in valid},
              "sealed_files_sha256": {f.name: _sha(f.read_bytes()) for f in sorted((dest / "sealed").glob("*.jsonl"))},
              "provenance_files_sha256": {f.name: _sha(f.read_bytes()) for f in sorted(prov.iterdir())},
              "transcript_head_sha256": prev, "export_sha256": manifest["export_sha256"],
              "is_ground_truth": False, "revealed": False,
              "independence_basis": "technical sandbox (probe in provenance) + gateway that only forwards staged blind "
                                    "prompts; proposals rebuilt from the provider transcript"}
    _write_json(dest / "generation_record.json", record)
    return {k: record[k] for k in ("n_items", "n_valid", "n_failed", "models_reported_by_provider")}


# ================================================================================================ CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run_02: independently auditable AI proposals (sandbox + gateway).")
    ap.add_argument("command", choices=["stage", "probe", "dry-run", "run", "seal", "worker"])
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--budget-usd", type=float, default=None)
    ap.add_argument("--approve", default=None, help="sha256 of the dry-run report you approved")
    ap.add_argument("--python", default=None, help="base Python for the sandbox venv (default: this one)")
    ap.add_argument("--sandbox", type=Path, default=None)
    ap.add_argument("--socket", type=Path, default=None)
    a = ap.parse_args(argv)
    try:
        if a.command == "worker":
            return worker(a.sandbox, a.socket)
        if a.command == "stage":
            d = stage(a.root, a.run_dir, a.out_dir, a.python)
            print(json.dumps({"root": d["root"], "n_items": d["n_items"], "files": len(d["files"])}, indent=2))
        elif a.command == "probe":
            print(json.dumps(probe(a.root, Path("."), a.out_dir), indent=2))
        elif a.command == "dry-run":
            r = dry_run(a.root, a.budget_usd, Path("."), a.out_dir)
            print((Path(a.root).expanduser() / "control" / "dry_run_report.md").read_text(encoding="utf-8"))
            print(f"approval token (dry-run report sha256): {r['report_sha256']}")
        elif a.command == "run":
            if not a.approve or a.budget_usd is None:
                ap.error("run needs --approve <dry-run sha256> and --budget-usd")
            print(json.dumps(run(a.root, a.approve, a.budget_usd, project=Path("."), out_dir=a.out_dir), indent=2))
        else:
            print(json.dumps(seal(a.root, a.run_dir, a.out_dir), indent=2))
    except RunError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
