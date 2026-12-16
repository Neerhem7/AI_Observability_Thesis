"""QASPER pipeline CLI: download -> inspect -> preprocess (+ summary).

Usage (from the project root, with the venv active)::

    python -m src.data.qasper_pipeline download              # once; network
    python -m src.data.qasper_pipeline inspect               # document raw structure
    python -m src.data.qasper_pipeline preprocess            # mode from config (pilot by default)
    python -m src.data.qasper_pipeline preprocess --pilot    # force pilot (20 papers/split)
    python -m src.data.qasper_pipeline preprocess --full     # all papers

Outputs
-------
Processed data (``data/processed/qasper/<mode>/``, mode = pilot | full):
    qasper_<split>_questions.jsonl   one QasperRecord per question (no full text)
    qasper_<split>_papers.jsonl      one QasperPaper per paper (with full text)
    qasper_<split>_answers.csv       one row per (question, annotation); lists as JSON
    preprocessing_manifest.json      source revision, settings, counts, file hashes
Reports (``results/dataset_reports/qasper/``):
    qasper_raw_structure.{json,md}   from ``inspect``
    <mode>/qasper_summary.{json,md}  from ``preprocess``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src.config import load_config, resolve_path
from src.data.dataset_statistics import qasper_summary_markdown, summarize_qasper
from src.data.qasper_loader import (
    download_qasper,
    inspect_snapshot,
    inspection_markdown,
    load_raw_snapshot,
    qasper_settings,
    read_manifest,
    select_pilot_indices,
)
from src.data.qasper_preprocessing import answers_to_rows, convert_split
from src.observability import setup_logging
from src.preprocessing import assert_not_raw_path

logger = logging.getLogger("src.data.qasper_pipeline")

# Fields left out of the per-question JSONL: the full text lives in the papers file.
_QUESTION_FILE_EXCLUDE = {"full_text", "figures_and_tables"}


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
def reports_dir(config: dict[str, Any]) -> Path:
    base = config.get("outputs", {}).get("dataset_reports_dir", "results/dataset_reports")
    return resolve_path(base) / "qasper"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """Write rows as UTF-8 JSONL (stable key order, non-ASCII kept). Returns row count."""
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    _atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def write_answers_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Flat answer table. List-valued cells are serialised as JSON arrays."""
    df = pd.DataFrame(rows)
    for col in ("extractive_spans", "evidence", "highlighted_evidence"):
        if col in df.columns:
            df[col] = df[col].map(
                lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, list) else None
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------
def run_download(config: dict[str, Any]) -> Path:
    s = qasper_settings(config)
    return download_qasper(s["raw_dir"], s["hf_dataset_id"], s["hf_revision"])


def run_inspect(config: dict[str, Any]) -> dict[str, Any]:
    s = qasper_settings(config)
    dataset_dict = load_raw_snapshot(s["raw_dir"])
    manifest = read_manifest(s["raw_dir"])
    report = inspect_snapshot(dataset_dict)
    out = reports_dir(config)
    _atomic_write_text(out / "qasper_raw_structure.json", json.dumps(report, indent=2))
    _atomic_write_text(out / "qasper_raw_structure.md", inspection_markdown(report, manifest))
    if report["fields_not_mapped_by_preprocessing"]:
        logger.warning("Unmapped fields: %s", report["fields_not_mapped_by_preprocessing"])
    logger.info("Wrote raw structure report to %s", out)
    return report


def run_preprocess(
    config: dict[str, Any],
    pilot: bool | None = None,
    examples_per_split: int | None = None,
) -> dict[str, Any]:
    """Convert every split of the raw snapshot and write processed files + summary.

    ``pilot``/``examples_per_split`` override the config when not None.
    """
    s = qasper_settings(config)
    pilot = s["pilot_enabled"] if pilot is None else pilot
    n_pilot = examples_per_split if examples_per_split is not None else s["pilot_examples_per_split"]
    if pilot and n_pilot <= 0:
        raise ValueError("examples_per_split must be positive in pilot mode")
    mode = "pilot" if pilot else "full"

    out_dir = Path(s["processed_dir"]) / mode
    # Raw data lives under data/raw/; refuse to write anywhere inside it.
    assert_not_raw_path(out_dir, Path(s["raw_dir"]).parent)

    dataset_dict = load_raw_snapshot(s["raw_dir"])
    manifest = read_manifest(s["raw_dir"])
    if s["hf_revision"] and manifest.get("hf_revision") != s["hf_revision"]:
        raise RuntimeError(
            f"Raw snapshot revision {manifest.get('hf_revision')} does not match "
            f"configured hf_revision {s['hf_revision']}."
        )

    papers_by_split, records_by_split, reports, raw_sizes = {}, {}, {}, {}
    outputs: dict[str, str] = {}
    for split_name, split in dataset_dict.items():
        raw_sizes[split_name] = split.num_rows
        selected = split
        if pilot:
            indices = select_pilot_indices(split.num_rows, n_pilot, s["seed"])
            selected = split.select(indices)
            logger.info("Pilot mode: %d/%d papers from %s", len(indices), split.num_rows, split_name)

        papers, records, report = convert_split(iter(selected), split_name)
        papers_by_split[split_name], records_by_split[split_name] = papers, records
        reports[split_name] = report.to_dict()

        q_path = out_dir / f"qasper_{split_name}_questions.jsonl"
        p_path = out_dir / f"qasper_{split_name}_papers.jsonl"
        a_path = out_dir / f"qasper_{split_name}_answers.csv"
        write_jsonl(q_path, (r.model_dump(mode="json", exclude=_QUESTION_FILE_EXCLUDE) for r in records))
        write_jsonl(p_path, (p.model_dump(mode="json") for p in papers))
        write_answers_csv(a_path, answers_to_rows(records))
        for path in (q_path, p_path, a_path):
            outputs[path.name] = sha256_file(path)

    created_at = datetime.now(timezone.utc).isoformat()
    context = {
        "source": manifest.get("hf_dataset_id"),
        "revision": manifest.get("hf_revision"),
        "mode": mode,
        "pilot_examples_per_split": n_pilot if pilot else None,
        "random_seed": s["seed"],
        "created_at": created_at,
    }
    summary = summarize_qasper(papers_by_split, records_by_split, reports, raw_sizes, context)

    rep_dir = reports_dir(config) / mode
    _atomic_write_text(rep_dir / "qasper_summary.json", json.dumps(summary, indent=2, ensure_ascii=False))
    _atomic_write_text(rep_dir / "qasper_summary.md", qasper_summary_markdown(summary))

    processing_manifest = {
        **context,
        "raw_snapshot_manifest": manifest,
        "conversion_reports": reports,
        "output_files_sha256": outputs,
        "notes": "Text fields are verbatim; missing values are null; answer_type/answer_text "
        "are derived (official evaluator precedence). Questions files omit full_text, "
        "which is stored once per paper in the papers files.",
    }
    _atomic_write_text(
        out_dir / "preprocessing_manifest.json",
        json.dumps(processing_manifest, indent=2, ensure_ascii=False),
    )
    logger.info(
        "Preprocessing (%s) done: %d papers, %d questions, %d annotations -> %s",
        mode, summary["num_papers"], summary["num_questions"],
        summary["num_answer_annotations"], out_dir,
    )
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="QASPER loading and preprocessing pipeline")
    parser.add_argument("--config", default=None, help="Path to experiment_config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download", help="Download QASPER from Hugging Face into data/raw/qasper (once)")
    sub.add_parser("inspect", help="Document the raw dataset structure")
    for name in ("preprocess", "all"):
        p = sub.add_parser(
            name,
            help="Convert raw -> processed + summary"
            if name == "preprocess"
            else "inspect + preprocess (download first if no snapshot exists)",
        )
        mode = p.add_mutually_exclusive_group()
        mode.add_argument("--pilot", dest="pilot", action="store_true", default=None,
                          help="Pilot mode (overrides config)")
        mode.add_argument("--full", dest="pilot", action="store_false",
                          help="Process all papers (overrides config)")
        p.add_argument("--examples-per-split", type=int, default=None,
                       help="Pilot size per split (default from config: 20)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    setup_logging(config)
    try:
        if args.command == "download":
            run_download(config)
        elif args.command == "inspect":
            run_inspect(config)
        elif args.command == "preprocess":
            run_preprocess(config, args.pilot, args.examples_per_split)
        elif args.command == "all":
            s = qasper_settings(config)
            if not (Path(s["raw_dir"]) / "hf_snapshot").exists():
                run_download(config)
            run_inspect(config)
            run_preprocess(config, args.pilot, args.examples_per_split)
    except Exception:
        logger.exception("QASPER pipeline step '%s' failed", args.command)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
