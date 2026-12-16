"""SummEval pipeline CLI: download -> inspect -> preprocess (+ validation and report).

Usage (from the project root, with the venv active)::

    python -m src.data.summeval_pipeline download     # network; skips verified files
    python -m src.data.summeval_pipeline inspect      # raw structure report
    python -m src.data.summeval_pipeline preprocess   # processed files + report + validation
    python -m src.data.summeval_pipeline validate     # re-check integrity + validation only
    python -m src.data.summeval_pipeline all          # download (if needed) + inspect + preprocess

Outputs
-------
Raw (``data/raw/summeval/``, never modified after download):
    model_annotations.aligned.jsonl, cnndm/<source>/stories/<hash>.story, DOWNLOAD_MANIFEST.json
Processed (``data/processed/summeval/``):
    summeval_summaries.jsonl      one SummEvalSummaryRecord per (document, system)
    summeval_documents.jsonl      one SummEvalDocument per article (text + references)
    summeval_ratings_long.csv     one row per individual rating
    summeval_exclusions.jsonl     excluded raw lines with reasons
    preprocessing_manifest.json   source hashes, settings, counts, output hashes
Reports (``results/dataset_reports/summeval/``):
    summeval_raw_structure.{json,md}, summeval_summary.{json,md}, summeval_validation.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src.config import load_config, resolve_path
from src.data.summeval_loader import (
    ANNOTATIONS_FILENAME,
    download_summeval,
    iter_annotation_lines,
    read_manifest,
    read_story,
    sha256_file,
    story_highlights,
    summeval_settings,
    verify_raw_integrity,
)
from src.data.summeval_preprocessing import ConversionResult, convert, ratings_long_rows
from src.data.summeval_statistics import (
    inspect_raw,
    raw_structure_markdown,
    summarize_summeval,
    summary_markdown,
    validate,
)
from src.observability import setup_logging
from src.preprocessing import assert_not_raw_path

logger = logging.getLogger("src.data.summeval_pipeline")

# Documented in the official README: 16 systems x 100 articles = 1,600 summaries.
EXPECTED_COUNTS = {"summary_records": 1600, "documents": 100, "systems": 16}


def reports_dir(config: dict[str, Any]) -> Path:
    base = config.get("outputs", {}).get("dataset_reports_dir", "results/dataset_reports")
    return resolve_path(base) / "summeval"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    _atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def run_download(config: dict[str, Any]) -> dict[str, Any]:
    s = summeval_settings(config)
    return download_summeval(s["raw_dir"], s)


def run_conversion(s: dict[str, Any]) -> ConversionResult:
    return convert(iter_annotation_lines(s["raw_dir"]), s["raw_dir"], s["dimensions"],
                   s["rating_min"], s["rating_max"])


def run_inspect(config: dict[str, Any]) -> dict[str, Any]:
    s = summeval_settings(config)
    manifest = read_manifest(s["raw_dir"])
    report = inspect_raw(iter_annotation_lines(s["raw_dir"]))
    out = reports_dir(config)
    _atomic_write_text(out / "summeval_raw_structure.json", json.dumps(report, indent=2, ensure_ascii=False))
    _atomic_write_text(out / "summeval_raw_structure.md", raw_structure_markdown(report, manifest))
    logger.info("Wrote raw structure report to %s", out)
    return report


def _highlights(s: dict[str, Any], result: ConversionResult) -> dict[str, list[str]]:
    out = {}
    for d in result.documents:
        story = read_story(s["raw_dir"], d.story_filepath)
        if story is not None:
            out[d.document_id] = story_highlights(story)
    return out


def run_preprocess(config: dict[str, Any]) -> dict[str, Any]:
    s = summeval_settings(config)
    out_dir = Path(s["processed_dir"])
    assert_not_raw_path(out_dir, Path(s["raw_dir"]).parent)

    integrity = verify_raw_integrity(s["raw_dir"], s)
    if not integrity["ok"]:
        raise RuntimeError(f"Raw SummEval data failed the integrity check: {integrity}")
    manifest = read_manifest(s["raw_dir"])

    result = run_conversion(s)
    rerun = run_conversion(s)  # reproducibility check: same input -> identical output

    outputs: dict[str, str] = {}
    paths = {
        "summaries": out_dir / "summeval_summaries.jsonl",
        "documents": out_dir / "summeval_documents.jsonl",
        "exclusions": out_dir / "summeval_exclusions.jsonl",
        "ratings": out_dir / "summeval_ratings_long.csv",
    }
    write_jsonl(paths["summaries"], (r.model_dump(mode="json") for r in result.records))
    write_jsonl(paths["documents"], (d.model_dump(mode="json") for d in result.documents))
    write_jsonl(paths["exclusions"], (e.model_dump(mode="json") for e in result.exclusions))
    df = pd.DataFrame(ratings_long_rows(result.records),
                      columns=["record_id", "document_id", "system_id", "annotator_group",
                               "annotator_position", "annotator_id", "dimension", "rating"])
    df["rating"] = df["rating"].astype("Int64")  # nullable: missing stays empty, never 0
    tmp = paths["ratings"].with_name(paths["ratings"].name + ".tmp")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(tmp, index=False)
    os.replace(tmp, paths["ratings"])
    for p in paths.values():
        outputs[p.name] = sha256_file(p)

    ann_entry = manifest["files"][ANNOTATIONS_FILENAME]
    context = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_repo": s["source_repo"],
        "source_repo_commit": s["source_repo_commit"],
        "annotations_url": ann_entry.get("url"),
        "annotations_sha256": ann_entry["sha256"],
        "dimensions": list(s["dimensions"]),
        "rating_scale": [s["rating_min"], s["rating_max"]],
    }
    summary = summarize_summeval(result, s["dimensions"], s["rating_min"], s["rating_max"],
                                 context, _highlights(s, result))
    validation = validate(result, s["dimensions"], s["rating_min"], s["rating_max"],
                          s["expected_annotators"], integrity, rerun, EXPECTED_COUNTS)

    rep = reports_dir(config)
    _atomic_write_text(rep / "summeval_summary.json", json.dumps(summary, indent=2, ensure_ascii=False))
    _atomic_write_text(rep / "summeval_validation.json", json.dumps(validation, indent=2, ensure_ascii=False))
    _atomic_write_text(rep / "summeval_summary.md", summary_markdown(summary, validation))

    _atomic_write_text(out_dir / "preprocessing_manifest.json", json.dumps({
        **context,
        "raw_download_manifest": manifest,
        "counts": summary["counts"],
        "exclusions_by_reason": result.exclusion_counts(),
        "validation_passed": validation["passed"],
        "output_files_sha256": outputs,
        "decisions": [
            "One record per raw line (document x system); summary text verbatim.",
            "All individual expert and crowd ratings kept, in raw order; nothing averaged or binarised.",
            "annotator_id is null: the raw data has no annotator identifiers; annotator_position "
            "is the 0-based list position.",
            "Missing ratings stay null (none in the official file); invalid ratings exclude the line.",
            "Exact duplicate keys: first kept; conflicting duplicate keys: all excluded.",
            "Identical summaries from different systems are kept (distinct outputs).",
            "Article text = official pair_data.py parsing of the original story file.",
        ],
    }, indent=2, ensure_ascii=False))
    logger.info("SummEval preprocessing done: %d records, %d documents, %d excluded; validation %s",
                len(result.records), len(result.documents), len(result.exclusions),
                "passed" if validation["passed"] else "FAILED")
    return {"summary": summary, "validation": validation}


def run_validate(config: dict[str, Any]) -> dict[str, Any]:
    s = summeval_settings(config)
    integrity = verify_raw_integrity(s["raw_dir"], s)
    result, rerun = run_conversion(s), run_conversion(s)
    validation = validate(result, s["dimensions"], s["rating_min"], s["rating_max"],
                          s["expected_annotators"], integrity, rerun, EXPECTED_COUNTS)
    _atomic_write_text(reports_dir(config) / "summeval_validation.json",
                       json.dumps(validation, indent=2, ensure_ascii=False))
    return validation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SummEval download and preprocessing pipeline")
    parser.add_argument("--config", default=None, help="Path to experiment_config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, help_ in [
        ("download", "Download annotations + referenced CNN/DM stories (skips verified files)"),
        ("inspect", "Document the raw annotation file structure"),
        ("preprocess", "Raw -> processed files, summary report and validation"),
        ("validate", "Integrity + validation checks only"),
        ("all", "download + inspect + preprocess"),
    ]:
        sub.add_parser(name, help=help_)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    setup_logging(config)
    try:
        if args.command in ("download", "all"):
            run_download(config)
        if args.command in ("inspect", "all"):
            run_inspect(config)
        if args.command in ("preprocess", "all"):
            if not run_preprocess(config)["validation"]["passed"]:
                return 2
        if args.command == "validate":
            return 0 if run_validate(config)["passed"] else 2
    except Exception:
        logger.exception("SummEval pipeline step '%s' failed", args.command)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
