"""RAGTruth pipeline CLI: download -> inspect -> preprocess (+ reports and validation).

Usage (project root, venv active)::

    python -m src.data.ragtruth.pipeline download     # network: pinned official files only
    python -m src.data.ragtruth.pipeline preprocess   # verify hashes, convert, write reports
    python -m src.data.ragtruth.pipeline verify       # re-check raw hashes only
    python -m src.data.ragtruth.pipeline all          # download (if needed) + preprocess

Outputs
-------
Raw (``data/raw/ragtruth/``; never modified after download):
    response.jsonl, source_info.jsonl, docs/LICENSE, docs/README.md,
    docs/niu-etal-2024-ragtruth.pdf, DOWNLOAD_MANIFEST.json
Processed (``data/processed/ragtruth/``; deterministic, refuses to overwrite different content):
    ragtruth_sources.jsonl, ragtruth_responses.jsonl, ragtruth_spans.csv,
    ragtruth_exclusions.jsonl, preprocessing_manifest.json
Reports (``results/dataset_reports/ragtruth/<run_id>/``; a new folder per run):
    download_manifest.json, inspection_report.{json,md}, dataset_statistics.{json,md},
    annotation_mapping.{json,md}, span_integrity_report.json, split_integrity_report.json,
    exclusion_report.json, official_statistics_check.json, validation.json,
    processing_manifest.json, hallucination_rate_by_model_task.png, README.md
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import load_config, resolve_path
from src.data.ragtruth.download import (
    CITATION,
    LICENSE_NOTE,
    RESPONSE_FILE,
    SOURCE_FILE,
    download_ragtruth,
    ragtruth_settings,
    read_manifest,
    require_raw_integrity,
    sha256_file,
    verify_raw_integrity,
)
from src.data.ragtruth.integrity import span_integrity_report, split_integrity_report
from src.data.ragtruth.labels import (
    ANNOTATION_LEVELS,
    ANNOTATION_MAPPING,
    DERIVATION_RULE,
    LABEL_RULE_VERSION,
    RESPONSE_FIELD_SEMANTICS,
    SPAN_FLAG_SEMANTICS,
)
from src.data.ragtruth.loader import read_lines
from src.data.ragtruth.preprocessing import SPAN_COLUMNS, ConversionResult, convert, record_rows, span_rows
from src.data.ragtruth.statistics import (
    compare_with_official,
    compute_statistics,
    inspect_raw,
    inspection_markdown,
    statistics_markdown,
)
from src.observability import setup_logging
from src.preprocessing import assert_not_raw_path

logger = logging.getLogger("src.data.ragtruth.pipeline")

PIPELINE_VERSION = "ragtruth-preprocess-v1"
PROCESSED_FILES = ("ragtruth_sources.jsonl", "ragtruth_responses.jsonl", "ragtruth_spans.csv",
                   "ragtruth_exclusions.jsonl", "preprocessing_manifest.json")
DECISIONS = [
    "All text (prompt, source_info, response, label text and meta) is stored verbatim; no normalisation is "
    "stored. Normalised text is computed only inside the duplicate analysis of the split report.",
    "Source records are task-specific (QA: question + passages; Summary: article; Data2txt: structured_data) "
    "and also keep the verbatim source_info value.",
    "Original 'labels' lists are stored verbatim (original_labels) next to a parsed copy (spans) with "
    "integrity checks; derived labels live in separate derived_* fields.",
    "Offsets: zero-based, end-exclusive Unicode code-point offsets into 'response' (verified on every span). "
    "Spans are never repaired, merged, deduplicated or dropped.",
    "Derived response label: positive iff >= 1 annotated span with a documented label_type; negative iff the "
    "labels list is empty (every response was annotated; official is_halu = len(labels) > 0). Unknown label "
    "types give null. No text heuristics.",
    "quality (good / incorrect_refusal / truncated) is preserved and NOT folded into the hallucination label; "
    "derived_official_baseline_eligible records the official baseline filter (quality == 'good').",
    "implicit_true and due_to_null spans remain hallucinations (paper's strict RAG definition); a separate "
    "derived variant excludes implicit_true spans.",
    "Official train/test split kept; no validation split is created.",
    "Lines are excluded only when they cannot be represented, always with a reason; exact duplicate lines keep "
    "the first occurrence, conflicting duplicate ids exclude every copy.",
    "Annotations, derived labels and integrity flags are ground truth / diagnostics for offline evaluation and "
    "must never be used as runtime detector features.",
]


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------
def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def _csv_bytes(rows: list[dict[str, Any]], columns: list[str]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in columns})
    return buf.getvalue().encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def reports_root(config: dict[str, Any], s: dict[str, Any]) -> Path:
    base = config.get("outputs", {}).get("dataset_reports_dir", "results/dataset_reports")
    return resolve_path(base) / s["reports_subdir"]


def _run_id(input_hashes: dict[str, str]) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    h = hashlib.sha256(json.dumps(input_hashes, sort_keys=True).encode()).hexdigest()[:6]
    return f"ragtruth_data_{ts}_{h}"


# ---------------------------------------------------------------------------
# Building outputs
# ---------------------------------------------------------------------------
def build_processed(res: ConversionResult, input_hashes: dict[str, str], s: dict[str, Any]) -> dict[str, bytes]:
    """Deterministic processed files (no timestamps), keyed by file name."""
    src_rows, resp_rows, ex_rows = record_rows(res)
    files = {
        "ragtruth_sources.jsonl": _jsonl_bytes(src_rows),
        "ragtruth_responses.jsonl": _jsonl_bytes(resp_rows),
        "ragtruth_spans.csv": _csv_bytes(span_rows(res), SPAN_COLUMNS),
        "ragtruth_exclusions.jsonl": _jsonl_bytes(ex_rows),
    }
    manifest = {
        "pipeline_version": PIPELINE_VERSION,
        "label_rule_version": LABEL_RULE_VERSION,
        "source_repo": s["source_repo"], "source_release_tag": s["source_release_tag"],
        "source_commit": s["source_commit"],
        "input_files_sha256": input_hashes,
        "counts": {"sources": len(res.sources), "responses": len(res.responses),
                   "spans": sum(len(r.spans) for r in res.responses), "exclusions": len(res.exclusions),
                   "raw_source_lines": res.source_lines, "raw_response_lines": res.response_lines},
        "exclusions_by_reason": res.exclusion_counts(),
        "output_files_sha256": {k: _sha(v) for k, v in files.items()},
        "derivation_rule": DERIVATION_RULE,
        "decisions": DECISIONS,
        "note": "No timestamps: identical inputs give byte-identical processed files. Run-level metadata "
        "(times, report hashes) is in results/dataset_reports/ragtruth/<run_id>/processing_manifest.json.",
    }
    files["preprocessing_manifest.json"] = _json_bytes(manifest)
    return files


def write_processed(out_dir: Path, files: dict[str, bytes]) -> str:
    """Write processed files; identical existing content is fine, different content is refused."""
    existing = {name: (out_dir / name) for name in files if (out_dir / name).exists()}
    differs = [n for n, p in existing.items() if p.read_bytes() != files[n]]
    if differs:
        raise FileExistsError(
            f"Processed RAGTruth files already exist with different content: {differs} in {out_dir}. "
            "Refusing to overwrite; move them aside explicitly if a re-run is intended."
        )
    for name, data in files.items():
        if name not in existing:
            _atomic_write_bytes(out_dir / name, data)
    return "unchanged (identical content already present)" if len(existing) == len(files) else "written"


def annotation_mapping_doc() -> dict[str, Any]:
    return {
        "what_ragtruth_calls_a_hallucination": "Content of a generated response that conflicts with, or is not "
        "supported by, the context provided in the prompt (retrieved passages, news article, or structured "
        "business data). Defined relative to the provided context, not to world truth (paper Sec. 3.1, 3.4).",
        "annotation_levels": ANNOTATION_LEVELS,
        "label_types": ANNOTATION_MAPPING,
        "label_types_are": "categorical (4 values) at span level; the response-level label is binary and derived",
        "span_flags": SPAN_FLAG_SEMANTICS,
        "response_fields": RESPONSE_FIELD_SEMANTICS,
        "supported_claims": "Not annotated. Anything not marked as a span is implicitly judged acceptable by "
        "the annotators; there are no 'supported' spans or evidence links.",
        "evidence_links": "None. Spans are not linked to passages/sentences of the context; the free-text "
        "meta comment sometimes explains the reason.",
        "annotation_process": "Each response independently labelled by two annotators (Label Studio); "
        "agreement 91.8% response-level, 78.8% span-level; a third review where they differed considerably. "
        "Only the final labels are released (no per-annotator labels, no adjudication record).",
        "task_specific_definitions": "One taxonomy for all tasks. Task-specific conventions: Data2txt null "
        "values = unknown, not negation (due_to_null); QA prompt asks for the refusal string when the "
        "passages lack the answer; Summary word limit in the prompt is NOT a basis for annotation "
        "(paper Table 9 caption).",
        "derived_response_label": DERIVATION_RULE,
        "separation_of_concerns": {
            "1_original_annotation": "original_labels (verbatim) and spans[*].{start,end,text,label_type,meta,"
            "due_to_null,implicit_true}; also quality",
            "2_derived_response_level_label": "derived_* fields (rule above)",
            "3_runtime_observable_signals": "none in this milestone. Only prompt/context/response text and "
            "generation metadata (model, temperature) are observable at runtime; annotations are not",
            "4_offline_evaluation_metrics": "none in this milestone. Response-level P/R/F1 and char-level span "
            "P/R/F1 (paper Sec. 5.3) will use the annotations as ground truth",
            "rule": "Ground-truth annotations, derived labels, quality and integrity flags must never be used "
            "as runtime detector features.",
        },
        "mapping_applied_to_stored_labels": False,
    }


def mapping_markdown(doc: dict[str, Any]) -> str:
    L = ["# RAGTruth annotation semantics and label mapping", "",
         f"**Hallucination (RAGTruth):** {doc['what_ragtruth_calls_a_hallucination']}", "",
         "## Label types (original names, unchanged)", "",
         "| label_type | axis | severity | official baseline group | paper definition |", "|---|---|---|---|---|"]
    for k, v in doc["label_types"].items():
        L.append(f"| {k} | {v['axis']} | {v['severity']} | {v['official_baseline_group']} | {v['paper_definition']} |")
    L += ["", "## Annotation levels", ""] + [f"- **{k}**: {v}" for k, v in doc["annotation_levels"].items()]
    L += ["", "## Span flags", ""] + [f"- **{k}**: {v}" for k, v in doc["span_flags"].items()]
    L += ["", "## Response fields", ""] + [f"- **{k}**: {v}" for k, v in doc["response_fields"].items()]
    for k in ("supported_claims", "evidence_links", "annotation_process", "task_specific_definitions"):
        L += ["", f"**{k.replace('_', ' ').capitalize()}:** {doc[k]}"]
    L += ["", "## Derived response-level label", ""] + [f"- **{k}**: {v}" for k, v in doc["derived_response_label"].items()]
    L += ["", "## Separation of concerns", ""] + [f"- **{k}**: {v}" for k, v in doc["separation_of_concerns"].items()]
    return "\n".join(L) + "\n"


def _convention_identified(ev: dict[str, Any]) -> bool:
    """Code points match every span; inclusive-end, one-based and byte conventions do not.

    UTF-16 code units are indistinguishable from code points when no character lies
    outside the Basic Multilingual Plane, so they may also match; that is reported, not a failure.
    """
    ok = ev["conventions_matching_all_spans"]
    rivals = {"zero_based_end_inclusive_codepoints", "one_based_end_inclusive_codepoints",
              "one_based_end_exclusive_codepoints", "zero_based_end_exclusive_utf8_bytes"}
    return "zero_based_end_exclusive_codepoints" in ok and not rivals & set(ok)


def validate(res: ConversionResult, rerun_files: dict[str, bytes], files: dict[str, bytes],
             integrity_before: dict[str, Any], integrity_after: dict[str, Any], official: dict[str, Any],
             spans: dict[str, Any], splits: dict[str, Any], source_lines, response_lines) -> dict[str, Any]:
    raw_resp = {row["id"]: row for _, row, err in response_lines if not err and isinstance(row.get("id"), str)}
    raw_src = {row["source_id"]: row for _, row, err in source_lines if not err and isinstance(row.get("source_id"), str)}
    text_ok = all(r.response == raw_resp[r.response_id]["response"] and r.original_labels == raw_resp[r.response_id]["labels"]
                  and json.dumps(r.original_labels, ensure_ascii=False) == json.dumps(raw_resp[r.response_id]["labels"], ensure_ascii=False)
                  for r in res.responses)
    src_ok = all(s.prompt == raw_src[s.source_id]["prompt"]
                 and json.dumps(s.source_info, ensure_ascii=False) == json.dumps(raw_src[s.source_id]["source_info"], ensure_ascii=False)
                 for s in res.sources)
    label_ok = all((r.derived_hallucination is None) or (r.derived_hallucination == (len(r.original_labels) > 0))
                   for r in res.responses)
    accounted = (len(res.responses) + sum(e.file == "response.jsonl" for e in res.exclusions) == res.response_lines
                 and len(res.sources) + sum(e.file == "source_info.jsonl" for e in res.exclusions) == res.source_lines)
    checks = {
        "raw_integrity_before": integrity_before["ok"],
        "raw_integrity_after": integrity_after["ok"],
        "every_raw_line_accounted_for": accounted,
        "response_text_and_labels_verbatim": text_ok,
        "source_prompt_and_context_verbatim": src_ok,
        "all_spans_valid_against_response": spans["invalid_spans"] == 0,
        "offset_convention_identified": _convention_identified(spans["offset_convention"]["evidence"]),
        "derived_label_consistent_with_annotation": label_ok,
        "official_readme_statistics_reproduced": official["all_match"],
        "each_source_in_exactly_one_split": not splits["sources_with_mixed_response_splits"],
        "paper_test_design_reproduced": splits["paper_test_design"]["matches"],
        "no_cross_split_duplicate_source_content": all(
            v["cross_split_groups"] == 0 for k, v in splits["content_duplicates_between_sources"].items()),
        "deterministic_rerun": rerun_files == files,
    }
    return {"checks": checks, "passed": all(checks.values()),
            "note": "A failed check is reported, never auto-fixed. 'all_spans_valid' and the official-statistics "
            "check describe the data; they are expected to pass for the pinned release."}


def hallucination_heatmap(stats: dict[str, Any], path: Path) -> Path | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from src.detection.plots import BLUES, TEXT, TEXT_2

    cells = stats["responses_by_task_and_model"]
    tasks = ["QA", "Summary", "Data2txt"]
    models = sorted({k.split("/", 1)[1] for k in cells})
    if not models:
        return None
    m = np.full((len(models), len(tasks)), np.nan)
    for i, mod in enumerate(models):
        for j, t in enumerate(tasks):
            v = cells.get(f"{t}/{mod}")
            if v and v["hallucination_rate"] is not None:
                m[i, j] = v["hallucination_rate"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
    ax.imshow(m, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i in range(len(models)):
        for j in range(len(tasks)):
            v = m[i, j]
            ax.text(j, i, "n/a" if np.isnan(v) else f"{v:.0%}", ha="center", va="center", fontsize=9,
                    color="white" if (not np.isnan(v) and v > 0.55) else TEXT)
    ax.set_xticks(range(len(tasks)), ["QA (MS MARCO)", "Summary (CNN/DM + news)", "Data2txt (Yelp)"])
    ax.set_yticks(range(len(models)), models)
    ax.tick_params(colors=TEXT_2, labelsize=8.5, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.suptitle("Share of responses with ≥1 annotated hallucination span", x=0.02, ha="left", fontsize=10.5, color=TEXT)
    fig.text(0.02, 0.005, "All splits and quality values; 1 cell = 1 model × task (n ≈ 940-1,030 responses). "
             "Tables: dataset_statistics.md", fontsize=7.5, color=TEXT_2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def render_readme(run_id: str, s: dict[str, Any], stats: dict[str, Any], validation: dict[str, Any],
                  outputs: dict[str, str]) -> str:
    c = stats["counts"]
    L = [f"# RAGTruth dataset report — {run_id}", "",
         f"Source: {s['source_repo']} (release {s['source_release_tag']}, commit `{s['source_commit']}`).", "",
         f"Citation: {CITATION}", "", f"Licence: {LICENSE_NOTE}", "",
         f"Sources {c['sources']}, responses {c['responses']}, spans {c['spans']}, excluded lines "
         f"{c['excluded_lines']}. Derived labels: {c['positive_responses']} positive / {c['negative_responses']} "
         f"negative / {c['undetermined_responses']} undetermined.", "",
         f"Validation: **{'PASSED' if validation['passed'] else 'FAILED'}**", ""]
    L += [f"- {k}: {'pass' if v else 'FAIL'}" for k, v in validation["checks"].items()]
    L += ["", "## Files", ""] + [f"- `{k}` sha256 `{v[:16]}…`" for k, v in outputs.items()]
    L += ["", "## Use in later milestones", "",
          "- Ground truth only: annotations, derived labels, `quality` and integrity flags are never runtime features.",
          "- No validation split exists; any dev split must be carved from `train` by `source_id` and documented.",
          "- Decide explicitly whether to follow the official baseline filter (`quality == 'good'`).", ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def run_download(config: dict[str, Any]) -> dict[str, Any]:
    s = ragtruth_settings(config)
    return download_ragtruth(s["raw_dir"], s)


def run_preprocess(config: dict[str, Any]) -> dict[str, Any]:
    s = ragtruth_settings(config)
    raw_dir, out_dir = Path(s["raw_dir"]), Path(s["processed_dir"])
    assert_not_raw_path(out_dir, raw_dir.parent)
    started = datetime.now(timezone.utc).isoformat()
    integrity_before = require_raw_integrity(raw_dir, s)
    manifest = read_manifest(raw_dir)
    input_hashes = {name: sha256_file(raw_dir / name) for name in (RESPONSE_FILE, SOURCE_FILE)}

    source_lines, response_lines = read_lines(raw_dir)
    res = convert(source_lines, response_lines)
    files = build_processed(res, input_hashes, s)
    s2, r2 = read_lines(raw_dir)
    rerun_files = build_processed(convert(s2, r2), input_hashes, s)  # determinism check

    inspection = inspect_raw(source_lines, response_lines)
    stats = compute_statistics(res)
    spans = span_integrity_report(res)
    splits = split_integrity_report(res, s["shingle_words"], s["containment_threshold"])
    official = compare_with_official(res)
    mapping = annotation_mapping_doc()

    processed_status = write_processed(out_dir, files)
    integrity_after = verify_raw_integrity(raw_dir, s)
    validation = validate(res, rerun_files, files, integrity_before, integrity_after, official, spans, splits,
                          source_lines, response_lines)

    base_id = _run_id(input_hashes)
    run_id, n = base_id, 1
    while (reports_root(config, s) / run_id).exists():  # never overwrite an earlier run's reports
        n += 1
        run_id = f"{base_id}_{n}"
    rep = reports_root(config, s) / run_id
    report_files: dict[str, bytes] = {
        "download_manifest.json": _json_bytes(manifest),
        "inspection_report.json": _json_bytes(inspection),
        "inspection_report.md": inspection_markdown(inspection, manifest).encode("utf-8"),
        "dataset_statistics.json": _json_bytes(stats),
        "dataset_statistics.md": statistics_markdown(stats, official, splits, spans).encode("utf-8"),
        "annotation_mapping.json": _json_bytes(mapping),
        "annotation_mapping.md": mapping_markdown(mapping).encode("utf-8"),
        "span_integrity_report.json": _json_bytes(spans),
        "split_integrity_report.json": _json_bytes(splits),
        "exclusion_report.json": _json_bytes({
            "total": len(res.exclusions), "by_reason": res.exclusion_counts(),
            "exclusions": [e.model_dump(mode="json") for e in res.exclusions],
            "policy": "Lines are excluded only when they cannot be represented; nothing is dropped silently. "
            "Response-level problems that do not prevent representation are integrity_flags instead."}),
        "official_statistics_check.json": _json_bytes(official),
        "validation.json": _json_bytes(validation),
    }
    for name, data in report_files.items():
        _atomic_write_bytes(rep / name, data)
    fig = hallucination_heatmap(stats, rep / "hallucination_rate_by_model_task.png")
    outputs = {name: _sha(data) for name, data in report_files.items()}
    if fig:
        outputs[fig.name] = sha256_file(fig)
    proc_manifest = {
        "run_id": run_id, "pipeline_version": PIPELINE_VERSION, "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "command": "python -m src.data.ragtruth.pipeline preprocess",
        "source": {"repo": s["source_repo"], "release_tag": s["source_release_tag"], "commit": s["source_commit"]},
        "input_files_sha256": input_hashes,
        "raw_integrity_before": integrity_before, "raw_integrity_after": integrity_after,
        "processed_dir": str(out_dir), "processed_files_status": processed_status,
        "processed_files_sha256": {k: _sha(v) for k, v in files.items()},
        "report_files_sha256": outputs,
        "validation_passed": validation["passed"],
        "network_calls_during_preprocess": 0, "llm_or_paid_api_calls": 0,
    }
    _atomic_write_bytes(rep / "processing_manifest.json", _json_bytes(proc_manifest))
    _atomic_write_bytes(rep / "README.md", render_readme(run_id, s, stats, validation, {
        **outputs, "processing_manifest.json": _sha(_json_bytes(proc_manifest))}).encode("utf-8"))
    logger.info("RAGTruth preprocessing done: %d sources, %d responses, %d exclusions; validation %s; reports in %s",
                len(res.sources), len(res.responses), len(res.exclusions),
                "passed" if validation["passed"] else "FAILED", rep)
    return {"run_dir": rep, "validation": validation, "stats": stats, "processed_status": processed_status}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["download", "preprocess", "verify", "all"])
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    setup_logging(config)
    s = ragtruth_settings(config)
    if args.command in ("download", "all"):
        run_download(config)
    if args.command == "verify":
        res = verify_raw_integrity(s["raw_dir"], s)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    if args.command in ("preprocess", "all"):
        out = run_preprocess(config)
        print(f"Reports: {out['run_dir']}\nValidation: {'PASSED' if out['validation']['passed'] else 'FAILED'}")
        return 0 if out["validation"]["passed"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
