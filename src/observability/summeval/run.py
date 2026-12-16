"""SummEval runtime quality signals (Milestone 6D).

Usage::

    python -m src.observability.summeval.run                       # 6C run from config
    python -m src.observability.summeval.run --fault-run <dir>     # another 6C run

Inputs (read-only, verified):
* the Milestone 6C run folder (every file re-hashed against its ``run_manifest.json``;
  its integrity audit must have passed);
* ``data/processed/summeval/`` (verified against its preprocessing manifest and
  against the input hashes recorded by the 6C run). Only the source ARTICLE
  text is used, no references and no ratings;
* ``data/raw/summeval/`` is only re-hashed (before/after) for the audit.

Outputs: ``results/observability/summeval/<run_id>/`` (new folder per run, never
overwritten). The signal table holds provenance columns + the allowlisted
runtime-quality features only. Labels are used for offline analysis files and
never written into the table. No LLM, network or paid API is used, and no
operational telemetry is produced (SummEval has none).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import get_dataset_config, load_config, resolve_path
from src.data.summeval_loader import SummEvalIntegrityError, read_manifest, summeval_settings, verify_raw_integrity
from src.evaluation.summeval.data import load_processed
from src.experiment_tracker import generate_experiment_id, get_git_commit
from src.observability import setup_logging
from src.observability.summeval import analysis as A
from src.observability.summeval import integrity as I
from src.observability.summeval import signals as SIG
from src.observability.summeval.features import (
    OPERATIONAL_INTERFACE,
    PROVENANCE_COLUMNS,
    REGISTRY,
    RUNTIME_QUALITY_ALLOWLIST,
    audit_feature_columns,
    feature_metadata,
)
from src.schemas import SummEvalDegradationCase, SummEvalExcludedTransformation

logger = logging.getLogger("src.observability.summeval.run")

PIPELINE_VERSION = "summeval-observability-v1"
TABLE_FILE = "runtime_quality_signals.csv"


class InputIntegrityError(RuntimeError):
    """An input (6C run or processed data) is missing, altered or failed its own audit."""


def obs_settings(config: dict[str, Any]) -> dict[str, Any]:
    o = dict(config.get("summeval_observability") or {})
    fr = o.get("fault_run_dir")
    return {
        "fault_run_dir": resolve_path(fr) if fr else None,
        "results_dir": resolve_path(o.get("results_dir", "results/observability/summeval")),
        "analysis_split": o.get("analysis_split", "train"),
        "redundancy_threshold": float(o.get("redundancy_threshold", 0.9)),
        "suspicious_auc_margin": float(o.get("suspicious_auc_margin", 0.4)),
        "require_raw_check": bool(o.get("require_raw_check", True)),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_hashes(path: Path) -> dict[str, str]:
    return {p.name: _sha256_file(p) for p in sorted(Path(path).iterdir()) if p.is_file()}


def raw_check(raw_dir: Path, settings: dict[str, Any]) -> dict[str, Any]:
    try:
        read_manifest(raw_dir)
    except SummEvalIntegrityError:
        return {"ok": None, "status": "raw manifest not available"}
    return verify_raw_integrity(raw_dir, settings)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def load_fault_run(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    mpath = run_dir / "run_manifest.json"
    if not mpath.exists():
        raise InputIntegrityError(f"No 6C run manifest at {mpath}. Run: python -m src.faults.summeval.run")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    expected = manifest.get("output_files_sha256") or {}
    bad = [f for f, h in expected.items() if not (run_dir / f).exists() or _sha256_file(run_dir / f) != h]
    if not expected or bad:
        raise InputIntegrityError(f"6C run files differ from their manifest: {bad or 'no hashes recorded'}")
    audit = json.loads((run_dir / "integrity_audit.json").read_text(encoding="utf-8"))
    if audit.get("passed") is not True:
        raise InputIntegrityError("the 6C integrity audit did not pass; refusing to use this run")
    cases = [SummEvalDegradationCase.model_validate_json(l)
             for l in (run_dir / "cases.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    excluded = [SummEvalExcludedTransformation.model_validate_json(l)
                for l in (run_dir / "excluded.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    split = json.loads((run_dir / "document_split.json").read_text(encoding="utf-8"))
    doc_split = {d: s for s, ids in split["document_ids"].items() for d in ids}
    return {"dir": run_dir, "manifest": manifest, "cases": cases, "excluded": excluded,
            "split": split, "doc_split": doc_split, "manifest_sha256": _sha256_file(mpath)}


def load_inputs(config: dict[str, Any], fault_run_dir: Path) -> dict[str, Any]:
    fr = load_fault_run(fault_run_dir)
    ds = get_dataset_config(config, "summeval")
    data = load_processed(Path(ds["processed_dir"]), verify=True)
    recorded = (fr["manifest"].get("inputs") or {}).get("input_sha256") or {}
    if recorded != data["provenance"]["input_sha256"]:
        raise InputIntegrityError("processed SummEval files differ from the inputs recorded by the 6C run")
    return {"fault_run": fr, "records": {r.record_id: r for r in data["records"]},
            "documents": data["documents"], "provenance": data["provenance"]}


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------
def build_table(cases: list[SummEvalDegradationCase], documents: dict[str, Any]) -> pd.DataFrame:
    """One row per case: provenance + allowlisted features. No label column is created."""
    rows = []
    for c in sorted(cases, key=lambda x: x.case_id):
        doc = documents.get(c.document_id)
        source = doc.text if doc is not None else None
        sig = SIG.compute_signals(c.modified_summary, source)
        row = {"case_id": c.case_id, "original_case_id": c.original_case_id,
               "original_record_id": c.original_record_id, "document_id": c.document_id,
               "system_id": c.system_id, "split": c.split, "text_sha256": I.sha256_text(c.modified_summary),
               "source_sha256": I.sha256_text(source) if source is not None else None}
        row.update({f: sig[f.removeprefix("rq_")] for f in RUNTIME_QUALITY_ALLOWLIST})
        rows.append(row)
    table = pd.DataFrame(rows, columns=PROVENANCE_COLUMNS + RUNTIME_QUALITY_ALLOWLIST)
    audit_feature_columns([c for c in table.columns if c not in PROVENANCE_COLUMNS])
    return table


def offline_labels(table: pd.DataFrame, cases: list[SummEvalDegradationCase]) -> pd.Series:
    """Degradation type per table row, for OFFLINE analysis only (never written into the table)."""
    t = {c.case_id: c.degradation_type.value for c in cases}
    return table["case_id"].map(t).rename("offline_degradation_type")


def signal_fn(summary, source):
    sig = SIG.compute_signals(summary, source)
    return {f: sig[f.removeprefix("rq_")] for f in RUNTIME_QUALITY_ALLOWLIST}


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def run(config: dict[str, Any], fault_run_dir: Path | None = None, require_raw_check: bool | None = None) -> dict[str, Any]:
    s = obs_settings(config)
    if fault_run_dir is not None:
        s["fault_run_dir"] = Path(fault_run_dir)
    if require_raw_check is not None:
        s["require_raw_check"] = require_raw_check
    if s["fault_run_dir"] is None:
        raise InputIntegrityError("No 6C run configured (summeval_observability.fault_run_dir or --fault-run)")
    ds = get_dataset_config(config, "summeval")
    processed_dir, raw_dir = Path(ds["processed_dir"]), Path(ds["raw_dir"])
    sv = summeval_settings(config)

    before = {"processed": dir_hashes(processed_dir), "fault_run": dir_hashes(s["fault_run_dir"]),
              "raw": raw_check(raw_dir, sv)}
    inp = load_inputs(config, s["fault_run_dir"])
    fr = inp["fault_run"]
    cases, excluded = fr["cases"], fr["excluded"]

    table = build_table(cases, inp["documents"])
    labels = offline_labels(table, cases)
    run_id = generate_experiment_id("summeval_obs")
    out = s["results_dir"] / run_id
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True)
    table.to_csv(out / TABLE_FILE, index=False, na_rep="")
    written = pd.read_csv(out / TABLE_FILE, keep_default_na=True, float_precision="round_trip")  # audit what was actually written

    # ---- analysis (offline) ----
    feats = RUNTIME_QUALITY_ALLOWLIST
    stats = A.summary_statistics(written, feats)
    by_split = A.grouped_distribution(written, feats, written["split"], "split")
    kind = labels.map(lambda t: "original" if t == "none" else "degraded")
    by_type = pd.concat([A.grouped_distribution(written, feats, kind, "original_vs_degraded"),
                         A.grouped_distribution(written, feats, labels, "degradation_type")], ignore_index=True)
    by_type.insert(0, "use", "offline_analysis_only")
    train_mask = written["split"] == s["analysis_split"]
    corr = A.feature_correlations(written[train_mask], feats, s["redundancy_threshold"])
    assoc = A.label_association(written[train_mask].reset_index(drop=True), feats,
                                labels[train_mask].reset_index(drop=True), s["suspicious_auc_margin"])
    correlation = pd.concat([corr, assoc], ignore_index=True, sort=False)
    redundant = A.redundancy_groups(corr)
    suspicious = assoc[assoc["near_deterministic_flag"]][["feature_a", "feature_b", "auc",
                                                          "mirrors_transformation_a_priori"]]
    miss_gap = assoc[assoc["missingness_gap_flag"]][["feature_a", "feature_b", "missing_rate_degraded",
                                                     "missing_rate_original"]]

    # ---- audit ----
    texts = {c.case_id: c.modified_summary for c in cases}
    sources = {d: doc.text for d, doc in inp["documents"].items()}
    expected = (fr["manifest"].get("counts") or {}).get("cases")
    checks = {
        "input_6c_manifest_hashes": {"ok": True, "files_verified": len(fr["manifest"]["output_files_sha256"])},
        "input_6c_audit_passed": {"ok": True},
        "processed_inputs_match_6c_run": {"ok": True, "input_sha256": inp["provenance"]["input_sha256"]},
        "feature_columns_equal_allowlist": I.check_feature_columns(list(written.columns)),
        "signal_function_inputs": I.check_signal_function_inputs(),
        "record_coverage": I.check_coverage(written, cases, excluded, expected),
        "split_integrity": I.check_split(written, fr["doc_split"], cases),
        "source_linkage_and_hashes": I.check_linkage(written, cases, inp["records"], inp["documents"]),
        "deterministic_recompute": I.check_recompute(written, texts, sources, signal_fn),
        "same_text_same_features": I.check_text_identity(written),
        "finite_values": I.check_finite(written),
        "label_not_encoded_in_any_feature": I.check_label_not_encoded(written, labels),
        "no_operational_columns": {"ok": not any(c.startswith("op_") for c in written.columns)},
    }
    after = {"processed": dir_hashes(processed_dir), "fault_run": dir_hashes(s["fault_run_dir"]),
             "raw": raw_check(raw_dir, sv)}
    immut = {
        "processed_data_unchanged": I.check_unchanged(before["processed"], after["processed"]),
        "milestone_6c_run_unchanged": I.check_unchanged(before["fault_run"], after["fault_run"]),
    }
    raw_ok = before["raw"].get("ok") is True and after["raw"].get("ok") is True
    raw_status = "PASS" if raw_ok else ("NOT_AVAILABLE" if before["raw"].get("ok") is None else "FAIL")
    immut["raw_data_unchanged"] = {"ok": raw_ok or (raw_status == "NOT_AVAILABLE" and not s["require_raw_check"]),
                                   "status": raw_status, "required": s["require_raw_check"],
                                   "files_checked": before["raw"].get("files_checked")}
    audit = {"run_id": run_id, "checks": checks, "immutability": immut,
             "passed": all(v["ok"] for v in checks.values()) and all(v["ok"] for v in immut.values())}

    grp = pd.DataFrame({"k": written["text_sha256"] + "|" + written["source_sha256"].fillna(""), "label": labels})
    nlab = grp.groupby("k")["label"].nunique()
    sizes = grp.groupby("k").size()
    summary_dups = {
        "identical_text_groups": int((sizes > 1).sum()),
        "rows_in_identical_text_groups": int(sizes[sizes > 1].sum()),
        "identical_text_groups_with_different_labels": int((nlab > 1).sum()),
        "note": "Rows with the same text and article have identical features by construction. Groups whose rows "
                "carry different injected labels cannot be separated by any runtime signal.",
    }
    summary = {
        "run_id": run_id, "rows": int(len(written)),
        "originals": int((labels == "none").sum()), "degraded": int((labels != "none").sum()),
        "feature_count": len(feats), **stats,
        "redundancy_threshold_abs_spearman_train": s["redundancy_threshold"],
        "redundant_groups_train": redundant,
        "near_deterministic_label_associations_train": suspicious.to_dict("records"),
        "missingness_gap_associations_train": miss_gap.to_dict("records"),
        "analysis_split_for_correlations": s["analysis_split"],
        "duplicate_texts": summary_dups,
        "provenance_leakage_warning": "case_id encodes the degradation type, and case_id != original_case_id "
                                      "exactly for degraded rows; provenance columns must never be used or "
                                      "combined into features.",
        "note": "Descriptive only. Association with injected labels is not evidence of reliability or "
                "factual correctness; no feature was selected using any split.",
    }
    write_outputs(out, run_id, written, stats, summary, by_split, by_type, correlation, audit, s, inp, config)
    logger.info("SummEval observability run %s: %d rows, %d features, audit passed=%s -> %s",
                run_id, len(written), len(feats), audit["passed"], out)
    return {"run_id": run_id, "output_dir": out, "table": written, "labels": labels, "summary": summary,
            "audit": audit, "correlation": correlation}


def _fmt(v: Any, nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return "null"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def render_report(run_id: str, summary: dict[str, Any], audit: dict[str, Any], by_type: pd.DataFrame,
                  s: dict[str, Any], fault_run_id: str) -> str:
    L = [f"# SummEval runtime quality signals: `{run_id}`", "",
         f"Input: Milestone 6C run `{fault_run_id}`. Rows: {summary['rows']} "
         f"({summary['originals']} originals, {summary['degraded']} degraded copies). "
         f"Features: {summary['feature_count']} (runtime_quality allowlist).", "",
         "> These signals are **proxies** computed from the summary text and its source article. They do not "
         "measure factual correctness; lexical overlap does not establish entailment, and readability formulas "
         "are not quality judgements. Injected labels describe a transformation; any association between a "
         "signal and those labels is not evidence that the signal detects real hallucinations or errors.", "",
         "> **Operational telemetry:** SummEval contains no generation telemetry. Latency, tokens, cost, retries "
         "and request status are NOT available and were not produced; transformation run time is not "
         "generation latency. The `runtime_operational` category is an interface only.", "",
         "No LLM, network or paid API was used.", "",
         "## Features (allowlist)", "", "| feature | group | definition | null when |", "|---|---|---|---|"]
    for f in RUNTIME_QUALITY_ALLOWLIST:
        spec = REGISTRY[f]
        L.append(f"| `{f}` | {spec.group} | {spec.definition} | {spec.null_when} |")
    L += ["", "## Missing values and distributions (all rows)", "",
          "| feature | missing % | mean | std | min | median | max |", "|---|---:|---:|---:|---:|---:|---:|"]
    for f, st in summary["features"].items():
        L.append(f"| `{f}` | {_fmt(st['missing_pct'], 2)} | {_fmt(st['mean'])} | {_fmt(st['std'])} | "
                 f"{_fmt(st['min'])} | {_fmt(st['median'])} | {_fmt(st['max'])} |")
    L += ["", f"Constant features: {summary['constant_features'] or 'none'}.", "",
          "## Original vs degraded means (offline analysis only)", "",
          "| feature | " + " | ".join(sorted(by_type[by_type.grouping == 'degradation_type'].group.unique())) + " |",
          "|---|" + "---:|" * by_type[by_type.grouping == "degradation_type"].group.nunique()]
    piv = by_type[by_type.grouping == "degradation_type"].pivot(index="feature", columns="group", values="mean")
    for f in RUNTIME_QUALITY_ALLOWLIST:
        L.append(f"| `{f}` | " + " | ".join(_fmt(piv.loc[f, g]) for g in piv.columns) + " |")
    L += ["", f"## Redundancy (train, |Spearman| >= {summary['redundancy_threshold_abs_spearman_train']})", ""]
    L += [f"- {', '.join(g)}" for g in summary["redundant_groups_train"]] or ["- none"]
    L += ["", f"## Signals that (nearly) reveal a transformation (train AUC >= {0.5 + s['suspicious_auc_margin']:.2f} "
          f"or <= {0.5 - s['suspicious_auc_margin']:.2f}; diagnostic, not selection)", "",
          "| feature | comparison | AUC | mirrors transformation a priori |", "|---|---|---:|---|"]
    for r in summary["near_deterministic_label_associations_train"]:
        L.append(f"| `{r['feature_a']}` | {r['feature_b']} | {_fmt(r['auc'])} | {r['mirrors_transformation_a_priori']} |")
    if summary["missingness_gap_associations_train"]:
        L += ["", "Missingness that differs by >= 20 points between a degradation type and originals (train):", ""]
        L += [f"- `{r['feature_a']}` ({r['feature_b']}): {_fmt(r['missing_rate_degraded'])} vs "
              f"{_fmt(r['missing_rate_original'])}" for r in summary["missingness_gap_associations_train"]]
    d = summary["duplicate_texts"]
    L += ["", "## Duplicate texts", "",
          f"{d['identical_text_groups']} groups ({d['rows_in_identical_text_groups']} rows) share the same text and "
          f"article, so their features are identical; {d['identical_text_groups_with_different_labels']} of these "
          "groups contain different injected labels."]
    L += ["", "## Integrity and leakage audit", "", "| check | result |", "|---|---|"]
    for k, v in audit["checks"].items():
        L.append(f"| {k} | {'PASS' if v['ok'] else 'FAIL'} |")
    for k, v in audit["immutability"].items():
        L.append(f"| {k} | {v['status']} |")
    L += ["", f"**Audit passed: {audit['passed']}**", "", "## Limitations", "",
          "- English-only heuristics (syllables, stopwords); readability is unstable for short texts and null below 5 words.",
          "- Overlap/novelty signals reward extractive copying; abstractive but correct summaries look 'novel', and "
          "copied but misleading text looks 'grounded'.",
          "- Several signals mirror the 6C transformations by construction (see table above); detection results "
          "built on them partly measure the injection mechanism.",
          "- Most SummEval systems output lower-cased, PTB-tokenised text, so casing/punctuation signals partly "
          "identify the system, not quality.",
          "- `case_id` encodes the degradation type, and `case_id != original_case_id` exactly for degraded rows; "
          "provenance columns must never be used as, parsed into, or combined into features.",
          "- Feature distributions of originals are those of 2017-era SummEval systems, not of a modern LLM "
          "application; thresholds learned here may not transfer.", ""]
    return "\n".join(L)


def write_outputs(out, run_id, table, stats, summary, by_split, by_type, correlation, audit, s, inp, config) -> None:
    fr = inp["fault_run"]
    (out / "feature_metadata.json").write_text(json.dumps({
        **feature_metadata(),
        "signals_version": SIG.SIGNALS_VERSION,
        "settings": {"near_empty_max_words": SIG.NEAR_EMPTY_MAX_WORDS,
                     "readability_min_words": SIG.READABILITY_MIN_WORDS,
                     "duplicate_ngram_n": SIG.DUPLICATE_NGRAM_N,
                     "sentence_start_tokens": SIG.SENTENCE_START_TOKENS},
        "language": "en", "operational_interface": [f.name for f in OPERATIONAL_INTERFACE],
    }, indent=2), encoding="utf-8")
    (out / "feature_allowlist.json").write_text(json.dumps({
        "category": "runtime_quality", "features": RUNTIME_QUALITY_ALLOWLIST,
        "provenance_columns_not_features": PROVENANCE_COLUMNS,
        "rule": "Only these columns may be detector inputs. Labels are not in the table; join them from the "
                "6C cases.jsonl by case_id for targets only.",
    }, indent=2), encoding="utf-8")
    (out / "summary_statistics.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    by_split.to_csv(out / "distribution_by_split.csv", index=False)
    by_type.to_csv(out / "distribution_by_case_type.csv", index=False)
    correlation.to_csv(out / "correlation_analysis.csv", index=False)
    (out / "integrity_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    (out / "report.md").write_text(render_report(run_id, summary, audit, by_type, s,
                                                 fr["manifest"].get("fault_run_id")), encoding="utf-8")
    manifest = {
        "run_id": run_id, "created_at": datetime.now(timezone.utc).isoformat(),
        "pipeline_version": PIPELINE_VERSION, "signals_version": SIG.SIGNALS_VERSION,
        "dataset": "summeval", "llm_or_api_calls": 0, "network_calls": 0,
        "operational_telemetry": "not_available (SummEval has no generation telemetry; nothing was simulated)",
        "inputs": {"fault_run_dir": str(fr["dir"]), "fault_run_id": fr["manifest"].get("fault_run_id"),
                   "fault_run_manifest_sha256": fr["manifest_sha256"],
                   "fault_run_is_real_data": fr["manifest"].get("is_real_data"),
                   "processed": inp["provenance"]},
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in s.items()},
        "config_section": config.get("summeval_observability"),
        "rows": int(len(table)), "feature_count": len(RUNTIME_QUALITY_ALLOWLIST),
        "audit_passed": audit["passed"], "git_commit": get_git_commit(),
        "versions": {"python": sys.version.split()[0], "platform": platform.platform(),
                     "pandas": pd.__version__},
        "output_files_sha256": dir_hashes(out),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="SummEval runtime quality signals (no LLM calls)")
    p.add_argument("--config", default=None)
    p.add_argument("--fault-run", default=None, help="Milestone 6C run folder")
    args = p.parse_args(argv)
    config = load_config(args.config)
    setup_logging(config)
    res = run(config, fault_run_dir=resolve_path(args.fault_run) if args.fault_run else None)
    print(f"run: {res['run_id']}\noutput: {res['output_dir']}\nrows: {res['summary']['rows']}  "
          f"features: {res['summary']['feature_count']}\naudit passed: {res['audit']['passed']}")
    return 0 if res["audit"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
