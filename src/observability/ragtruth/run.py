"""RAGTruth runtime-quality signals (Milestone 7B).

Usage::

    python -m src.observability.ragtruth.run

Inputs (read-only, verified before use):
* ``data/raw/ragtruth/`` - re-hashed against the pinned 7A hashes (before and after);
* ``data/processed/ragtruth/`` - every file re-hashed against ``preprocessing_manifest.json``,
  whose recorded input hashes must equal the raw files; counts must match.

Only source records (prompt, source_info) and response TEXT reach the extractor.
Annotations are read for the offline diagnostic only and never written to the
signal table. Output: ``results/observability/ragtruth/<run_id>/`` (new folder per
run). No LLM, network or paid API is used; no operational telemetry is produced.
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

from src.config import load_config, resolve_path
from src.data.ragtruth.download import (
    RESPONSE_FILE,
    SOURCE_FILE,
    RAGTruthIntegrityError,
    ragtruth_settings,
    sha256_file,
    verify_raw_integrity,
)
from src.experiment_tracker import generate_experiment_id, get_git_commit
from src.observability import setup_logging
from src.observability.ragtruth import analysis as A
from src.observability.ragtruth import integrity as I
from src.observability.ragtruth.common import DUPLICATE_NGRAM_N, NEAR_EMPTY_MAX_WORDS, READABILITY_MIN_WORDS
from src.observability.ragtruth.extract import SIGNALS_VERSION, extract_signals
from src.observability.ragtruth.features import (
    ALL_FEATURES,
    ALL_TASKS,
    OPERATIONAL_INTERFACE,
    PROVENANCE_COLUMNS,
    REGISTRY,
    allowlists_doc,
    audit_feature_columns,
    feature_metadata,
    features_for_task,
)
from src.observability.ragtruth.inputs import build_runtime_input
from src.observability.ragtruth.qa import REFUSAL_PATTERNS

logger = logging.getLogger("src.observability.ragtruth.run")

PIPELINE_VERSION = "ragtruth-observability-v1"
TABLE_FILE = "runtime_quality_signals.csv"
PROCESSED_FILES = ("ragtruth_sources.jsonl", "ragtruth_responses.jsonl", "ragtruth_spans.csv",
                   "ragtruth_exclusions.jsonl")
LABEL_COLUMNS = ("derived_hallucination", "quality")  # offline diagnostic only


class InputIntegrityError(RuntimeError):
    """Raw or processed RAGTruth inputs are missing, altered or inconsistent."""


def obs_settings(config: dict[str, Any]) -> dict[str, Any]:
    o = dict(config.get("ragtruth_observability") or {})
    return {
        "results_dir": resolve_path(o.get("results_dir", "results/observability/ragtruth")),
        "expected_total": o.get("expected_total", 17790),
        "analysis_split": o.get("analysis_split", "train"),
        "redundancy_threshold": float(o.get("redundancy_threshold", 0.9)),
        "identification_eta2_threshold": float(o.get("identification_eta2_threshold", 0.25)),
        "require_raw_check": bool(o.get("require_raw_check", True)),
        "annotation_invariance_check": bool(o.get("annotation_invariance_check", True)),
    }


def dir_hashes(path: Path) -> dict[str, str]:
    return {p.name: sha256_file(p) for p in sorted(Path(path).iterdir()) if p.is_file()}


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def load_inputs(config: dict[str, Any], require_raw_check: bool = True) -> dict[str, Any]:
    rs = ragtruth_settings(config)
    raw_dir, proc = Path(rs["raw_dir"]), Path(rs["processed_dir"])
    raw = verify_raw_integrity(raw_dir, rs)
    if require_raw_check and not raw["ok"]:
        raise RAGTruthIntegrityError(f"Raw RAGTruth files failed verification: {raw['missing']} {raw['mismatch']}")
    mpath = proc / "preprocessing_manifest.json"
    if not mpath.exists():
        raise InputIntegrityError(f"No 7A preprocessing manifest at {mpath}. Run: python -m src.data.ragtruth.pipeline preprocess")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    expected = manifest.get("output_files_sha256") or {}
    bad = [f for f in PROCESSED_FILES if f not in expected or not (proc / f).exists()
           or sha256_file(proc / f) != expected[f]]
    if bad:
        raise InputIntegrityError(f"Processed RAGTruth files differ from their 7A manifest: {bad}")
    raw_inputs = {n: sha256_file(raw_dir / n) for n in (RESPONSE_FILE, SOURCE_FILE) if (raw_dir / n).exists()}
    if require_raw_check and raw_inputs != manifest.get("input_files_sha256"):
        raise InputIntegrityError("Processed files were not produced from the current raw files")
    sources = {s["source_id"]: s for s in _jsonl(proc / "ragtruth_sources.jsonl")}
    responses = _jsonl(proc / "ragtruth_responses.jsonl")
    counts = manifest.get("counts") or {}
    if len(responses) != counts.get("responses") or len(sources) != counts.get("sources"):
        raise InputIntegrityError(f"Counts differ from the 7A manifest: {len(responses)} responses, {len(sources)} sources")
    return {"sources": sources, "responses": responses, "manifest": manifest, "manifest_sha256": sha256_file(mpath),
            "raw_check": raw, "raw_dir": raw_dir, "processed_dir": proc}


def context_of(source: dict[str, Any]) -> str | None:
    return build_runtime_input(source, "").context_text


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------
def runtime_view(responses: list[dict[str, Any]]) -> list[tuple[str, str, str]]:
    """The only response fields the feature path reads: (response_id, source_id, response text)."""
    return [(r["response_id"], r["source_id"], r["response"]) for r in responses]


def build_table(responses: list[dict[str, Any]], sources: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Provenance columns + all runtime-quality features. No annotation column is created."""
    meta = {r["response_id"]: (r["task_type"], r["source"], r["model"], r.get("temperature"), r["split"])
            for r in responses}
    rows = []
    for rid, sid, text in runtime_view(responses):
        src = sources[sid]
        inp = build_runtime_input(src, text)
        task, corpus, model, temp, split = meta[rid]
        row = {"response_id": rid, "source_id": sid, "task_type": task, "source_corpus": corpus, "model": model,
               "temperature": temp, "split": split, "response_sha256": I.sha256_text(text),
               "context_sha256": I.sha256_text(inp.context_text)}
        row.update(extract_signals(inp))
        rows.append(row)
    table = pd.DataFrame(rows, columns=PROVENANCE_COLUMNS + ALL_FEATURES)
    audit_feature_columns([c for c in table.columns if c not in PROVENANCE_COLUMNS])
    return table


def offline_labels(responses: list[dict[str, Any]]) -> pd.DataFrame:
    """Annotation fields for OFFLINE diagnostics only (never joined into the signal table)."""
    return pd.DataFrame([{"response_id": r["response_id"], **{k: r.get(k) for k in LABEL_COLUMNS}} for r in responses])


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def run(config: dict[str, Any], require_raw_check: bool | None = None) -> dict[str, Any]:
    s = obs_settings(config)
    if require_raw_check is not None:
        s["require_raw_check"] = require_raw_check
    rs = ragtruth_settings(config)
    before = {"processed": dir_hashes(rs["processed_dir"]),
              "raw": dir_hashes(rs["raw_dir"]) if Path(rs["raw_dir"]).exists() else {}}
    inp = load_inputs(config, s["require_raw_check"])
    sources, responses = inp["sources"], inp["responses"]

    table = build_table(responses, sources)
    run_id = generate_experiment_id("ragtruth_obs")
    out = s["results_dir"] / run_id
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True)
    table.to_csv(out / TABLE_FILE, index=False, na_rep="")
    written = pd.read_csv(out / TABLE_FILE, keep_default_na=True, float_precision="round_trip",
                          dtype={"response_id": str, "source_id": str})

    # ---- analysis (offline) ----
    labels = offline_labels(responses)
    train = written[written["split"] == s["analysis_split"]]
    stats = A.summary_statistics(written)
    by_split, by_task, by_model = (A.distributions(written, b) for b in ("split", "task_type", "model"))
    corr, redundant = A.correlations(train, s["redundancy_threshold"])
    ident = A.identification_risk(train, s["identification_eta2_threshold"])
    correlation = pd.concat([corr.assign(analysis="feature_pair_correlation_train"), ident],
                            ignore_index=True, sort=False)
    diag = A.label_diagnostics(train, labels)

    # ---- audit ----
    prompt_sha = {sid: I.sha256_text(src.get("prompt")) for sid, src in sources.items()}
    checks: dict[str, Any] = {
        "inputs_verified_against_7a_manifest": {"ok": True, "files": list(PROCESSED_FILES),
                                                "manifest_sha256": inp["manifest_sha256"]},
        "feature_columns_equal_allowlists": I.check_feature_columns(list(written.columns)),
        "extractor_receives_runtime_inputs_only": I.check_extractor_structure(),
        "all_responses_accounted_for": I.check_coverage(written, responses, s["expected_total"],
                                                        (inp["manifest"].get("counts") or {}).get("responses")),
        "official_splits_unchanged": I.check_split(written, responses, sources),
        "provenance_hashes": I.check_provenance(written, responses, sources, context_of),
        "deterministic_recompute": I.check_recompute(written, lambda: _roundtrip(build_table(responses, sources), out)),
        "same_runtime_input_same_features": I.check_same_input_same_features(written, prompt_sha),
        "missing_values_handled": I.check_missing_values(written),
        "no_feature_equals_label (diagnostic)": {"ok": True, "diagnostic_only": True,
                                                 "exact_label_reproductions": A.label_equals_feature(written, labels)},
        "no_operational_columns": {"ok": not any(c.startswith("op_") for c in written.columns)},
    }
    if s["annotation_invariance_check"]:
        checks["annotation_changes_do_not_change_features"] = I.check_annotation_invariance(
            written, lambda rs_: _roundtrip(build_table(rs_, sources), out), responses)
    rs_after = verify_raw_integrity(rs["raw_dir"], rs)
    after = {"processed": dir_hashes(rs["processed_dir"]),
             "raw": dir_hashes(rs["raw_dir"]) if Path(rs["raw_dir"]).exists() else {}}
    immut = {"processed_data_unchanged": I.check_unchanged(before["processed"], after["processed"]),
             "raw_data_unchanged": {**I.check_unchanged(before["raw"], after["raw"]),
                                    "pinned_hashes_ok_before": inp["raw_check"]["ok"], "pinned_hashes_ok_after": rs_after["ok"]}}
    if s["require_raw_check"]:
        immut["raw_data_unchanged"]["ok"] = immut["raw_data_unchanged"]["ok"] and inp["raw_check"]["ok"] and rs_after["ok"]
    audit = {"run_id": run_id, "checks": checks, "immutability": immut,
             "passed": all(v["ok"] for v in checks.values()) and all(v["ok"] for v in immut.values())}

    summary = {
        "run_id": run_id, **stats, "feature_count": len(ALL_FEATURES),
        "feature_count_by_task": {t: len(features_for_task(t)) for t in ALL_TASKS},
        "analysis_split": s["analysis_split"],
        "redundancy_threshold_abs_spearman_train": s["redundancy_threshold"],
        "redundant_groups_train": redundant,
        "identification_eta2_threshold": s["identification_eta2_threshold"],
        "task_or_model_identifying_features_train": ident[ident["identification_flag"]][
            ["analysis", "task_type", "feature_a", "eta2"]].to_dict("records"),
        "input_only_features": [f for f in ALL_FEATURES if REGISTRY[f].input_only],
        "note": "Descriptive only. No feature was selected or dropped; label diagnostics are train-only and offline.",
    }
    write_outputs(out, run_id, written, summary, by_split, by_task, by_model, correlation, diag, audit, s, inp, config)
    logger.info("RAGTruth observability run %s: %d rows, %d features, audit passed=%s -> %s",
                run_id, len(written), len(ALL_FEATURES), audit["passed"], out)
    return {"run_id": run_id, "output_dir": out, "table": written, "summary": summary, "audit": audit,
            "correlation": correlation, "diagnostics": diag}


def _roundtrip(table: pd.DataFrame, out: Path) -> pd.DataFrame:
    """Write/read through CSV exactly like the real table, so comparisons see identical floats."""
    tmp = out / ".recompute.tmp.csv"
    table.to_csv(tmp, index=False, na_rep="")
    df = pd.read_csv(tmp, keep_default_na=True, float_precision="round_trip", dtype={"response_id": str, "source_id": str})
    tmp.unlink()
    return df


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
def _fmt(v: Any, nd: int = 3) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return "null"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def render_report(run_id: str, summary: dict[str, Any], audit: dict[str, Any], diag: pd.DataFrame,
                  s: dict[str, Any]) -> str:
    L = [f"# RAGTruth runtime-quality signals: `{run_id}`", "",
         f"Rows: {summary['rows']} responses ({summary['rows_by_task']}); splits {summary['rows_by_split']}. "
         f"Features: {summary['feature_count']} runtime_quality columns; per task "
         f"{summary['feature_count_by_task']} (common + task-specific).", "",
         "> **Proxies, not correctness.** Every signal is computed from the prompt, question, context/source data "
         "and response text an application would see at runtime. Lexical overlap with the context does not "
         "establish that a statement is supported, novelty does not establish a hallucination, and readability "
         "is not quality.", "",
         "> **No operational telemetry.** RAGTruth contains historical responses only: no latency, token counts, "
         "retries, request status or cost. None were produced; preprocessing time is not inference latency. An "
         "operational-only or hybrid experiment needs new, real inference runs.", "",
         "> **No annotations as inputs.** Hallucination labels, spans, offsets, `implicit_true`, `due_to_null`, "
         "annotator comments, `quality` and all `derived_*` fields are absent from the signal table; changing "
         "them all does not change any feature (audit below).", "",
         "## Features", "", "| feature | tasks | definition | null when |", "|---|---|---|---|"]
    for f in ALL_FEATURES:
        sp = REGISTRY[f]
        L.append(f"| `{f}` | {', '.join(sp.tasks) if len(sp.tasks) < 3 else 'all'}{' (input-only)' if sp.input_only else ''} "
                 f"| {sp.definition} | {sp.null_when} |")
    for t in ALL_TASKS:
        b = summary["by_task"][t]
        L += ["", f"## {t}: distributions ({b['rows']} rows)", "",
              "| feature | missing % | mean | std | min | median | max |", "|---|---:|---:|---:|---:|---:|---:|"]
        for f, st in b["features"].items():
            L.append(f"| `{f}` | {_fmt(st['missing_pct'], 2)} | {_fmt(st['mean'])} | {_fmt(st['std'])} | "
                     f"{_fmt(st['min'])} | {_fmt(st['median'])} | {_fmt(st['max'])} |")
        L += ["", f"Constant: {b['constant_features'] or 'none'}. All-null: {b['all_null_features'] or 'none'}.", "",
              f"Redundant groups (train, |Spearman| >= {summary['redundancy_threshold_abs_spearman_train']}):"]
        L += [f"- {', '.join(g)}" for g in summary["redundant_groups_train"][t]] or ["- none"]
    L += ["", f"## Task / model identification risk (train, rank eta² >= {summary['identification_eta2_threshold']})", "",
          "| analysis | task | feature | eta² |", "|---|---|---|---:|"]
    for r in summary["task_or_model_identifying_features_train"]:
        L.append(f"| {r['analysis']} | {r['task_type']} | `{r['feature_a']}` | {_fmt(r['eta2'])} |")
    L += ["", f"Input-only features (identical for the 6 responses of a source): {summary['input_only_features']}."]
    auc = diag[diag["analysis"] == "offline_auc_vs_derived_hallucination_train"].copy()
    auc["dev"] = (auc["auc"] - 0.5).abs()
    L += ["", "## Offline diagnostic: association with the derived hallucination label (train only)", "",
          "Not feature selection and not a detector. AUC 0.5 = no association; values below 0.5 mean lower in "
          "hallucinated responses. Association is not evidence that a signal detects hallucinations "
          "(e.g. length and model identity are confounded with the label).", "",
          "| task | strongest 5 features (AUC) |", "|---|---|"]
    for t in ALL_TASKS:
        top = auc[auc.task_type == t].sort_values("dev", ascending=False).head(5)
        L.append(f"| {t} | " + "; ".join(f"`{r.feature}` {_fmt(r.auc)}" for r in top.itertuples()) + " |")
    ref = diag[diag["analysis"] == "offline_refusal_heuristic_vs_quality_annotation_train"]
    for r in ref.itertuples():
        L.append(f"\nRefusal heuristic `{r.feature}` vs annotated quality (train QA, offline): {r.contingency}")
    L += ["", "## Integrity and leakage audit", "", "| check | result |", "|---|---|"]
    for k, v in audit["checks"].items():
        L.append(f"| {k} | {'PASS' if v['ok'] else 'FAIL'} |")
    for k, v in audit["immutability"].items():
        L.append(f"| {k} | {v['status'] if v['ok'] else 'FAIL'} |")
    L += ["", f"**Audit passed: {audit['passed']}**", "", "## Limitations", "",
          "- English heuristics (tokeniser, stopwords, syllables, refusal patterns).",
          "- QA passages are short snippets; answers may legitimately use general knowledge (RAGTruth labels such "
          "content `implicit_true` but still a hallucination); overlap cannot separate the two.",
          "- Data2txt context is a flattened JSON record; key-name matching misses synonyms, and novel numbers "
          "include legitimate conversions beyond the 12-hour normalisation.",
          "- Summary limits come from the prompt; length-to-limit says nothing about faithfulness.",
          "- Several features identify the task or generator model (table above); per-task models and grouping "
          "by source are required in later detection work.",
          "- `temperature` and `model` are provenance only; temperature varies only for open models.", ""]
    return "\n".join(L)


def write_outputs(out, run_id, table, summary, by_split, by_task, by_model, correlation, diag, audit, s, inp, config):
    (out / "feature_metadata.json").write_text(json.dumps({
        **feature_metadata(), "signals_version": SIGNALS_VERSION,
        "settings": {"near_empty_max_words": NEAR_EMPTY_MAX_WORDS, "readability_min_words": READABILITY_MIN_WORDS,
                     "duplicate_ngram_n": DUPLICATE_NGRAM_N, "qa_refusal_patterns": list(REFUSAL_PATTERNS)},
        "operational_interface": [f.name for f in OPERATIONAL_INTERFACE], "language": "en",
    }, indent=2), encoding="utf-8")
    (out / "feature_allowlists.json").write_text(json.dumps(allowlists_doc(), indent=2), encoding="utf-8")
    (out / "summary_statistics.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    by_split.to_csv(out / "distribution_by_split.csv", index=False)
    by_task.to_csv(out / "distribution_by_task.csv", index=False)
    by_model.to_csv(out / "distribution_by_model.csv", index=False)
    correlation.to_csv(out / "correlation_analysis.csv", index=False)
    d = diag.copy()
    d.insert(0, "use", "offline_diagnostic_only_not_features")
    d.to_csv(out / "offline_label_diagnostics.csv", index=False)
    (out / "integrity_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    (out / "report.md").write_text(render_report(run_id, summary, audit, diag, s), encoding="utf-8")
    manifest = {
        "run_id": run_id, "created_at": datetime.now(timezone.utc).isoformat(),
        "pipeline_version": PIPELINE_VERSION, "signals_version": SIGNALS_VERSION, "dataset": "ragtruth",
        "llm_or_api_calls": 0, "network_calls": 0,
        "operational_telemetry": "not_available (RAGTruth has no generation telemetry; nothing was simulated)",
        "inputs": {"processed_dir": str(inp["processed_dir"]), "raw_dir": str(inp["raw_dir"]),
                   "preprocessing_manifest_sha256": inp["manifest_sha256"],
                   "processed_files_sha256": {k: v for k, v in inp["manifest"]["output_files_sha256"].items()},
                   "raw_input_files_sha256": inp["manifest"].get("input_files_sha256"),
                   "source_commit": inp["manifest"].get("source_commit")},
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in s.items()},
        "config_section": config.get("ragtruth_observability"),
        "rows": int(len(table)), "feature_count": len(ALL_FEATURES), "audit_passed": audit["passed"],
        "git_commit": get_git_commit(),
        "versions": {"python": sys.version.split()[0], "platform": platform.platform(), "pandas": pd.__version__},
        "output_files_sha256": dir_hashes(out),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="RAGTruth runtime-quality signals (no LLM calls)")
    p.add_argument("--config", default=None)
    args = p.parse_args(argv)
    config = load_config(args.config)
    setup_logging(config)
    res = run(config)
    print(f"run: {res['run_id']}\noutput: {res['output_dir']}\nrows: {res['summary']['rows']}  "
          f"features: {res['summary']['feature_count']}\naudit passed: {res['audit']['passed']}")
    return 0 if res["audit"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
