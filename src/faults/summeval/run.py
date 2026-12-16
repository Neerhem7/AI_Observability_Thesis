"""SummEval controlled summary degradation run (Milestone 6C).

Usage::

    python -m src.faults.summeval.run                # settings from config (summeval_faults)
    python -m src.faults.summeval.run --seed 7       # another seed

Inputs (read-only): ``data/processed/summeval/`` (verified against its
preprocessing manifest) and, for the audit, ``data/raw/summeval/`` (re-hashed
before and after). Outputs: ``results/faults/summeval/<fault_run_id>/``, a new
folder per run that is never overwritten:

* ``cases.jsonl``           originals (label ``none``) + degraded copies (SummEvalDegradationCase)
* ``excluded.jsonl``        (summary, type) pairs that could not be transformed reliably, with reasons
* ``document_split.json``   document-level split used (all variants of an article stay together)
* ``cases_summary.csv``     one row per case, no text
* ``statistics.json``       counts, success/exclusion rates, length distributions, duplicates
* ``integrity_audit.json``  immutability, linkage, hash, label, contradiction, split, reproducibility checks
* ``report.md``             human-readable report
* ``run_manifest.json``     config, settings, versions, input and output hashes

No LLM, no network and no paid API is used. Injection labels describe the
transformation; they are not human quality judgements.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import platform
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from src.config import get_dataset_config, load_config, resolve_path
from src.data.summeval_loader import SummEvalIntegrityError, read_manifest, summeval_settings, verify_raw_integrity
from src.evaluation.summeval.data import DOCUMENTS_FILE, SUMMARIES_FILE, load_processed
from src.evaluation.summeval.splits import document_level_split, write_split
from src.experiment_tracker import generate_experiment_id, get_git_commit
from src.faults.summeval import build as B
from src.faults.summeval import integrity as I
from src.faults.summeval.text import word_count
from src.faults.summeval.transforms import DegradationSettings
from src.observability import setup_logging
from src.schemas import SummEvalDegradationType as DT

logger = logging.getLogger("src.faults.summeval.run")

DEFAULT_FRACTIONS = {"train": 0.6, "validation": 0.2, "test": 0.2}


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
def fault_settings(config: dict[str, Any]) -> dict[str, Any]:
    f = dict(config.get("summeval_faults") or {})
    seed = f.get("seed")
    t = dict(f.get("transformations") or {})
    s = DegradationSettings(
        min_words_out=int(t.get("min_words_out", 5)),
        min_sentence_words=int(t.get("min_sentence_words", 3)),
        truncation_keep_fraction=float(t.get("truncation_keep_fraction", 0.5)),
        truncation_min_removed_words=int(t.get("truncation_min_removed_words", 3)),
        irrelevant_max_overlap=float(t.get("irrelevant_max_overlap", 0.05)),
        irrelevant_min_words=int(t.get("irrelevant_min_words", 8)),
        irrelevant_max_words=int(t.get("irrelevant_max_words", 40)),
        irrelevant_position=str(t.get("irrelevant_position", "random_boundary")),
        contradiction_methods=tuple(t.get("contradiction_methods") or ("number_substitution", "negation_insertion")),
        negation_support_window=int(t.get("negation_support_window", 2)),
    )
    types = [DT(x) for x in (f.get("degradation_types") or [d.value for d in B.DEGRADATION_TYPES])]
    split = f.get("split") or {}
    split_seed = split.get("seed")
    base_seed = int(config["random_seed"] if seed is None else seed)
    return {
        "seed": base_seed,
        "types": types,
        "transformations": s,
        "include_originals": bool(f.get("include_originals", True)),
        "split_fractions": dict(split.get("fractions") or DEFAULT_FRACTIONS),
        "split_seed": int(base_seed if split_seed is None else split_seed),
        "require_raw_check": bool(f.get("require_raw_check", True)),
        "results_dir": resolve_path(f.get("results_dir", "results/faults/summeval")),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot(processed_dir: Path, raw_dir: Path, settings: dict[str, Any] | None) -> dict[str, Any]:
    """Hashes (and mtimes) of the processed files plus a raw-manifest re-hash."""
    processed = {}
    for name in sorted(p.name for p in Path(processed_dir).iterdir() if p.is_file()):
        p = Path(processed_dir) / name
        processed[name] = {"sha256": _sha256_file(p), "mtime_ns": p.stat().st_mtime_ns, "bytes": p.stat().st_size}
    try:
        read_manifest(raw_dir)
        raw = verify_raw_integrity(raw_dir, settings)
    except SummEvalIntegrityError:
        raw = {"ok": None, "status": "raw manifest not available"}
    return {"processed": processed, "raw": raw}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def _dist(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "std": None, "min": None, "p25": None, "median": None, "p75": None, "max": None}
    a = np.asarray(values, dtype=float)
    q = np.percentile(a, [25, 50, 75])
    return {"n": int(a.size), "mean": round(float(a.mean()), 3), "std": round(float(a.std(ddof=0)), 3),
            "min": float(a.min()), "p25": float(q[0]), "median": float(q[1]), "p75": float(q[2]),
            "max": float(a.max())}


def compute_statistics(cases, excluded, records, documents, split, types) -> dict[str, Any]:
    n_orig = len(records)
    deg = [c for c in cases if c.is_degraded]
    by_type = Counter(c.degradation_type.value for c in deg)
    exc_by_type = Counter(e.degradation_type.value for e in excluded)
    reasons: dict[str, Counter] = defaultdict(Counter)
    for e in excluded:
        reasons[e.degradation_type.value][e.reason] += 1
    per_type = {}
    for t in types:
        tv = t.value
        cs = [c for c in deg if c.degradation_type == t]
        ow = [word_count(c.original_summary) for c in cs]
        mw = [word_count(c.modified_summary) for c in cs]
        oc = [len(c.original_summary) for c in cs]
        mc = [len(c.modified_summary) for c in cs]
        methods = Counter(c.transformation_method for c in cs)
        attempted = by_type[tv] + exc_by_type[tv]
        per_type[tv] = {
            "taxonomy_letter": B.TAXONOMY_LETTER[t],
            "attempted": attempted, "succeeded": by_type[tv], "excluded": exc_by_type[tv],
            "success_rate": round(by_type[tv] / attempted, 4) if attempted else None,
            "exclusion_reasons": dict(sorted(reasons[tv].items())),
            "methods": dict(sorted(methods.items())),
            "original_words": _dist(ow), "modified_words": _dist(mw),
            "word_change": _dist([m - o for o, m in zip(ow, mw)]),
            "original_chars": _dist(oc), "modified_chars": _dist(mc),
        }
    doc_split = {d: s for s, ids in split.items() for d in ids}
    split_counts = {s: {"documents": len(ids),
                        "original_summaries": sum(1 for r in records.values() if doc_split[r.document_id] == s),
                        "cases": sum(1 for c in cases if c.split == s),
                        "degraded_cases": sum(1 for c in deg if c.split == s)} for s, ids in split.items()}
    sys_counts: dict[str, Counter] = defaultdict(Counter)
    for c in cases:
        sys_counts[c.system_id][c.degradation_type.value] += 1
    doc_counts = Counter(c.document_id for c in deg)
    news = Counter(documents[d].news_source for d in doc_counts)
    return {
        "original_summaries": n_orig,
        "original_cases": sum(1 for c in cases if not c.is_degraded),
        "degraded_cases": len(deg),
        "total_cases": len(cases),
        "excluded_transformations": len(excluded),
        "degraded_cases_by_type": dict(sorted(by_type.items())),
        "per_type": per_type,
        "original_summary_words": _dist([word_count(r.summary) for r in records.values()]),
        "splits": split_counts,
        "documents_with_degraded_cases": len(doc_counts),
        "degraded_cases_per_document": _dist(list(doc_counts.values())),
        "documents_by_news_source": dict(sorted(news.items())),
        "cases_by_system_and_type": {s: dict(sorted(v.items())) for s, v in sorted(sys_counts.items())},
        "duplicates": I.duplicate_stats(cases),
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
TAXONOMY_TEXT = {
    DT.INFORMATION_OMISSION: "One sentence (>= min_sentence_words words) is removed, chosen with the case seed. Single-sentence summaries are excluded.",
    DT.CONTRADICTION: "A fact copied from the article is changed: a number with an adjacent anchor word found next to it in the article is replaced by a value absent from the article, or `not` is inserted after an auxiliary verb inside a 5-gram copied from the article (whose negation is absent from the article). Verified lexically against the article; cases without a verifiable contradiction are excluded.",
    DT.IRRELEVANT_INSERTION: "A complete sentence from another article of the same split, with content-word Jaccard overlap <= max_overlap against the target article, is inserted at a sentence boundary, in the summary's surface style (case, tokenisation).",
    DT.REPETITION: "A sentence (>= min_sentence_words words) is duplicated right after itself.",
    DT.TRUNCATION: "Only the first ceil(keep_fraction x words) whitespace tokens are kept (deterministic, no randomness).",
}


def render_report(run_id: str, st: dict[str, Any], audit: dict[str, Any], fs: dict[str, Any]) -> str:
    L = [f"# SummEval controlled summary degradations: `{run_id}`", "",
         "> **Label semantics.** An injected label names the transformation applied to a COPY of a real "
         "SummEval summary. It does not prove that the modified summary is unreliable, and it is not a human "
         "quality judgement. Original SummEval human ratings belong only to the unmodified originals (they stay "
         "in the processed SummEval file and are not copied here). Degraded copies have no human rating. "
         "`quality_evaluation` stays empty until an actual evaluation is run.", "",
         "No LLM, network or paid API was used. Source articles are used only offline, to build and verify "
         "the transformations; they are not runtime observability features.", "",
         "## Taxonomy", ""]
    for t in fs["types"]:
        L.append(f"- **{B.TAXONOMY_LETTER[t]}. `{t.value}`**: {TAXONOMY_TEXT[t]}")
    L += ["", "## Counts", "",
          f"- Original summaries: {st['original_summaries']} (original cases kept: {st['original_cases']})",
          f"- Degraded cases: {st['degraded_cases']}; total cases: {st['total_cases']}",
          f"- Excluded (summary, type) pairs: {st['excluded_transformations']}", "",
          "| type | attempted | succeeded | excluded | success rate | exclusion reasons |",
          "|---|---:|---:|---:|---:|---|"]
    for tv, p in st["per_type"].items():
        rs = "; ".join(f"{k}: {v}" for k, v in p["exclusion_reasons"].items()) or "-"
        L.append(f"| {p['taxonomy_letter']}. {tv} | {p['attempted']} | {p['succeeded']} | {p['excluded']} | "
                 f"{p['success_rate']:.1%} | {rs} |")
    L += ["", "## Length (words), original vs modified", "",
          "| type | orig mean | mod mean | orig median | mod median | mean change | min mod |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for tv, p in st["per_type"].items():
        o, m, d = p["original_words"], p["modified_words"], p["word_change"]
        if o["n"]:
            L.append(f"| {tv} | {o['mean']} | {m['mean']} | {o['median']} | {m['median']} | {d['mean']} | {m['min']} |")
    c = st["per_type"].get(DT.CONTRADICTION.value)
    if c:
        L += ["", "## Contradiction verification", "",
              f"Methods: {c['methods']}. Every stored contradiction was re-verified from scratch against its "
              f"article by the audit ({audit['checks']['contradiction_reverification']['contradictions_reverified']} "
              f"re-verified, {audit['checks']['contradiction_reverification']['violations']} failures). The check is "
              "lexical: the original value or phrase is in the article in the same local context, and the new "
              "value or negated phrase is not. It cannot rule out paraphrased support elsewhere in the article."]
    L += ["", "## Splits (document level)", "", "| split | documents | original summaries | cases | degraded |",
          "|---|---:|---:|---:|---:|"]
    for s, v in st["splits"].items():
        L.append(f"| {s} | {v['documents']} | {v['original_summaries']} | {v['cases']} | {v['degraded_cases']} |")
    d = st["duplicates"]
    L += ["", "## Duplicates", "",
          f"{d['identical_degraded_text_groups']} groups ({d['cases_in_identical_groups']} cases) of identical "
          f"degraded text within a document and type, by type {d['groups_by_type']} "
          f"({d['groups_with_identical_originals']} with identical originals, "
          f"{d['groups_with_different_originals']} with different originals). {d['note']}.", "",
          "## Integrity audit", "", "| check | ok | violations |", "|---|---|---:|"]
    for k, v in audit["checks"].items():
        L.append(f"| {k} | {'PASS' if v['ok'] else 'FAIL'} | {v.get('violations', len(v.get('undocumented_duplicates', [])))} |")
    for k in ("processed_data_unchanged", "raw_data_unchanged"):
        L.append(f"| {k} | {audit[k]['status']} | - |")
    L += ["", f"**Audit passed: {audit['passed']}**", "",
          "## Limitations", "",
          "- Transformations are rule-based. Contradiction verification is lexical and anchored to the source, not semantic entailment.",
          "- Omission removes a sentence, not a semantically delimited information unit.",
          "- Inserted sentences are real article text from other documents. They may be off-topic or sensitive, and are low-overlap by construction rather than judged irrelevant by a human.",
          "- Degraded summaries have no human ratings. Whether a degraded copy is actually worse must be established by a separate quality evaluation.",
          "- SummEval has no official split; the document-level split here is seeded and reproducible.", ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def _versions() -> dict[str, Any]:
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for pkg in ("numpy", "pydantic"):
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = None
    return out


def run(config: dict[str, Any], seed: int | None = None, require_raw_check: bool | None = None) -> dict[str, Any]:
    fs = fault_settings(config)
    if seed is not None:
        fs["seed"] = int(seed)
        fs["split_seed"] = int(seed)
    if require_raw_check is not None:
        fs["require_raw_check"] = require_raw_check
    ds = get_dataset_config(config, "summeval")
    processed_dir, raw_dir = Path(ds["processed_dir"]), Path(ds["raw_dir"])
    sv = summeval_settings(config)

    before = snapshot(processed_dir, raw_dir, sv)
    data = load_processed(processed_dir, verify=True)
    records = {r.record_id: r for r in data["records"]}
    documents = data["documents"]
    split = document_level_split(list(documents), fs["split_fractions"], fs["split_seed"])

    run_id = generate_experiment_id("summeval_faults")
    created = datetime.now(timezone.utc)
    kw = dict(base_seed=fs["seed"], fault_run_id=run_id, created_at=created, types=fs["types"],
              settings=fs["transformations"], include_originals=fs["include_originals"])
    cases, excluded = B.build_cases(data["records"], documents, split, **kw)
    # Independent second build from a fresh load, for the reproducibility check.
    data2 = load_processed(processed_dir, verify=True)
    rebuilt, _ = B.build_cases(data2["records"], data2["documents"], split, **kw)

    checks = I.audit_cases(cases, excluded, records, documents, split, fs["types"], fs["include_originals"],
                           fs["transformations"].min_words_out, rebuilt=rebuilt)
    after = snapshot(processed_dir, raw_dir, sv)
    proc_same = before["processed"] == after["processed"]
    raw_ok = before["raw"].get("ok") is True and after["raw"].get("ok") is True
    raw_status = ("PASS" if raw_ok else "FAIL" if before["raw"].get("ok") is False or after["raw"].get("ok") is False
                  else "NOT_AVAILABLE")
    audit = {
        "fault_run_id": run_id,
        "checks": checks,
        "processed_data_unchanged": {"status": "PASS" if proc_same else "FAIL",
                                     "before": before["processed"], "after": after["processed"],
                                     "matches_preprocessing_manifest": True},
        "raw_data_unchanged": {"status": raw_status, "before": before["raw"], "after": after["raw"],
                               "required": fs["require_raw_check"]},
    }
    audit["passed"] = (all(v["ok"] for v in checks.values()) and proc_same
                       and (raw_ok or (not fs["require_raw_check"] and raw_status == "NOT_AVAILABLE")))
    stats = compute_statistics(cases, excluded, records, documents, split, fs["types"])

    out = fs["results_dir"] / run_id
    write_outputs(out, run_id, cases, excluded, split, stats, audit, fs, data, config, created)
    logger.info("SummEval degradation run %s: %d cases (%d degraded), %d excluded, audit passed=%s -> %s",
                run_id, len(cases), stats["degraded_cases"], len(excluded), audit["passed"], out)
    return {"fault_run_id": run_id, "output_dir": out, "cases": cases, "excluded": excluded,
            "statistics": stats, "audit": audit, "split": split}


def write_outputs(out: Path, run_id, cases, excluded, split, stats, audit, fs, data, config, created) -> None:
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite existing run folder {out}")
    out.mkdir(parents=True)
    with (out / "cases.jsonl").open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(c.model_dump_json() + "\n")
    with (out / "excluded.jsonl").open("w", encoding="utf-8") as f:
        for e in excluded:
            f.write(e.model_dump_json() + "\n")
    write_split(out / "document_split.json", split, fs["split_seed"], fs["split_fractions"])
    cols = ["case_id", "original_case_id", "split", "document_id", "system_id", "original_record_id",
            "is_degraded", "degradation_type", "transformation_method", "human_ratings_apply",
            "original_words", "modified_words", "original_sha256", "modified_sha256", "random_seed"]
    with (out / "cases_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for c in cases:
            w.writerow({"case_id": c.case_id, "original_case_id": c.original_case_id, "split": c.split,
                        "document_id": c.document_id, "system_id": c.system_id,
                        "original_record_id": c.original_record_id, "is_degraded": c.is_degraded,
                        "degradation_type": c.degradation_type.value,
                        "transformation_method": c.transformation_method or "",
                        "human_ratings_apply": c.human_ratings_apply,
                        "original_words": word_count(c.original_summary),
                        "modified_words": word_count(c.modified_summary),
                        "original_sha256": c.original_sha256, "modified_sha256": c.modified_sha256,
                        "random_seed": c.random_seed})
    (out / "statistics.json").write_text(json.dumps(stats, indent=2, default=str), encoding="utf-8")
    (out / "integrity_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    (out / "report.md").write_text(render_report(run_id, stats, audit, fs), encoding="utf-8")
    s = fs["transformations"]
    manifest = {
        "fault_run_id": run_id,
        "created_at": created.isoformat(),
        "framework_version": B.FRAMEWORK_VERSION,
        "dataset": "summeval",
        # Real SummEval only if the raw download manifest exists and re-hashes cleanly.
        "is_real_data": audit["raw_data_unchanged"]["status"] == "PASS",
        "llm_or_api_calls": 0,
        "label_source": "controlled_transformation",
        "label_semantics": "injected labels describe the transformation; they are not human quality judgements",
        "seed": fs["seed"],
        "split": {"unit": "document", "seed": fs["split_seed"], "fractions": fs["split_fractions"]},
        "degradation_types": [t.value for t in fs["types"]],
        "include_originals": fs["include_originals"],
        "transformation_settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in s.__dict__.items()},
        "inputs": data["provenance"],
        "config_section": config.get("summeval_faults"),
        "git_commit": get_git_commit(),
        "versions": _versions(),
        "audit_passed": audit["passed"],
        "counts": {"cases": len(cases), "degraded": stats["degraded_cases"], "excluded": len(excluded)},
        "output_files_sha256": {p.name: _sha256_file(p) for p in sorted(out.iterdir()) if p.is_file()},
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="SummEval controlled summary degradations (no LLM calls)")
    p.add_argument("--config", default=None)
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args(argv)
    config = load_config(args.config)
    setup_logging(config)
    res = run(config, seed=args.seed)
    st, audit = res["statistics"], res["audit"]
    print(f"run: {res['fault_run_id']}\noutput: {res['output_dir']}")
    print(f"cases: {st['total_cases']} (originals {st['original_cases']}, degraded {st['degraded_cases']}), "
          f"excluded: {st['excluded_transformations']}")
    for tv, v in st["per_type"].items():
        print(f"  {v['taxonomy_letter']}. {tv}: {v['succeeded']}/{v['attempted']} {v['exclusion_reasons']}")
    print(f"integrity audit passed: {audit['passed']}")
    return 0 if audit["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
