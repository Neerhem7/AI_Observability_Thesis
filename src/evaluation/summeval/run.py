"""SummEval evaluation run: automatic metrics vs human ratings (exploratory, full dataset).

Usage::

    python -m src.evaluation.summeval.run                      # settings from config
    python -m src.evaluation.summeval.run --n-boot 200         # faster CIs
    python -m src.evaluation.summeval.run --bertscore          # enable optional BERTScore
    python -m src.evaluation.summeval.run --write-split train=0.6,validation=0.2,test=0.2

Inputs (read-only): ``data/processed/summeval/`` (verified against its manifest).
Outputs: ``results/evaluation/summeval/<evaluation_id>/``. A new folder per run;
existing runs are never overwritten. See ``write_outputs`` for the file list.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import logging
import platform
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import get_dataset_config, load_config, resolve_path
from src.data.summeval_loader import SYSTEM_DESCRIPTIONS
from src.evaluation import make_evaluation_result
from src.evaluation.summeval import correlation as C
from src.evaluation.summeval import human as H
from src.evaluation.summeval import plots
from src.evaluation.summeval.data import DIMENSIONS, GROUPS, load_processed, summary_table
from src.evaluation.summeval.metrics import compute_scores, metric_specs
from src.evaluation.summeval.report import render_report
from src.evaluation.summeval.splits import document_level_split, write_split
from src.experiment_tracker import generate_experiment_id
from src.observability import setup_logging
from src.schemas import SummEvalSummaryEvaluation

logger = logging.getLogger("src.evaluation.summeval.run")

METRIC_LABELS = {
    "rouge1_f_orig": "ROUGE-1 F (orig ref)", "rouge2_f_orig": "ROUGE-2 F (orig ref)",
    "rougeL_f_orig": "ROUGE-L F (orig ref)", "rouge1_f_multi11": "ROUGE-1 F (11 refs)",
    "rouge2_f_multi11": "ROUGE-2 F (11 refs)", "rougeL_f_multi11": "ROUGE-L F (11 refs)",
    "src_unigram_precision": "Source unigram precision", "src_novel_bigram_rate": "Source novel-bigram rate",
    "bertscore_f_orig": "BERTScore F (orig ref)", "bertscore_f_multi11": "BERTScore F (11 refs)",
}


def eval_settings(config: dict[str, Any]) -> dict[str, Any]:
    e = copy.deepcopy((config.get("evaluation") or {}).get("summeval") or {})
    boot = e.get("bootstrap") or {}
    seed = boot.get("seed")
    return {
        "dimensions": tuple(e.get("human_dimensions") or DIMENSIONS),
        "methods": tuple(e.get("correlation_methods") or C.METHODS),
        "levels": tuple(e.get("correlation_levels") or ("summary", "system", "within_document")),
        "human_aggregate": e.get("human_aggregate", "mean"),
        "n_boot": int(boot.get("n_boot", 1000)),
        "seed": int(config["random_seed"] if seed is None else seed),
        "metrics": e.get("metrics") or {},
        "results_dir": resolve_path(e.get("results_dir", "results/evaluation/summeval")),
    }


def _v(pkg: str) -> str | None:
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------
def run_analysis(data: dict[str, Any], s: dict[str, Any], bertscore_fn=None) -> dict[str, Any]:
    t0 = time.time()
    records, documents = data["records"], data["documents"]
    dims = s["dimensions"]
    specs = metric_specs(s["metrics"])
    items = [{"record_id": r.record_id, "summary": r.summary,
              "references": documents[r.document_id].references if r.document_id in documents else [],
              "source": documents[r.document_id].text if r.document_id in documents else None}
             for r in records]
    scores, status = compute_scores(items, specs, s["metrics"].get("bertscore"), bertscore_fn)
    metric_names = [sp.name for sp in specs]
    computed = [m for m in metric_names if status.get(m) == "computed"]

    table = summary_table(records, documents, dims)
    by_id = {r["record_id"]: r for r in scores}
    for row in table:
        sc = by_id[row["record_id"]]
        for k, v in sc.items():
            if k not in ("record_id", "references_used"):
                row[k] = v
        row["_references_used"] = sc["references_used"]
        row["system_type"] = SYSTEM_DESCRIPTIONS.get(row["system_id"], {}).get("type")

    agg = s["human_aggregate"]
    human_cols = [f"{g}_{d}_{agg}" for g in GROUPS for d in dims]
    corr = C.correlation_table(table, computed, human_cols, s["levels"], s["methods"], s["n_boot"], s["seed"])

    # Sensitivity analyses (summary level): same metrics, different data / aggregation.
    sens: list[dict[str, Any]] = []
    first_copies = [r for r in table if r["duplicate_first_copy"]]
    sens += C.correlation_table(first_copies, computed, human_cols, ["summary"], s["methods"],
                                s["n_boot"], s["seed"], analysis="duplicates_first_copy_only")
    non_identical = [r for r in table if not r["crowd_all_identical"]]
    sens += C.correlation_table(non_identical, computed, [c for c in human_cols if c.startswith("crowd")],
                                ["summary"], s["methods"], s["n_boot"], s["seed"],
                                analysis="crowd_excluding_identical_rating_sets")
    alt = "median" if agg == "mean" else "mean"
    sens += C.correlation_table(table, computed, [f"{g}_{d}_{alt}" for g in GROUPS for d in dims],
                                ["summary"], s["methods"], s["n_boot"], s["seed"],
                                analysis=f"{alt}_aggregate")

    # Human-rating analysis
    human = {
        "individual": H.individual_rating_stats(records, dims),
        "individual_by_system": H.individual_rating_stats(records, dims, by="system"),
        "per_summary_aggregate": H.aggregate_stats(table, dims),
        "dispersion": H.within_summary_dispersion(records, dims),
        "expert_vs_crowd": H.expert_crowd_relation(table, dims),
        "duplicates": H.duplicate_rating_consistency(table, dims),
    }

    # Per-system and per-document tables
    sys_extra: dict[str, dict[str, Any]] = {}
    for sid in {r["system_id"] for r in table}:
        sub = [r for r in table if r["system_id"] == sid]
        e: dict[str, Any] = {**{k: v for k, v in SYSTEM_DESCRIPTIONS.get(sid, {}).items()},
                             "share_lowercased": round(sum(r["lowercased"] for r in sub) / len(sub), 3),
                             "share_tokenised": round(sum(r["tokenised"] for r in sub) / len(sub), 3),
                             "mean_summary_words": round(sum(r["summary_words"] for r in sub) / len(sub), 2),
                             "duplicates_of_other_system": sum(1 for r in sub if r["duplicate_group"])}
        for m in computed:
            v = [r[m] for r in sub if r.get(m) is not None]
            e[m] = round(sum(v) / len(v), 4) if v else None
        sys_extra[sid] = e
    per_system = H.per_unit_table(table, "system", sys_extra, dims)
    doc_extra: dict[str, dict[str, Any]] = {}
    for did, doc in documents.items():
        sub = [r for r in table if r["document_id"] == did]
        e = {"news_source": doc.news_source, "source_partition": doc.source_partition,
             "document_words": len(doc.text.split()) if doc.text else None,
             "n_references": len(doc.references),
             "summaries_in_duplicate_groups": sum(1 for r in sub if r["duplicate_group"]),
             "crowd_identical_sets": sum(1 for r in sub if r["crowd_all_identical"])}
        for m in computed:
            v = [r[m] for r in sub if r.get(m) is not None]
            e[f"{m}_mean"] = round(sum(v) / len(v), 4) if v else None
        doc_extra[did] = e
    per_document = H.per_unit_table(table, "document", doc_extra, dims)

    limitations = investigate_limitations(table, human, records, documents, dims)
    return {
        "specs": specs, "status": status, "computed_metrics": computed, "table": table,
        "correlations": corr, "sensitivity": sens, "human": human, "per_system": per_system,
        "per_document": per_document, "limitations": limitations, "human_columns": human_cols,
        "seconds": round(time.time() - t0, 1),
    }


def investigate_limitations(table, human, records, documents, dims) -> dict[str, Any]:
    agg = {(r["group"], r["dimension"]): r for r in human["per_summary_aggregate"]}
    ind = {(r["group"], r["dimension"]): r for r in human["individual"]}
    fmt = pd.DataFrame(table).groupby("system_id")[["lowercased", "tokenised"]].mean().round(3)
    return {
        "rating_skew": {
            f"{g}_{d}": {"share_individual_ratings_5_pct": ind[(g, d)]["pct_5"],
                         "share_summaries_mean_5": agg[(g, d)]["share_at_max_5"],
                         "per_summary_mean_sd": agg[(g, d)]["sd"]}
            for g in GROUPS for d in dims
        },
        "crowd_identical_rating_sets": {
            "summaries": sum(r["crowd_all_identical"] for r in table), "of": len(table)},
        "duplicate_system_outputs": {
            "summaries_in_groups": human["duplicates"]["summaries_in_groups"],
            "groups": human["duplicates"]["duplicate_groups"],
            "extra_copies": sum(1 for r in table if r["duplicate_group"] and not r["duplicate_first_copy"]),
            "rating_consistency": {k: v for k, v in human["duplicates"].items()
                                   if k not in ("summaries_in_groups", "duplicate_groups")},
            "policy": "kept with system identity; a first-copy-only sensitivity analysis is reported",
        },
        "documents": {"n": len(documents),
                      "source_partitions": {k: int(v) for k, v in pd.Series(
                          [d.source_partition for d in documents.values()]).value_counts().items()},
                      "news_sources": {k: int(v) for k, v in pd.Series(
                          [d.news_source for d in documents.values()]).value_counts().items()}},
        "annotator_identities": "not available; positions are list positions only",
        "text_format": {
            "summaries_lowercased": int(sum(r["lowercased"] for r in table)),
            "summaries_tokenised": int(sum(r["tokenised"] for r in table)),
            "by_system": fmt.to_dict(orient="index"),
        },
    }


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
def _csv(df_rows: list[dict[str, Any]], path: Path, columns: list[str] | None = None) -> None:
    df = pd.DataFrame(df_rows)
    if columns:
        df = df[[c for c in columns if c in df.columns] + [c for c in df.columns if c not in columns]]
    for c in df.columns:
        if df[c].map(lambda v: isinstance(v, (list, dict))).any():
            df[c] = df[c].map(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)
    df.to_csv(path, index=False)


def write_outputs(res: dict[str, Any], s: dict[str, Any], data: dict[str, Any], out: Path,
                  evaluation_id: str, config: dict[str, Any], is_real: bool = True) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=False)  # never overwrite a previous run
    figs = out / "figures"
    table = res["table"]
    computed = res["computed_metrics"]
    all_metrics = [sp.name for sp in res["specs"]]

    # Per-summary scores
    score_cols = ["record_id", "document_id", "system_id", "system_type", "news_source"] + all_metrics
    _csv([{k: v for k, v in r.items() if k != "_references_used"} for r in table],
         out / "per_summary_scores.csv", score_cols)
    with (out / "per_summary_evaluations.jsonl").open("w", encoding="utf-8") as f:
        for r in table:
            human_keys = [k for k in r if k.split("_")[0] in GROUPS and k.split("_")[-1] in ("mean", "median", "n")]
            rec = SummEvalSummaryEvaluation(
                evaluation_id=evaluation_id, record_id=r["record_id"], document_id=r["document_id"],
                system_id=r["system_id"], metrics={m: r.get(m) for m in all_metrics},
                references_used=r["_references_used"], human_aggregates={k: r[k] for k in human_keys},
                flags={k: r[k] for k in ("lowercased", "tokenised", "duplicate_group", "duplicate_first_copy",
                                         "crowd_all_identical", "summary_words")},
            )
            f.write(rec.model_dump_json() + "\n")

    # Human ratings
    _csv(res["human"]["individual"], out / "human_rating_stats.csv")
    _csv(res["human"]["per_summary_aggregate"], out / "human_rating_aggregate_stats.csv")
    _csv(res["human"]["individual_by_system"], out / "human_rating_stats_by_system.csv")
    _csv(res["human"]["dispersion"], out / "human_rating_dispersion.csv")
    _csv(res["per_system"], out / "per_system.csv")
    _csv(res["per_document"], out / "per_document.csv")

    corr_cols = ["analysis", "level", "method", "metric", "human_group", "dimension", "r", "ci_low",
                 "ci_high", "ci_excludes_zero", "n", "n_docs", "n_summaries_complete", "n_missing_pairs",
                 "undefined_reason", "n_boot", "n_boot_valid"]
    _csv(res["correlations"], out / "correlations.csv", corr_cols)
    _csv(res["sensitivity"], out / "correlations_sensitivity.csv", corr_cols)
    with (out / "evaluation_results_long.jsonl").open("w", encoding="utf-8") as f:
        for c in res["correlations"]:
            if c["r"] is None or c["method"] not in ("pearson", "spearman", "kendall"):
                continue
            er = make_evaluation_result(
                evaluation_id, "summeval", c["method"], c["r"], sample_id=None,
                evaluator="src.evaluation.summeval",
                details={k: c[k] for k in ("level", "metric", "human_group", "dimension", "n", "n_docs",
                                           "ci_low", "ci_high", "analysis")})
            f.write(er.model_dump_json() + "\n")
    (out / "dataset_limitations.json").write_text(json.dumps(res["limitations"], indent=2, default=str))

    # Figures
    labels = METRIC_LABELS
    plots.rating_distributions(res["human"]["individual"], figs / "human_rating_distributions.png")
    for level in s["levels"]:
        for method in s["methods"]:
            plots.correlation_heatmap(res["correlations"], computed, level, method,
                                      figs / f"correlation_heatmap_{level}_{method}.png", labels)
    for g in GROUPS:
        plots.correlation_ci_plot(res["correlations"], computed, g, "summary", "spearman",
                                  figs / f"correlation_ci_summary_spearman_{g}.png", labels, s["n_boot"])
    if "rouge1_f_multi11" in computed:
        plots.system_scatter(res["per_system"], "rouge1_f_multi11", "expert_relevance_mean",
                             figs / "systems_rouge1_vs_expert_relevance.png", labels,
                             "Systems: ROUGE-1 (11 refs) vs expert relevance")
    if "src_novel_bigram_rate" in computed:
        plots.system_scatter(res["per_system"], "src_novel_bigram_rate", "expert_consistency_mean",
                             figs / "systems_novel_bigrams_vs_expert_consistency.png", labels,
                             "Systems: novel bigrams vs expert consistency")

    metadata = {
        "evaluation_id": evaluation_id,
        "dataset": "summeval",
        "data_kind": "real" if is_real else "test_fixture",
        "analysis_type": "exploratory, full dataset (no held-out split)",
        "inputs": data["provenance"],
        "settings": {k: (list(v) if isinstance(v, tuple) else (str(v) if isinstance(v, Path) else v))
                     for k, v in s.items()},
        "human_aggregation": {
            "primary": f"per-summary {s['human_aggregate']} of each group's available ratings "
                       "(expert: up to 3, crowd: up to 5); expert and crowd never pooled",
            "system_level": "system mean over its summaries of the per-summary aggregate",
            "within_document": "correlation across the 16 systems inside each article, averaged",
        },
        "metrics": [sp.describe() for sp in res["specs"]],
        "metric_status": res["status"],
        "semantic_similarity_note": "No separate sentence-embedding metric: BERTScore (optional) "
        "already covers embedding similarity to the references, and another model download is "
        "not justified for this milestone.",
        "versions": {"python": platform.python_version(), "rouge-score": _v("rouge-score"),
                     "nltk": _v("nltk"), "numpy": _v("numpy"), "scipy": _v("scipy"),
                     "pandas": _v("pandas"), "bert-score": _v("bert-score"), "torch": _v("torch")},
        "runtime_seconds": res["seconds"],
        "not_runtime_signals": "Automatic metrics and human ratings here are offline evaluation "
        "quantities; they must not be used as runtime observability inputs or detector features.",
    }
    (out / "evaluation_metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    if s.get("split_fractions"):
        split = document_level_split([r["document_id"] for r in table], s["split_fractions"], s["seed"])
        write_split(out / "document_split.json", split, s["seed"], s["split_fractions"])
        metadata["document_split"] = {"file": "document_split.json", "seed": s["seed"],
                                      "fractions": s["split_fractions"],
                                      "note": "utility output for future work; not used in this analysis"}
        (out / "evaluation_metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    (out / "evaluation_report.md").write_text(render_report(res, s, metadata), encoding="utf-8")
    hashes = {str(p.relative_to(out)): _sha256(p) for p in sorted(out.rglob("*")) if p.is_file()}
    (out / "output_manifest.json").write_text(json.dumps({"evaluation_id": evaluation_id,
                                                           "files_sha256": hashes}, indent=2))
    return metadata


def run(config: dict[str, Any], n_boot: int | None = None, bertscore: bool = False,
        bertscore_fn=None, is_real: bool = True, split_fractions: dict[str, float] | None = None) -> Path:
    s = eval_settings(config)
    s["split_fractions"] = split_fractions
    if n_boot is not None:
        s["n_boot"] = n_boot
    if bertscore:
        s["metrics"].setdefault("bertscore", {})["enabled"] = True
    ds = get_dataset_config(config, "summeval")
    data = load_processed(ds["processed_dir"])
    res = run_analysis(data, s, bertscore_fn)
    evaluation_id = generate_experiment_id("summeval_eval")
    out = s["results_dir"] / evaluation_id
    write_outputs(res, s, data, out, evaluation_id, config, is_real)
    logger.info("SummEval evaluation %s written to %s (%.0fs)", evaluation_id, out, res["seconds"])
    return out


def parse_fractions(text: str) -> dict[str, float]:
    out = {}
    for part in text.split(","):
        k, v = part.split("=")
        out[k.strip()] = float(v)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="SummEval automatic metrics vs human ratings")
    p.add_argument("--config", default=None)
    p.add_argument("--n-boot", type=int, default=None, help="bootstrap replicates (default from config)")
    p.add_argument("--bertscore", action="store_true", help="enable optional BERTScore (model download)")
    p.add_argument("--write-split", default=None, metavar="NAME=FRAC,...",
                   help="also write a document-level split (e.g. train=0.6,validation=0.2,test=0.2)")
    args = p.parse_args(argv)
    config = load_config(args.config)
    setup_logging(config)
    try:
        fr = parse_fractions(args.write_split) if args.write_split else None
        out = run(config, args.n_boot, args.bertscore, split_fractions=fr)
        print(out)
    except Exception:
        logger.exception("SummEval evaluation failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
