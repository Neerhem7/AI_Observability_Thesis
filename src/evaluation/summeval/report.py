"""Markdown evaluation report for a SummEval evaluation run."""

from __future__ import annotations

from typing import Any

from src.data.dataset_statistics import markdown_table
from src.evaluation.summeval.data import GROUPS


def _f(v: Any, nd: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def _cell(r: dict[str, Any] | None) -> str:
    if not r or r.get("r") is None:
        return "n/a" + (f" ({r['undefined_reason']})" if r and r.get("undefined_reason") else "")
    ci = f" [{_f(r['ci_low'])}, {_f(r['ci_high'])}]" if r.get("ci_low") is not None else ""
    return f"{_f(r['r'])}{ci}"


def _corr_block(rows, metrics, labels, level, method, group, dims, analysis="primary") -> str:
    idx = {(r["metric"], r["dimension"]): r for r in rows
           if r["level"] == level and r["method"] == method and r["human_group"] == group
           and r["analysis"] == analysis}
    if not idx:
        return "_not computed_"
    body = [[labels.get(m, m), *[_cell(idx.get((m, d))) for d in dims]] for m in metrics]
    any_r = next(iter(idx.values()))
    n_note = f"n = {any_r['n']}" + (f" ({any_r['n_docs']} articles)" if level != "within_document" else
                                    " articles with a defined correlation")
    return markdown_table(["metric", *dims], body) + f"\n\n{n_note}; 95% CI: document-grouped bootstrap " \
        f"({any_r.get('n_boot')} replicates)."


def render_report(res: dict[str, Any], s: dict[str, Any], meta: dict[str, Any]) -> str:
    from src.evaluation.summeval.run import METRIC_LABELS as labels  # avoid import cycle

    dims = list(s["dimensions"])
    metrics = res["computed_metrics"]
    L: list[str] = [
        f"# SummEval evaluation: automatic metrics vs human ratings",
        "",
        f"Evaluation id: `{meta['evaluation_id']}` · data: **{meta['data_kind']}** processed SummEval "
        f"(annotations SHA-256 `{meta['inputs'].get('annotations_sha256')}`) · seed {s['seed']} · "
        f"{s['n_boot']} bootstrap replicates",
        "",
        "> **Scope.** This is an exploratory, descriptive analysis of the full dataset (1,600 summaries of "
        "100 articles), not a held-out evaluation. A correlation with human ratings does not show "
        "that a metric measures factual correctness or reliability. Reference overlap is not "
        "factual correctness. Automatic scores and human ratings here are offline evaluation "
        "quantities, not runtime observability signals.",
        "",
        "## 1. Automatic metrics",
        "",
        markdown_table(["metric", "measures", "references", "implementation", "status"], [
            [labels.get(sp.name, sp.name), sp.measures, sp.reference_set, sp.implementation,
             res["status"].get(sp.name)] for sp in res["specs"]
        ]),
        "",
        "Reference sets: `orig` = reference 0, the original CNN/DailyMail reference; `multi11` = all 11 "
        "references, scored against the best-matching reference per ROUGE type; `source` = the article "
        "(reference-free). Reference indices are stored per score in `per_summary_evaluations.jsonl`.",
        "",
        "Limitations:",
        "",
    ]
    seen = set()
    for sp in res["specs"]:
        if sp.family not in seen:
            seen.add(sp.family)
            L.append(f"- **{sp.family}**: {sp.limitations}")
    L += ["", f"- **semantic similarity**: {meta['semantic_similarity_note']}", ""]

    if not any(sp.family == "bertscore" for sp in res["specs"]):
        L += ["BERTScore is implemented but **disabled** (it needs torch and a ~1.4 GB model download). "
              "To enable it: `pip install -e '.[summeval-models]'`, then `python -m "
              "src.evaluation.summeval.run --bertscore`.", ""]

    # Human ratings
    ind = res["human"]["individual"]
    L += ["## 2. Human ratings", "",
          "Individual ratings (unchanged; expert and crowd kept separate):", "",
          markdown_table(["group", "dimension", "n", "mean", "median", "SD", "IQR", "% rated 5", "% rated 1"],
                         [[r["group"], r["dimension"], r["n"], _f(r["mean"]), r["median"], _f(r["sd"]),
                           r["iqr"], r["pct_5"], r["pct_1"]] for r in ind]),
          "",
          f"Derived per-summary aggregate = {meta['human_aggregation']['primary']}:", "",
          markdown_table(["group", "dimension", "n", "mean", "median", "SD", "IQR", "share with mean = 5"],
                         [[r["group"], r["dimension"], r["n"], _f(r["mean"]), _f(r["median"]), _f(r["sd"]),
                           _f(r["iqr"]), _f(r["share_at_max_5"])] for r in res["human"]["per_summary_aggregate"]]),
          "",
          "Within-summary dispersion (descriptive; annotator identities are unavailable, so this is "
          "**not** annotator-level agreement):", "",
          markdown_table(["group", "dimension", "share all ratings equal", "mean within-summary SD", "mean range"],
                         [[r["group"], r["dimension"], _f(r["share_all_ratings_equal"]),
                           _f(r["mean_within_summary_sd"]), _f(r["mean_range"])] for r in res["human"]["dispersion"]]),
          "",
          "Crowd minus expert (mean of per-summary means): "
          + ", ".join(f"{r['dimension']} {r['mean_crowd_minus_expert']:+.2f}" for r in res["human"]["expert_vs_crowd"]),
          "", "Per-system and per-document rating tables: `per_system.csv`, `per_document.csv`, "
          "`human_rating_stats_by_system.csv`.", ""]

    # Correlations
    L += ["## 3. Correlations with human ratings", "",
          "Human score per summary = the group's mean rating. Expert (3 ratings) and crowd (5 ratings) "
          "are analysed separately and never pooled. Missing values: pairwise complete cases; n is "
          "reported per table (there are no missing ratings and no missing ROUGE scores in this data). "
          "A correlation with a constant input is reported as n/a, not 0.", ""]
    level_text = {
        "summary": "Summary level: pooled over all summaries. The 16 summaries of an article are not "
                   "independent, so the CIs resample articles.",
        "system": "System level: system means (n = 16). The CIs resample articles and recompute the "
                  "system means, so they reflect the article sample only. The 16 systems are treated as "
                  "fixed, and with n = 16 a few systems can drive the result.",
        "within_document": "Within-document: the correlation across the 16 systems inside each article, "
                           "averaged over articles. Removes article-level difficulty.",
    }
    for level in s["levels"]:
        for method in s["methods"]:
            for g in GROUPS:
                L += [f"### {level.replace('_', '-')} level · {method.capitalize()} · {g} ratings", "",
                      level_text[level], "",
                      _corr_block(res["correlations"], metrics, labels, level, method, g, dims), ""]

    # Sensitivity
    L += ["## 4. Sensitivity analyses (summary level, Spearman)", "",
          "Each row: change in Spearman r against the primary analysis for the same metric and human "
          "column (mean |Δr| and max |Δr| over metrics).", ""]
    prim = {(r["metric"], r["human_aggregate"].rsplit("_", 1)[0]): r["r"] for r in res["correlations"]
            if r["level"] == "summary" and r["method"] == "spearman"}
    sens_rows = []
    for analysis in sorted({r["analysis"] for r in res["sensitivity"]}):
        for g in GROUPS:
            for d in dims:
                deltas = [abs(r["r"] - prim[(r["metric"], f"{g}_{d}")]) for r in res["sensitivity"]
                          if r["analysis"] == analysis and r["method"] == "spearman" and r["human_group"] == g
                          and r["dimension"] == d and r["r"] is not None
                          and prim.get((r["metric"], f"{g}_{d}")) is not None]
                n = next((r["n"] for r in res["sensitivity"] if r["analysis"] == analysis
                          and r["human_group"] == g and r["dimension"] == d), None)
                if deltas:
                    sens_rows.append([analysis, g, d, n, _f(sum(deltas) / len(deltas), 3), _f(max(deltas), 3)])
    L += [markdown_table(["analysis", "group", "dimension", "n", "mean |Δr|", "max |Δr|"], sens_rows), "",
          "Full values: `correlations_sensitivity.csv`.", ""]

    # Per-system
    L += ["## 5. Per-system view", ""]
    show = [m for m in ("rouge1_f_multi11", "rouge2_f_multi11", "src_novel_bigram_rate") if m in metrics]
    L += [markdown_table(
        ["system", "type", *[labels[m] for m in show], *[f"expert {d}" for d in dims], "% lowercased",
         "% tokenised", "dup. outputs"],
        [[r["system_id"], r.get("type"), *[_f(r.get(m), 3) for m in show],
          *[_f(r.get(f"expert_{d}_mean")) for d in dims], _f(100 * r["share_lowercased"], 0),
          _f(100 * r["share_tokenised"], 0), r["duplicates_of_other_system"]] for r in res["per_system"]]), ""]

    # Limitations
    lim = res["limitations"]
    sk = lim["rating_skew"]
    dup = lim["duplicate_system_outputs"]
    L += ["## 6. Dataset limitations (measured in this run)", "",
          f"- **Ceiling effects:** {sk['expert_consistency']['share_individual_ratings_5_pct']}% of expert "
          f"consistency ratings and {sk['expert_fluency']['share_individual_ratings_5_pct']}% of expert "
          f"fluency ratings are 5. The per-summary expert mean is exactly 5 for "
          f"{_f(100 * sk['expert_consistency']['share_summaries_mean_5'], 1)}% (consistency) and "
          f"{_f(100 * sk['expert_fluency']['share_summaries_mean_5'], 1)}% (fluency) of summaries. The range "
          "is restricted and there are many ties, so correlations for these dimensions mostly reflect the "
          "few low-rated summaries. They are not binarised.",
          f"- **Identical crowd rating sets:** {lim['crowd_identical_rating_sets']['summaries']} of "
          f"{lim['crowd_identical_rating_sets']['of']} summaries got the same ratings from all 5 crowd "
          "workers on all four dimensions. See the crowd-only sensitivity analysis.",
          f"- **Duplicate system outputs:** {dup['summaries_in_groups']} summaries in {dup['groups']} groups "
          f"({dup['extra_copies']} extra copies) are identical to another system's summary of the same "
          "article. They are kept with their system identity. Their metric scores are identical by "
          "construction, but their human ratings are not always identical: "
          + ", ".join(f"{k}: {v['groups_with_identical_aggregate']}/{dup['groups']} groups identical"
                      for k, v in dup["rating_consistency"].items() if k.startswith("expert")) + ".",
          f"- **Small sample:** {lim['documents']['n']} articles ("
          + ", ".join(f"{k} {v}" for k, v in lim["documents"]["news_sources"].items())
          + "), all from the " + ", ".join(lim["documents"]["source_partitions"])
          + " partition. The CIs resample articles; system-level results rest on 16 points.",
          "- **No annotator identities:** annotator-level agreement and annotator bias cannot be estimated. "
          "Only within-summary dispersion is reported.",
          f"- **Text format:** {lim['text_format']['summaries_lowercased']} summaries are lower-cased and "
          f"{lim['text_format']['summaries_tokenised']} look tokenised (e.g. `team 's`). The ROUGE "
          "tokenizer lower-cases and drops punctuation, so this does not change ROUGE scores. Raw "
          "texts are unchanged.",
          "- **Exploratory:** no split was used. A document-level split utility exists "
          "(`src/evaluation/summeval/splits.py`) for future held-out work.", ""]

    L += ["## 7. Files", "",
          "`per_summary_scores.csv`, `per_summary_evaluations.jsonl`, `human_rating_*.csv`, "
          "`per_system.csv`, `per_document.csv`, `correlations.csv`, `correlations_sensitivity.csv`, "
          "`evaluation_results_long.jsonl`, `dataset_limitations.json`, `evaluation_metadata.json`, "
          "`output_manifest.json`, `figures/*.png`.", ""]
    return "\n".join(L)
