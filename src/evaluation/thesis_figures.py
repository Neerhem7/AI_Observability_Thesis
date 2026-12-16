"""Thesis figures (read-only; no API calls). Run from the repository root:

    python -m src.evaluation.thesis_figures --out thesis/figures

Plots only numbers already reported in the evidence documents, the exploratory-analysis JSON and the
raw run files. Labels are read only to colour points; nothing is modelled here.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.pilot_exploratory_analysis import load_pilot, _jsonl

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e3e3e3"

plt.rcParams.update({
    "font.family": "serif", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def _save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def fig_summeval(out):
    # Table tab:res-summeval-cat (from THESIS_RESULTS_TABLES / SummEval detection report)
    cats = ["Omission", "Contradiction", "Irrelevant\ninsertion", "Repetition", "Truncation"]
    prev = [0.490, 0.457, 0.500, 0.500, 0.498]
    full = [(0.867, .84, .90), (0.727, .62, .83), (0.995, .99, 1.00), (1.000, 1.00, 1.00), (0.992, .99, 1.00)]
    cons = [(0.744, .72, .78), (0.670, .60, .74), (0.750, .71, .80), (0.535, .53, .55), (0.942, .91, .97)]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    x = np.arange(len(cats))
    for i, p in enumerate(prev):
        ax.plot([i - .32, i + .32], [p, p], color=INK2, ls="--", lw=1.2, label="Prevalence" if i == 0 else None)
    for data, dx, c, lab, m in [(full, -.12, BLUE, "Full features", "o"), (cons, .12, ORANGE, "Conservative features", "s")]:
        v = np.array(data)
        ax.errorbar(x + dx, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt=m, color=c, ms=6,
                    capsize=2.5, lw=1.4, label=lab)
    ax.set_xticks(x, cats)
    ax.set_ylabel("Average precision")
    ax.set_ylim(0.4, 1.03)
    ax.legend(loc="lower left", ncol=3, fontsize=8.5, bbox_to_anchor=(0, 1.0))
    _save(fig, out, "summeval_by_degradation")


def fig_ragtruth(out):
    # Table tab:res-ragtruth
    tasks = ["Question answering", "Summarisation", "Data-to-text"]
    prev = [0.178, 0.227, 0.643]
    prior = [0.294, 0.467, 0.864]
    lr = [(0.541, 0.438, 0.633), (0.410, 0.356, 0.478), (0.857, 0.826, 0.886)]
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    y = np.arange(len(tasks))[::-1]
    v = np.array(lr)
    ax.scatter(prev, y, marker="|", s=260, color=INK2, lw=2, label="Prevalence", zorder=3)
    ax.scatter(prior, y, marker="D", s=40, color=ORANGE, label="Generator-identity prior", zorder=3)
    ax.errorbar(v[:, 0], y, xerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", color=BLUE, ms=6,
                capsize=2.5, lw=1.4, label="Quality-only detector (LR)", zorder=4)
    ax.set_yticks(y, tasks)
    ax.set_xlabel("Average precision")
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", ncol=3, fontsize=8.5, bbox_to_anchor=(0, 1.0))
    _save(fig, out, "ragtruth_vs_prior")


def fig_families(out, res):
    det = res["detection_summary_task"]
    fam = [("quality_only", "Quality-only", BLUE), ("operational_only", "Operational-only", ORANGE),
           ("hybrid", "Hybrid", AQUA)]
    fig, ax = plt.subplots(figsize=(6.0, 2.3))
    for i, (k, lab, c) in enumerate(fam):
        f = det["families"][k]
        a, (lo, hi) = f["ap_of_mean_score"], f["ap_ci"]
        yy = 2 - i
        ax.errorbar(a, yy, xerr=[[a - lo], [hi - a]], fmt="o", color=c, ms=7, capsize=3, lw=1.6)
        ax.annotate(f"{a:.3f}", (hi, yy), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=8.5, color=INK)
    ax.axvline(det["prevalence"], color=INK2, ls="--", lw=1.2)
    ax.annotate(f"Prevalence {det['prevalence']:.3f}", (det["prevalence"], 2.45), xytext=(4, 0),
                textcoords="offset points", fontsize=8.5, color=INK2)
    ax.set_yticks([2, 1, 0], [f[1] for f in fam])
    ax.set_ylim(-0.5, 2.7)
    ax.set_xlim(0, 0.7)
    ax.set_xlabel("Average precision (out-of-fold, 95% bootstrap CI)")
    ax.grid(axis="y", visible=False)
    _save(fig, out, "exploratory_families")


def fig_pilot_strip(out, root):
    rows, y, _ = load_pilot(root)
    r, lab = rows["Summary"], np.array(y["Summary"])
    lat = np.array([x["telemetry"].end_to_end_latency_ms for x in r]) / 1000
    tok = np.array([x["telemetry"].output_tokens for x in r])
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.6))
    for ax, v, name in [(axes[0], tok, "Output tokens"), (axes[1], lat, "End-to-end latency (s)")]:
        for g, c, txt in [(0, BLUE, f"Not hallucinated\n(n={int((lab == 0).sum())})"),
                          (1, ORANGE, f"Hallucinated\n(n={int((lab == 1).sum())})")]:
            vv = v[lab == g]
            ax.scatter(g + rng.uniform(-.13, .13, len(vv)), vv, s=22, color=c, alpha=.85,
                       edgecolor="white", lw=.6, zorder=3)
            m = np.median(vv)
            ax.plot([g - .25, g + .25], [m, m], color=INK, lw=1.6, zorder=4)
        ax.set_xticks([0, 1], [f"Not\nhallucinated\n(n={int((lab == 0).sum())})",
                               f"Hallucinated\n\n(n={int((lab == 1).sum())})"], fontsize=8.5)
        ax.set_xlim(-.6, 1.6)
        ax.set_title(name, fontsize=10, color=INK)
        ax.grid(axis="x", visible=False)
    _save(fig, out, "pilot_operational_strip")


def fig_qasper(out, root):
    recs = {d["question_id"]: d for d in _jsonl(root / "results/experiments/qasper/baseline/"
                                                  "qasper_baseline_20261216T180345Z_ce3a07/qa_records.jsonl")}
    pq = root / "results/experiment_design/qasper/real_baseline_per_question_scores.csv"
    rows = [r for r in csv.DictReader(open(pq)) if r["answer_f1_answered"] != ""]
    tok = np.array([recs[r["question_id"]]["operational_signals"]["output_tokens"] for r in rows])
    f1 = np.array([float(r["answer_f1_answered"]) for r in rows])
    na = np.array([recs[r["question_id"]]["quality_signals"]["answerability_claim"] == "not_answerable"
                   for r in rows])
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.scatter(tok[~na], f1[~na], s=26, color=BLUE, edgecolor="white", lw=.6,
               label=f"Claimed answerable (n={int((~na).sum())})", zorder=3)
    ax.scatter(tok[na], f1[na], s=30, marker="s", color=ORANGE, edgecolor="white", lw=.6,
               label=f"Claimed not answerable (n={int(na.sum())})", zorder=3)
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullLocator, ScalarFormatter
    ax.xaxis.set_major_locator(FixedLocator([30, 50, 100, 200, 400]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlabel("Output tokens (log scale)")
    ax.set_ylabel("Answer-F1")
    ax.set_ylim(-0.04, 1.04)
    ax.legend(loc="lower left", ncol=2, fontsize=8.5, bbox_to_anchor=(0, 1.0))
    _save(fig, out, "qasper_tokens_vs_f1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="thesis/figures")
    ap.add_argument("--root", default=".")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = json.loads((root / "results/experiment_design/hybrid/pilot_exploratory_analysis.json").read_text())
    fig_summeval(out)
    fig_ragtruth(out)
    fig_families(out, res)
    fig_pilot_strip(out, root)
    fig_qasper(out, root)
    print("written:", sorted(p.name for p in out.glob("*.pdf")))


if __name__ == "__main__":
    main()
