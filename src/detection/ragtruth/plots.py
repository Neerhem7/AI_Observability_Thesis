"""Charts for RAGTruth detection (PNG), in the style of the earlier detection charts
(``src.detection.plots``): fixed colour per series, prevalence drawn as the random
baseline, values in the CSV outputs as the table view."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.detection.metrics import average_precision, pr_curve  # noqa: E402
from src.detection.plots import BLUES, TEXT, TEXT_2, _style  # noqa: E402

TASKS = ("QA", "Summary", "Data2txt")
FAMILY_LABELS = {"common": "common", "task_specific": "task-\nspecific", "full": "full",
                 "full_minus_model_identifying": "full −\nmodel-id.", "full_minus_task_identifying": "full −\ntask-id.",
                 "full_minus_input_only": "full −\ninput-only"}
GEN_LABELS = {"gpt-3.5-turbo-0613": "GPT-3.5", "gpt-4-0613": "GPT-4", "llama-2-13b-chat": "Llama-2\n13B",
              "llama-2-70b-chat": "Llama-2\n70B", "llama-2-7b-chat": "Llama-2\n7B", "mistral-7B-instruct": "Mistral\n7B"}
SERIES = {  # same three hues, same order as the QASPER / SummEval detection charts
    "full|logistic_regression": ("#257de0", "LR, full allowlist"),
    "full_minus_model_identifying|logistic_regression": ("#f47230", "LR, without model-identifying features"),
    "full|single_feature_rule": ("#00b894", "Single-feature rule (full)"),
}


def pr_curves(curves: dict[str, dict], prevalence: dict[str, float], path: Path, title: str) -> Path | None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=150, sharey=True)
    drawn = False
    for ax, task in zip(axes, TASKS):
        for key, (color, label) in SERIES.items():
            c = curves.get(f"{task}|{key}")
            if c is None:
                continue
            pc = pr_curve(c["y"], c["score"])
            if pc is None:
                continue
            drawn = True
            ax.step(pc["recall"], pc["precision"], where="post", color=color, linewidth=2,
                    label=f"{label} (AP {average_precision(c['y'], c['score']):.2f})")
        p = prevalence.get(task)
        if p is not None:
            ax.axhline(p, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
            ax.text(0.01, p - 0.045, f"prevalence {p:.2f}", fontsize=8, color=TEXT_2, ha="left")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Recall", color=TEXT_2, fontsize=9)
        ax.set_title(task, loc="left", fontsize=10, color=TEXT)
        _style(ax)
        ax.legend(frameon=False, fontsize=7.5, loc="lower left" if task == "Data2txt" else "upper right")
    axes[0].set_ylabel("Precision", color=TEXT_2, fontsize=9)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    if not drawn:
        plt.close(fig)
        return None
    fig.savefig(path)
    plt.close(fig)
    return path


def confusion_matrices(cms: dict[str, dict], path: Path, title: str) -> Path | None:
    """cms: {"<task>|<operating point>": {tn, fp, fn, tp}} laid out tasks x operating points."""
    ops = sorted({k.split("|")[1] for k in cms})
    if not cms:
        return None
    fig, axes = plt.subplots(len(ops), 3, figsize=(10.5, 3.3 * len(ops)), dpi=150, squeeze=False)
    for i, op in enumerate(ops):
        for j, task in enumerate(TASKS):
            ax = axes[i][j]
            cm = cms.get(f"{task}|{op}")
            if cm is None:
                ax.axis("off")
                continue
            m = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
            ax.imshow(m, cmap=BLUES, vmin=0, vmax=max(1, m.max()))
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, str(m[a, b]), ha="center", va="center", fontsize=12,
                            color="#ffffff" if m[a, b] > 0.55 * m.max() else TEXT)
            ax.set_xticks([0, 1], ["pred. no halluc.", "pred. halluc."], fontsize=8, color=TEXT_2)
            ax.set_yticks([0, 1], ["no halluc.", "halluc."], fontsize=8, color=TEXT_2)
            ax.set_title(f"{task}: {op.replace('_', ' ')}", fontsize=9.5, color=TEXT)
            for s in ax.spines.values():
                s.set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def ap_by_family(rows: list[dict], path: Path, title: str) -> Path | None:
    """rows: task, family, ap, lo, hi, prevalence (LR, primary target). One bar colour (families
    are ordinal labels on the axis, not series); dashed tick = prevalence per task."""
    if not rows:
        return None
    fams = list(dict.fromkeys(r["family"] for r in rows))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), dpi=150, sharey=True)
    for ax, task in zip(axes, TASKS):
        rs = [r for r in rows if r["task"] == task]
        x = np.arange(len(rs))
        vals = [r["ap"] for r in rs]
        ax.bar(x, vals, 0.7, color="#257de0", edgecolor="white", linewidth=1.5)
        lo = [r["ap"] - r["lo"] if r["lo"] is not None else 0 for r in rs]
        hi = [r["hi"] - r["ap"] if r["hi"] is not None else 0 for r in rs]
        ax.errorbar(x, vals, yerr=[lo, hi], fmt="none", ecolor=TEXT_2, elinewidth=0.9, capsize=2.5)
        for xi, v, h in zip(x, vals, hi):
            ax.text(xi, v + h + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
        if rs:
            ax.axhline(rs[0]["prevalence"], color=TEXT_2, linewidth=1.1, linestyle=(0, (4, 3)))
            ax.text(len(rs) - 0.5, rs[0]["prevalence"] + 0.015, "prevalence", fontsize=7.5, color=TEXT_2, ha="right")
        ax.set_xticks(x, [FAMILY_LABELS.get(r["family"], r["family"]) for r in rs], fontsize=7.5)
        ax.set_ylim(0, 1.1)
        ax.set_title(task, loc="left", fontsize=10, color=TEXT)
        _style(ax)
    axes[0].set_ylabel("Average precision (test), 95% source-bootstrap CI", color=TEXT_2, fontsize=8.5)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    del fams
    return path


def ap_by_generator(rows: list[dict], path: Path, title: str) -> Path | None:
    """rows: task, generator, ap_full, ap_reduced, prevalence. Dots per generator; grey tick = prevalence."""
    if not rows:
        return None
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), dpi=150, sharey=True)
    for ax, task in zip(axes, TASKS):
        rs = [r for r in rows if r["task"] == task]
        x = np.arange(len(rs))
        ax.scatter(x - 0.12, [r["ap_full"] for r in rs], s=60, color=SERIES["full|logistic_regression"][0],
                   edgecolor="white", linewidth=2, zorder=3, label="LR, full allowlist")
        ax.scatter(x + 0.12, [r["ap_reduced"] for r in rs], s=60,
                   color=SERIES["full_minus_model_identifying|logistic_regression"][0], edgecolor="white",
                   linewidth=2, zorder=3, label="LR, without model-identifying features")
        ax.hlines([r["prevalence"] for r in rs], x - 0.3, x + 0.3, colors=TEXT_2, linestyles=(0, (4, 3)),
                  linewidth=1.1, label="prevalence (random AP)")
        ax.set_xticks(x, [GEN_LABELS.get(r["generator"], r["generator"]) for r in rs], fontsize=7.5)
        ax.set_ylim(0, 1.05)
        ax.set_title(task, loc="left", fontsize=10, color=TEXT)
        _style(ax)
    axes[0].set_ylabel("Average precision (test, per generator)", color=TEXT_2, fontsize=9)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8, loc="upper right", ncol=3)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)
    return path
