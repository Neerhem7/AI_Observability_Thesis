"""Static charts (PNG) for the detection comparison.

Colours: the first three slots of the validated reference categorical palette
(blue, orange, aqua; all-pairs CVD-safe). Orange/aqua are below 3:1 contrast on
white, so every bar carries a direct value label and every chart has a table
view (comparison_table.csv/.md). Detector colour is fixed per detector, never
by rank. Confusion matrices use one sequential hue (blue) with printed counts.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

DETECTOR_COLORS = {"quality_only": "#257de0", "operational_only": "#f47230", "hybrid": "#00b894"}
DETECTOR_LABELS = {"quality_only": "Quality-only", "operational_only": "Operational-only", "hybrid": "Hybrid"}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#257de0", "#0b3d78"])


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def metric_bars(rows: list[dict], title: str, path: Path, subtitle: str = "") -> Path | None:
    """Grouped bars: precision / recall / F1 per detector. ``rows``: detector, precision, recall, f1."""
    rows = [r for r in rows if r.get("f1") is not None or r.get("recall") is not None]
    if not rows:
        return None
    metrics = ["precision", "recall", "f1"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    width = 0.8 / len(rows)
    x = np.arange(len(metrics))
    for i, r in enumerate(rows):
        vals = [r.get(m) for m in metrics]
        pos = x - 0.4 + width * (i + 0.5)
        bars = ax.bar(pos, [v if v is not None else 0 for v in vals], width * 0.92,
                      color=DETECTOR_COLORS[r["detector"]], label=DETECTOR_LABELS[r["detector"]],
                      edgecolor="white", linewidth=1.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, "n/a" if v is None else f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(x, ["Precision", "Recall", "F1"])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (test split)", color=TEXT_2, fontsize=9)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, color=TEXT)
    if subtitle:
        ax.set_title(subtitle, loc="left", fontsize=8.5, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def ap_bars(rows: list[dict], title: str, path: Path, subtitle: str = "") -> Path | None:
    """Average precision per detector, each with its random-ranking baseline (prevalence) as a tick."""
    rows = [r for r in rows if r.get("average_precision") is not None]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150)
    x = np.arange(len(rows))
    bars = ax.bar(x, [r["average_precision"] for r in rows], 0.55,
                  color=[DETECTOR_COLORS[r["detector"]] for r in rows], edgecolor="white", linewidth=1.5)
    for b, r in zip(bars, rows):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, f"{r['average_precision']:.2f}",
                ha="center", va="bottom", fontsize=8, color=TEXT)
        if r.get("random_ap") is not None:
            ax.hlines(r["random_ap"], b.get_x() - 0.04, b.get_x() + b.get_width() + 0.04, colors=TEXT_2,
                      linestyles=(0, (4, 3)), linewidth=1.2)
    base = next((r["random_ap"] for r in rows if r.get("random_ap") is not None), None)
    if base is not None:
        ax.text(len(rows) - 0.5, base + 0.015, f"random ranking = prevalence ({base:.2f})", fontsize=8,
                color=TEXT_2, ha="right")
    ax.set_xticks(x, [DETECTOR_LABELS[r["detector"]] for r in rows], fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Average precision (PR-AUC)", color=TEXT_2, fontsize=9)
    _style(ax)
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, color=TEXT)
    if subtitle:
        ax.set_title(subtitle, loc="left", fontsize=8.5, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def pr_curves(curves: dict[str, dict | None], baseline: float | None, title: str, path: Path,
              subtitle: str = "") -> Path | None:
    curves = {k: v for k, v in curves.items() if v}
    if not curves:
        return None
    fig, ax = plt.subplots(figsize=(6.2, 4.6), dpi=150)
    for det, c in curves.items():
        ax.step(c["recall"], c["precision"], where="post", color=DETECTOR_COLORS[det], linewidth=2,
                label=DETECTOR_LABELS[det])
    if baseline is not None:
        ax.axhline(baseline, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(0.01, baseline + 0.015, f"random detector (positive rate {baseline:.2f})", fontsize=8, color=TEXT_2)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Recall", color=TEXT_2, fontsize=9)
    ax.set_ylabel("Precision", color=TEXT_2, fontsize=9)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, color=TEXT)
    if subtitle:
        ax.set_title(subtitle, loc="left", fontsize=8.5, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def confusion_matrices(cms: dict[str, dict], title: str, path: Path) -> Path | None:
    cms = {k: v for k, v in cms.items() if v}
    if not cms:
        return None
    fig, axes = plt.subplots(1, len(cms), figsize=(3.3 * len(cms), 3.4), dpi=150, squeeze=False)
    for ax, (det, cm) in zip(axes[0], cms.items()):
        m = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(m, cmap=BLUES, vmin=0, vmax=max(1, m.max()))
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=12,
                        color="#ffffff" if m[i, j] > 0.55 * m.max() else TEXT)
        ax.set_xticks([0, 1], ["pred normal", "pred failure"], fontsize=8, color=TEXT_2)
        ax.set_yticks([0, 1], ["normal", "failure"], fontsize=8, color=TEXT_2)
        ax.set_title(DETECTOR_LABELS[det], fontsize=10, color=TEXT)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def category_recall(rows: dict[str, list[dict]], categories: list[str], title: str, path: Path) -> Path | None:
    """Recall per failure category (grouped bars), detectors in fixed colours."""
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=150)
    x = np.arange(len(categories))
    width = 0.8 / len(rows)
    for i, (det, cats) in enumerate(rows.items()):
        by = {c["failure_type"]: c for c in cats}
        vals = [by.get(c, {}).get("recall") for c in categories]
        pos = x - 0.4 + width * (i + 0.5)
        bars = ax.bar(pos, [v or 0 for v in vals], width * 0.92, color=DETECTOR_COLORS[det],
                      label=DETECTOR_LABELS[det], edgecolor="white", linewidth=1.5)
        for b, v, c in zip(bars, vals, categories):
            n = by.get(c, {}).get("n", 0)
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015,
                    "absent" if not n else f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=TEXT)
    # n per category = largest over detectors (a detector may not see a category, e.g. no response)
    n_max = {c: max((next((x.get("n", 0) for x in cats if x["failure_type"] == c), 0) for cats in rows.values()),
                    default=0) for c in categories}
    ns = [f"{c.replace('_', ' ')}\n(n={n_max[c]})" for c in categories]
    ax.set_xticks(x, ns, fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Recall (share flagged)", color=TEXT_2, fontsize=9)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def coefficient_chart(coefs, detector: str, title: str, path: Path, top: int = 12) -> Path | None:
    if coefs is None or coefs.empty:
        return None
    d = coefs.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(d) + 1.4), dpi=150)
    color = DETECTOR_COLORS[detector]
    ax.barh(d["feature"], d["coefficient_standardised"], color=color, height=0.6)
    for y, v in enumerate(d["coefficient_standardised"]):
        ax.text(v + (0.02 if v >= 0 else -0.02), y, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8, color=TEXT)
    ax.axvline(0, color=TEXT_2, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.set_xlabel("Standardised coefficient (log-odds per SD)", color=TEXT_2, fontsize=9)
    lim = max(0.5, float(np.abs(d["coefficient_standardised"]).max()) * 1.3)
    ax.set_xlim(-lim, lim)
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path
