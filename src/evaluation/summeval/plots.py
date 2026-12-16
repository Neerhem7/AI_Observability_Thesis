"""Static charts (PNG) for the SummEval evaluation.

Colours come from the validated reference palette:
- categorical slots blue ``#257de0`` (expert / extractive) and orange ``#f47230`` (crowd / abstractive)
- a diverging blue <-> red scale with a grey midpoint for correlations, so the sign is readable
Orange sits below 3:1 contrast on white, so values are printed directly on the marks,
and every chart has a CSV table view in the same run folder. Colour follows the
entity (expert/crowd, system type), never its rank.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_gray_red", ["#0f4a96", "#519ced", "#efefef", "#f07a7b", "#a82526"])
GROUP_COLORS = {"expert": BLUE, "crowd": ORANGE}
TYPE_COLORS = {"extractive": BLUE, "abstractive": ORANGE}
DIMS = ("coherence", "consistency", "fluency", "relevance")


def _style(ax, grid_axis: str = "y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    if grid_axis:
        getattr(ax, f"{grid_axis}axis").grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _title(fig, title: str, subtitle: str = ""):
    """Title + subtitle placed above the axes at fixed physical offsets (no overlap at any height)."""
    h = fig.get_size_inches()[1]
    top = max(ax.get_position().y1 for ax in fig.axes) if fig.axes else 0.9
    fig.text(0.01, top + 0.42 / h, title, ha="left", va="bottom", fontsize=11, color=TEXT)
    if subtitle:
        fig.text(0.01, top + 0.22 / h, subtitle, ha="left", va="bottom", fontsize=8, color=TEXT_2)


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def rating_distributions(stats: list[dict[str, Any]], path: Path) -> Path:
    """Share of individual ratings 1-5, expert vs crowd, one panel per dimension."""
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4), dpi=150, sharey=True)
    x = np.arange(1, 6)
    for ax, d in zip(axes, DIMS):
        for i, g in enumerate(("expert", "crowd")):
            row = next(s for s in stats if s["group"] == g and s["dimension"] == d)
            vals = [row[f"pct_{k}"] or 0 for k in range(1, 6)]
            bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.36, color=GROUP_COLORS[g],
                          label=g.capitalize(), edgecolor="white", linewidth=1)
            for b, v in zip(bars, vals):
                if v >= 1:
                    ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}", ha="center",
                            va="bottom", fontsize=6, color=TEXT)
        ax.set_title(d.capitalize(), fontsize=9, color=TEXT, loc="left")
        ax.set_xticks(x)
        ax.set_xlabel("Rating", fontsize=8, color=TEXT_2)
        _style(ax)
    axes[0].set_ylabel("% of individual ratings", fontsize=8, color=TEXT_2)
    axes[-1].legend(frameon=False, fontsize=8, loc="upper left")
    axes[0].set_ylim(0, 100)
    fig.subplots_adjust(top=0.78, wspace=0.08)
    _title(fig, "SummEval human ratings: expert vs crowd",
           "Individual ratings (expert n=4,800, crowd n=8,000 per dimension). Table: human_rating_stats.csv")
    return _save(fig, path)


def correlation_heatmap(rows: list[dict[str, Any]], metrics: list[str], level: str, method: str,
                        path: Path, labels: dict[str, str]) -> Path | None:
    sel = [r for r in rows if r["level"] == level and r["method"] == method and r["analysis"] == "primary"]
    if not sel:
        return None
    cols = [(g, d) for g in ("expert", "crowd") for d in DIMS]
    mat = np.full((len(metrics), len(cols)), np.nan)
    for r in sel:
        if r["metric"] in metrics and r["r"] is not None:
            mat[metrics.index(r["metric"]), cols.index((r["human_group"], r["dimension"]))] = r["r"]
    fig, ax = plt.subplots(figsize=(9.5, 0.42 * len(metrics) + 1.8), dpi=150)
    im = ax.imshow(mat, cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, "n/a" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if not np.isnan(v) and abs(v) > 0.55 else TEXT)
    ax.set_xticks(range(len(cols)), [f"{g}\n{d}" for g, d in cols], fontsize=7, color=TEXT_2)
    ax.set_yticks(range(len(metrics)), [labels.get(m, m) for m in metrics], fontsize=7, color=TEXT_2)
    ax.axvline(3.5, color="white", linewidth=3)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.ax.tick_params(labelsize=7, colors=TEXT_2)
    cb.outline.set_visible(False)
    n = {"summary": "n ≤ 1,600 summaries", "system": "n = 16 systems",
         "within_document": "mean over 100 articles"}[level]
    fig.subplots_adjust(top=0.84 if len(metrics) > 6 else 0.78)
    _title(fig, f"{method.capitalize()} correlation with human ratings ({level.replace('_', '-')} level)",
           f"{n}; human score = mean of the group's ratings per summary. Exploratory, full dataset. "
           "Table: correlations.csv")
    return _save(fig, path)


def correlation_ci_plot(rows: list[dict[str, Any]], metrics: list[str], group: str, level: str,
                        method: str, path: Path, labels: dict[str, str], n_boot: int = 1000) -> Path | None:
    sel = {(r["metric"], r["dimension"]): r for r in rows
           if r["level"] == level and r["method"] == method and r["human_group"] == group
           and r["analysis"] == "primary"}
    if not sel:
        return None
    fig, axes = plt.subplots(1, 4, figsize=(12, 0.36 * len(metrics) + 1.6), dpi=150, sharey=True)
    y = np.arange(len(metrics))[::-1]
    color = GROUP_COLORS[group]
    for ax, d in zip(axes, DIMS):
        for yi, m in zip(y, metrics):
            r = sel.get((m, d))
            if not r or r["r"] is None:
                ax.text(0, yi, "n/a", fontsize=7, color=TEXT_2, va="center", ha="center")
                continue
            if r["ci_low"] is not None:
                ax.plot([r["ci_low"], r["ci_high"]], [yi, yi], color=color, linewidth=2, solid_capstyle="round")
            ax.plot(r["r"], yi, "o", color=color, markersize=6, markeredgecolor="white", markeredgewidth=1.5)
            ax.text(1.02, yi, f"{r['r']:.2f}", fontsize=6.5, color=TEXT, va="center",
                    transform=ax.get_yaxis_transform())
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.set_xlim(-0.6, 1.0)
        ax.set_title(d.capitalize(), fontsize=9, color=TEXT, loc="left")
        _style(ax, grid_axis="x")
    axes[0].set_yticks(y, [labels.get(m, m) for m in metrics], fontsize=7)
    fig.subplots_adjust(top=0.86, wspace=0.38)
    _title(fig, f"{method.capitalize()} correlation with {group} ratings, 95% CI ({level}-level)",
           f"Bootstrap resampling source articles ({n_boot:,} replicates). Exploratory, not held-out. "
           "Table: correlations.csv")
    return _save(fig, path)


def system_scatter(per_system: list[dict[str, Any]], metric: str, human: str, path: Path,
                   labels: dict[str, str], title: str = "Systems: automatic metric vs expert rating") -> Path | None:
    pts = [r for r in per_system if r.get(metric) is not None and r.get(human) is not None]
    if not pts:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=150)
    for t in ("extractive", "abstractive"):
        sub = [r for r in pts if r.get("type") == t]
        ax.scatter([r[metric] for r in sub], [r[human] for r in sub], s=64, color=TYPE_COLORS[t],
                   edgecolor="white", linewidth=2, label=t.capitalize(), zorder=3)
    ax.margins(x=0.06, y=0.08)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    _place_labels(fig, ax, [(r[metric], r[human], r["system_id"]) for r in pts])
    ax.set_xlabel(f"{labels.get(metric, metric)} (system mean)", fontsize=8, color=TEXT_2)
    ax.set_ylabel(f"{human.replace('_', ' ')} (system mean, 1–5)", fontsize=8, color=TEXT_2)
    _style(ax, grid_axis="y")
    fig.subplots_adjust(top=0.85)
    _title(fig, title,
           "16 systems, 100 articles each. Table: per_system.csv")
    return _save(fig, path)


def _place_labels(fig, ax, points: list[tuple[float, float, str]], fontsize: float = 7) -> None:
    """Label points without overlap: try offsets (in points) around each marker and keep
    the first one whose text box hits no other label or marker. Far offsets get a leader line."""
    fig.canvas.draw()
    to_disp = ax.transData.transform
    scale = fig.dpi / 72.0
    marker_r = 5 * scale
    disp = [to_disp((x, y)) for x, y, _ in points]
    boxes: list[tuple[float, float, float, float]] = []
    cands = [(6, 3), (6, -11), (-6, 3), (-6, -11), (8, 14), (-8, 14), (8, -22), (-8, -22),
             (22, 0), (-22, 0), (14, 26), (-14, 26), (14, -34), (-14, -34)]

    def overlaps(b):
        if any(not (b[2] < o[0] or b[0] > o[2] or b[3] < o[1] or b[1] > o[3]) for o in boxes):
            return True
        return any(b[0] - marker_r < dx < b[2] + marker_r and b[1] - marker_r < dy < b[3] + marker_r
                   for dx, dy in disp)

    order = sorted(range(len(points)), key=lambda i: (-points[i][1], points[i][0]))
    unplaced: list[str] = []
    for i in order:
        x, y, text = points[i]
        px, py = disp[i]
        w, h = (len(text) * fontsize * 0.72 + 3) * scale, fontsize * 1.35 * scale
        chosen = None
        for ox, oy in cands:
            left = px + ox * scale if ox >= 0 else px + ox * scale - w
            box = (left, py + oy * scale, left + w, py + oy * scale + h)
            if not overlaps(box):
                chosen = (ox, oy)
                break
        if chosen is None:  # no free spot: listed in a note instead of an overlapping label
            unplaced.append(f"{text} ({x:.3g}, {y:.3g})")
            continue
        ox, oy = chosen
        left = px + ox * scale if ox >= 0 else px + ox * scale - w
        boxes.append((left, py + oy * scale, left + w, py + oy * scale + h))
        far = abs(ox) > 10 or abs(oy) > 13
        ax.annotate(text, (x, y), xytext=(ox, oy), textcoords="offset points", fontsize=fontsize,
                    color=TEXT, ha="left" if ox >= 0 else "right", va="bottom",
                    arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.7, shrinkA=0, shrinkB=4)
                    if far else None)
    if unplaced:
        ax.text(0.0, -0.2, "Overlapping, not labelled (x, y): " + "; ".join(unplaced),
                transform=ax.transAxes, fontsize=fontsize, color=TEXT_2, ha="left", va="top", wrap=True)
