"""Charts for SummEval detection (PNG). Same palette and style as the QASPER detection
charts (``src.detection.plots``): fixed colour per series, direct value labels,
prevalence shown as the random baseline, a table view in the CSV outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.detection.plots import BLUES, GRID, TEXT, TEXT_2, _style  # noqa: E402

SERIES = {
    "full|logistic_regression": ("#257de0", "LR, full features"),
    "conservative|logistic_regression": ("#f47230", "LR, conservative features"),
    "full|single_feature_rule": ("#00b894", "Single-feature rule, full"),
}


def pr_curves(curves: dict[str, dict | None], prevalence: float, title: str, subtitle: str, path: Path) -> Path | None:
    curves = {k: v for k, v in curves.items() if v and k in SERIES}
    if not curves:
        return None
    fig, ax = plt.subplots(figsize=(6.6, 4.6), dpi=150)
    for k in SERIES:
        if k in curves:
            c = curves[k]
            ax.step(c["recall"], c["precision"], where="post", color=SERIES[k][0], linewidth=2,
                    label=f"{SERIES[k][1]} (AP {c['ap']:.2f})")
    ax.axhline(prevalence, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(0.01, prevalence - 0.04, f"random / always-positive = prevalence ({prevalence:.2f})", fontsize=8,
            color=TEXT_2)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Recall", color=TEXT_2, fontsize=9)
    ax.set_ylabel("Precision", color=TEXT_2, fontsize=9)
    _style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, color=TEXT)
    ax.set_title(subtitle, loc="left", fontsize=8.5, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def ap_full_vs_conservative(rows: list[dict], title: str, subtitle: str, path: Path) -> Path | None:
    """rows: task label, n, prevalence, full/conservative AP and CI. Two fixed-colour bars per task,
    dashed prevalence tick per task (the random/always-positive AP), 95 % document-bootstrap whiskers."""
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    x = np.arange(len(rows))
    w = 0.36
    for j, (fs, key) in enumerate((("full", "full|logistic_regression"),
                                   ("conservative", "conservative|logistic_regression"))):
        color, label = SERIES[key]
        vals = [r[f"{fs}_ap"] for r in rows]
        pos = x + (j - 0.5) * w
        bars = ax.bar(pos, vals, w * 0.92, color=color, label=label, edgecolor="white", linewidth=1.5)
        lo = [r[f"{fs}_ap"] - r[f"{fs}_lo"] if r[f"{fs}_lo"] is not None else 0 for r in rows]
        hi = [r[f"{fs}_hi"] - r[f"{fs}_ap"] if r[f"{fs}_hi"] is not None else 0 for r in rows]
        ax.errorbar(pos, vals, yerr=[lo, hi], fmt="none", ecolor=TEXT_2, elinewidth=0.9, capsize=2.5)
        for b, v, h in zip(bars, vals, hi):
            ax.text(b.get_x() + b.get_width() / 2, v + h + 0.015, f"{v:.2f}", ha="center", va="bottom",
                    fontsize=7.5, color=TEXT)
    for i, r in enumerate(rows):
        ax.hlines(r["prevalence"], i - 0.42, i + 0.42, colors=TEXT_2, linestyles=(0, (4, 3)), linewidth=1.1)
    ax.plot([], [], color=TEXT_2, linestyle=(0, (4, 3)), linewidth=1.1, label="prevalence (random AP)")
    ax.set_xticks(x, [f"{r['label'].replace(' ', chr(10))}\n(n={r['n']})" for r in rows], fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Average precision, test split", color=TEXT_2, fontsize=9)
    _style(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, color=TEXT)
    ax.set_title(subtitle, loc="left", fontsize=8.5, color=TEXT_2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def confusion_matrices(cms: dict[str, dict], title: str, path: Path) -> Path | None:
    if not cms:
        return None
    fig, axes = plt.subplots(1, len(cms), figsize=(3.5 * len(cms), 3.5), dpi=150, squeeze=False)
    for ax, (label, cm) in zip(axes[0], cms.items()):
        m = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(m, cmap=BLUES, vmin=0, vmax=max(1, m.max()))
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=12,
                        color="#ffffff" if m[i, j] > 0.55 * m.max() else TEXT)
        ax.set_xticks([0, 1], ["pred original", "pred degraded"], fontsize=8, color=TEXT_2)
        ax.set_yticks([0, 1], ["original", "degraded"], fontsize=8, color=TEXT_2)
        ax.set_title(label, fontsize=9.5, color=TEXT)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.suptitle(title, x=0.02, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


__all__ = ["pr_curves", "ap_full_vs_conservative", "confusion_matrices", "GRID"]
