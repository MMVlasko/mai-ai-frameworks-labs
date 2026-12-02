from __future__ import annotations

import matplotlib

import matplotlib.pyplot as plt

PALETTE = [
    "#4C72B0", "#DD8452", "#55A868", "#C44E52",
    "#8172B3", "#937860", "#DA8BC3", "#8C8C8C",
]


def setup() -> None:
    """Применяет единый стиль ко всем графикам ноутбука."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "figure.figsize": (8, 5),
        "figure.dpi": 110,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "legend.frameon": False,
    })


def bar_compare(labels, values, title, ylabel, baseline=None, ax=None, color="#4C72B0"):
    """Столбчатая диаграмма сравнения вариантов модели."""
    ax = ax or plt.gca()
    bars = ax.bar(range(len(values)), values, color=color, alpha=0.85)
    ax.set_xticks(range(len(values)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    if baseline is not None:
        ax.axhline(baseline, color="#C44E52", linestyle="--", linewidth=1.2,
                   label=f"бейзлайн: {baseline:.4f}")
        ax.legend()
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8)
    return ax
