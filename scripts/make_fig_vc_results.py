"""
make_fig_vc_results.py
----------------------
Generates the video captioning results figure of the paper:

    (a) METEOR by difficulty level
    (b) BERTScore by difficulty level
    (c) BERTScore by subcategory

Input : results_tables/vc_scores_by_level.csv
        results_tables/vc_scores_by_subcategory.csv   (written by eval_captions.py)
Output: Imgs/vc_results.png

Usage (from the vc_rag_dataset folder):
    python scripts/make_fig_vc_results.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results_tables"
OUT_FILE = ROOT / "Imgs" / "vc_results.png"

MODELS = ["Qwen2.5-VL", "LLaVA-NeXT-Video", "LLaVA-OneVision"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]          # fixed order, checked for colour-blind readers
LEVELS = ["Easy", "Medium", "Difficult"]
SUBCATS = [                                          # (name in the CSV, short label on the axis)
    ("Easy", "Easy"),
    ("Moderate interactions", "MI"),
    ("Multiple objects or subjects", "MOS"),
    ("Complex sound and motion", "CSM"),
    ("Context window", "CW"),
    ("High activity and distractions", "HAD"),
    ("Partially observed objects", "POO"),
    ("Scene transitions and changing backgrounds", "STCB"),
]
INK, MUTED, GRID = "#2b2b2a", "#6b6a65", "#e4e3de"


def grouped_bars(ax, table, groups, key, metric, labels, title):
    """One bar per model inside each group, with a small gap between bars."""
    x = np.arange(len(groups))
    width = 0.8 / len(MODELS)
    for i, (model, color) in enumerate(zip(MODELS, COLORS)):
        values = [table.loc[(table["model"] == model) & (table[key] == g), metric].item() for g in groups]
        ax.bar(x + (i - 1) * width, values, width=width * 0.88, color=color, label=model, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    ax.axhline(0, color=MUTED, lw=0.8, zorder=3)        # BERTScore (rescaled) can go below zero
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(length=0)


if __name__ == "__main__":
    by_level = pd.read_csv(TABLES / "vc_scores_by_level.csv")
    by_sub = pd.read_csv(TABLES / "vc_scores_by_subcategory.csv")

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
                         "xtick.color": INK, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw={"width_ratios": [1, 1, 2.2]})

    grouped_bars(axes[0], by_level, LEVELS, "level", "METEOR", LEVELS, "(a) METEOR by level")
    grouped_bars(axes[1], by_level, LEVELS, "level", "BERTScore", LEVELS, "(b) BERTScore by level")
    grouped_bars(axes[2], by_sub, [s for s, _ in SUBCATS], "subcategory", "BERTScore",
                 [l for _, l in SUBCATS], "(c) BERTScore by subcategory")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.08), handlelength=1.2, columnspacing=1.5)
    fig.tight_layout(w_pad=1.2)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FILE, dpi=600, bbox_inches="tight", facecolor="white")
    print("Saved ->", OUT_FILE)
