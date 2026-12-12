"""
make_fig_vc_audio.py
--------------------
Generates the figure that compares captions made from the frames only with
captions made from the frames plus the audio track (given as text):

    (a) BERTScore by difficulty level, frames only (light bar) and
        frames + audio (dark bar), for each model
    (b) change in METEOR when the audio is added, by difficulty level
    (c) change in BERTScore when the audio is added, by subcategory

Input : results_tables/vc_scores_by_level.csv
        results_tables/vc_scores_by_subcategory.csv   (written by eval_captions.py)
Output: Imgs/vc_audio.png

Usage (from the vc_rag_dataset folder):
    python scripts/make_fig_vc_audio.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results_tables"
OUT_FILE = ROOT / "Imgs" / "vc_audio.png"

MODELS = ["Qwen2.5-VL", "LLaVA-NeXT-Video", "LLaVA-OneVision"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]          # same colours as in vc_results.png
LEVELS = ["Easy", "Medium", "Difficult", "All"]
LEVEL_LABELS = ["Easy", "Med.", "Diff.", "All"]
SUBCATS = [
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


def light(hex_color, amount=0.55):
    """Mix a colour with white (used for the frames-only bars)."""
    rgb = np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(rgb + (1 - rgb) * amount)


def style(ax, title):
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    ax.axhline(0, color=MUTED, lw=0.8, zorder=3)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def paired_bars(ax, table, metric, title):
    """For each level: one pair of bars per model (frames only, then with audio)."""
    x = np.arange(len(LEVELS))
    slot = 0.84 / len(MODELS)
    w = slot / 2 * 0.92
    for i, (m, c) in enumerate(zip(MODELS, COLORS)):
        get = lambda name: [table.loc[(table.model == name) & (table.level == lv), metric].item() for lv in LEVELS]
        base = x - 0.42 + i * slot
        ax.bar(base + w / 2, get(m), w, color=light(c), zorder=2)
        ax.bar(base + w * 1.5, get(m + "-Audio"), w, color=c, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(LEVEL_LABELS, fontsize=7)
    style(ax, title)


if __name__ == "__main__":
    by_level = pd.read_csv(TABLES / "vc_scores_by_level.csv")
    by_sub = pd.read_csv(TABLES / "vc_scores_by_subcategory.csv")

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
                         "xtick.color": INK, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw={"width_ratios": [1.15, 1.15, 1.9]})

    paired_bars(axes[0], by_level, "BERTScore", "(a) BERTScore by level")

    def gain_bars(ax, table, key, groups, labels, metric, title):
        x = np.arange(len(groups))
        width = 0.8 / len(MODELS)
        for i, (m, c) in enumerate(zip(MODELS, COLORS)):
            get = lambda name: np.array([table.loc[(table.model == name) & (table[key] == g), metric].item()
                                         for g in groups])
            ax.bar(x + (i - 1) * width, get(m + "-Audio") - get(m), width * 0.88, color=c, zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7)
        style(ax, title)

    gain_bars(axes[1], by_level, "level", LEVELS, LEVEL_LABELS, "METEOR", "(b) METEOR gain with audio")
    gain_bars(axes[2], by_sub, "subcategory", [s for s, _ in SUBCATS], [l for _, l in SUBCATS], "BERTScore",
              "(c) BERTScore gain with audio, by subcategory")
    poo = [l for _, l in SUBCATS].index("POO")
    axes[2].annotate("one looping\ncaption", xy=(poo + 0.27, -0.30), xytext=(poo - 1.9, -0.27),
                     fontsize=6.5, color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))

    handles = [Patch(color=c, label=m) for m, c in zip(MODELS, COLORS)]
    handles += [Patch(color=light("#6b6a65"), label="Frames only"), Patch(color="#6b6a65", label="Frames + audio")]
    fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 1.08), handlelength=1.2, columnspacing=1.3)
    fig.tight_layout(w_pad=1.2)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FILE, dpi=600, bbox_inches="tight", facecolor="white")
    print("Saved ->", OUT_FILE)
