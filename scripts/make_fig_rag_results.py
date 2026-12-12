"""
make_fig_rag_results.py
-----------------------
Generates the retrieval results figure of the paper:

    (a) Recall@k for k = 1..100, corpus setting (all 2,681 clips)
    (b) Recall@k for k = 1..50,  within-video setting (clips of the query's video)
    (c) MRR by subcategory, within-video setting

Input : results_tables/rag_scores_per_query.csv
        results_tables/rag_scores_by_subcategory.csv   (written by rag_baselines.py)
Output: Imgs/rag_results.png

Usage (from the vc_rag_dataset folder):
    python scripts/make_fig_rag_results.py
"""

from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLES = ROOT / "results_tables"
OUT_FILE = ROOT / "Imgs" / "rag_results.png"

MODELS = ["SigLIP", "CLIP-L14", "X-CLIP"]
LABELS = {"SigLIP": "SigLIP", "CLIP-L14": "CLIP ViT-L/14", "X-CLIP": "X-CLIP", "Random": "Random"}
COLORS = {"SigLIP": "#2a78d6", "CLIP-L14": "#eb6834", "X-CLIP": "#1baf7a", "Random": "#9a9893"}
SUBCATS = [
    ("Easy", "Easy"),
    ("Multiple objects or subjects", "MOS"),
    ("Complex sound and motion", "CSM"),
    ("Context window", "CW"),
    ("High activity and distractions", "HAD"),
    ("Partially observed objects", "POO"),
    ("Scene transitions and changing backgrounds", "STCB"),
]
INK, MUTED, GRID = "#2b2b2a", "#6b6a65", "#e4e3de"


def style(ax, title):
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


def recall_curve(df, setting, model, ks):
    d = df[(df.setting == setting) & (df.model == model)]
    if model == "Random":                       # expected value of a random ranking: min(k, n) / n
        n = d["n_candidates"].to_numpy()[:, None]
        return (np.minimum(ks[None, :], n) / n).mean(0)
    ranks = d["median_rank"].to_numpy()[:, None]   # per query, this column holds the rank of the true clip
    return (ranks <= ks[None, :]).mean(0)


def curves(ax, df, setting, kmax, title):
    ks = np.arange(1, kmax + 1)
    for m in MODELS + ["Random"]:
        ax.plot(ks, recall_curve(df, setting, m, ks), color=COLORS[m], lw=1.4,
                ls="--" if m == "Random" else "-", label=LABELS[m], zorder=3)
    ax.set_xscale("log")
    ticks = [1, 10, 100] if kmax >= 100 else [1, 5, 10, 50]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(k) for k in ticks])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.tick_params(which="minor", length=0)
    ax.set_xlim(1, kmax)
    ax.set_ylim(0, 1)
    ax.set_xlabel("k", fontsize=7.5, color=MUTED)
    ax.set_ylabel("Recall@k", fontsize=7.5, color=MUTED)
    style(ax, title)


if __name__ == "__main__":
    per_query = pd.read_csv(TABLES / "rag_scores_per_query.csv")
    by_sub = pd.read_csv(TABLES / "rag_scores_by_subcategory.csv")

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
                         "xtick.color": INK, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw={"width_ratios": [1, 1, 1.9]})

    curves(axes[0], per_query, "corpus", 100, "(a) Whole collection")
    curves(axes[1], per_query, "within_video", 50, "(b) Inside the video")

    ax = axes[2]
    sub = by_sub[by_sub.setting == "within_video"]
    x = np.arange(len(SUBCATS))
    order = MODELS + ["Random"]
    width = 0.8 / len(order)
    for i, m in enumerate(order):
        vals = [sub.loc[(sub.model == m) & (sub.subcategory == s), "MRR"].item() for s, _ in SUBCATS]
        ax.bar(x + (i - 1.5) * width, vals, width=width * 0.88, color=COLORS[m], zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in SUBCATS], fontsize=7)
    ax.set_ylabel("MRR", fontsize=7.5, color=MUTED)
    ax.spines["bottom"].set_visible(False)
    style(ax, "(c) MRR inside the video, by subcategory")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.08), handlelength=1.8, columnspacing=1.5)
    fig.tight_layout(w_pad=1.2)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FILE, dpi=600, bbox_inches="tight", facecolor="white")
    print("Saved ->", OUT_FILE)
