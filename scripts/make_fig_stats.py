"""
make_fig_stats.py
-----------------
Generates Fig. 1 of the paper: distributions of the Video-RAG part of the
dataset by difficulty level.

    (a) video duration (s)       (b) number of clips per video
    (c) clip duration (s)        (d) query length (words)

Input : dataset/dataset_labels/for_v_rag/ground_truth_dataset.json
Output: Imgs/stats_distributions.png

Usage (from the vc_rag_dataset folder):
    python scripts/make_fig_stats.py

Requirements: matplotlib
"""

import json
import random
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window, just write the image file
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent          # vc_rag_dataset/
GT_FILE = ROOT / "dataset" / "dataset_labels" / "for_v_rag" / "ground_truth_dataset.json"
OUT_FILE = ROOT / "Imgs" / "stats_distributions.png"

# ---------------------------------------------------------------------------
# Difficulty level of each video, read from the prefix of its identifier
# ---------------------------------------------------------------------------
LEVELS = ["Easy", "Medium", "Difficult"]
PREFIX_TO_LEVEL = {
    "EC": 0,                                       # easy category
    "MI": 1, "MOS": 1,                             # medium subcategories
    "CSM": 2, "CW": 2, "HAD": 2, "POO": 2, "STCB": 2,  # difficult subcategories
}


def level_of(video_id: str) -> int:
    """'CW_v_12' -> 2 (Difficult)."""
    return PREFIX_TO_LEVEL[video_id.split("_v_")[0]]


def count_words(text: str) -> int:
    """Number of words in a text (quotes and punctuation are ignored)."""
    return len(re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower()))


# ---------------------------------------------------------------------------
# Read the annotations and collect the four measures per level
# ---------------------------------------------------------------------------
def load_measures():
    queries = json.loads(GT_FILE.read_text(encoding="utf-8"))["queries"]

    video_end = {}      # video_id -> end time of its last clip (= video duration)
    clip_count = {}     # video_id -> number of clips
    clip_dur = [[] for _ in LEVELS]
    query_len = [[] for _ in LEVELS]

    for q in queries:
        for clip in q["relevant_clips"]:
            vid = clip["video_id"]
            video_end[vid] = max(video_end.get(vid, 0.0), clip["t_end"])
            clip_count[vid] = clip_count.get(vid, 0) + 1
            clip_dur[level_of(vid)].append(clip["t_end"] - clip["t_start"])
        first_vid = q["relevant_clips"][0]["video_id"]
        query_len[level_of(first_vid)].append(count_words(q["query_text"]))

    video_dur = [[] for _ in LEVELS]
    clips_per_video = [[] for _ in LEVELS]
    for vid in video_end:
        video_dur[level_of(vid)].append(video_end[vid])
        clips_per_video[level_of(vid)].append(clip_count[vid])

    return video_dur, clips_per_video, clip_dur, query_len


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
# One blue hue from light to dark, because the levels are ordered
# (palette checked for contrast and colour-blind readability).
COLORS = ["#86b6ef", "#2a78d6", "#104281"]
INK, MUTED, GRID = "#2b2b2a", "#6b6a65", "#e4e3de"


def make_figure(measures, out_file: Path):
    titles = ["(a) Video duration (s)", "(b) Clips per video",
              "(c) Clip duration (s)", "(d) Query length (words)"]
    show_points = [True, True, False, False]   # one dot per video in (a) and (b)

    plt.rcParams.update({
        "font.family": "serif", "font.size": 8,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": MUTED,
    })
    fig, axes = plt.subplots(2, 2, figsize=(3.4, 3.3))
    random.seed(0)  # same jitter every run

    for ax, data, title, points in zip(axes.ravel(), measures, titles, show_points):
        box = ax.boxplot(
            data, widths=0.5, patch_artist=True, showfliers=False,
            medianprops=dict(color=INK, lw=1.2),
            whiskerprops=dict(color=MUTED, lw=0.8),
            capprops=dict(color=MUTED, lw=0.8),
            boxprops=dict(lw=0),
        )
        for patch, color in zip(box["boxes"], COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.85)

        if points:
            for i, values in enumerate(data):
                x = [i + 1 + random.uniform(-0.15, 0.15) for _ in values]
                ax.scatter(x, values, s=8, color=INK, alpha=0.55, lw=0, zorder=3)

        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(LEVELS, fontsize=6.5)
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)

    fig.tight_layout(w_pad=0.8, h_pad=1.0)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    measures = load_measures()
    for name, data in zip(["video duration", "clips/video", "clip duration", "query length"], measures):
        print(f"{name:15s}", " | ".join(f"{lvl}: n={len(d)}" for lvl, d in zip(LEVELS, data)))
    make_figure(measures, OUT_FILE)
    print(f"Saved -> {OUT_FILE}")
