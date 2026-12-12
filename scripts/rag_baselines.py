"""
rag_baselines.py
----------------
Zero-shot retrieval baselines for the Video-RAG part of the dataset
(2,681 queries, one relevant clip each, 64 videos).

Every retriever searches the VIDEO FRAMES of the clips. None of them reads
the clip descriptions, because the queries were written from those
descriptions and searching them would give an unfair advantage.

Models
    CLIP-L/14  openai/clip-vit-large-patch14            (image-text, 4 frames per clip, mean-pooled)
    SigLIP     google/siglip-so400m-patch14-384         (image-text, 4 frames per clip, mean-pooled)
    X-CLIP     microsoft/xclip-base-patch32             (video-text, 8 frames per clip)
    Random     chance level, computed exactly (no model)

Two search settings
    corpus        : rank all 2,681 clips of the dataset for each query
    within_video  : rank only the clips of the query's own video (moment localization)

Metrics (per query, then averaged overall / per level / per subcategory)
    R@1, R@5, R@10, R@50, MRR, median rank
    Temporal IoU of the top-1 clip with the ground-truth clip (0 if it is in
    another video), and R@1 with IoU >= 0.3 / 0.5 / 0.7

Input
    dataset/dataset_labels/for_v_rag/ground_truth_dataset.json
    dataset/dataset_videos/**/<video_id>_360p.mp4
Output
    results_rag/<Model>/ranked_results.json      per-query ranks and top-50 clips (both settings)
    results_rag/run_info.json                    model ids, library versions, GPU, timings
    results_tables/rag_scores_overall.csv
    results_tables/rag_scores_by_level.csv
    results_tables/rag_scores_by_subcategory.csv

Usage (from the vc_rag_dataset folder)
    python scripts/rag_baselines.py                 # full run (GPU recommended)
    python scripts/rag_baselines.py --smoke-test    # 2 videos, small CLIP model, CPU is fine
    python scripts/rag_baselines.py --eval-only     # recompute the tables from saved results

Requirements
    torch (CUDA build), transformers, opencv-python, numpy, pandas, pillow,
    sentencepiece and protobuf (needed by the SigLIP tokenizer)

Note: clips of a video do not overlap, so the top-1 IoU is either about 1
(correct clip) or about 0 (wrong clip), and mean IoU ends up close to R@1.
"""

import argparse
import json
import platform
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
GT_FILE = ROOT / "dataset" / "dataset_labels" / "for_v_rag" / "ground_truth_dataset.json"
VIDEO_DIR = ROOT / "dataset" / "dataset_videos"
OUT_DIR = ROOT / "results_rag"
TABLE_DIR = ROOT / "results_tables"

MODELS = {
    "CLIP-L14": ("clip", "openai/clip-vit-large-patch14"),
    "SigLIP":   ("siglip", "google/siglip-so400m-patch14-384"),
    "X-CLIP":   ("xclip", "microsoft/xclip-base-patch32"),
}
SMOKE_MODELS = {"CLIP-B32 (smoke test)": ("clip", "openai/clip-vit-base-patch32")}

FRAMES_PER_CLIP = 8                 # X-CLIP uses all 8
IMAGE_FRAMES = [1, 3, 5, 7]         # image models use 4 of them (spread over the clip)
TOP_K_SAVED = 50

LEVEL = {"EC": "Easy", "MI": "Medium", "MOS": "Medium", "CSM": "Difficult", "CW": "Difficult",
         "HAD": "Difficult", "POO": "Difficult", "STCB": "Difficult"}
SUBCAT = {"EC": "Easy", "MI": "Moderate interactions", "MOS": "Multiple objects or subjects",
          "CSM": "Complex sound and motion", "CW": "Context window",
          "HAD": "High activity and distractions", "POO": "Partially observed objects",
          "STCB": "Scene transitions and changing backgrounds"}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def clean_query(text):
    """Remove the quotes that wrap some queries."""
    return text.strip().strip('"').strip()


def load_ground_truth():
    queries = json.loads(GT_FILE.read_text(encoding="utf-8"))["queries"]
    clips = {}                       # clip_id -> {video_id, t_start, t_end}
    rows = []
    for q in queries:
        c = q["relevant_clips"][0]
        clips[c["clip_id"]] = {"video_id": c["video_id"], "t_start": c["t_start"], "t_end": c["t_end"]}
        prefix = c["video_id"].split("_v_")[0]
        rows.append({"query_id": q["id"], "query": clean_query(q["query_text"]),
                     "category": q["category"], "gt_clip": c["clip_id"], "video_id": c["video_id"],
                     "level": LEVEL[prefix], "subcategory": SUBCAT[prefix]})
    return rows, clips


def find_video(video_id):
    hits = list(VIDEO_DIR.rglob(f"{video_id}_360p.mp4"))
    if len(hits) != 1:
        raise FileNotFoundError(f"{video_id}: found {len(hits)} files under {VIDEO_DIR}")
    return hits[0]


def read_clip_frames(video_path, clip_list):
    """For each (clip_id, t_start, t_end), return FRAMES_PER_CLIP RGB frames spread over the clip."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = {}
    for clip_id, t0, t1 in clip_list:
        times = [t0 + (i + 0.5) / FRAMES_PER_CLIP * (t1 - t0) for i in range(FRAMES_PER_CLIP)]
        frames = []
        for t in times:
            idx = min(max(int(round(t * fps)), 0), max(n_frames - 1, 0))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok:                          # rare: decoding past the end, reuse the last good frame
                frame = frames[-1] if frames else np.zeros((360, 640, 3), np.uint8)
            else:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
        out[clip_id] = [Image.fromarray(f) for f in frames]
    cap.release()
    return out


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def as_tensor(output):
    """transformers 4.x returns the embeddings as a tensor, 5.x returns an
    output object whose .pooler_output holds the same (projected) embeddings."""
    return output if torch.is_tensor(output) else output.pooler_output


class Retriever:
    def __init__(self, kind, model_id, device):
        from transformers import AutoModel, AutoProcessor, CLIPModel, CLIPProcessor, XCLIPModel, XCLIPProcessor
        self.kind, self.device = kind, device
        dtype = torch.float16 if device == "cuda" else torch.float32
        if kind == "clip":
            self.model = CLIPModel.from_pretrained(model_id, torch_dtype=dtype)
            self.proc = CLIPProcessor.from_pretrained(model_id)
        elif kind == "siglip":
            self.model = AutoModel.from_pretrained(model_id, torch_dtype=dtype)
            self.proc = AutoProcessor.from_pretrained(model_id)
        elif kind == "xclip":
            self.model = XCLIPModel.from_pretrained(model_id, torch_dtype=dtype)
            self.proc = XCLIPProcessor.from_pretrained(model_id)
        self.model.to(device).eval()
        self.dtype = dtype

    @torch.no_grad()
    def embed_text(self, texts, batch=64):
        out = []
        for i in range(0, len(texts), batch):
            chunk = texts[i:i + batch]
            if self.kind == "siglip":     # SigLIP was trained with fixed-length padding
                enc = self.proc(text=chunk, padding="max_length", truncation=True, return_tensors="pt")
            else:
                enc = self.proc(text=chunk, padding=True, truncation=True, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
            out.append(as_tensor(self.model.get_text_features(**enc)).float().cpu())
        return torch.nn.functional.normalize(torch.cat(out), dim=-1).numpy()

    @torch.no_grad()
    def embed_clips(self, clip_frames, batch=16):
        """clip_frames: {clip_id: [PIL frames]} -> {clip_id: unit vector}"""
        ids = list(clip_frames)
        vecs = []
        for i in range(0, len(ids), batch):
            chunk = ids[i:i + batch]
            if self.kind == "xclip":
                videos = [clip_frames[c] for c in chunk]
                pix = self.proc(videos=videos, return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
                v = as_tensor(self.model.get_video_features(pixel_values=pix)).float()
            else:
                images = [clip_frames[c][j] for c in chunk for j in IMAGE_FRAMES]
                pix = self.proc(images=images, return_tensors="pt")["pixel_values"].to(self.device, self.dtype)
                f = torch.nn.functional.normalize(as_tensor(self.model.get_image_features(pixel_values=pix)).float(), dim=-1)
                v = f.view(len(chunk), len(IMAGE_FRAMES), -1).mean(1)      # average the frames of a clip
            vecs.append(torch.nn.functional.normalize(v, dim=-1).cpu())
        vecs = torch.cat(vecs).numpy()
        return dict(zip(ids, vecs))


# ---------------------------------------------------------------------------
# Retrieval and scoring
# ---------------------------------------------------------------------------
def temporal_iou(a, b):
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union if union > 0 else 0.0


def rank_queries(q_emb, rows, clip_ids, clip_emb, clips):
    """Rank clips for every query in both settings and keep what is needed for the metrics."""
    sims = q_emb @ clip_emb.T                       # (queries, clips)
    col = {c: i for i, c in enumerate(clip_ids)}
    by_video = {}
    for i, c in enumerate(clip_ids):
        by_video.setdefault(clips[c]["video_id"], []).append(i)
    results = []
    for qi, r in enumerate(rows):
        s = sims[qi]
        gt = r["gt_clip"]
        gt_span = (clips[gt]["t_start"], clips[gt]["t_end"])
        entry = {"query_id": r["query_id"], "gt_clip": gt}
        for setting, cand in (("corpus", np.arange(len(clip_ids))), ("within_video", np.array(by_video[r["video_id"]]))):
            order = cand[np.argsort(-s[cand], kind="stable")]
            rank = int(np.where(order == col[gt])[0][0]) + 1
            top1 = clip_ids[order[0]]
            same_video = clips[top1]["video_id"] == r["video_id"]
            iou = temporal_iou((clips[top1]["t_start"], clips[top1]["t_end"]), gt_span) if same_video else 0.0
            entry[setting] = {"rank": rank, "n_candidates": int(len(cand)), "top1_iou": round(iou, 4),
                              "top": [[clip_ids[j], round(float(s[j]), 4)] for j in order[:TOP_K_SAVED]]}
        results.append(entry)
    return results


def random_baseline(rows, clips):
    """Exact expected scores of a random ranking (no sampling noise)."""
    n_total = len(clips)
    per_video = pd.Series([c["video_id"] for c in clips.values()]).value_counts().to_dict()
    out = []
    for r in rows:
        e = {"query_id": r["query_id"], "gt_clip": r["gt_clip"]}
        for setting, n in (("corpus", n_total), ("within_video", per_video[r["video_id"]])):
            harmonic = sum(1.0 / k for k in range(1, n + 1))
            e[setting] = {"expected": True, "n_candidates": n,
                          **{f"R@{k}": min(k, n) / n for k in (1, 5, 10, 50)},
                          "MRR": harmonic / n, "median_rank": (n + 1) / 2}
        out.append(e)
    return out


def per_query_metrics(model, rows, results):
    meta = {r["query_id"]: r for r in rows}
    table = []
    for e in results:
        r = meta[e["query_id"]]
        for setting in ("corpus", "within_video"):
            x = e[setting]
            base = {"model": model, "setting": setting, "query_id": e["query_id"],
                    "level": r["level"], "subcategory": r["subcategory"], "n_candidates": x["n_candidates"]}
            if x.get("expected"):           # random baseline: already expected values
                base.update({k: x[k] for k in ("R@1", "R@5", "R@10", "R@50", "MRR", "median_rank")})
                base.update({"mean_IoU": np.nan, "R@1,IoU>=0.3": np.nan, "R@1,IoU>=0.5": np.nan, "R@1,IoU>=0.7": np.nan})
            else:
                rk, iou = x["rank"], x["top1_iou"]
                base.update({"R@1": float(rk <= 1), "R@5": float(rk <= 5), "R@10": float(rk <= 10),
                             "R@50": float(rk <= 50), "MRR": 1.0 / rk, "median_rank": rk, "mean_IoU": iou,
                             "R@1,IoU>=0.3": float(iou >= 0.3), "R@1,IoU>=0.5": float(iou >= 0.5),
                             "R@1,IoU>=0.7": float(iou >= 0.7)})
            table.append(base)
    return table


def write_tables(all_rows):
    df = pd.DataFrame(all_rows)
    metrics = ["R@1", "R@5", "R@10", "R@50", "MRR", "mean_IoU", "R@1,IoU>=0.3", "R@1,IoU>=0.5", "R@1,IoU>=0.7"]
    agg = {m: "mean" for m in metrics}
    agg.update({"median_rank": "median", "n_candidates": "mean", "query_id": "count"})

    def summarize(keys):
        t = df.groupby(keys).agg(agg).rename(columns={"query_id": "queries", "n_candidates": "mean_candidates"})
        return t.round(4)

    TABLE_DIR.mkdir(exist_ok=True)
    summarize(["setting", "model"]).to_csv(TABLE_DIR / "rag_scores_overall.csv")
    summarize(["setting", "model", "level"]).to_csv(TABLE_DIR / "rag_scores_by_level.csv")
    summarize(["setting", "model", "subcategory"]).to_csv(TABLE_DIR / "rag_scores_by_subcategory.csv")
    df.to_csv(TABLE_DIR / "rag_scores_per_query.csv", index=False)
    print(summarize(["setting", "model"])[["R@1", "R@5", "R@10", "R@50", "MRR", "median_rank", "mean_IoU"]].to_string())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true", help="2 videos, small CLIP model, quick check")
    ap.add_argument("--eval-only", action="store_true", help="only rebuild the tables from saved results")
    args = ap.parse_args()

    rows, clips = load_ground_truth()
    models = SMOKE_MODELS if args.smoke_test else MODELS
    out_dir = OUT_DIR / "smoke_test" if args.smoke_test else OUT_DIR
    if args.smoke_test:
        keep = sorted({c["video_id"] for c in clips.values()})[:2]
        clips = {k: v for k, v in clips.items() if v["video_id"] in keep}
        rows = [r for r in rows if r["video_id"] in keep]
    clip_ids = sorted(clips)
    print(f"{len(rows)} queries, {len(clip_ids)} clips, {len({c['video_id'] for c in clips.values()})} videos")

    if not args.eval_only:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        import transformers
        info = {"device": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
                "torch": torch.__version__, "transformers": transformers.__version__,
                "frames_per_clip": FRAMES_PER_CLIP, "image_frames_used": len(IMAGE_FRAMES), "models": {}}
        retrievers = {name: Retriever(kind, mid, device) for name, (kind, mid) in models.items()}
        queries = [r["query"] for r in rows]

        # 1) clip embeddings, video by video (frames are read once and shared by all models)
        clip_vecs = {name: {} for name in retrievers}
        clip_time = {name: 0.0 for name in retrievers}
        videos = sorted({c["video_id"] for c in clips.values()})
        for vi, vid in enumerate(videos, 1):
            todo = [(c, clips[c]["t_start"], clips[c]["t_end"]) for c in clip_ids if clips[c]["video_id"] == vid]
            frames = read_clip_frames(find_video(vid), todo)
            for name, ret in retrievers.items():
                t0 = time.time()
                clip_vecs[name].update(ret.embed_clips(frames))
                clip_time[name] += time.time() - t0
            print(f"[{vi:2d}/{len(videos)}] {vid:10s} {len(todo):4d} clips embedded")

        # 2) query embeddings, ranking, and saving
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, ret in retrievers.items():
            t0 = time.time()
            q_emb = ret.embed_text(queries)
            emb = np.stack([clip_vecs[name][c] for c in clip_ids])
            results = rank_queries(q_emb, rows, clip_ids, emb, clips)
            q_time = time.time() - t0
            (out_dir / name).mkdir(exist_ok=True)
            json.dump(results, open(out_dir / name / "ranked_results.json", "w", encoding="utf-8"), indent=1)
            info["models"][name] = {"model_id": models[name][1],
                                    "clip_embedding_seconds": round(clip_time[name], 1),
                                    "query_embedding_and_search_seconds": round(q_time, 1),
                                    "ms_per_query_search": round(1000 * q_time / len(rows), 2)}
            print(f"{name}: saved {len(results)} ranked queries")
        (out_dir / "Random").mkdir(exist_ok=True)
        json.dump(random_baseline(rows, clips), open(out_dir / "Random" / "ranked_results.json", "w"), indent=1)
        json.dump(info, open(out_dir / "run_info.json", "w"), indent=2)

    # 3) metrics tables from the saved per-query results
    all_rows = []
    for folder in sorted(p for p in out_dir.iterdir() if p.is_dir() and (p / "ranked_results.json").exists()):
        if folder.name == "smoke_test":
            continue
        results = json.loads((folder / "ranked_results.json").read_text(encoding="utf-8"))
        all_rows += per_query_metrics(folder.name, rows, results)
    if args.smoke_test:
        print(pd.DataFrame(all_rows).groupby(["setting", "model"])[["R@1", "R@5", "MRR", "mean_IoU"]].mean().round(3))
        print("Smoke test OK (tables not written).")
    else:
        write_tables(all_rows)
        print("Tables written to", TABLE_DIR)


if __name__ == "__main__":
    main()
