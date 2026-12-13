import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
from pathlib import Path
import faiss
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from src.rerank_eval import search_with_filters
from src.train_two_tower import QUERIES

DATA_DIR = Path("data")
ARTIFACTS = Path("artifacts")


def plot_pareto():
    with open(ARTIFACTS / "pareto_results.json") as f:
        rows = json.load(f)

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=160)
    base = [r for r in rows if r["pipeline"].startswith("baseline")]
    vesper = [r for r in rows if r["pipeline"].startswith("vesper")]

    ax.scatter(
        [r["mst_js_divergence"] for r in base],
        [r["ndcg_at_10"] for r in base],
        color="#d9534f", s=110, zorder=4, label="Baseline (Skewed InfoNCE)"
    )
    ax.plot(
        [r["mst_js_divergence"] for r in vesper],
        [r["ndcg_at_10"] for r in vesper],
        "-o", color="#1f77b4", linewidth=2, markersize=8, zorder=4, label="Vesper (IPS + Parity Re-Rank)"
    )

    for r in rows:
        label = r["pipeline"].replace("baseline_", "base ").replace("vesper_", "")
        ax.annotate(label, (r["mst_js_divergence"], r["ndcg_at_10"]), textcoords="offset points", xytext=(6, 5), fontsize=8.5)

    ax.invert_xaxis()  # Right = lower JS divergence (higher representation parity)
    ax.set_xlabel("Representation Parity  (← Higher Skew  |  Lower MST JS-Divergence →)", fontsize=10)
    ax.set_ylabel("Search Relevance (NDCG@10)", fontsize=10)
    ax.set_title("Vesper: Relevance vs. Monk Skin Tone Parity Frontier", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "pareto_curve.png")
    plt.close()


def plot_visual_comparison(query_idx: int = 0):
    df = pd.read_parquet(DATA_DIR / "catalog.parquet")
    mst_probs = np.stack([np.array(json.loads(x), dtype=np.float32) for x in df["mst_probs_cal"]])

    configs = [
        ("Baseline (Unmitigated)", "baseline", 0.0, None),
        ("Vesper (Calibrated γ=0.4)", "vesper", 0.4, None),
        ("Vesper + User Filter (MST 7–10)", "vesper", 0.4, (7, 10)),
    ]

    fig, axes = plt.subplots(len(configs), 6, figsize=(11, 6.2), dpi=150)
    fig.suptitle(f'Query: "{QUERIES[query_idx]}" — Top-6 Retrieval Comparison', fontsize=12, fontweight="bold")

    for row_idx, (title, model_name, gamma, mst_filter) in enumerate(configs):
        i_vecs = np.load(ARTIFACTS / f"{model_name}_i_vecs.npy").astype(np.float32)
        q_vecs = np.load(ARTIFACTS / f"{model_name}_q_vecs.npy").astype(np.float32)
        index = faiss.IndexFlatIP(i_vecs.shape[1])
        index.add(i_vecs)

        ranked, _ = search_with_filters(
            index, q_vecs[query_idx], df, i_vecs, mst_probs, mst_range=mst_filter, gamma_parity=gamma
        )

        for col_idx in range(6):
            ax = axes[row_idx, col_idx]
            item = df.iloc[ranked[col_idx]]
            ax.imshow(Image.open(item["image_path"]))
            ax.set_xticks([])
            ax.set_yticks([])
            mst_lbl = f"MST {item['mst_bucket']}" if item["mst_bucket"] > 0 else "Apparel"
            ax.set_title(mst_lbl, fontsize=8)
            if col_idx == 0:
                ax.set_ylabel(title, fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(ARTIFACTS / "visual_comparison.png")
    plt.close()


if __name__ == "__main__":
    plot_pareto()
    plot_visual_comparison(query_idx=0)
    print("Saved artifacts/pareto_curve.png and artifacts/visual_comparison.png")