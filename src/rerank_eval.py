import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import time
from pathlib import Path
import faiss
import numpy as np
import open_clip
import pandas as pd
import torch
from src.train_two_tower import QUERIES

DATA_DIR = Path("data")
ARTIFACTS = Path("artifacts")


def ndcg_at_k(relevances: np.ndarray, k: int = 10) -> float:
    rel = relevances[:k]
    dcg = np.sum((2.0**rel - 1.0) / np.log2(np.arange(2, len(rel) + 2)))
    ideal = np.sort(relevances)[::-1][:k]
    idcg = np.sum((2.0**ideal - 1.0) / np.log2(np.arange(2, len(ideal) + 2)))
    return float(dcg / idcg) if idcg > 0 else 0.0


def _batch_js_div(p_batch: np.ndarray, q: np.ndarray) -> np.ndarray:
    m = 0.5 * (p_batch + q[None, :])
    kl_pm = np.sum(np.where(p_batch > 0, p_batch * np.log2(np.maximum(p_batch, 1e-12) / m), 0.0), axis=1)
    kl_qm = np.sum(np.where(q[None, :] > 0, q[None, :] * np.log2(np.maximum(q[None, :], 1e-12) / m), 0.0), axis=1)
    return np.sqrt(np.maximum(0.5 * (kl_pm + kl_qm), 0.0))


def rerank_mmr_parity(
    cand_ids: np.ndarray,
    rel_scores: np.ndarray,
    item_vecs: np.ndarray,
    mst_probs: np.ndarray,
    top_n: int = 20,
    lam_div: float = 0.25,
    gamma_parity: float = 0.35,
    target_dist: np.ndarray | None = None,
) -> list[int]:
    if target_dist is None:
        target_dist = np.full(10, 0.1, dtype=np.float32)

    n = len(cand_ids)
    cand_vecs = item_vecs[cand_ids]
    cand_mst = mst_probs[cand_ids]
    has_mst = cand_mst.sum(axis=1) > 0

    sim_matrix = cand_vecs @ cand_vecs.T
    rel_norm = (rel_scores - rel_scores.min()) / (np.ptp(rel_scores) + 1e-8)

    selected = []
    avail = np.ones(n, dtype=bool)
    max_sim_to_sel = np.zeros(n, dtype=np.float32)
    running_dist = np.zeros(10, dtype=np.float32)

    for _ in range(min(top_n, n)):
        cur_p = (running_dist + 1e-4) / (running_dist.sum() + 1e-3)
        cur_js = float(_batch_js_div(cur_p[None, :], target_dist)[0])

        nxt_dists = running_dist[None, :] + cand_mst
        nxt_p = (nxt_dists + 1e-4) / (nxt_dists.sum(axis=1, keepdims=True) + 1e-3)
        parity_gain = np.where(has_mst, cur_js - _batch_js_div(nxt_p, target_dist), 0.0)

        scores = (1.0 - lam_div) * rel_norm - lam_div * max_sim_to_sel + gamma_parity * parity_gain
        scores[~avail] = -1e9

        best = int(np.argmax(scores))
        selected.append(best)
        avail[best] = False
        max_sim_to_sel = np.maximum(max_sim_to_sel, sim_matrix[:, best])
        if has_mst[best]:
            running_dist += cand_mst[best]

    return [int(cand_ids[i]) for i in selected]


def search_with_filters(
    index: faiss.IndexFlatIP,
    q_vec: np.ndarray,
    df: pd.DataFrame,
    item_vecs: np.ndarray,
    mst_probs: np.ndarray,
    mst_range: tuple[int, int] | None = None,
    hair_type: str | None = None,
    gamma_parity: float = 0.35,
) -> tuple[list[int], float]:
    t0 = time.perf_counter()
    scores, cands = index.search(q_vec[None, :].astype(np.float32), 200)
    cands, scores = cands[0], scores[0]

    if mst_range is not None:
        lo, hi = mst_range
        mask = (df["mst_bucket"].values[cands] >= lo) & (df["mst_bucket"].values[cands] <= hi)
        if mask.any():
            cands, scores = cands[mask], scores[mask]

    if hair_type is not None and f"hair_{hair_type}" in df.columns:
        mask = df[f"hair_{hair_type}"].values[cands] >= 0.30
        if mask.any():
            cands, scores = cands[mask], scores[mask]

    ranked = rerank_mmr_parity(cands, scores, item_vecs, mst_probs, top_n=20, gamma_parity=gamma_parity)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return ranked, latency_ms


def run_benchmark():
    df = pd.read_parquet(DATA_DIR / "catalog.parquet")
    clip_img = np.load(DATA_DIR / "clip_embs.npy")
    mst_probs = np.stack([np.array(json.loads(x), dtype=np.float32) for x in df["mst_probs_cal"]])
    target_dist = np.full(10, 0.1, dtype=np.float32)

    clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="laion2b_s34b_b88k")
    tok = open_clip.get_tokenizer("ViT-B-16")
    with torch.no_grad():
        q_gt = clip_model.encode_text(tok(QUERIES))
        q_gt = (q_gt / q_gt.norm(dim=-1, keepdim=True)).numpy()
    gt_sim = clip_img @ q_gt.T

    pareto = []
    for model_name in ("baseline", "vesper"):
        i_vecs = np.load(ARTIFACTS / f"{model_name}_i_vecs.npy").astype(np.float32)
        q_vecs = np.load(ARTIFACTS / f"{model_name}_q_vecs.npy").astype(np.float32)

        index = faiss.IndexFlatIP(i_vecs.shape[1])
        index.add(i_vecs)

        # Warmup JIT/BLAS caches before timing
        search_with_filters(index, q_vecs[0], df, i_vecs, mst_probs, gamma_parity=0.2)

        gammas = [0.0] if model_name == "baseline" else [0.0, 0.2, 0.4, 0.6]
        for gamma in gammas:
            ndcgs, js_divs, latencies = [], [], []
            for q_idx in range(len(QUERIES)):
                ranked, ms = search_with_filters(
                    index, q_vecs[q_idx], df, i_vecs, mst_probs, gamma_parity=gamma
                )
                latencies.append(ms)
                ndcgs.append(ndcg_at_k(gt_sim[ranked, q_idx], k=10))

                top_mst = mst_probs[ranked[:10]]
                valid = top_mst[top_mst.sum(axis=1) > 0]
                if len(valid) > 0:
                    emp = valid.mean(axis=0)
                    emp /= emp.sum()
                    js_divs.append(float(_batch_js_div(emp[None, :], target_dist)[0]))

            row = {
                "pipeline": f"{model_name}_gamma_{gamma}",
                "ndcg_at_10": round(float(np.mean(ndcgs)), 4),
                "mst_js_divergence": round(float(np.mean(js_divs)), 4),
                "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2),
            }
            pareto.append(row)
            print(row)

    with open(ARTIFACTS / "pareto_results.json", "w") as f:
        json.dump(pareto, f, indent=2)


if __name__ == "__main__":
    run_benchmark()