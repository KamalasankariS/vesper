# Vesper

**Representation-Aware Two-Tower Retrieval & Calibrated Re-Ranking for Multimodal Visual Search**

Visual search and recommendation pipelines trained on historical engagement logs inherit and amplify demographic skew: underrepresented groups drift farther from generic query vectors in embedding space (**Stage-1 retrieval starvation**), while greedy top-$K$ ranking collapses visual diversity (**Stage-2 exposure bias**).

**Vesper** implements a two-stage neural retrieval and re-ranking architecture that diagnoses and mitigates representation skew across Monk Skin Tone (MST 1–10) and hair pattern attributes without sacrificing search relevance or serving latency.

---

## Architecture

```text
[Query] ──► Stage 1: Two-Tower ANN Retrieval (FAISS IndexFlatIP, Top-200)
               │  • IPS-weighted InfoNCE + False-Negative Masking
               │  • Subgroup Cosine Alignment Parity Regularizer
               ▼
           Stage 2: Vectorized MMR + JS-Divergence Re-Ranker (Top-20)
               │  • Marginal JS-Divergence reduction toward target MST distribution
               │  • User-controllable MST range & hair pattern pre-filters
               ▼
           [Calibrated Results — 1.35 ms p95 end-to-end]

```

### Pipeline Stages

1. **Multimodal Attribute Tagging & Subgroup Audit (`src/ingest.py`, `src/audit.py`):**
* Extracts `ViT-B-16` (`laion2b_s34b_b88k`) embeddings, hair-texture zero-shot distributions, and continuous 10-bin Monk Skin Tone (`MST 1–10`) probability vectors via CIE $L^*a^*b^*$ perceptual $\Delta E$ distance.
* Applies luminance- and spread-aware temperature calibration (`mst_probs_cal`) to prevent overconfident misassignment on underexposed images.


2. **Stage-1 Debiased Two-Tower Retrieval (`src/train_two_tower.py`):**
* Trains dual projection towers (`512 -> 512 -> 256`, L2-normalized) against skewed historical click logs using clipped Inverse Propensity Scoring (IPS), in-batch false-negative masking, and a cosine-gap parity penalty between light (`MST 1–3`) and deep (`MST 7–10`) cohorts.


3. **Stage-2 Vectorized Re-Ranking & User Controls (`src/rerank_eval.py`):**
* Scores Top-200 FAISS candidates with a vectorized greedy objective balancing query relevance, visual MMR diversity ($\lambda$), and marginal Jensen-Shannon divergence reduction ($\gamma$) toward a uniform MST target distribution, alongside optional user-specified MST and hair-pattern filters.



---

## Benchmark Results (5,000-Item Catalog)

### Stage 1: Retrieval Starvation Mitigation (Top-200 ANN Pool)

| Model | MST 7–10 Share @200 | Relative Lift |
| --- | --- | --- |
| `baseline` (skewed InfoNCE) | 25.43% | — |
| **`vesper` (IPS + FN Masking + Parity Reg.)** | **33.34%** | **+31.1%** |

### Stage 2: Relevance vs. Representation Parity Frontier

| Pipeline | NDCG@10 | MST JS-Divergence (↓ fairer) | p95 Latency |
| --- | --- | --- | --- |
| `baseline_gamma_0.0` | 0.7995 | 0.4908 | 1.13 ms |
| `vesper_gamma_0.0` (debiased Stage 1 only) | 0.8674 | 0.4812 | 1.49 ms |
| `vesper_gamma_0.2` | 0.8667 | 0.4639 | 1.35 ms |
| **`vesper_gamma_0.4` (Pareto optimal)** | **0.8744** | **0.4630** | **1.35 ms** |
| `vesper_gamma_0.6` | 0.8607 | 0.4864 | 1.30 ms |

At $\gamma = 0.4$, **Vesper** increases `NDCG@10` by **+9.37%** (`0.7995 -> 0.8744`) while reducing `MST JS-Divergence` by **5.66%** (`0.4908 -> 0.4630`) in **1.35 ms p95**.

---

## Quickstart

```bash
uv sync
OMP_NUM_THREADS=1 uv run python src/ingest.py
OMP_NUM_THREADS=1 uv run python src/audit.py
OMP_NUM_THREADS=1 uv run python src/train_two_tower.py
OMP_NUM_THREADS=1 uv run python -m src.rerank_eval
OMP_NUM_THREADS=1 uv run python -m src.plot_artifacts

```

```

