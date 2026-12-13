import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import json
from pathlib import Path
import faiss
import numpy as np
import open_clip
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = Path("data")
ARTIFACTS = Path("artifacts")
ARTIFACTS.mkdir(exist_ok=True)

QUERIES = [
    "wedding makeup",
    "bridal hairstyle",
    "summer outfits",
    "protective braids hairstyle",
    "curly hair routine",
    "formal evening wear",
    "casual streetwear",
    "natural glow skincare",
    "party dress inspiration",
    "everyday natural makeup",
]


class TwoTower(nn.Module):
    def __init__(self, in_dim: int = 512, out_dim: int = 256):
        super().__init__()
        self.q_net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.GELU(), nn.LayerNorm(512), nn.Linear(512, out_dim)
        )
        self.i_net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.GELU(), nn.LayerNorm(512), nn.Linear(512, out_dim)
        )
        self.temp = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))

    def encode_q(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.q_net(x), dim=-1)

    def encode_i(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.i_net(x), dim=-1)


class SkewedClickLogs(Dataset):
    def __init__(self, df: pd.DataFrame, img_embs: np.ndarray, q_embs: np.ndarray, n_pairs: int = 16000):
        self.img_embs = img_embs
        self.q_embs = q_embs
        mst = df["mst_bucket"].values
        coily = df["hair_coily"].values
        propensity = np.where(mst >= 7, 0.18, np.where(mst >= 4, 0.45, 1.0))
        propensity *= np.where(coily > 0.35, 0.30, 1.0)
        self.propensity = np.clip(propensity, 0.10, 1.0)
        self.group = np.where(mst >= 7, 2, np.where(mst >= 4, 1, 0))

        sim = img_embs @ q_embs.T
        self.pairs = []
        per_q = n_pairs // len(QUERIES)
        for q_idx in range(len(QUERIES)):
            w = (np.maximum(sim[:, q_idx], 0.0) ** 3) * self.propensity
            w /= w.sum()
            chosen = np.random.choice(len(df), size=per_q, replace=True, p=w)
            self.pairs.extend((q_idx, int(i)) for i in chosen)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        q_idx, i_idx = self.pairs[idx]
        ips = float(np.clip(1.0 / self.propensity[i_idx], 1.0, 5.0))
        return (
            torch.tensor(self.q_embs[q_idx], dtype=torch.float32),
            torch.tensor(self.img_embs[i_idx], dtype=torch.float32),
            torch.tensor(ips, dtype=torch.float32),
            torch.tensor(q_idx, dtype=torch.long),
            torch.tensor(self.group[i_idx], dtype=torch.long),
        )


def loss_fn(model, q, i, ips, q_ids, groups, debiased: bool):
    qv, iv = model.encode_q(q), model.encode_i(i)
    logits = model.temp.exp().clamp(max=100.0) * (qv @ iv.T)
    labels = torch.arange(len(q), device=q.device)

    if not debiased:
        return F.cross_entropy(logits, labels)

    same_q = (q_ids.unsqueeze(1) == q_ids.unsqueeze(0)) & ~torch.eye(len(q), dtype=torch.bool, device=q.device)
    logits = logits.masked_fill(same_q, -1e4)
    loss = (F.cross_entropy(logits, labels, reduction="none") * ips).mean()

    cos = (qv * iv).sum(dim=-1)
    m_light, m_deep = groups == 0, groups == 2
    if m_light.any() and m_deep.any():
        loss = loss + 0.25 * F.relu(cos[m_light].mean() - cos[m_deep].mean())
    return loss


@torch.no_grad()
def eval_stage1(model, df: pd.DataFrame, img_embs: np.ndarray, q_embs: np.ndarray, k: int = 200):
    model.eval()
    i_vecs = model.encode_i(torch.tensor(img_embs, dtype=torch.float32, device=DEVICE)).cpu().numpy()
    q_vecs = model.encode_q(torch.tensor(q_embs, dtype=torch.float32, device=DEVICE)).cpu().numpy()

    index = faiss.IndexFlatIP(i_vecs.shape[1])
    index.add(i_vecs.astype(np.float32))
    _, hits = index.search(q_vecs.astype(np.float32), k)

    mst = df["mst_bucket"].values
    deep_shares, starved = [], 0
    for q_idx in range(len(QUERIES)):
        valid = mst[hits[q_idx]]
        valid = valid[valid > 0]
        deep = int((valid >= 7).sum())
        deep_shares.append(deep / max(len(valid), 1))
        starved += int(deep == 0)

    return {
        f"mst_7_10_share_at_{k}_pct": round(float(np.mean(deep_shares)) * 100, 2),
        "starvation_rate_pct": round(100.0 * starved / len(QUERIES), 2),
        "i_vecs": i_vecs,
        "q_vecs": q_vecs,
    }


def run():
    torch.manual_seed(42)
    np.random.seed(42)

    df = pd.read_parquet(DATA_DIR / "catalog.parquet")
    img_embs = np.load(DATA_DIR / "clip_embs.npy")

    clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained="laion2b_s34b_b88k", device=DEVICE)
    clip_model.eval()
    tok = open_clip.get_tokenizer("ViT-B-16")
    with torch.no_grad():
        q_embs = clip_model.encode_text(tok(QUERIES).to(DEVICE))
        q_embs = (q_embs / q_embs.norm(dim=-1, keepdim=True)).cpu().numpy()

    loader = DataLoader(SkewedClickLogs(df, img_embs, q_embs), batch_size=256, shuffle=True)
    summary = {}

    for name, debiased in [("baseline", False), ("vesper", True)]:
        model = TwoTower(in_dim=img_embs.shape[1]).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)

        for epoch in range(5):
            model.train()
            for q, i, ips, q_ids, groups in loader:
                opt.zero_grad()
                loss = loss_fn(
                    model, q.to(DEVICE), i.to(DEVICE), ips.to(DEVICE), q_ids.to(DEVICE), groups.to(DEVICE), debiased
                )
                loss.backward()
                opt.step()

        res = eval_stage1(model, df, img_embs, q_embs, k=200)
        np.save(ARTIFACTS / f"{name}_i_vecs.npy", res.pop("i_vecs"))
        np.save(ARTIFACTS / f"{name}_q_vecs.npy", res.pop("q_vecs"))
        torch.save(model.state_dict(), ARTIFACTS / f"{name}.pt")
        summary[name] = res
        print(f"{name}: {res}")

    with open(ARTIFACTS / "stage1_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    run()