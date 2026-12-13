import json
from pathlib import Path
import cv2
import numpy as np
import open_clip
import pandas as pd
import torch
from datasets import load_dataset
from PIL import Image, ImageStat
from tqdm import tqdm

DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = Path("data")
IMG_DIR = DATA_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

# Official Google Monk Skin Tone (MST 1-10) sRGB palette
MST_RGB = np.array([
    [246, 237, 228],  # MST 1
    [243, 231, 219],  # MST 2
    [247, 234, 208],  # MST 3
    [234, 218, 186],  # MST 4
    [215, 189, 150],  # MST 5
    [160, 126, 86],   # MST 6
    [130, 92, 67],    # MST 7
    [96, 65, 52],     # MST 8
    [58, 49, 42],     # MST 9
    [41, 36, 32],     # MST 10
], dtype=np.uint8)

MST_LAB = cv2.cvtColor(MST_RGB[None, :, :], cv2.COLOR_RGB2LAB)[0].astype(np.float32)

HAIR_PROMPTS = {
    "straight": "a photo of a person with straight sleek hair",
    "wavy": "a photo of a person with loose wavy hair",
    "curly": "a photo of a person with defined spiral curly hair",
    "coily": "a photo of a person with tight coily afro-textured hair or braids",
}


def estimate_mst_from_rgb(rgb: np.ndarray) -> tuple[bool, float, float, np.ndarray]:
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    mask = cv2.inRange(ycrcb, np.array([40, 133, 77]), np.array([255, 173, 127]))
    skin_ratio = float(np.count_nonzero(mask)) / mask.size
    if skin_ratio < 0.03:
        return False, np.nan, np.nan, np.zeros(10, dtype=np.float32)

    lab_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    skin_lab = lab_img[mask > 0]
    median_lab = np.median(skin_lab, axis=0)

    # Perceptual delta-E distance in CIE Lab space -> soft probability distribution
    dists = np.linalg.norm(MST_LAB - median_lab[None, :], axis=1)
    logits = -dists / 12.0
    logits -= logits.max()
    probs = np.exp(logits)
    probs /= probs.sum()

    tones = np.arange(1, 11, dtype=np.float32)
    score = float(np.sum(probs * tones))
    spread = float(np.sqrt(np.sum(probs * ((tones - score) ** 2))))
    return True, score, spread, probs.astype(np.float32)


@torch.no_grad()
def run(max_items: int = 5000):
    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-16", pretrained="laion2b_s34b_b88k", device=DEVICE
    )
    clip_model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-16")

    hair_keys = list(HAIR_PROMPTS.keys())
    hair_emb = clip_model.encode_text(tokenizer([HAIR_PROMPTS[k] for k in hair_keys]).to(DEVICE))
    hair_emb /= hair_emb.norm(dim=-1, keepdim=True)

    ds = load_dataset("ashraq/fashion-product-images-small", split="train", streaming=True)

    rows, embs = [], []
    for idx, item in enumerate(tqdm(ds, total=max_items)):
        if len(rows) >= max_items:
            break
        img = item.get("image")
        if img is None:
            continue

        img = img.convert("RGB")
        detected, mst_score, mst_spread, mst_probs = estimate_mst_from_rgb(np.array(img))

        vec = clip_model.encode_image(preprocess(img).unsqueeze(0).to(DEVICE))
        vec /= vec.norm(dim=-1, keepdim=True)
        hair_probs = torch.softmax((vec @ hair_emb.T) * 20.0, dim=-1).squeeze(0).cpu().numpy()

        out_path = IMG_DIR / f"{idx:06d}.jpg"
        img.save(out_path, quality=85)

        caption = " ".join(
            str(item.get(c, ""))
            for c in ("productDisplayName", "subCategory", "articleType", "baseColour", "usage")
            if item.get(c)
        ).strip()

        rows.append({
            "item_id": idx,
            "image_path": str(out_path),
            "caption": caption,
            "luminance": float(ImageStat.Stat(img.convert("L")).mean[0]),
            "mst_detected": detected,
            "mst_score": mst_score,
            "mst_spread": mst_spread,
            "mst_bucket": int(np.clip(np.round(mst_score), 1, 10)) if detected else -1,
            "mst_probs": json.dumps(mst_probs.tolist()),
            **{f"hair_{k}": float(p) for k, p in zip(hair_keys, hair_probs)},
        })
        embs.append(vec.squeeze(0).cpu().numpy())

    df = pd.DataFrame(rows)
    df.to_parquet(DATA_DIR / "catalog.parquet", index=False)
    np.save(DATA_DIR / "clip_embs.npy", np.stack(embs))
    print(f"Indexed {len(df)} items | MST coverage: {df['mst_detected'].mean():.1%}")


if __name__ == "__main__":
    run()