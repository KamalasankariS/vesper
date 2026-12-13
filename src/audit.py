import json
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path("data")
ARTIFACTS = Path("artifacts")
ARTIFACTS.mkdir(exist_ok=True)


def run():
    df = pd.read_parquet(DATA_DIR / "catalog.parquet")
    faces = df[df["mst_detected"]].copy()

    faces["cohort"] = pd.cut(
        faces["mst_bucket"], bins=[0, 3, 6, 10], labels=["mst_1_3", "mst_4_6", "mst_7_10"]
    )

    report = (
        faces.groupby("cohort", observed=False)
        .agg(
            count=("item_id", "count"),
            share_pct=("item_id", lambda s: round(100.0 * len(s) / len(faces), 2)),
            mean_spread=("mst_spread", lambda s: round(float(s.mean()), 4)),
            mean_luminance=("luminance", lambda s: round(float(s.mean()), 2)),
            low_light_pct=("luminance", lambda s: round(100.0 * (s < 85.0).mean(), 2)),
        )
        .reset_index()
    )
    print(report.to_string(index=False))

    calibrated = []
    for _, r in df.iterrows():
        p = np.array(json.loads(r["mst_probs"]), dtype=np.float32)
        if not r["mst_detected"] or p.sum() == 0:
            calibrated.append(p.tolist())
            continue

        # Smooth confidence when image is underexposed or predictor variance is high
        temp = 1.0 + (0.35 if r["luminance"] < 85.0 else 0.0) + (0.25 if r["mst_spread"] > 0.85 else 0.0)
        logits = np.log(np.clip(p, 1e-6, 1.0)) / temp
        cal = np.exp(logits) / np.exp(logits).sum()
        calibrated.append(cal.tolist())

    df["mst_probs_cal"] = [json.dumps(x) for x in calibrated]
    df.to_parquet(DATA_DIR / "catalog.parquet", index=False)
    report.to_json(ARTIFACTS / "audit_report.json", orient="records", indent=2)


if __name__ == "__main__":
    run()