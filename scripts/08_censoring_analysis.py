import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
print("Running censoring analysis (seed 0 test predictions)...")

def rmse(d):
    return np.sqrt(((d.Y - d.pred) ** 2).mean())

for m in ["target_mean", "xgboost", "deepdta"]:
    f = ROOT / "results" / "preds" / f"{m}_seed0.csv"
    if not f.exists():
        print(f"{m:12s} MISSING: {f}")
        continue
    d = pd.read_csv(f)
    spike = (d.Y - 5).abs() < 1e-3
    print(f"{m:12s} share at pKd 5: {spike.mean():.2f} | "
          f"RMSE on those rows: {rmse(d[spike]):.3f} | "
          f"RMSE on the rest: {rmse(d[~spike]):.3f}")