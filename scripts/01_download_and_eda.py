"""Step 1: download BindingDB_Kd, describe it, verify the cold-drug splits.

Run from the repo root:  python scripts/01_download_and_eda.py
Outputs: figures/eda_distributions.png, results/eda_summary.txt
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import get_full_df, get_splits, ROOT

(ROOT / "figures").mkdir(exist_ok=True)
(ROOT / "results").mkdir(exist_ok=True)

df = get_full_df()
lines = []
def log(s=""):
    print(s); lines.append(str(s))

log(f"Rows (drug-target pairs): {len(df)}")
log(f"Unique drugs:   {df.Drug.nunique()}")
log(f"Unique targets: {df.Target.nunique()}")
log("pKd summary:\n" + df.Y.describe().to_string())
log(f"SMILES length   median/max: {df.Drug.str.len().median():.0f} / {df.Drug.str.len().max()}")
log(f"Protein length  median/max: {df.Target.str.len().median():.0f} / {df.Target.str.len().max()}")
per_t = df.groupby("Target_ID").size()
log(f"Rows per target  median/max: {per_t.median():.0f} / {per_t.max()}")
per_d = df.groupby("Drug_ID").size()
log(f"Rows per drug    median/max: {per_d.median():.0f} / {per_d.max()}")

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].hist(df.Y, bins=50); ax[0].set_xlabel("pKd"); ax[0].set_ylabel("pairs"); ax[0].set_title("Affinity distribution")
ax[1].hist(per_t, bins=50, log=True); ax[1].set_xlabel("pairs per target"); ax[1].set_title("Target frequency")
ax[2].hist(df.Target.str.len(), bins=50); ax[2].set_xlabel("protein length"); ax[2].set_title("Protein length")
plt.tight_layout(); plt.savefig(ROOT / "figures" / "eda_distributions.png", dpi=200)

log("\nSplit check (cold-drug):")
for seed in range(5):
    tr, va, te = get_splits(seed)   # asserts no drug overlap
    n_unseen_t = (~te.Target_ID.isin(tr.Target_ID)).sum()
    log(f" seed {seed}: train={len(tr)} val={len(va)} test={len(te)} | "
        f"test rows with a target unseen in train: {n_unseen_t}")

(ROOT / "results" / "eda_summary.txt").write_text("\n".join(lines))
