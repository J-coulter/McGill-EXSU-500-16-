"""Step 6: manuscript figures (your own work) + the required interpretability artifact.

 1. Predicted vs true pKd scatter for each model (seed 0)
 2. Test RMSE binned by how many training examples the target has (honest limitation)
 3. SHAP for XGBoost (top features) + top fingerprint bits drawn as substructures
Outputs go to figures/.  Requires results from scripts 02-04.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data import get_splits, ROOT
from src.metrics import PRED_DIR, rmse

FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
models = [m for m in ["global_mean", "target_mean", "xgboost", "deepdta"]
          if (PRED_DIR / f"{m}_seed0.csv").exists()]
if not models:
    sys.exit("No predictions found. Run scripts 02-04 first.")
preds = {m: pd.read_csv(PRED_DIR / f"{m}_seed0.csv") for m in models}

# 1. predicted vs true --------------------------------------------------------
show = [m for m in models if m != "global_mean"]
fig, axes = plt.subplots(1, len(show), figsize=(4.2 * len(show), 4), squeeze=False)
for ax, m in zip(axes[0], show):
    d = preds[m]
    ax.scatter(d.Y, d.pred, s=3, alpha=0.25)
    lo, hi = d.Y.min(), d.Y.max()
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("true pKd"); ax.set_ylabel("predicted pKd")
    ax.set_title(f"{m}  (RMSE {rmse(d.Y, d.pred):.2f})")
plt.tight_layout(); plt.savefig(FIG / "pred_vs_true.png", dpi=200); plt.close()

# 2. error vs. number of training examples for the target --------------------
train, val, test = get_splits(0)
counts = train.groupby("Target_ID").size()
tcount = test.Target_ID.map(counts).fillna(0).values          # aligned with test rows
bins = [-1, 0, 10, 50, 200, 1e9]
labels = ["0 (unseen)", "1-10", "11-50", "51-200", ">200"]
cat = pd.cut(tcount, bins=bins, labels=labels)
rows = []
for m in models:
    d = preds[m]
    assert len(d) == len(test)
    for lab in labels:
        mask = np.asarray(cat == lab)
        if mask.sum() > 0:
            rows.append({"model": m, "train examples for target": lab,
                         "n_test": int(mask.sum()), "RMSE": rmse(d.Y[mask], d.pred[mask])})
tab = pd.DataFrame(rows)
tab.to_csv(ROOT / "results" / "rmse_by_target_size.csv", index=False)
piv = tab.pivot(index="train examples for target", columns="model", values="RMSE").reindex(labels)
piv.plot(kind="bar", figsize=(7, 4)); plt.ylabel("test RMSE"); plt.xticks(rotation=0)
plt.title("Error by training-set size of the target (seed 0)")
plt.tight_layout(); plt.savefig(FIG / "rmse_by_target_size.png", dpi=200); plt.close()

# 3. SHAP on XGBoost ------------------------------------------------------------
model_path = ROOT / "results" / "xgb_seed0.json"
if model_path.exists():
    import xgboost as xgb, shap
    from src.features import featurize, feature_names, FP_BITS

    mdl = xgb.XGBRegressor(); mdl.load_model(str(model_path))
    sub = test.sample(min(2000, len(test)), random_state=0)
    X = featurize(sub)
    sv = shap.TreeExplainer(mdl).shap_values(X)
    names = feature_names()
    shap.summary_plot(sv, X, feature_names=names, max_display=20, show=False)
    plt.tight_layout(); plt.savefig(FIG / "shap_summary.png", dpi=200); plt.close()

    # Draw the top drug fingerprint bits as substructures (nice-to-have)
    try:
        from rdkit import Chem
        from rdkit.Chem import Draw, AllChem
        imp = np.abs(sv).mean(0)
        top_bits = [int(i) for i in np.argsort(-imp) if i < FP_BITS][:6]
        found = []
        for b in top_bits:
            for smi in sub.Drug.unique():
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    continue
                bi = {}
                AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=FP_BITS, bitInfo=bi)
                if b in bi:
                    found.append((m, b, bi)); break
        if found:
            fig, axes = plt.subplots(1, len(found), figsize=(3 * len(found), 3), squeeze=False)
            for ax, (m, b, bi) in zip(axes[0], found):
                ax.imshow(Draw.DrawMorganBit(m, b, bi)); ax.set_title(f"bit {b}"); ax.axis("off")
            plt.tight_layout(); plt.savefig(FIG / "shap_top_substructures.png", dpi=200); plt.close()
    except Exception as e:
        print("Substructure drawing skipped:", e)
else:
    print("results/xgb_seed0.json not found - run 03_xgboost.py for SHAP.")
print("Figures written to", FIG)
