"""Step 5: build the headline table (mean +/- SD over seeds, plus bootstrap CI on RMSE).

Outputs: results/summary.csv, results/summary.md
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from src.metrics import METRIC_DIR, PRED_DIR, RESULTS, bootstrap_ci

files = sorted(METRIC_DIR.glob("*.csv"))
if not files:
    sys.exit("No results found. Run scripts 02-04 first.")
res = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

cols = ["RMSE", "MAE", "Pearson", "Spearman", "CI"]
order = [m for m in ["global_mean", "target_mean", "xgboost", "deepdta"] if m in res.model.unique()]
rows = []
for m in order:
    r = res[res.model == m]
    row = {"model": m, "n_seeds": len(r)}
    for c in cols:
        row[c] = f"{r[c].mean():.3f} ± {r[c].std():.3f}" if r[c].notna().any() else "n/a"
    p = PRED_DIR / f"{m}_seed0.csv"
    if p.exists():
        d = pd.read_csv(p)
        lo, hi = bootstrap_ci(d.Y, d.pred)
        row["RMSE 95% CI (seed 0, bootstrap)"] = f"[{lo:.3f}, {hi:.3f}]"
    rows.append(row)

summary = pd.DataFrame(rows)
summary.to_csv(RESULTS / "summary.csv", index=False)
try:
    (RESULTS / "summary.md").write_text(summary.to_markdown(index=False))
except ImportError:                       # needs `pip install tabulate`
    (RESULTS / "summary.md").write_text(summary.to_string(index=False))
print(summary.to_string(index=False))
