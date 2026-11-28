"""Regression metrics, bootstrap confidence intervals and result saving."""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error, mean_absolute_error
from lifelines.utils import concordance_index

from .data import ROOT

RESULTS = ROOT / "results"
PRED_DIR = RESULTS / "preds"
METRIC_DIR = RESULTS / "metrics"


def rmse(y, p):
    return mean_squared_error(y, p) ** 0.5


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    # Constant predictors (baselines) have undefined correlation -> NaN
    if np.std(p) < 1e-12:
        pear = spear = np.nan
    else:
        pear, spear = pearsonr(y, p)[0], spearmanr(y, p)[0]
    return dict(RMSE=rmse(y, p),
                MAE=mean_absolute_error(y, p),
                Pearson=pear,
                Spearman=spear,
                CI=concordance_index(y, p))


def bootstrap_ci(y, p, fn=rmse, n=1000, seed=0):
    """95% percentile bootstrap CI of fn(y, p), resampling test rows."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y, float), np.asarray(p, float)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vals.append(fn(y[i], p[i]))
    return tuple(np.percentile(vals, [2.5, 97.5]))


def save_run(model_name, seed, test, pred):
    """Save test predictions and metrics for one (model, seed)."""
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    METRIC_DIR.mkdir(parents=True, exist_ok=True)
    out = test[["Drug_ID", "Target_ID", "Y"]].copy()
    out["pred"] = np.asarray(pred, float)
    out.to_csv(PRED_DIR / f"{model_name}_seed{seed}.csv", index=False)
    m = metrics(test.Y, pred)
    pd.DataFrame([{"model": model_name, "seed": seed, **m}]).to_csv(
        METRIC_DIR / f"{model_name}_seed{seed}.csv", index=False)
    print(f"[{model_name} seed {seed}] " + "  ".join(f"{k}={v:.3f}" for k, v in m.items()))
    return m
