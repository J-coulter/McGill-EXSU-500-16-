"""Model 2: XGBoost on Morgan fingerprint + dipeptide composition.

Step A (once):   python scripts/03_xgboost.py --tune
    Small grid search on seed 0, scored on VALIDATION RMSE only.
    Writes results/xgb_best_params.json.
Step B:          python scripts/03_xgboost.py
    Final runs on seeds 0-4 with the chosen params (test set predicted once per seed).
"""
import sys, json, argparse, itertools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import xgboost as xgb
from src.data import get_splits, ROOT
from src.features import featurize
from src.metrics import save_run, rmse

PARAMS_FILE = ROOT / "results" / "xgb_best_params.json"
DEFAULTS = dict(max_depth=8, learning_rate=0.05, colsample_bytree=0.5)
GRID = dict(max_depth=[6, 8, 10], learning_rate=[0.05, 0.1], colsample_bytree=[0.3, 0.5])


def make_model(params, n_estimators, seed):
    return xgb.XGBRegressor(n_estimators=n_estimators, subsample=0.8, tree_method="hist",
                            early_stopping_rounds=50, random_state=seed, n_jobs=-1, **params)


ap = argparse.ArgumentParser()
ap.add_argument("--tune", action="store_true", help="grid search on seed-0 validation set")
ap.add_argument("--seeds", type=int, default=5)
args = ap.parse_args()

if args.tune:
    train, val, _ = get_splits(0)               # test split is never featurised or scored here
    Xtr, Xva = featurize(train), featurize(val)
    best, best_p = float("inf"), None
    keys = list(GRID)
    for combo in itertools.product(*GRID.values()):
        p = dict(zip(keys, combo))
        m = make_model(p, 1000, 0)
        m.fit(Xtr, train.Y, eval_set=[(Xva, val.Y)], verbose=False)
        v = rmse(val.Y.values, m.predict(Xva))
        print(p, f"val RMSE {v:.4f}")
        if v < best:
            best, best_p = v, p
    print("BEST:", best_p, best)
    PARAMS_FILE.write_text(json.dumps(best_p, indent=2))
    sys.exit()

params = json.loads(PARAMS_FILE.read_text()) if PARAMS_FILE.exists() else DEFAULTS
print("Using params:", params)

for seed in range(args.seeds):
    train, val, test = get_splits(seed)
    Xtr, Xva, Xte = featurize(train), featurize(val), featurize(test)
    model = make_model(params, 2000, seed)
    model.fit(Xtr, train.Y, eval_set=[(Xva, val.Y)], verbose=False)   # early stop on VAL
    pred = model.predict(Xte)                                           # test used once
    save_run("xgboost", seed, test, pred)
    if seed == 0:
        model.save_model(str(ROOT / "results" / "xgb_seed0.json"))      # for SHAP in 06
