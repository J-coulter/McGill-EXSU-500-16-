"""Model 3: DeepDTA-style two-branch CNN. Use a GPU (e.g. free Colab T4).

    python scripts/04_deepdta.py                        # seeds 0-4, default hyperparameters
    python scripts/04_deepdta.py --seeds 1 --epochs 5   # quick smoke test

Early stopping uses the VALIDATION set only; the test set is predicted once per seed.
Hyperparameters (lr, dropout, ...) should be chosen on seed-0 validation RMSE,
then kept fixed for all seeds.
"""
import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from src.data import get_splits, ROOT
from src.deepdta import train_cnn, predict_df, dev
from src.metrics import save_run

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--patience", type=int, default=10)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--dropout", type=float, default=0.3)
ap.add_argument("--batch_size", type=int, default=256)
args = ap.parse_args()

print("device:", dev)
for seed in range(args.seeds):
    print(f"=== seed {seed} ===")
    train, val, test = get_splits(seed)
    model, dvocab, pvocab, best_val = train_cnn(
        train, val, seed=seed, epochs=args.epochs, patience=args.patience,
        lr=args.lr, dropout=args.dropout, batch_size=args.batch_size)
    pred = predict_df(model, test, dvocab, pvocab)      # test used once
    save_run("deepdta", seed, test, pred)
    if seed == 0:
        torch.save(model.state_dict(), ROOT / "results" / "deepdta_seed0.pt")
