"""Model 1: trivial baselines (required by the spec).

 - global_mean : predict the training mean pKd for everything
 - target_mean : predict the mean pKd of that protein in train (fallback: global mean)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from src.data import get_splits
from src.metrics import save_run

for seed in range(5):
    train, val, test = get_splits(seed)

    save_run("global_mean", seed, test, np.full(len(test), train.Y.mean()))

    tmean = train.groupby("Target_ID").Y.mean()
    pred = test.Target_ID.map(tmean).fillna(train.Y.mean()).values
    save_run("target_mean", seed, test, pred)
