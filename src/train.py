"""Train the deployed binding-affinity model.

Follows the protocol in docs/evaluation-protocol.md:

  * BindingDB_Kd from Therapeutics Data Commons
  * Kd (nM) converted to pKd = 9 - log10(Kd); non-positive Kd dropped
  * duplicate drug-target pairs collapsed to the median pKd
  * cold-drug split grouped by canonical SMILES, 70/10/20, split seed 42
    (two nested GroupShuffleSplit calls, so no drug appears in more than
    one of train / validation / test)
  * five training seeds, reported as mean +/- SD

The five seed models are kept as an ensemble: the interface uses their
spread, combined with the validation residual spread, as its confidence
measure. Artefacts land in artifacts/.

Usage:  python -m src.train [--data-dir data] [--out artifacts]
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.features import N_FEATURES, canonical_smiles, featurise  # noqa: E402

SPLIT_SEED = 42
TRAIN_SEEDS = [0, 1, 2, 3, 4]
TEST_FRACTION = 0.20
VALIDATION_FRACTION_OF_REMAINDER = 0.125  # 0.125 * 0.8 = 0.10 of the whole


#: Harvard Dataverse file id that Therapeutics Data Commons itself downloads
#: BindingDB_Kd from (tdc.metadata.name2id["bindingdb_kd"]). Used as a direct
#: fallback when PyTDC cannot be installed, so the data is identical either way.
TDC_BINDINGDB_KD_URL = "https://dataverse.harvard.edu/api/access/datafile/4291555"


def load_raw(data_dir: str) -> pd.DataFrame:
    """Return the raw BindingDB_Kd table with columns Drug, Target, Y (Kd in nM).

    Prefers PyTDC when it is importable; otherwise downloads the same file TDC
    serves and reads it directly.
    """
    try:
        from tdc.multi_pred import DTI

        return DTI(name="BindingDB_Kd", path=data_dir).get_data()
    except ImportError:
        import urllib.request

        directory = pathlib.Path(data_dir)
        directory.mkdir(parents=True, exist_ok=True)
        local = directory / "bindingdb_kd.tab"
        if not local.exists():
            print("PyTDC unavailable; fetching the TDC file directly ...", flush=True)
            urllib.request.urlretrieve(TDC_BINDINGDB_KD_URL, local)
        frame = pd.read_csv(local, sep="\t")
        return frame.rename(
            columns={"X1": "Drug", "X2": "Target", "ID1": "Drug_ID", "ID2": "Target_ID"}
        )


def load_pairs(data_dir: str) -> pd.DataFrame:
    frame = load_raw(data_dir)
    frame = frame[frame["Y"] > 0].copy()
    frame["pKd"] = 9.0 - np.log10(frame["Y"])
    frame["canonical_drug"] = frame["Drug"].map(canonical_smiles)
    frame = frame.dropna(subset=["canonical_drug", "Target"])
    pairs = (
        frame.groupby(["canonical_drug", "Target"], as_index=False)["pKd"]
        .median()
        .reset_index(drop=True)
    )
    return pairs


def cold_drug_split(pairs: pd.DataFrame):
    groups = pairs["canonical_drug"].to_numpy()
    outer = GroupShuffleSplit(
        n_splits=1, test_size=TEST_FRACTION, random_state=SPLIT_SEED
    )
    remainder_idx, test_idx = next(outer.split(pairs, groups=groups))
    inner = GroupShuffleSplit(
        n_splits=1,
        test_size=VALIDATION_FRACTION_OF_REMAINDER,
        random_state=SPLIT_SEED,
    )
    sub_train, sub_validation = next(
        inner.split(pairs.iloc[remainder_idx], groups=groups[remainder_idx])
    )
    return (
        remainder_idx[sub_train],
        remainder_idx[sub_validation],
        test_idx,
    )


def build_matrix(pairs: pd.DataFrame) -> np.ndarray:
    matrix = np.zeros((len(pairs), N_FEATURES), dtype=np.float32)
    for row, (smiles, sequence) in enumerate(
        zip(pairs["canonical_drug"], pairs["Target"])
    ):
        matrix[row] = featurise(smiles, sequence)
    return matrix


def metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    from scipy.stats import pearsonr, spearmanr

    residual = prediction - truth
    return {
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "pearson_r": float(pearsonr(truth, prediction)[0]),
        "spearman_rho": float(spearmanr(truth, prediction)[0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default="artifacts")
    parser.add_argument("--n-estimators", type=int, default=600)
    args = parser.parse_args()

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    started = time.time()
    print("Loading BindingDB_Kd through TDC ...", flush=True)
    pairs = load_pairs(args.data_dir)
    print(
        f"  {len(pairs):,} unique drug-target pairs, "
        f"{pairs['canonical_drug'].nunique():,} unique drugs, "
        f"{pairs['Target'].nunique():,} unique targets",
        flush=True,
    )

    train_idx, validation_idx, test_idx = cold_drug_split(pairs)
    overlap = set(pairs.iloc[train_idx]["canonical_drug"]) & set(
        pairs.iloc[test_idx]["canonical_drug"]
    )
    assert not overlap, "cold-drug split leaked a drug between train and test"
    print(
        f"  split: {len(train_idx):,} train / {len(validation_idx):,} validation"
        f" / {len(test_idx):,} test",
        flush=True,
    )

    print("Building features ...", flush=True)
    features = build_matrix(pairs)
    target = pairs["pKd"].to_numpy(dtype=np.float32)

    x_train, y_train = features[train_idx], target[train_idx]
    x_validation, y_validation = features[validation_idx], target[validation_idx]
    x_test, y_test = features[test_idx], target[test_idx]

    import xgboost as xgb

    per_seed_test: list[dict[str, float]] = []
    validation_predictions = []
    test_predictions = []

    for seed in TRAIN_SEEDS:
        print(f"Training seed {seed} ...", flush=True)
        model = xgb.XGBRegressor(
            n_estimators=args.n_estimators,
            max_depth=8,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.6,
            min_child_weight=5,
            reg_lambda=1.0,
            objective="reg:squarederror",
            tree_method="hist",
            random_state=seed,
            n_jobs=-1,
            early_stopping_rounds=40,
        )
        model.fit(
            x_train,
            y_train,
            eval_set=[(x_validation, y_validation)],
            verbose=False,
        )
        model.save_model(out / f"model_seed{seed}.json")
        validation_predictions.append(model.predict(x_validation))
        prediction = model.predict(x_test)
        test_predictions.append(prediction)
        seed_metrics = metrics(y_test, prediction)
        per_seed_test.append(seed_metrics)
        print(
            f"  seed {seed}: RMSE {seed_metrics['rmse']:.3f}, "
            f"Pearson r {seed_metrics['pearson_r']:.3f}",
            flush=True,
        )

    ensemble_validation = np.mean(validation_predictions, axis=0)
    ensemble_test = np.mean(test_predictions, axis=0)

    summary = {
        "dataset": "BindingDB_Kd (Therapeutics Data Commons)",
        "n_pairs": int(len(pairs)),
        "n_drugs": int(pairs["canonical_drug"].nunique()),
        "n_targets": int(pairs["Target"].nunique()),
        "split": {
            "scheme": "cold-drug, grouped by canonical SMILES",
            "fractions": "70 / 10 / 20",
            "split_seed": SPLIT_SEED,
            "n_train": int(len(train_idx)),
            "n_validation": int(len(validation_idx)),
            "n_test": int(len(test_idx)),
        },
        "training_seeds": TRAIN_SEEDS,
        "per_seed_test": per_seed_test,
        "test_mean_sd": {
            key: {
                "mean": float(np.mean([m[key] for m in per_seed_test])),
                "sd": float(np.std([m[key] for m in per_seed_test], ddof=1)),
            }
            for key in per_seed_test[0]
        },
        "ensemble_test": metrics(y_test, ensemble_test),
        "ensemble_validation": metrics(y_validation, ensemble_validation),
        # Spread of the validation residuals, used by the interface to widen
        # its interval beyond the ensemble's own disagreement.
        "validation_residual_sd": float(
            np.std(ensemble_validation - y_validation, ddof=1)
        ),
        "train_pkd_mean": float(np.mean(y_train)),
        "train_pkd_sd": float(np.std(y_train, ddof=1)),
        "minutes": round((time.time() - started) / 60, 1),
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["test_mean_sd"], indent=2))
    print(f"Artefacts written to {out}/")


if __name__ == "__main__":
    main()
