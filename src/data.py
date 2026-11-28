"""Data loading and (cold-drug) splitting for BindingDB_Kd from TDC.

Every script gets its splits from get_splits(seed), so all models are
evaluated on exactly the same train/val/test partitions.
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"          # downloaded by TDC; never committed (.gitignore)

_data = None

# PyTDC imports these at load time for its single-cell / language-model features.
# We never use those features, so on machines where they are not installed we
# replace them with dummies instead of installing heavy, hard-to-build packages.
_UNUSED = {"tiledbsoma", "cellxgene_census", "gget", "accelerate",
           "datasets", "evaluate", "transformers"}


def _import_dti():
    for _ in range(30):
        try:
            from tdc.multi_pred import DTI
            return DTI
        except ModuleNotFoundError as e:
            name = e.name or ""
            if name.split(".")[0] not in _UNUSED:
                raise              # a genuinely needed package: let the error show
            parts = name.split(".")
            for i in range(1, len(parts) + 1):
                sys.modules.setdefault(".".join(parts[:i]), MagicMock())
    raise ImportError("Could not import tdc.multi_pred")


def load_data():
    """Download (first call only) and preprocess BindingDB_Kd.

    - harmonize_affinities: collapse duplicate (drug, target) pairs
    - convert_to_log: Kd in nM -> pKd = -log10(Kd in M); higher = tighter binding
    """
    global _data
    if _data is None:
        DTI = _import_dti()
        DATA_DIR.mkdir(exist_ok=True)
        d = DTI(name="BindingDB_Kd", path=str(DATA_DIR))
        d.harmonize_affinities(mode="max_affinity")
        d.convert_to_log(form="binding")
        _data = d
    return _data


def get_full_df():
    return load_data().get_data()


def get_splits(seed, frac=(0.7, 0.1, 0.2)):
    """Cold-drug split: no drug in the test (or val) set appears in train.

    Returns train, val, test DataFrames with columns
    Drug_ID, Drug (SMILES), Target_ID, Target (amino-acid sequence), Y (pKd).
    """
    s = load_data().get_split(method="cold_split", column_name="Drug",
                              seed=seed, frac=list(frac))
    train, val, test = s["train"], s["valid"], s["test"]
    # Leakage guard: fail loudly if any drug is shared between partitions.
    tr, va, te = set(train.Drug), set(val.Drug), set(test.Drug)
    assert not (tr & te) and not (tr & va) and not (va & te), "Drug leakage between splits!"
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)