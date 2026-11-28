"""Hand-crafted features for the classical (XGBoost / RF) model.

Drug:    Morgan (ECFP4-like) fingerprint, 2048 bits
Protein: dipeptide composition, 400 dims (normalised counts)
"""
from itertools import product
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

FP_BITS = 2048
_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)

AA = "ACDEFGHIKLMNPQRSTVWY"
DIPEP = {a + b: i for i, (a, b) in enumerate(product(AA, AA))}


def drug_feat(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return np.zeros(FP_BITS, np.float32)
    return _gen.GetFingerprintAsNumPy(m).astype(np.float32)


def prot_feat(seq):
    v = np.zeros(400, np.float32)
    for i in range(len(seq) - 1):
        j = DIPEP.get(seq[i:i + 2])
        if j is not None:
            v[j] += 1
    return v / max(1, len(seq) - 1)


def featurize(df):
    """Features for every row. Computed once per unique drug / protein (much faster)."""
    dcache = {s: drug_feat(s) for s in df.Drug.unique()}
    pcache = {s: prot_feat(s) for s in df.Target.unique()}
    D = np.stack(df.Drug.map(dcache).values)
    P = np.stack(df.Target.map(pcache).values)
    return np.hstack([D, P])


def feature_names():
    return [f"fp_{i}" for i in range(FP_BITS)] + [f"dipep_{a+b}" for a, b in product(AA, AA)]
