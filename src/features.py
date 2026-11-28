"""Feature extraction shared by training and the deployed interface.

Drug side:   Morgan (ECFP4) fingerprint, radius 2, 1024 bits.
Target side: dipeptide composition, 20 x 20 = 400 normalised counts.

Keeping this in one module guarantees the interface builds features exactly
the way the trained model saw them.
"""

from __future__ import annotations

import numpy as np

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
DIPEPTIDES = [a + b for a in AMINO_ACIDS for b in AMINO_ACIDS]

FP_BITS = 1024
FP_RADIUS = 2
N_FEATURES = FP_BITS + len(DIPEPTIDES)


def canonical_smiles(smiles: str) -> str | None:
    """Return the canonical SMILES, or None when RDKit cannot parse it."""
    from rdkit import Chem

    if smiles is None:
        return None
    text = str(smiles).strip()
    if not text:
        return None
    mol = Chem.MolFromSmiles(text)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def clean_sequence(sequence: str) -> str:
    """Upper-case a protein sequence and drop anything that is not one of the
    twenty standard amino-acid letters (whitespace, FASTA headers, digits, X,
    U, B, Z and so on)."""
    if sequence is None:
        return ""
    lines = [
        line for line in str(sequence).splitlines() if not line.startswith(">")
    ]
    joined = "".join(lines).upper()
    return "".join(ch for ch in joined if ch in AMINO_ACIDS)


def morgan_fingerprint(smiles: str, bit_info: dict | None = None) -> np.ndarray:
    """Binary Morgan fingerprint. Raises ValueError on an unparsable molecule."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError("RDKit could not parse this SMILES string.")
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=FP_RADIUS, fpSize=FP_BITS
    )
    if bit_info is not None:
        extra = rdFingerprintGenerator.AdditionalOutput()
        extra.AllocateBitInfoMap()
        fp = generator.GetFingerprint(mol, additionalOutput=extra)
        bit_info.update(extra.GetBitInfoMap())
    else:
        fp = generator.GetFingerprint(mol)
    array = np.zeros(FP_BITS, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(fp, array)
    return array


def dipeptide_composition(sequence: str) -> np.ndarray:
    """Normalised dipeptide counts. An empty or one-residue sequence gives an
    all-zero vector rather than an error."""
    residues = clean_sequence(sequence)
    counts = np.zeros(len(DIPEPTIDES), dtype=np.float32)
    if len(residues) < 2:
        return counts
    index = {dp: i for i, dp in enumerate(DIPEPTIDES)}
    for i in range(len(residues) - 1):
        slot = index.get(residues[i : i + 2])
        if slot is not None:
            counts[slot] += 1.0
    total = counts.sum()
    if total > 0:
        counts /= total
    return counts


def featurise(smiles: str, sequence: str, bit_info: dict | None = None) -> np.ndarray:
    """Concatenated drug and target features for one pair."""
    return np.concatenate(
        [morgan_fingerprint(smiles, bit_info), dipeptide_composition(sequence)]
    )


def feature_names() -> list[str]:
    return [f"morgan_bit_{i}" for i in range(FP_BITS)] + [
        f"dipeptide_{dp}" for dp in DIPEPTIDES
    ]
