"""Prediction, confidence and interpretability for the demonstration interface.

Kept apart from the user interface so the logic can be tested without a browser
and so any front end gives identical answers. Everything here runs the team's
own trained model (`results/xgb_seed0.json`) through `src.features`, the same
feature code the training scripts use.
"""

from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import sys
from dataclasses import dataclass, field

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.features import AA, DIPEP, FP_BITS, drug_feat, prot_feat  # noqa: E402

MODEL_PATH = ROOT / "results" / "xgb_seed0.json"
ERROR_BY_SUPPORT_PATH = ROOT / "results" / "rmse_by_target_size.csv"
SUMMARY_PATH = ROOT / "results" / "summary.csv"
TARGET_SUPPORT_PATH = HERE / "target_support.json"

PROTOTYPE_NOTICE = (
    "Course prototype — research and educational purposes only. "
    "This is not a medical device and is not for clinical use."
)

MAX_SMILES_LENGTH = 1000
MAX_SEQUENCE_LENGTH = 5000

#: Fraction of a target's pairs that land in the training split (70/10/20).
TRAIN_FRACTION = 0.7
#: Used only if results/rmse_by_target_size.csv is missing.
DEFAULT_RMSE = 0.955

DIPEPTIDES = sorted(DIPEP, key=DIPEP.get)
N_FEATURES = FP_BITS + len(DIPEPTIDES)


class InvalidInput(Exception):
    """Raised when the input cannot be scored; the message is shown to the user."""


@dataclass
class Prediction:
    pkd: float
    kd_nm: float
    strength: str
    interval: tuple[float, float]
    margin: float
    bucket: str
    bucket_rmse: float
    train_pairs: int | None
    dropped_residues: int
    baseline: float
    contributions: list[tuple[str, float]] = field(default_factory=list)


def load_model():
    import xgboost as xgb

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model at {MODEL_PATH}. Run `python scripts/03_xgboost.py` first."
        )
    model = xgb.XGBRegressor()
    model.load_model(str(MODEL_PATH))
    return model


def load_error_buckets() -> dict[str, float]:
    """XGBoost RMSE by how many training pairs the target had, from the team's
    own held-out analysis."""
    buckets: dict[str, float] = {}
    if ERROR_BY_SUPPORT_PATH.exists():
        with ERROR_BY_SUPPORT_PATH.open() as handle:
            for row in csv.DictReader(handle):
                if row["model"] == "xgboost":
                    buckets[row["train examples for target"]] = float(row["RMSE"])
    return buckets


def load_summary_row() -> dict[str, str]:
    if not SUMMARY_PATH.exists():
        return {}
    with SUMMARY_PATH.open() as handle:
        for row in csv.DictReader(handle):
            if row["model"] == "xgboost":
                return row
    return {}


def load_target_support() -> dict[str, int]:
    if TARGET_SUPPORT_PATH.exists():
        return json.loads(TARGET_SUPPORT_PATH.read_text())
    return {}


def clean_sequence(raw: str) -> tuple[str, int]:
    """Strip FASTA headers and whitespace, upper-case, and drop any letter that
    is not one of the twenty standard amino acids. Returns the cleaned sequence
    and how many letters were dropped."""
    lines = [line for line in str(raw).splitlines() if not line.startswith(">")]
    letters = [character for character in "".join(lines).upper() if character.isalpha()]
    kept = [character for character in letters if character in AA]
    return "".join(kept), len(letters) - len(kept)


def support_for_target(sequence: str, support: dict[str, int]) -> int | None:
    """Approximate number of training pairs BindingDB_Kd holds for this target,
    or None when the target does not appear in the dataset at all."""
    digest = hashlib.sha1(sequence.encode()).hexdigest()[:16]
    total = support.get(digest)
    if total is None:
        return None
    return int(round(total * TRAIN_FRACTION))


def bucket_for_support(train_pairs: int | None, buckets: dict[str, float]):
    if not buckets:
        return "overall", DEFAULT_RMSE
    if train_pairs is None or train_pairs == 0:
        label = "0 (unseen)"
    elif train_pairs <= 10:
        label = "1-10"
    elif train_pairs <= 50:
        label = "11-50"
    elif train_pairs <= 200:
        label = "51-200"
    else:
        label = ">200"
    return label, buckets.get(label, DEFAULT_RMSE)


def describe_bit(bit: int, smiles: str) -> str:
    """Name the chemical environment a Morgan bit stands for, when RDKit can."""
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return f"substructure (bit {bit})"
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FP_BITS)
    extra = rdFingerprintGenerator.AdditionalOutput()
    extra.AllocateBitInfoMap()
    generator.GetFingerprint(molecule, additionalOutput=extra)
    hits = extra.GetBitInfoMap().get(bit)
    if not hits:
        return f"substructure (bit {bit})"
    atom_index, radius = hits[0]
    try:
        environment = Chem.FindAtomEnvironmentOfRadiusN(molecule, radius, atom_index)
        fragment = Chem.MolToSmiles(Chem.PathToSubmol(molecule, environment))
    except Exception:
        fragment = ""
    atom = molecule.GetAtomWithIdx(atom_index).GetSymbol()
    if fragment:
        return f"substructure `{fragment}` around {atom}{atom_index} (radius {radius})"
    return f"environment of atom {atom}{atom_index} (radius {radius})"


def strength_band(pkd: float) -> str:
    if pkd >= 8:
        return "strong binding"
    if pkd >= 6:
        return "moderate binding"
    return "weak binding"


def predict(
    smiles: str,
    sequence: str,
    model,
    buckets: dict[str, float],
    support: dict[str, int],
    n_contributions: int = 8,
) -> Prediction:
    """Score one drug-target pair. Raises InvalidInput with a message meant for
    the user when the input cannot be scored."""
    import xgboost as xgb
    from rdkit import Chem

    smiles = (smiles or "").strip()
    sequence_raw = (sequence or "").strip()

    if not smiles or not sequence_raw:
        raise InvalidInput("Enter both a drug SMILES string and a protein sequence.")
    if len(smiles) > MAX_SMILES_LENGTH:
        raise InvalidInput(
            f"That SMILES string is longer than {MAX_SMILES_LENGTH} characters. "
            "Please check the input."
        )
    if len(sequence_raw) > MAX_SEQUENCE_LENGTH:
        raise InvalidInput(
            f"That sequence is longer than {MAX_SEQUENCE_LENGTH} characters. "
            "Please check the input."
        )
    if Chem.MolFromSmiles(smiles) is None:
        raise InvalidInput(
            "That SMILES string could not be parsed as a molecule. "
            "Please check it and try again."
        )

    residues, dropped = clean_sequence(sequence_raw)
    if len(residues) < 2:
        raise InvalidInput(
            "That protein sequence has fewer than two standard amino-acid residues. "
            "Please paste a single-letter sequence, for example "
            "`MSHHWGYGKHNGPEHWHKDF...`."
        )

    try:
        features = np.hstack([drug_feat(smiles), prot_feat(residues)]).reshape(1, -1)
        pkd = float(model.predict(features)[0])
        contributions = model.get_booster().predict(
            xgb.DMatrix(features), pred_contribs=True
        )[0]
    except Exception as error:  # keep the interface alive on anything unforeseen
        raise InvalidInput(
            f"The model could not score this input ({type(error).__name__}). "
            "Please try a different molecule or sequence."
        ) from error

    train_pairs = support_for_target(residues, support)
    bucket, rmse = bucket_for_support(train_pairs, buckets)
    margin = 1.96 * rmse

    described: list[tuple[str, float]] = []
    order = np.argsort(-np.abs(contributions[:N_FEATURES]))[:n_contributions]
    for index in order:
        value = float(contributions[index])
        if abs(value) < 1e-6:
            continue
        if index < FP_BITS:
            text = describe_bit(int(index), smiles)
            label = text if features[0, index] > 0 else f"absence of {text}"
            if features[0, index] > 0:
                label = f"drug {label}"
        else:
            dipeptide = DIPEPTIDES[int(index) - FP_BITS]
            label = (
                f"target dipeptide {dipeptide} "
                f"(frequency {features[0, index]:.4f})"
            )
        described.append((label, value))

    return Prediction(
        pkd=pkd,
        kd_nm=10 ** (9 - pkd),
        strength=strength_band(pkd),
        interval=(pkd - margin, pkd + margin),
        margin=margin,
        bucket=bucket,
        bucket_rmse=rmse,
        train_pairs=train_pairs,
        dropped_residues=dropped,
        baseline=float(contributions[-1]),
        contributions=described,
    )
