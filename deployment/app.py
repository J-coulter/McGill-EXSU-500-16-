"""Public demonstration interface for the EXSU 500 Group 16 binding-affinity model.

Runs the team's own trained XGBoost model (`results/xgb_seed0.json`, produced by
`scripts/03_xgboost.py`) through the same feature code every script uses
(`src/features.py`), so the deployed predictions match the reported ones.

Takes the input the model consumes -- a drug SMILES string and a protein
sequence -- and returns the prediction, a confidence measure, and an
interpretability output, per Section 5.3 of the assignment.

Run locally:  python deployment/app.py
"""

from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import sys

import gradio as gr
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import AA, DIPEP, FP_BITS, drug_feat, prot_feat  # noqa: E402

MODEL_PATH = ROOT / "results" / "xgb_seed0.json"
ERROR_BY_SUPPORT_PATH = ROOT / "results" / "rmse_by_target_size.csv"
SUMMARY_PATH = ROOT / "results" / "summary.csv"
TARGET_SUPPORT_PATH = pathlib.Path(__file__).resolve().parent / "target_support.json"

PROTOTYPE_NOTICE = (
    "**Course prototype — research and educational purposes only. "
    "This is not a medical device and is not for clinical use.**"
)

MAX_SMILES_LENGTH = 1000
MAX_SEQUENCE_LENGTH = 5000

#: Fraction of each target's pairs that land in the training split (70/10/20).
TRAIN_FRACTION = 0.7

DIPEPTIDES = sorted(DIPEP, key=DIPEP.get)


def load_model():
    import xgboost as xgb

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No trained model at {MODEL_PATH}. Run `python scripts/03_xgboost.py` first."
        )
    model = xgb.XGBRegressor()
    model.load_model(str(MODEL_PATH))
    return model


def load_error_buckets() -> list[tuple[str, float, int]]:
    """XGBoost RMSE by how many training pairs the target had, from the team's
    own held-out analysis in results/rmse_by_target_size.csv."""
    buckets: list[tuple[str, float, int]] = []
    if not ERROR_BY_SUPPORT_PATH.exists():
        return buckets
    with ERROR_BY_SUPPORT_PATH.open() as handle:
        for row in csv.DictReader(handle):
            if row["model"] != "xgboost":
                continue
            buckets.append(
                (
                    row["train examples for target"],
                    float(row["RMSE"]),
                    int(row["n_test"]),
                )
            )
    return buckets


def load_headline_metrics() -> str:
    if not SUMMARY_PATH.exists():
        return ""
    frame = pd.read_csv(SUMMARY_PATH)
    row = frame[frame["model"] == "xgboost"]
    if row.empty:
        return ""
    row = row.iloc[0]
    return (
        f"RMSE **{row['RMSE']}** pKd, Pearson **{row['Pearson']}**, "
        f"Spearman **{row['Spearman']}**, concordance index **{row['CI']}** "
        f"(mean ± SD over {int(row['n_seeds'])} seeds)"
    )


MODEL = load_model()
ERROR_BUCKETS = load_error_buckets()
HEADLINE_METRICS = load_headline_metrics()
TARGET_SUPPORT: dict[str, int] = (
    json.loads(TARGET_SUPPORT_PATH.read_text()) if TARGET_SUPPORT_PATH.exists() else {}
)
#: Fallback when the error-by-support table is missing: pooled test RMSE.
DEFAULT_RMSE = 0.955


def clean_sequence(raw: str) -> tuple[str, int]:
    """Strip FASTA headers and whitespace, upper-case, and drop any letter that
    is not one of the twenty standard amino acids. Returns the sequence and how
    many letters were dropped."""
    lines = [line for line in str(raw).splitlines() if not line.startswith(">")]
    joined = "".join(lines).upper()
    letters = [character for character in joined if character.isalpha()]
    kept = [character for character in letters if character in AA]
    return "".join(kept), len(letters) - len(kept)


def support_for_target(sequence: str) -> int | None:
    """Approximate number of training pairs BindingDB_Kd holds for this target,
    or None when the target does not appear in the dataset at all."""
    digest = hashlib.sha1(sequence.encode()).hexdigest()[:16]
    total = TARGET_SUPPORT.get(digest)
    if total is None:
        return None
    return int(round(total * TRAIN_FRACTION))


def bucket_for_support(train_pairs: int | None) -> tuple[str, float]:
    """Pick the held-out RMSE bucket matching this target's training support."""
    if not ERROR_BUCKETS:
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
    for name, rmse, _ in ERROR_BUCKETS:
        if name == label:
            return name, rmse
    return "overall", DEFAULT_RMSE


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


def predict(smiles: str, sequence: str):
    """Returns (prediction markdown, confidence markdown, interpretability markdown)."""
    import xgboost as xgb

    smiles = (smiles or "").strip()
    sequence_raw = (sequence or "").strip()

    if not smiles or not sequence_raw:
        return "Enter both a drug SMILES string and a protein sequence.", "", ""
    if len(smiles) > MAX_SMILES_LENGTH:
        return (
            f"That SMILES string is longer than {MAX_SMILES_LENGTH} characters. "
            "Please check the input.",
            "",
            "",
        )
    if len(sequence_raw) > MAX_SEQUENCE_LENGTH:
        return (
            f"That sequence is longer than {MAX_SEQUENCE_LENGTH} characters. "
            "Please check the input.",
            "",
            "",
        )

    from rdkit import Chem

    if Chem.MolFromSmiles(smiles) is None:
        return (
            "That SMILES string could not be parsed as a molecule. "
            "Please check it and try again.",
            "",
            "",
        )

    residues, dropped = clean_sequence(sequence_raw)
    if len(residues) < 2:
        return (
            "That protein sequence has fewer than two standard amino-acid "
            "residues. Please paste a single-letter sequence, for example "
            "`MSHHWGYGKHNGPEHWHKDF...`.",
            "",
            "",
        )

    try:
        features = np.hstack([drug_feat(smiles), prot_feat(residues)]).reshape(1, -1)
        prediction = float(MODEL.predict(features)[0])
        contributions = MODEL.get_booster().predict(
            xgb.DMatrix(features), pred_contribs=True
        )[0]
    except Exception as error:  # keep the interface alive on anything unforeseen
        return (
            f"The model could not score this input ({type(error).__name__}). "
            "Please try a different molecule or sequence.",
            "",
            "",
        )

    kd_nm = 10 ** (9 - prediction)
    strength = (
        "strong binding" if prediction >= 8
        else "moderate binding" if prediction >= 6
        else "weak binding"
    )
    prediction_text = (
        f"### Predicted pKd: **{prediction:.2f}**\n\n"
        f"Equivalent Kd ≈ **{kd_nm:,.1f} nM** — in the range usually described as "
        f"{strength}.\n\n"
        "Higher pKd means tighter predicted binding. This is a model estimate, "
        "not a measurement."
    )

    train_pairs = support_for_target(residues)
    label, rmse = bucket_for_support(train_pairs)
    margin = 1.96 * rmse
    low, high = prediction - margin, prediction + margin

    if train_pairs is None:
        support_line = (
            "- This protein sequence does **not** appear in BindingDB_Kd, so the "
            "model has never seen this target. That is the least reliable case."
        )
    else:
        support_line = (
            f"- BindingDB_Kd holds roughly **{train_pairs} training pairs** for this "
            f"target, which puts it in the *{label}* group."
        )

    confidence_text = (
        "### Confidence\n\n"
        f"**95% interval: {low:.2f} – {high:.2f} pKd** (±{margin:.2f})\n\n"
        f"{support_line}\n"
        f"- Held-out RMSE for that group was **{rmse:.2f}** pKd "
        "(`results/rmse_by_target_size.csv`), and the interval is ±1.96 × that "
        "error.\n"
        "- Accuracy depends heavily on how well represented the target is: the "
        "model is roughly twice as accurate on well-studied targets as on ones "
        "it has never seen.\n"
    )
    if dropped > 0:
        confidence_text += (
            f"\n*Note: {dropped} non-standard residue(s) were ignored; only the "
            "20 standard amino acids are modelled.*\n"
        )

    n_features = FP_BITS + len(DIPEPTIDES)
    order = np.argsort(-np.abs(contributions[:n_features]))[:8]
    rows = []
    for index in order:
        value = float(contributions[index])
        if abs(value) < 1e-6:
            continue
        if index < FP_BITS:
            present = features[0, index] > 0
            described = describe_bit(int(index), smiles)
            label_text = (
                f"drug {described}" if present else f"absence of {described}"
            )
        else:
            dipeptide = DIPEPTIDES[int(index) - FP_BITS]
            frequency = float(features[0, index])
            label_text = (
                f"target dipeptide **{dipeptide}** (frequency {frequency:.4f})"
            )
        direction = "increases" if value > 0 else "decreases"
        rows.append(f"| {label_text} | {value:+.3f} | {direction} predicted affinity |")

    baseline = float(contributions[-1])
    interpretability_text = (
        "### What drove this prediction\n\n"
        f"Starting point (model's base value): **{baseline:.2f}** pKd. The features "
        "below are the eight largest SHAP contributions moving the prediction away "
        "from it.\n\n"
        "| Feature | Contribution (pKd) | Effect |\n|---|---|---|\n"
        + "\n".join(rows)
        + "\n\nThese are exact Shapley values from the gradient-boosted trees, the "
        "same attribution method behind `figures/shap_summary.png`. They describe "
        "this model's behaviour on this input, not a causal or pharmacological "
        "mechanism."
    )

    return prediction_text, confidence_text, interpretability_text


EXAMPLES = [
    [
        "Cc1ccc(CNS(=O)(=O)c2ccc(S(N)(=O)=O)s2)cc1",
        "MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLKGGPLDGTYRLIQFHFHWGSLDGQGSEHTVDKKKYAAELHLVHWNTKYGDFGKAVQQPDGLAVLGIFLKVGSAKPGLQKVVDVLDSIKTKGKSADFTNFDPRGLLPESLDYWTYPGSLTTPPLLECVTWIVLKEPISVSSEQVLKFRKLNFNGEGEPEELMVDNWRPAQPLKNRQIKASFK",
    ],
    ["CC(=O)Oc1ccccc1C(=O)O", "MKWVTFISLLLLFSSAYSRGVFRRDTHKSEIAHRFKDLGEEHFKGLVLIAFSQ"],
]

CSS = """
#notice {background:#7f1d1d; color:#fff; padding:14px 18px; border-radius:8px;
         font-size:1.02rem; line-height:1.45; margin-bottom:10px;}
#notice p, #notice strong, #notice * {margin:0; color:#ffffff !important;}
#footer-notice {border-top:1px solid #d1d5db; margin-top:18px; padding-top:10px;
                font-size:0.92rem;}
"""

with gr.Blocks(title="Drug-Target Binding Affinity Prototype") as demo:
    # Rendered first and never hidden, so the notice is visible at all times.
    gr.Markdown(PROTOTYPE_NOTICE, elem_id="notice")

    gr.Markdown(
        "# Drug–target binding affinity prediction\n"
        "McGill EXSU 500 — Applications of Artificial Intelligence in "
        "Experimental Surgery, Group 16.\n\n"
        "Enter a small molecule as SMILES and a protein target as a "
        "single-letter amino-acid sequence. The model predicts **pKd**, the "
        "negative log of the dissociation constant."
    )

    with gr.Row():
        with gr.Column():
            smiles_input = gr.Textbox(
                label="Drug (SMILES)",
                placeholder="CC(=O)Oc1ccccc1C(=O)O",
                lines=2,
            )
            sequence_input = gr.Textbox(
                label="Protein target (amino-acid sequence)",
                placeholder="MSHHWGYGKHNGPEHWHKDFPIAK...",
                lines=6,
            )
            submit = gr.Button("Predict binding affinity", variant="primary")
            gr.Examples(
                examples=EXAMPLES,
                inputs=[smiles_input, sequence_input],
                label="Examples (a carbonic anhydrase II inhibitor; aspirin and albumin)",
            )
        with gr.Column():
            prediction_output = gr.Markdown()
            confidence_output = gr.Markdown()
            interpretability_output = gr.Markdown()

    about = [
        "### About this model",
        "- Gradient-boosted trees (XGBoost) on Morgan fingerprints (ECFP4-like, "
        f"{FP_BITS} bits) for the drug and dipeptide composition "
        f"({len(DIPEPTIDES)} features) for the target — the `xgboost` model from "
        "`scripts/03_xgboost.py`, the best of the four the team compared.",
        "- Trained on BindingDB_Kd obtained through Therapeutics Data Commons, "
        "duplicate pairs harmonised to the strongest affinity and converted to pKd.",
        "- Evaluated on a **cold-drug split**: no drug in the test set appears in "
        "training, which is the honest setting for a new candidate molecule and "
        "scores lower than a random split would.",
    ]
    if HEADLINE_METRICS:
        about.append(f"- Held-out test performance: {HEADLINE_METRICS}.")
    about.append(
        "- Known limits: Kd values come from heterogeneous assays, coverage is "
        "biased toward well-studied targets, the target is represented only by "
        "amino-acid composition rather than structure, and performance on protein "
        "families absent from BindingDB is unknown."
    )
    gr.Markdown("\n".join(about))

    gr.Markdown(
        PROTOTYPE_NOTICE
        + "\n\nCode and licensing: "
        "[github.com/J-coulter/McGill-EXSU-500-16-]"
        "(https://github.com/J-coulter/McGill-EXSU-500-16-). "
        "Data: BindingDB (CC BY 4.0; ChEMBL-derived records CC BY-SA 3.0) "
        "obtained through Therapeutics Data Commons.",
        elem_id="footer-notice",
    )

    submit.click(
        predict,
        inputs=[smiles_input, sequence_input],
        outputs=[prediction_output, confidence_output, interpretability_output],
    )

if __name__ == "__main__":
    demo.launch(css=CSS)
