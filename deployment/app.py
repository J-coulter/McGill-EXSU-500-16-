"""Public demonstration interface for the EXSU 500 Group 16 binding-affinity model.

Takes the input the model consumes (a drug SMILES string and a protein
sequence) and returns the predicted pKd, a confidence measure, and an
interpretability view of which features drove the prediction.

Run locally:  python deployment/app.py
"""

from __future__ import annotations

import json
import pathlib
import sys

import gradio as gr
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.features import (  # noqa: E402
    AMINO_ACIDS,
    DIPEPTIDES,
    FP_BITS,
    N_FEATURES,
    clean_sequence,
    dipeptide_composition,
    morgan_fingerprint,
)

ARTIFACTS = ROOT / "artifacts"
TRAIN_SEEDS = [0, 1, 2, 3, 4]

PROTOTYPE_NOTICE = (
    "**Course prototype — research and educational purposes only. "
    "This is not a medical device and is not for clinical use.**"
)

MAX_SMILES_LENGTH = 1000
MAX_SEQUENCE_LENGTH = 5000


def load_models():
    import xgboost as xgb

    models = []
    for seed in TRAIN_SEEDS:
        path = ARTIFACTS / f"model_seed{seed}.json"
        if not path.exists():
            continue
        booster = xgb.Booster()
        booster.load_model(str(path))
        models.append(booster)
    if not models:
        raise FileNotFoundError(
            f"No trained model found in {ARTIFACTS}. Run `python -m src.train` first."
        )
    metrics_path = ARTIFACTS / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    return models, metrics


MODELS, METRICS = load_models()
RESIDUAL_SD = float(METRICS.get("validation_residual_sd", 0.95))
TEST_RMSE = METRICS.get("ensemble_test", {}).get("rmse")
TEST_R = METRICS.get("ensemble_test", {}).get("pearson_r")
N_TRAIN = METRICS.get("split", {}).get("n_train")


def describe_bit(bit: int, bit_info: dict, smiles: str) -> str:
    """Name the chemical environment behind one Morgan bit, when RDKit can."""
    from rdkit import Chem

    hits = bit_info.get(bit)
    if not hits:
        return f"substructure (bit {bit})"
    atom_index, radius = hits[0]
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return f"substructure (bit {bit})"
    try:
        environment = Chem.FindAtomEnvironmentOfRadiusN(molecule, radius, atom_index)
        submol = Chem.PathToSubmol(molecule, environment)
        fragment = Chem.MolToSmiles(submol)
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
    sequence = (sequence or "").strip()

    if not smiles or not sequence:
        return (
            "Enter both a drug SMILES string and a protein sequence.",
            "",
            "",
        )
    if len(smiles) > MAX_SMILES_LENGTH:
        return (
            f"That SMILES string is longer than {MAX_SMILES_LENGTH} characters. "
            "Please check the input.",
            "",
            "",
        )
    if len(sequence) > MAX_SEQUENCE_LENGTH:
        return (
            f"That sequence is longer than {MAX_SEQUENCE_LENGTH} residues. "
            "Please check the input.",
            "",
            "",
        )

    bit_info: dict = {}
    try:
        drug_features = morgan_fingerprint(smiles, bit_info)
    except Exception:
        return (
            "That SMILES string could not be parsed as a molecule. "
            "Please check it and try again.",
            "",
            "",
        )

    residues = clean_sequence(sequence)
    if len(residues) < 2:
        return (
            "That protein sequence has fewer than two standard amino-acid "
            "residues. Please paste a single-letter sequence, for example "
            "`MSHHWGYGKHNGPEHWHKDF...`.",
            "",
            "",
        )
    dropped = len([c for c in sequence.upper() if c.isalpha()]) - len(residues)

    try:
        target_features = dipeptide_composition(residues)
        vector = np.concatenate([drug_features, target_features]).reshape(1, -1)
        matrix = xgb.DMatrix(vector)
        per_model = np.array([float(m.predict(matrix)[0]) for m in MODELS])
        contributions = np.mean(
            [m.predict(matrix, pred_contribs=True)[0] for m in MODELS], axis=0
        )
    except Exception as error:  # keep the interface alive on anything unforeseen
        return (
            f"The model could not score this input ({type(error).__name__}). "
            "Please try a different molecule or sequence.",
            "",
            "",
        )

    prediction = float(per_model.mean())
    ensemble_sd = float(per_model.std(ddof=1)) if len(per_model) > 1 else 0.0
    total_sd = float(np.sqrt(ensemble_sd**2 + RESIDUAL_SD**2))
    low, high = prediction - 1.96 * total_sd, prediction + 1.96 * total_sd
    kd_nm = 10 ** (9 - prediction)

    strength = (
        "strong binding" if prediction >= 8
        else "moderate binding" if prediction >= 6
        else "weak binding"
    )

    prediction_text = (
        f"### Predicted pKd: **{prediction:.2f}**\n\n"
        f"Equivalent Kd ≈ **{kd_nm:,.1f} nM** — in the range usually described "
        f"as {strength}.\n\n"
        f"Higher pKd means tighter predicted binding. This is a model estimate, "
        f"not a measurement."
    )

    agreement = (
        "the five models agree closely"
        if ensemble_sd < 0.15
        else "the five models disagree noticeably, so treat this with extra caution"
    )
    confidence_text = (
        f"### Confidence\n\n"
        f"**95% interval: {low:.2f} – {high:.2f} pKd** (±{1.96 * total_sd:.2f})\n\n"
        f"- Spread across the five seed models: **{ensemble_sd:.3f}** pKd — {agreement}.\n"
        f"- Held-out residual spread of the ensemble: **{RESIDUAL_SD:.3f}** pKd.\n"
        f"- The interval combines the two and is dominated by the second: on unseen "
        f"drugs the model is accurate to roughly ±2 pKd units at 95% confidence.\n"
    )
    if dropped > 0:
        confidence_text += (
            f"\n*Note: {dropped} non-standard residue(s) in the sequence were "
            f"ignored (only the 20 standard amino acids are modelled).*\n"
        )

    order = np.argsort(-np.abs(contributions[:N_FEATURES]))[:8]
    rows = []
    for index in order:
        value = float(contributions[index])
        if abs(value) < 1e-6:
            continue
        if index < FP_BITS:
            if drug_features[index] == 0:
                label = f"absence of {describe_bit(int(index), bit_info, smiles)}"
            else:
                label = f"drug {describe_bit(int(index), bit_info, smiles)}"
        else:
            dipeptide = DIPEPTIDES[int(index) - FP_BITS]
            frequency = float(target_features[int(index) - FP_BITS])
            label = f"target dipeptide **{dipeptide}** (frequency {frequency:.4f})"
        direction = "increases" if value > 0 else "decreases"
        rows.append(f"| {label} | {value:+.3f} | {direction} predicted affinity |")

    baseline = float(contributions[-1])
    interpretability_text = (
        "### What drove this prediction\n\n"
        f"Starting point (dataset average): **{baseline:.2f}** pKd. "
        "The features below are the eight largest SHAP contributions that move the "
        "prediction away from that average.\n\n"
        "| Feature | Contribution (pKd) | Effect |\n|---|---|---|\n"
        + "\n".join(rows)
        + "\n\nContributions are exact Shapley values from the gradient-boosted "
        "trees, averaged over the five seed models. They describe this model's "
        "behaviour on this input; they are not evidence of a causal or "
        "pharmacological mechanism."
    )

    return prediction_text, confidence_text, interpretability_text


EXAMPLES = [
    [
        "Cc1ccc(CNS(=O)(=O)c2ccc(S(N)(=O)=O)s2)cc1",
        "MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDDSQDKAVLKGGPLDGTYRLIQFHFHWGSLDGQGSEHTVDKKKYAAELHLVHWNTKYGDFGKAVQQPDGLAVLGIFLKVGSAKPGLQKVVDVLDSIKTKGKSADFTNFDPRGLLPESLDYWTYPGSLTTPPLLECVTWIVLKEPISVSSEQVLKFRKLNFNGEGEPEELMVDNWRPAQPLKNRQIKASFK",
    ],
    [
        "CC(=O)Oc1ccccc1C(=O)O",
        "MDPGQQPPPQPAPQGQGQPPSQPPQGQGPGTPAPGLGLGLGLAELAGEWLGARRAGLLAGSAAAVAG",
    ],
]

CSS = """
#notice {background:#7f1d1d; color:#fff; padding:14px 18px; border-radius:8px;
         font-size:1.02rem; line-height:1.45; margin-bottom:10px;}
#notice p {margin:0; color:#fff;}
#footer-notice {border-top:1px solid #d1d5db; margin-top:18px; padding-top:10px;
                font-size:0.92rem;}
"""

with gr.Blocks(title="Drug–Target Binding Affinity Prototype", css=CSS) as demo:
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
                label="Examples (a carbonic anhydrase II inhibitor, and a weak pair)",
            )
        with gr.Column():
            prediction_output = gr.Markdown()
            confidence_output = gr.Markdown()
            interpretability_output = gr.Markdown()

    model_card = [
        "### About this model",
        "- Gradient-boosted trees (XGBoost) on Morgan fingerprints (ECFP4, "
        f"{FP_BITS} bits) for the drug and dipeptide composition "
        f"({len(AMINO_ACIDS)}×{len(AMINO_ACIDS)} = {len(DIPEPTIDES)} features) "
        "for the target.",
        "- Trained on BindingDB_Kd via Therapeutics Data Commons"
        + (f", {N_TRAIN:,} drug–target pairs in the training split." if N_TRAIN else "."),
        "- Evaluated on a **cold-drug split** (no drug in the test set appears "
        "in training), which is the honest setting for a new candidate molecule "
        "and gives lower scores than a random split would.",
    ]
    if TEST_RMSE and TEST_R:
        model_card.append(
            f"- Held-out test performance: **RMSE {TEST_RMSE:.2f}** pKd, "
            f"**Pearson r {TEST_R:.2f}**."
        )
    model_card.append(
        "- Known limits: coverage is uneven across protein families, the "
        "target is represented only by amino-acid composition rather than "
        "structure, and accuracy on protein families absent from BindingDB is "
        "unknown."
    )
    gr.Markdown("\n".join(model_card))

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
    demo.launch()
