"""Use the saved seed-0 models to predict pKd for a drug-protein pair.

    python scripts/07_predict.py --demo
    python scripts/07_predict.py --smiles "CC(=O)Oc1ccccc1C(=O)O" --protein "MKTAYIAK..."
    python scripts/07_predict.py --smiles "..." --protein-file my_protein.txt

Needs results/xgb_seed0.json (from 03_xgboost.py) and, for the CNN,
results/deepdta_seed0.pt (from 04_deepdta.py). Run from the repo root.

COURSE PROTOTYPE for research and educational purposes. NOT a medical device.
NOT for clinical use or real drug-development decisions.
"""
import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

from src.data import ROOT, get_splits

RDLogger.DisableLog("rdApp.*")
AA = set("ACDEFGHIKLMNPQRSTVWY")
XGB_PATH = ROOT / "results" / "xgb_seed0.json"
CNN_PATH = ROOT / "results" / "deepdta_seed0.pt"

BANNER = ("COURSE PROTOTYPE - research and educational use only. "
          "Not a medical device. Not for clinical use.")


def check_inputs(smiles, protein):
    """Return a list of problems (empty list = inputs look usable)."""
    problems = []
    if Chem.MolFromSmiles(smiles) is None:
        problems.append("SMILES could not be parsed by RDKit.")
    protein = protein.strip().upper()
    bad = sorted(set(protein) - AA)
    if not protein:
        problems.append("Protein sequence is empty.")
    elif bad:
        problems.append(f"Protein has non-standard letters: {bad}")
    if len(protein) > 1000:
        problems.append("Protein longer than 1000 residues: the CNN truncates it (warning only).")
    return problems


def load_xgb():
    if not XGB_PATH.exists():
        return None
    import xgboost as xgb
    m = xgb.XGBRegressor()
    m.load_model(str(XGB_PATH))
    return m


def load_cnn():
    if not CNN_PATH.exists():
        return None
    import torch
    from src.deepdta import DeepDTA, build_vocab, dev
    train, _, _ = get_splits(0)               # vocabularies come from seed-0 TRAIN data
    dvocab, pvocab = build_vocab(train.Drug), build_vocab(train.Target)
    model = DeepDTA(len(dvocab), len(pvocab)).to(dev)
    model.load_state_dict(torch.load(CNN_PATH, map_location=dev))
    model.eval()
    return model, dvocab, pvocab


def predict_all(df, xgb_model, cnn):
    """df needs columns Drug (SMILES) and Target (sequence). Returns dict name -> array."""
    out = {}
    if xgb_model is not None:
        from src.features import featurize
        out["xgboost"] = xgb_model.predict(featurize(df))
    if cnn is not None:
        from src.deepdta import predict_df
        model, dvocab, pvocab = cnn
        d = df.copy()
        d["Y"] = 0.0                           # placeholder label, not used
        out["deepdta"] = predict_df(model, d, dvocab, pvocab)
    return out


def kd_nm(pkd):
    return 10 ** (9 - pkd)                     # pKd = -log10(Kd in M)


ap = argparse.ArgumentParser()
ap.add_argument("--demo", action="store_true", help="predict 8 seed-0 TEST pairs and compare with truth")
ap.add_argument("--smiles")
ap.add_argument("--protein")
ap.add_argument("--protein-file")
args = ap.parse_args()

print(BANNER, "\n")
xgb_model, cnn = load_xgb(), load_cnn()
if xgb_model is None and cnn is None:
    sys.exit("No saved models found in results/. Run scripts 03 and 04 first.")
print("Models loaded:", [n for n, m in [("xgboost", xgb_model), ("deepdta", cnn)] if m is not None], "\n")

if args.demo:
    _, _, test = get_splits(0)                 # drugs these models never saw in training
    df = test.sample(8, random_state=0).reset_index(drop=True)
    preds = predict_all(df, xgb_model, cnn)
    res = df[["Drug_ID", "Target_ID", "Y"]].rename(columns={"Y": "true_pKd"})
    for name, p in preds.items():
        res[f"{name}_pred"] = np.round(p, 2)
    print(res.to_string(index=False))
    sys.exit()

protein = args.protein
if args.protein_file:
    protein = "".join(Path(args.protein_file).read_text().split())   # strips newlines/spaces
    if protein.startswith(">"):
        sys.exit("Remove the FASTA header line (starting with '>') from the file.")
if not args.smiles or not protein:
    sys.exit("Give --smiles and --protein (or --protein-file), or use --demo.")

protein = protein.strip().upper()
problems = check_inputs(args.smiles, protein)
for p in problems:
    print("WARNING:", p)
if any("could not be parsed" in p or "non-standard" in p or "empty" in p for p in problems):
    sys.exit("Fix the input and try again; no prediction made.")

df = pd.DataFrame({"Drug": [args.smiles], "Target": [protein]})
for name, p in predict_all(df, xgb_model, cnn).items():
    v = float(p[0])
    print(f"{name:8s} predicted pKd = {v:.2f}  (about Kd = {kd_nm(v):,.1f} nM)")
print("\nTypical error of these models is about 1 pKd unit (roughly 9-fold in Kd).")
print(BANNER)
