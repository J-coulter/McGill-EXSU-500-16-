---
title: Drug-Target Binding Affinity Prototype
emoji: 🧪
colorFrom: indigo
colorTo: red
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
license: mit
---

# Drug–target binding affinity prediction — course prototype

**Course prototype — research and educational purposes only. This is not a
medical device and is not for clinical use.**

McGill EXSU 500, Applications of Artificial Intelligence in Experimental
Surgery, Group 16. Enter a small molecule as SMILES and a protein target as a
single-letter amino-acid sequence; the interface returns the predicted pKd, a
95% confidence interval, and the SHAP feature contributions behind the
prediction.

The model is the team's own trained XGBoost model (`results/xgb_seed0.json`
from `scripts/03_xgboost.py`) over Morgan fingerprints for the drug and
dipeptide composition for the target, trained on BindingDB_Kd obtained through
Therapeutics Data Commons under the cold-drug split described in
`docs/evaluation-protocol.md`. Held-out test performance is
RMSE 0.955 ± 0.025 pKd and Pearson r 0.724 ± 0.029.

Source, licensing and data attribution:
<https://github.com/J-coulter/McGill-EXSU-500-16->
