# Predicting drug–target binding affinity (BindingDB Kd) — EXSU 500

**Dataset:** BindingDB_Kd via Therapeutics Data Commons (TDC), https://tdcommons.ai/multi_pred_tasks/dti/
Source: BindingDB (https://www.bindingdb.org). Licence: <CHECK BindingDB / TDC licence and cite as requested>.

**Problem:** Regress binding affinity (pKd) of a small molecule to a protein target from its SMILES string
and the target's amino-acid sequence, to help prioritise compounds in early drug discovery.
**Task type:** Regression (cold-drug split).

**Team / roles:** data lead: ... | modelling lead: ... | interface lead: ... | writing lead: ...

## Reproduce
```bash
pip install -r requirements.txt
python scripts/01_download_and_eda.py     # downloads data into ./data (not committed), EDA, split checks
python scripts/02_baselines.py            # global-mean and per-target-mean baselines
python scripts/03_xgboost.py --tune       # grid search on seed-0 VALIDATION set
python scripts/03_xgboost.py              # final runs, seeds 0-4
python scripts/04_deepdta.py              # DeepDTA-style CNN (GPU recommended), seeds 0-4
python scripts/05_aggregate_results.py    # headline table -> results/summary.md
python scripts/06_figures.py              # figures -> figures/
```
Run all commands from the repository root.

## Evaluation protocol
Cold-drug split (70/10/20): no drug in val/test appears in train. Hyperparameters and early stopping
use validation only; the test set is predicted once per seed. 5 seeds (0-4) -> mean ± SD, plus bootstrap 95% CI.

## Results
<paste results/summary.md here>

## Interface
<URL if deployed>

## Model card, contributions, AI use
See MODEL_CARD.md. CRediT statement and Use of Generative AI statement: <add here>.

*Course prototype for research and educational purposes. Not a medical device. Not for clinical use.*
