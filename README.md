# McGill EXSU 500 (16): Drug–Target Binding Affinity Prediction

Applications of Artificial Intelligence in Experimental Surgery — Drug Development Project.

> **Course prototype for research and educational purposes. Not a medical device. Not for clinical use or real drug-development decisions.**

**Team:** <names> · **Roles:** data lead: <name> · modelling lead: <name> · interface lead: <name> · writing lead: <name>

## Project overview

We predict the binding affinity (pKd) of a small molecule to a protein target from the molecule's SMILES string and the target's amino-acid sequence, to help prioritise compounds before laboratory screening.

**Task type:** Regression (cold-drug split)

**Dataset:** BindingDB Kd subset (`BindingDB_Kd`) as distributed by [Therapeutics Data Commons (TDC)](https://tdcommons.ai/multi_pred_tasks/dti/).

**Original source:** [BindingDB](https://www.bindingdb.org/rwd/bind/index.jsp), a public database of experimentally measured protein–small-molecule binding affinities.

**Licence of the data:** TDC lists the dataset under CC BY 3.0 US. BindingDB's own data are released under Creative Commons licences (see the BindingDB website; data imported from ChEMBL carry CC BY-SA 3.0). <Confirm compatibility with the MIT code licence and cite as the custodians request.>

## Problem statement

Early-stage drug discovery requires researchers to evaluate large numbers of candidate molecules to identify those that may interact with a biological target. Experimental screening is essential but resource-intensive when applied to large compound libraries.

Each record in our data is a (drug, protein) pair with a measured Kd. We convert it to pKd = −log10(Kd in M), so higher values mean tighter binding, and frame the problem as regression.

## Why this matters

A computational model for binding-affinity prediction could help prioritise compounds before committing laboratory resources and narrow large candidate libraries to a manageable set. The intended use is to **support, not replace, experimental testing**. Predictions are estimates, and this model alone cannot establish clinical efficacy, prognosis or side effects.

## Dataset

| | |
|---|---|
| Raw pairs in TDC `BindingDB_Kd` | 52,284 (10,665 drugs, 1,413 proteins; figures from TDC) |
| After merging duplicate (drug, protein) measurements | **42,236 pairs** from <N> unique drugs and <N> unique proteins |
| Input | Drug SMILES + protein amino-acid sequence |
| Label | pKd (range <min>–<max>, median <x>) |

Duplicates are merged with TDC's `harmonize_affinities`, which keeps the strongest reported binding (the lowest Kd). All merged pairs are used; each belongs to exactly one of train, validation or test.

**Known data limitations**
- **Label pile-up at pKd 5.0:** about **47%** of pairs have pKd ≈ 5.0 (Kd ≈ 10 µM). This value is commonly reported in BindingDB for affinities weaker than an assay's tested range, so these labels likely represent censored weak or non-binders, not exact measurements. We treat them as exact in regression. This is likely, not confirmed for our file.
- Measurements come from many labs and assay conditions, so labels are noisy.
- Measurements are concentrated on some proteins and many proteins have few. <Add the top-10 share and the share of targets with ≤10 rows from the dataset numbers.>
- Inputs are sequences only, with no 3D structure.

Run `python scripts/01_download_and_eda.py` and `python scripts/09_dataset_numbers.py` for the full statistics (written to `results/`).

## Evaluation protocol

- **Splits:** cold-drug split from TDC (`get_split(method="cold_split", column_name="Drug")`), about 70/10/20 of **drugs** (row percentages differ slightly). No drug appears in more than one partition, and `src/data.py` asserts this. Because the split is by drug, results do not show generalisation to unseen proteins.
- **Seeds:** five seeds (0–4), each giving a different split. All models use the same five splits.
- **Tuning:** hyperparameters and early stopping use **validation data only**. The test set is predicted once per model per seed. XGBoost was tuned on the validation set of seed 0. <State what was done for the CNN, see below.>
- **Metrics:** RMSE (primary), MAE, Pearson, Spearman and concordance index (CI). Uncertainty is mean ± SD across seeds, plus a bootstrap 95% CI on seed 0 (rows are treated as independent, so these intervals are likely somewhat narrow).

## Models

| # | Model | Inputs |
|---|---|---|
| 1 | Baselines: global mean; per-target mean | none; target ID |
| 2 | XGBoost (hist trees; tuned: max_depth 10, learning rate 0.05, colsample 0.3) | 2,048-bit Morgan fingerprint (radius 2) + 400-dim dipeptide composition |
| 3 | DeepDTA-style two-branch 1D CNN (PyTorch) | tokenised SMILES (max 100) + protein sequence (max 1,000) |

CNN settings: learning rate 1e-3, dropout 0.3, batch size 256, early stopping patience 10, Adam with weight decay 1e-5. <If a validation-only CNN search is run, describe it here, report both runs, and state the order they were performed in.>

## Results

Cold-drug test sets, mean ± SD over 5 seeds. Lower is better for RMSE and MAE; higher for the rest.

| Model | RMSE | MAE | Pearson | Spearman | CI |
|---|---|---|---|---|---|
| Global mean | 1.334 ± 0.049 | 1.081 ± 0.030 | n/a | n/a | 0.500 ± 0.000 |
| Per-target mean | 1.018 ± 0.045 | 0.742 ± 0.033 | 0.647 ± 0.021 | 0.554 ± 0.025 | 0.742 ± 0.012 |
| **XGBoost** | **0.955 ± 0.025** | 0.751 ± 0.035 | **0.724 ± 0.029** | **0.618 ± 0.040** | **0.775 ± 0.021** |
| DeepDTA-style CNN (default settings) | 1.088 ± 0.056 | 0.822 ± 0.066 | 0.601 ± 0.068 | 0.549 ± 0.056 | 0.740 ± 0.020 |

The global-mean baseline predicts a constant, so correlations are undefined and CI is chance (0.5). The XGBoost and baseline rows come from `results/summary.md`; the CNN row is computed from the per-seed scores in `results/metrics/`, so replace it with the output of `scripts/05_aggregate_results.py` once rerun.

**Findings**
- XGBoost improves modestly over the strong per-target baseline on RMSE (in all five seeds) and on the ranking metrics, but not on MAE.
- Most of the predictable signal comes from protein identity; the drug's chemistry adds a modest gain.
- The default CNN did not beat the per-target baseline on average, and its validation curves were unstable.
- **Error by label group (seed 0 test set, descriptive only):** 54% of test pairs sit at pKd ≈ 5. RMSE on those rows was 0.571 (per-target mean), 0.589 (XGBoost) and 0.768 (CNN); on all other rows it was 1.308, 1.204 and 1.367. XGBoost's advantage comes entirely from the non-5.0 rows, where it is still off by about 1.2 pKd units (roughly 16-fold in Kd). See `scripts/08_censoring_analysis.py`.

**Figures** (written to `figures/`): label distribution, predicted vs true pKd, error by number of training examples for the target, and SHAP feature importance for XGBoost.

## Limitations

Typical error is about one pKd unit (roughly 9-fold in Kd), and larger on pairs with graded affinities. Labels are noisy and partly censored, inputs ignore 3D structure, the data favour well-studied proteins, and unseen-protein performance was not evaluated. The model has not been validated experimentally and must not be used for clinical or real drug-development decisions.

## Repository layout

```
src/        data.py (TDC loading, cold-drug splits), features.py, deepdta.py, metrics.py
scripts/    01_download_and_eda.py     download data, EDA, split checks
            02_baselines.py            global-mean and per-target-mean baselines
            03_xgboost.py              --tune (validation only), then final 5-seed runs
            04_deepdta.py              CNN, 5 seeds (GPU recommended)
            05_aggregate_results.py    results table (mean ± SD, bootstrap CI)
            06_figures.py              figures and SHAP
            07_predict.py              use the saved seed-0 models on your own SMILES + protein
            08_censoring_analysis.py   error on pKd-5 rows vs the rest (seed 0)
            09_dataset_numbers.py      dataset statistics for the report
results/    metrics, predictions, tuned parameters, tables
figures/    plots used in the manuscript
logs/       terminal logs of runs
MODEL_CARD.md   LICENSE   requirements.txt
```

## Reproduce

The data are **not** committed; TDC downloads them on first use into `data/`.

Use **Python 3.11**.

```bash
python -m venv .venv
# Windows PowerShell:  Set-ExecutionPolicy -Scope Process Bypass ; .venv\Scripts\Activate.ps1
# macOS/Linux:         source .venv/bin/activate
pip install -r requirements.txt
```

**Notes on the environment**
- PyTDC pulls in single-cell and language-model dependencies (for example `tiledbsoma`) that we do not use and that often fail to build. We install it with `pip install PyTDC --no-deps`, plus `fuzzywuzzy requests tqdm huggingface_hub seaborn`, and `src/data.py` stubs the unused modules at import time.
- For an NVIDIA RTX 50-series GPU, install the CUDA build of PyTorch, for example `pip install torch --index-url https://download.pytorch.org/whl/cu128`. The CPU build works but the CNN is slow.
- <Replace `requirements.txt` with the output of `pip freeze` from the working environment.>

Run from the repository root, in order:

```bash
python scripts/01_download_and_eda.py
python scripts/02_baselines.py
python scripts/03_xgboost.py --tune      # once, validation only
python scripts/03_xgboost.py             # seeds 0-4
python scripts/04_deepdta.py             # seeds 0-4; do not rerun casually, it overwrites saved CNN results
python scripts/05_aggregate_results.py
python scripts/06_figures.py
```

Optional: `python scripts/07_predict.py --demo` predicts 8 seed-0 test pairs; `--smiles "..." --protein "..."` predicts for your own pair. `scripts/08_censoring_analysis.py` and `scripts/09_dataset_numbers.py` produce the analyses cited above.

## Interface

<None built / URL if deployed.> Any interface must display the prototype notice above.

## Model card, contributions and AI use

- Model card for the best model (XGBoost): see [MODEL_CARD.md](MODEL_CARD.md).
- CRediT contribution statement:
-  J. Arcuri: Methodology, Software, Writing – original draft preparation. 

H. Alhaj Arhayem: Conceptualization, Investigation, Writing – original draft preparation, Writing-review & editing. 

L. Daigle: Methodology, Software, Writing – original draft. 

M. Glavac: Conceptualization, Project administration, Visualization, Writing – original draft preparation, Writing – review & editing. 
- Use of Generative AI statement: <add. Describe where Claude was used, including code generation, debugging, environment setup, analysis scripts and drafting, and who did what>

## Data source

- [BindingDB](https://www.bindingdb.org/rwd/bind/index.jsp)
- [TDC drug–target interaction datasets](https://tdcommons.ai/multi_pred_tasks/dti/)
