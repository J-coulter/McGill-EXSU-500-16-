# Model card — XGBoost on Morgan fingerprint + dipeptide composition

The best of the four models compared in this project, and the one served by the
public demonstration interface at
<https://exsu500-binding-affinity.streamlit.app/>.

- **Intended use:** Research/educational prototype for ranking small molecules
  by predicted pKd to a given protein. Not a medical device; not for clinical
  or real drug-development decisions.

- **Model:** Gradient-boosted regression trees (`xgboost.XGBRegressor`),
  `max_depth=10`, `learning_rate=0.05`, `colsample_bytree=0.3`,
  `subsample=0.8`, chosen by a grid search scored on seed-0 validation RMSE
  only (`results/xgb_best_params.json`). Early stopping on the validation set,
  patience 50. The deployed seed-0 model stopped at iteration 56 and kept 107
  trees; predictions use the first 57, which is what the metrics below measure.

- **Features:** 2,448 in total — a 2,048-bit Morgan (ECFP4-like, radius 2)
  fingerprint of the drug, and the 400 normalised dipeptide frequencies of the
  target sequence (`src/features.py`). No 3D structure, no binding-site
  information, no assay metadata.

- **Training data:** BindingDB_Kd via Therapeutics Data Commons — 42,236
  drug–target pairs, 9,887 unique drugs, 1,088 unique targets, duplicate pairs
  harmonised to the strongest affinity and converted to pKd
  (`results/eda_summary.txt`). Cold-drug split, 70/10/20, seeds 0–4. Seed 0:
  29,182 train / 3,876 validation / 9,178 test pairs.

- **Evaluation data:** held-out test drugs never seen in training (9,178 pairs
  at seed 0; 6,300–9,584 across the five seeds). Of the seed-0 test rows, 35
  involve a target that is also unseen in training.

- **Inputs / outputs:** SMILES string + protein sequence → predicted pKd
  (higher means tighter binding; pKd 9 corresponds to Kd = 1 nM).

- **Metrics (mean ± SD over 5 seeds):** RMSE **0.955 ± 0.025**, MAE
  **0.751 ± 0.035**, Pearson **0.724 ± 0.029**, Spearman **0.618 ± 0.040**,
  concordance index **0.775 ± 0.021**. Bootstrap 95% CI for seed-0 RMSE:
  [0.906, 0.942]. For comparison, predicting each target's mean gives RMSE
  1.018 ± 0.045 and the DeepDTA CNN gives 1.088 ± 0.056 under the same splits
  (`results/summary.md`).

- **Error depends strongly on how well known the target is.** Test RMSE by the
  number of training pairs for that target (`results/rmse_by_target_size.csv`):

  | Training pairs for the target | Test pairs | RMSE |
  |---|---:|---:|
  | 0 (unseen) | 35 | 1.57 |
  | 1–10 | 423 | 1.29 |
  | 11–50 | 958 | 1.07 |
  | 51–200 | 7,458 | 0.87 |
  | >200 | 304 | 0.93 |

  The interface uses this table to set its confidence interval, so a prediction
  for a target the model has never seen is reported with a visibly wider
  interval than one for a well-studied target.

- **Known limitations:** Kd values come from heterogeneous assays and
  laboratories; coverage is biased toward well-studied targets such as kinases;
  no 3D structure is used, and the target is represented only by amino-acid
  composition, so two proteins of similar composition look similar to the model
  regardless of fold or binding site; cold-drug performance does not imply
  performance on unseen targets; test molecules may differ in chemical space
  from training. A large share of the dataset sits at the 10,000 nM censoring
  boundary (median pKd 5.0), which compresses the weak-binding end.

- **Do not use on:** novel protein families absent from training,
  non-small-molecule ligands, or for any clinical decision.

- **Licensing:** code MIT; data-derived files CC BY-SA 4.0 with attribution to
  BindingDB, ChEMBL and Therapeutics Data Commons. See [`NOTICE.md`](NOTICE.md).
