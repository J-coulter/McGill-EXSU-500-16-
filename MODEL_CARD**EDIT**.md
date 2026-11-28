# Model card — <best model name>

- **Intended use:** Research/educational prototype for ranking small molecules by predicted pKd to a given protein. Not a medical device; not for clinical or real drug-development decisions.
- **Training data:** BindingDB_Kd (TDC), N pairs, N drugs, N targets. Cold-drug split, seed(s) ...
- **Evaluation data:** held-out test drugs never seen in training (N pairs).
- **Inputs / outputs:** SMILES + protein sequence -> predicted pKd.
- **Metrics (mean ± SD over 5 seeds):** RMSE, Pearson, Spearman, CI — see results/summary.md.
- **Known limitations:** Kd values come from heterogeneous assays; bias toward well-studied targets (e.g. kinases); no 3D structure; cold-drug performance does not imply performance on unseen targets; test molecules may differ in chemical space from training.
- **Do not use on:** novel protein families absent from training, non-small-molecule ligands, or for any clinical decision.
