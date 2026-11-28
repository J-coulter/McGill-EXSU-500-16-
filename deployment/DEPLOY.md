# The demonstration interface (Section 5.3)

A Streamlit app that runs the team's own trained model. It needs:

- `deployment/streamlit_app.py` — the interface
- `deployment/core.py` — prediction, confidence and interpretability
- `deployment/requirements.txt` — pinned dependencies
- `deployment/target_support.json` — per-target training-pair counts
- `src/features.py` — the same feature code the training scripts use
- from `results/`: `xgb_seed0.json`, `rmse_by_target_size.csv`, `summary.csv`

## Run it locally

```bash
pip install -r deployment/requirements.txt
streamlit run deployment/streamlit_app.py     # http://localhost:8501
```

## Deploy on Streamlit Community Cloud (free, public, no login)

1. Sign in at <https://share.streamlit.io> with the GitHub account that can
   administer this repository.
2. Click **Create app**, then **Yup, I have an app**.
3. Repository `J-coulter/McGill-EXSU-500-16-`, branch `main`, entrypoint
   `deployment/streamlit_app.py`.
4. Set the **App URL** subdomain, for example `exsu500-binding-affinity`.
5. Click **Deploy**. The first build takes a few minutes while it installs
   RDKit and XGBoost.

Community Cloud looks for a dependency file next to the entrypoint before it
looks at the repository root, so it uses `deployment/requirements.txt` and not
the root `requirements.txt` (which pulls in torch and PyTDC and is for running
the training scripts, not the demo).

Pushes to `main` redeploy the app automatically.

### Keeping it reachable until May 2027

An app with no traffic for 12 hours goes to sleep. It does not disappear: a
visitor sees a wake page and clicks once to bring it back, and no login is
needed to do so. Visiting the URL occasionally keeps it awake. Do not delete
the app or the GitHub repository, and keep the repository public, since the
app's visibility follows the repository's.

### Retraining the model it serves

```bash
python scripts/03_xgboost.py          # writes results/xgb_seed0.json
python scripts/05_aggregate_results.py
```

Push the new `results/` files and the deployed app picks them up.

### What `target_support.json` is

A lookup from a SHA-1 prefix of each protein sequence in BindingDB_Kd to the
number of drug pairs the dataset holds for it. The counts are approximate: they
are taken from the raw BindingDB_Kd table rather than from the harmonised
frame the training scripts build, so a target's count can be a little higher
than the number of pairs the model actually trained on. That only matters if a
target sits near a bucket boundary, and the interface says "roughly" for this
reason. The interface uses it to decide
which error bucket in `results/rmse_by_target_size.csv` applies to the query
target, so the confidence interval reflects how well represented that target
is. It stores no sequences, only hashes and counts. Regenerate it with:

```bash
python deployment/build_target_support.py
```
