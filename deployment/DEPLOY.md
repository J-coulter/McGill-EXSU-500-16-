# Deploying the demonstration interface

The interface is a Gradio app that runs the team's own trained model. It needs
`deployment/app.py`, `deployment/requirements.txt`,
`deployment/target_support.json`, `src/features.py`, and from `results/`:
`xgb_seed0.json`, `rmse_by_target_size.csv` and `summary.csv`.

## Run it locally

```bash
pip install -r deployment/requirements.txt
python deployment/app.py          # serves on http://127.0.0.1:7860
```

## Retrain the model it serves

```bash
python scripts/03_xgboost.py      # writes results/xgb_seed0.json
python scripts/05_aggregate_results.py
```

The app picks up the new `results/xgb_seed0.json` on its next start; no change
to `deployment/` is needed.

## Deploy to Hugging Face Spaces (free CPU tier)

1. Create an account at <https://huggingface.co/join>.
2. Create a Space: <https://huggingface.co/new-space> — SDK **Gradio**,
   hardware **CPU basic (free)**, visibility **Public**.
3. Create a write token at <https://huggingface.co/settings/tokens>.
4. Push the Space contents, flattened so `app.py` sits at the Space root:

```bash
git clone https://huggingface.co/spaces/<user>/<space-name> space && cd space
cp ../deployment/app.py ../deployment/requirements.txt .
cp ../deployment/target_support.json .
cp ../deployment/README.md README.md
mkdir -p src results
cp ../src/features.py src/
cp ../results/xgb_seed0.json ../results/rmse_by_target_size.csv \
   ../results/summary.csv results/
git add -A && git commit -m "Deploy binding-affinity prototype" && git push
```

The Space builds in a few minutes and is then reachable at
`https://huggingface.co/spaces/<user>/<space-name>` with no login.

### Keeping it live until May 2027

A free Space is paused after about 48 hours with no visitors and resumes when
someone opens its URL, so the link keeps working. Hugging Face emails the owner
if a Space is to be archived for long inactivity; visiting the URL clears that.
Keep the account's email address current and do not delete the Space.

### What `target_support.json` is

A lookup from a SHA-1 prefix of each protein sequence in BindingDB_Kd to the
number of drug pairs the dataset holds for it. The interface uses it to say
which error bucket in `results/rmse_by_target_size.csv` applies to the query
target, so the confidence interval reflects how well represented that target
is. It stores no sequences, only hashes and counts. Regenerate it with:

```bash
python deployment/build_target_support.py
```
