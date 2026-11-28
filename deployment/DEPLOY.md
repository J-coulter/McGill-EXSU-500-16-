# Deploying the demonstration interface

The interface is a Gradio app. It needs `deployment/app.py`,
`deployment/requirements.txt`, `src/features.py` and the trained artefacts in
`artifacts/`.

## Run it locally

```bash
pip install -r deployment/requirements.txt
python deployment/app.py          # serves on http://127.0.0.1:7860
```

## Retrain from scratch

```bash
python -m src.train --data-dir data --out artifacts
```

This downloads BindingDB_Kd through Therapeutics Data Commons (or directly from
the same Harvard Dataverse file if PyTDC will not install), applies the
cold-drug split with split seed 42, trains five seeds, and writes
`artifacts/model_seed*.json` and `artifacts/metrics.json`. Expect roughly ten
minutes on a laptop.

## Deploy to Hugging Face Spaces (free CPU tier)

1. Create an account at <https://huggingface.co/join>.
2. Create a Space: <https://huggingface.co/new-space> — SDK **Gradio**,
   hardware **CPU basic (free)**, visibility **Public**.
3. Create a write token at <https://huggingface.co/settings/tokens>.
4. Push the Space contents, flattened so `app.py` sits at the Space root:

```bash
git clone https://huggingface.co/spaces/<user>/<space-name> space && cd space
cp ../deployment/app.py ../deployment/requirements.txt .
cp ../deployment/README.md README.md
mkdir -p src artifacts
cp ../src/features.py src/
cp ../artifacts/model_seed*.json ../artifacts/metrics.json artifacts/
git add -A && git commit -m "Deploy binding-affinity prototype" && git push
```

The Space builds in a few minutes and is then reachable at
`https://huggingface.co/spaces/<user>/<space-name>` with no login.

### Keeping it live until May 2027

A free Space is paused after about 48 hours with no visitors and resumes when
someone opens its URL, so the link keeps working. Hugging Face emails the owner
if a Space is to be archived for long inactivity; visiting the URL clears that.
Keep the account's email address current and do not delete the Space.
