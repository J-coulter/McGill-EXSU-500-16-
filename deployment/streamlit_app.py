"""Public demonstration interface for the EXSU 500 Group 16 binding-affinity model.

Runs the team's own trained XGBoost model (`results/xgb_seed0.json`) and returns
the prediction, a confidence measure and an interpretability output, per
Section 5.3 of the assignment.

Run locally:   streamlit run deployment/streamlit_app.py
Deployed on:   Streamlit Community Cloud (see deployment/DEPLOY.md)
"""

from __future__ import annotations

import pathlib
import sys

import streamlit as st

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from core import (  # noqa: E402
    FP_BITS,
    PROTOTYPE_NOTICE,
    DIPEPTIDES,
    InvalidInput,
    load_error_buckets,
    load_model,
    load_summary_row,
    load_target_support,
    predict,
)

st.set_page_config(
    page_title="Drug–target binding affinity prototype",
    page_icon="🧪",
    layout="wide",
)

NOTICE_CSS = """
<style>
.prototype-notice {
    background: #7f1d1d;
    color: #ffffff;
    padding: 14px 18px;
    border-radius: 8px;
    font-size: 1.02rem;
    font-weight: 600;
    line-height: 1.45;
    margin-bottom: 1rem;
}
.prototype-notice-footer {
    border-top: 1px solid #d1d5db;
    margin-top: 1.5rem;
    padding-top: 0.75rem;
    font-size: 0.92rem;
}
</style>
"""

EXAMPLES = {
    "Carbonic anhydrase II inhibitor (well-studied target)": (
        "Cc1ccc(CNS(=O)(=O)c2ccc(S(N)(=O)=O)s2)cc1",
        "MSHHWGYGKHNGPEHWHKDFPIAKGERQSPVDIDTHTAKYDPSLKPLSVSYDQATSLRILNNGHAFNVEFDD"
        "SQDKAVLKGGPLDGTYRLIQFHFHWGSLDGQGSEHTVDKKKYAAELHLVHWNTKYGDFGKAVQQPDGLAVLG"
        "IFLKVGSAKPGLQKVVDVLDSIKTKGKSADFTNFDPRGLLPESLDYWTYPGSLTTPPLLECVTWIVLKEPIS"
        "VSSEQVLKFRKLNFNGEGEPEELMVDNWRPAQPLKNRQIKASFK",
    ),
    "Aspirin and serum albumin (weak pair)": (
        "CC(=O)Oc1ccccc1C(=O)O",
        "MKWVTFISLLLLFSSAYSRGVFRRDTHKSEIAHRFKDLGEEHFKGLVLIAFSQ",
    ),
    "Procainamide and KRAS (target the model has not seen)": (
        "CCN(CC)CCNC(=O)c1ccc(N)cc1",
        "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMR"
        "TGEGFLCVFAINNTKSFEDIHQYREQIKRVKDSDDVPMVLVGNKCDL",
    ),
}


@st.cache_resource(show_spinner="Loading the trained model …")
def load_everything():
    return load_model(), load_error_buckets(), load_target_support(), load_summary_row()


def show_notice(footer: bool = False) -> None:
    css_class = "prototype-notice-footer" if footer else "prototype-notice"
    st.markdown(
        f'<div class="{css_class}"><strong>{PROTOTYPE_NOTICE}</strong></div>',
        unsafe_allow_html=True,
    )


st.markdown(NOTICE_CSS, unsafe_allow_html=True)

# Rendered on every run, before anything else, so the notice is always visible.
show_notice()

st.title("Drug–target binding affinity prediction")
st.markdown(
    "McGill EXSU 500 — Applications of Artificial Intelligence in Experimental "
    "Surgery, Group 16. Enter a small molecule as SMILES and a protein target as "
    "a single-letter amino-acid sequence. The model predicts **pKd**, the "
    "negative log of the dissociation constant."
)

try:
    model, buckets, support, summary = load_everything()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

with st.sidebar:
    show_notice()
    st.header("About this model")
    st.markdown(
        "- Gradient-boosted trees (XGBoost) on Morgan fingerprints "
        f"(ECFP4-like, {FP_BITS} bits) for the drug and dipeptide composition "
        f"({len(DIPEPTIDES)} features) for the target — the `xgboost` model "
        "from `scripts/03_xgboost.py`, best of the four the team compared.\n"
        "- Trained on BindingDB_Kd via Therapeutics Data Commons, duplicate "
        "pairs harmonised to the strongest affinity and converted to pKd.\n"
        "- Evaluated on a **cold-drug split**: no test drug appears in "
        "training, the honest setting for a new candidate molecule."
    )
    if summary:
        st.markdown(
            f"- Held-out test performance: RMSE **{summary['RMSE']}** pKd, "
            f"Pearson **{summary['Pearson']}**, Spearman **{summary['Spearman']}**, "
            f"concordance index **{summary['CI']}** "
            f"(mean ± SD over {summary['n_seeds']} seeds)."
        )
    st.markdown(
        "- Known limits: Kd values come from heterogeneous assays, coverage is "
        "biased toward well-studied targets, the target is represented only by "
        "amino-acid composition rather than structure, and performance on "
        "protein families absent from BindingDB is unknown."
    )
    st.markdown(
        "[Source and licensing]"
        "(https://github.com/J-coulter/McGill-EXSU-500-16-) · Data: BindingDB "
        "(CC BY 4.0; ChEMBL-derived records CC BY-SA 3.0) obtained through "
        "Therapeutics Data Commons."
    )

if "smiles" not in st.session_state:
    st.session_state.smiles = ""
    st.session_state.sequence = ""


def use_example(name: str) -> None:
    st.session_state.smiles, st.session_state.sequence = EXAMPLES[name]


left, right = st.columns(2, gap="large")

with left:
    st.subheader("Input")
    example = st.selectbox(
        "Load an example", ["—"] + list(EXAMPLES), index=0, key="example_choice"
    )
    if example != "—":
        st.button(
            "Use this example", on_click=use_example, args=(example,), width="stretch"
        )

    st.text_area(
        "Drug (SMILES)",
        key="smiles",
        height=90,
        placeholder="CC(=O)Oc1ccccc1C(=O)O",
    )
    st.text_area(
        "Protein target (amino-acid sequence)",
        key="sequence",
        height=190,
        placeholder="MSHHWGYGKHNGPEHWHKDFPIAK…",
    )
    go = st.button("Predict binding affinity", type="primary", width="stretch")

with right:
    st.subheader("Result")
    if not go:
        st.info("Enter a drug and a target, then press **Predict binding affinity**.")
    else:
        try:
            result = predict(
                st.session_state.smiles,
                st.session_state.sequence,
                model,
                buckets,
                support,
            )
        except InvalidInput as problem:
            st.warning(str(problem))
        except Exception as error:  # last resort: never show a traceback
            st.error(
                f"Something went wrong while scoring this input "
                f"({type(error).__name__}). Please try a different molecule or "
                "sequence."
            )
        else:
            st.metric(
                "Predicted pKd",
                f"{result.pkd:.2f}",
                help="Higher pKd means tighter predicted binding.",
            )
            st.markdown(
                f"Equivalent Kd ≈ **{result.kd_nm:,.1f} nM** — in the range usually "
                f"described as {result.strength}. This is a model estimate, not a "
                "measurement."
            )

            st.markdown("#### Confidence")
            low, high = result.interval
            st.markdown(
                f"**95% interval: {low:.2f} – {high:.2f} pKd** (±{result.margin:.2f})"
            )
            if result.train_pairs is None:
                st.warning(
                    "This protein sequence does not appear in BindingDB_Kd, so the "
                    "model has never seen this target. That is the least reliable "
                    "case, and the interval below is correspondingly wide."
                )
            else:
                st.markdown(
                    f"- BindingDB_Kd holds roughly **{result.train_pairs} training "
                    f"pairs** for this target, putting it in the *{result.bucket}* "
                    "group."
                )
            st.markdown(
                f"- Held-out RMSE for that group was **{result.bucket_rmse:.2f}** pKd "
                "(`results/rmse_by_target_size.csv`); the interval is ±1.96 × that.\n"
                "- Accuracy depends heavily on how well represented the target is: "
                "the model is roughly twice as accurate on well-studied targets as "
                "on ones it has never seen."
            )
            if result.dropped_residues:
                st.caption(
                    f"{result.dropped_residues} non-standard residue(s) were ignored; "
                    "only the 20 standard amino acids are modelled."
                )

            st.markdown("#### What drove this prediction")
            st.markdown(
                f"Starting point (model's base value): **{result.baseline:.2f}** pKd. "
                "The features below are the largest SHAP contributions moving the "
                "prediction away from it."
            )
            table = ["| Feature | Contribution (pKd) | Effect |", "|---|---:|---|"]
            for label, value in result.contributions:
                effect = "increases" if value > 0 else "decreases"
                table.append(f"| {label} | {value:+.3f} | {effect} affinity |")
            st.markdown("\n".join(table))
            st.caption(
                "Exact Shapley values from the gradient-boosted trees, the same "
                "attribution method behind figures/shap_summary.png. They describe "
                "this model's behaviour on this input, not a causal or "
                "pharmacological mechanism."
            )

show_notice(footer=True)
