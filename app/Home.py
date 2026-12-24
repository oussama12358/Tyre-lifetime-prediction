"""Page 1 - Project overview."""
from components.common import (DISCLAIMER, available_models, get_config, get_dataset, get_metadata, kpi, read_metric_csv,
                               setup_page)
import streamlit as st

setup_page("Tyre Lifetime Prediction", "🛞")
st.caption("Explore simulated tyre wear, compare models and estimate remaining tyre life.")
st.markdown(f"<div class='banner'>{DISCLAIMER}</div>", unsafe_allow_html=True)

cfg, phys = get_config()
df, meta, models = get_dataset(), get_metadata(), available_models()
c1, c2, c3, c4 = st.columns(4)
kpi(c1, "Data records", f"{len(df):,}" if df is not None else "not generated")
kpi(c2, "Simulated tyres", f"{df.tyre_id.nunique():,}" if df is not None else "-")
kpi(c3, "Trained ML models", str(len([m for m in models if not m.startswith('physics')])) if models else "none")
kpi(c4, "Training mode", cfg["project"]["mode"])

st.subheader("What the app does")
st.write("It estimates tyre wear and remaining life, then compares three approaches:")
a, b, c = st.columns(3)
a.markdown("**Physics**  \nUses a simplified wear equation.")
b.markdown("**Machine learning**  \nLearns patterns from the simulated data.")
c.markdown("**Hybrid**  \nCombines the equation with a machine-learning correction.")

with st.expander("How the project works"):
    st.graphviz_chart("""
digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#ffffff", color="#f2a900", fontcolor="#111827", fontname="Helvetica"]; edge [color="#9aa6b6"];
 cfg [label="YAML config"]; gen [label="Synthetic generator\\n(longitudinal, noisy)"]; val [label="Validation +\\nquality report"];
 split [label="Group split\\n(unseen vehicles/tyres)"]; phys [label="Physics engine\\n(Archard)"]; ml [label="ML baselines"]; hyb [label="Hybrid residual"];
 opt [label="Optuna (val only)"]; sim [label="Lifetime simulator"]; sens [label="Sensitivity /\\nuncertainty"]; app [label="Streamlit app"];
 cfg->gen->val->split; split->ml; split->hyb; phys->hyb; phys->sim; opt->ml; opt->hyb; ml->sim; hyb->sim; sim->sens; sim->app; sens->app; }
""")

st.subheader("Model status")
if meta:
    t = read_metric_csv("test_metrics.csv")
    st.success(f"Best hybrid model: `{meta['primary_hybrid']}`. It was tested on {meta['split']['test_tyres']} tyres not used for training.")
    if t is not None:
        with st.expander("See model scores"):
            st.caption("Lower MAE/RMSE means smaller errors. R² closer to 1 means a better fit. Errors are in mm.")
            st.dataframe(t[["model", "mae_mm", "rmse_mm", "r2"]].style.format({"mae_mm": "{:.4f}", "rmse_mm": "{:.4f}", "r2": "{:.3f}"}), hide_index=True, width="stretch")
else:
    st.info("No trained model yet. Run `python scripts/generate_data.py` then `python scripts/train.py`.")

with st.expander("Important limitations"):
    st.markdown("""
- All data are simulated; scores do not represent real-world accuracy.
- The physics equation uses assumed values and is simplified.
- The replacement threshold can be changed and is not a universal rule.
- Remaining-life estimates are not validated for real tyres.
""")
