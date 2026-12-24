"""Page 5 - Sensitivity analysis (OAT + physical expectation checks)."""
import pandas as pd
import plotly.express as px
import streamlit as st
from components.common import available_models, get_config, get_metadata, get_model, read_metric_csv, require_models, setup_page
from src.simulation.sensitivity import VARIABLES, check_expectations, oat_sweep

setup_page("Sensitivity Analysis", "🎚️")
if not require_models():
    st.stop()
st.caption("See how changing one driving condition at a time changes predicted tyre wear.")
cfg, phys = get_config()
meta = get_metadata() or {}
models = available_models()
domain = get_model("domain")
prim = meta.get("primary_hybrid")
default = [m for m in ("physics_calibrated", "lightgbm", prim) if m in models]
sel = st.multiselect("Models", [m for m in models], default=default)
with st.expander("Advanced options"):
    n = st.slider("Points tested for each condition", 6, 25, 12)

@st.cache_data(show_spinner="Sweeping…")
def sweep(names: tuple, n: int):
    return oat_sweep({k: get_model(k) for k in names}, domain, n, cfg, phys)

if not sel:
    st.info("Select at least one model.")
    st.stop()
sw = sweep(tuple(sel), n)
st.caption("The chart changes one condition at a time and keeps the others at typical values. The tested range comes from the training data.")
var = st.selectbox("Variable", list(VARIABLES), format_func=lambda v: f"{v} - {VARIABLES[v][2]}")
st.plotly_chart(px.line(sw[sw.variable == var], x="value", y="wear_rate_mm_per_1000km", color="model", markers=True, template="plotly_dark",
                        labels={"value": var, "wear_rate_mm_per_1000km": "wear rate [mm/1000 km]"}), width="stretch")
with st.expander("Detailed results for all conditions"):
    st.markdown("Relative wear rate compares the change within each model.")
    rel = sw.copy()
    rel["relative"] = rel["wear_rate_mm_per_1000km"] / rel.groupby(["variable", "model"])["wear_rate_mm_per_1000km"].transform("min")
    st.plotly_chart(px.line(rel, x="value", y="relative", color="model", facet_col="variable", facet_col_wrap=3, template="plotly_dark", height=520)
                    .update_xaxes(matches=None), width="stretch")
    st.subheader("Expected-trend checks")
    chk = check_expectations(sw)
    st.dataframe(chk.style.format({"violating_step_fraction": "{:.2%}", "relative_range_pct": "{:.0f}"}), hide_index=True, width="stretch")
    bad = chk[~chk["pass"]]
    if len(bad):
        st.error(f"{len(bad)} check(s) do not follow the expected trend. See the failed rows above.")
    else:
        st.success("All selected models follow the expected trends for these settings. This does not prove they are correct in every situation.")
    sc_tab = read_metric_csv("scenario_comparison.csv")
    if sc_tab is not None:
        st.subheader("Scenario comparison from the last evaluation")
        st.dataframe(sc_tab, hide_index=True, width="stretch")
