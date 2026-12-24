"""Page 3 - Model comparison (physics vs ML vs hybrid)."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from components.common import figure_if_exists, get_config, get_metadata, read_metric_csv, require_models, setup_page
from src.utils.config import reports_dir

setup_page("Model Comparison", "⚖️")
if not require_models():
    st.stop()
cfg, _ = get_config()
meta = get_metadata() or {}
tm = read_metric_csv("test_metrics.csv")
if tm is None:
    st.info("Run `python scripts/train.py` (and `scripts/evaluate.py`) to generate the metrics.")
    st.stop()
tm = tm[tm.get("status", "ok").fillna("ok") == "ok"] if "status" in tm else tm
st.caption("Each model is tested on tyres it did not train on. Errors measure wear per record in mm.")
best = tm.sort_values("rmse_mm").iloc[0]
st.success(f"Lowest test RMSE: {best['model']} ({best['rmse_mm']:.4f} mm). Lower error is better.")
basic_cols = [c for c in ("model", "mae_mm", "rmse_mm", "r2") if c in tm.columns]
st.dataframe(tm.sort_values("rmse_mm")[basic_cols].style.format({"mae_mm": "{:.4f}", "rmse_mm": "{:.4f}", "r2": "{:.3f}"}),
             hide_index=True, width="stretch")
with st.expander("Show all scores and what they mean"):
    st.caption("MAE/RMSE: prediction error in mm (lower is better). R²: how well the model follows the data (closer to 1 is better). MAPE is a percentage error.")
    st.dataframe(tm.sort_values("rmse_mm").style.format({c: "{:.4f}" for c in tm.columns if c.endswith("_mm")} | {"r2": "{:.3f}", "mape_pct": "{:.1f}"}),
                 hide_index=True, width="stretch")
fig = px.bar(tm.sort_values("rmse_mm", ascending=False), x="rmse_mm", y="model", orientation="h", template="plotly_dark", title="RMSE [mm] (lower is better)")
st.plotly_chart(fig, width="stretch")

t1, t2, t3, t4 = st.tabs(["Actual vs predicted", "Residual diagnostics", "Tyre-level & CV", "Feature importance"])
pred_path = reports_dir(cfg) / "metrics" / "test_predictions.csv.gz"
with t1:
    st.caption("Each dot is one test record. Dots closer to the dashed line are more accurate.")
    if pred_path.exists():
        P = pd.read_csv(pred_path)
        models = [c for c in P.columns if c not in ("tyre_id", "vehicle_id", "observed", "ground_truth")]
        sel = st.multiselect("Models", models, default=[m for m in ("physics_calibrated", "lightgbm", meta.get("primary_hybrid")) if m in models])
        s = P.sample(min(3000, len(P)), random_state=0)
        f = go.Figure()
        for m in sel:
            f.add_trace(go.Scattergl(x=s["observed"], y=s[m], mode="markers", name=m, marker=dict(size=3, opacity=0.5)))
        mx = float(s["observed"].quantile(0.995)) * 1.1
        f.add_trace(go.Scatter(x=[0, mx], y=[0, mx], mode="lines", line=dict(dash="dash", color="white"), name="ideal"))
        f.update_layout(template="plotly_dark", xaxis_title="observed wear increment [mm]", yaxis_title="predicted [mm]", xaxis_range=[0, mx], yaxis_range=[0, mx])
        st.plotly_chart(f, width="stretch")
    else:
        figure_if_exists("actual_vs_predicted.png")
with t2:
    st.caption("This chart shows prediction errors. Values near zero indicate smaller errors.")
    if pred_path.exists():
        r = pd.DataFrame({m: (P[m] - P["observed"]) for m in sel})
        st.plotly_chart(px.histogram(r.melt(var_name="model", value_name="error_mm"), x="error_mm", color="model", barmode="overlay", opacity=0.6, nbins=100,
                                     range_x=[-0.06, 0.06], template="plotly_dark", title="Error distribution (pred - obs)"), width="stretch")
    figure_if_exists("error_by_slip.png")
with t3:
    st.caption("Extra checks: whole-tyre performance and consistency across data splits.")
    tl, cv = read_metric_csv("tyre_level_summary.csv"), read_metric_csv("cv_summary.csv")
    if tl is not None:
        st.markdown("**Tyre-level evaluation** (accumulated per-step predictions vs simulated truth, unseen tyres)")
        st.dataframe(tl.round(3), hide_index=True, width="stretch")
    if cv is not None:
        st.markdown("**Group-aware cross-validation** (train+validation vehicles)")
        st.dataframe(cv.round(4), hide_index=True, width="stretch")
    figure_if_exists("wear_progression.png", "Cumulative wear progression of unseen tyres")
    lk = read_metric_csv("leakage_demo.csv")
    if lk is not None:
        st.markdown("**Why group splitting matters** - row-level random splits share tyres between train and test and look optimistic:")
        st.dataframe(lk[["protocol", "model", "tyres_shared_train_test", "rmse_mm", "r2"]].round(4), hide_index=True, width="stretch")
with t4:
    st.caption("Feature importance shows which inputs the model used most. It does not show whether an input raises or lowers wear.")
    imp = read_metric_csv("feature_importance_hybrid.csv")
    if imp is not None:
        st.plotly_chart(px.bar(imp.head(15).iloc[::-1], x="importance", y="feature", orientation="h", template="plotly_dark",
                               title="Hybrid residual model - feature importance (split-gain based)"), width="stretch")
    figure_if_exists("feature_importance_lightgbm.png")
st.caption("All results are for simulated data. See Sensitivity Analysis to check how predictions change with conditions.")
