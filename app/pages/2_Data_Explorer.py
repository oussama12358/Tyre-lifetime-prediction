"""Page 2 - Data explorer."""
import json

import plotly.express as px
import streamlit as st
from components.common import get_config, get_dataset, kpi, require_dataset, setup_page
from src.data.validation import profile_dataset
from src.utils.config import reports_dir

setup_page("Data Explorer", "📊")
if not require_dataset():
    st.stop()
df = get_dataset()
cfg, _ = get_config()
st.caption("Explore the simulated tyre records. These are not real measurements.")
c = st.columns(4)
kpi(c[0], "Records", f"{len(df):,}"); kpi(c[1], "Data fields", str(df.shape[1])); kpi(c[2], "Simulated tyres", f"{df.tyre_id.nunique():,}")
kpi(c[3], "Empty values", f"{int(df.isna().sum().sum()):,}")

tab1, tab2, tab3, tab4 = st.tabs(["Data", "Quality checks", "Charts", "Relationships"])
with tab1:
    st.caption("A sample of the dataset and a summary of each field.")
    st.dataframe(df.head(100), width="stretch")
    with st.expander("Show a larger sample and field summary"):
        st.dataframe(df.head(500), width="stretch")
        st.dataframe(profile_dataset(df).round(4), width="stretch")
with tab2:
    st.caption("Checks for data problems. Unusual values are flagged for review; they are not always errors.")
    qp = reports_dir(cfg) / "metrics" / "data_quality.json"
    if qp.exists():
        q = json.loads(qp.read_text())
        st.metric("Validation status", q["status"].upper())
        st.write("Errors:", q["errors"] or "none")
        st.write("Warnings:", q["warnings"] or "none")
        st.write("Range violations:", q["range_violations"] or "none")
        st.write("IQR outliers (informational):", q["iqr_outliers_per_column"] or "none")
    else:
        st.info("Run `python scripts/generate_data.py` to produce the quality report.")
with tab3:
    st.caption("Choose a field to see its values and how operating conditions relate.")
    num = [c for c in df.select_dtypes("number").columns if c not in ("step_index",)]
    col = st.selectbox("Feature", num, index=num.index("normal_load_n") if "normal_load_n" in num else 0)
    color = st.selectbox("Colour by", [None, "tyre_type", "tyre_compound"])
    st.plotly_chart(px.histogram(df.sample(min(20000, len(df)), random_state=0), x=col, color=color, nbins=60, barmode="overlay", opacity=0.7,
                                 template="plotly_dark"), width="stretch")
    st.markdown("**Operating conditions**")
    sub = df.sample(min(5000, len(df)), random_state=1)
    a, b = st.columns(2)
    a.plotly_chart(px.scatter(sub, x="speed_kmh", y="tyre_temperature_c", color="slip_ratio", opacity=0.5, template="plotly_dark"), width="stretch")
    b.plotly_chart(px.scatter(sub, x="inflation_pressure_kpa", y="normal_load_n", color="tyre_type", opacity=0.5, template="plotly_dark"), width="stretch")
with tab4:
    st.caption("Correlation shows whether two fields tend to move together. It does not prove that one causes the other.")
    cols = ["normal_load_n", "inflation_pressure_kpa", "speed_kmh", "ambient_temperature_c", "tyre_temperature_c", "slip_ratio",
            "road_roughness_index", "camber_angle_deg", "current_tread_depth_mm", "physics_wear_increment_mm", "observed_wear_increment_mm"]
    st.plotly_chart(px.imshow(df[cols].corr(method="spearman").round(2), text_auto=True, aspect="auto", color_continuous_scale="RdBu_r",
                              zmin=-1, zmax=1, template="plotly_dark", title="Spearman correlation"), width="stretch")
    st.caption("Some fields are linked by design in this simulation; for example, speed affects tyre temperature.")
