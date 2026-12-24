"""Page 4 - Tyre lifetime simulator (iterative, closed loop)."""
import plotly.graph_objects as go
import streamlit as st
from components.common import get_config, get_metadata, get_model, kpi, available_models, require_models, setup_page
from src.models.registry import load_model, models_dir
from src.simulation.engine import Scenario, simulate, simulate_with_ensemble, standard_scenarios, compare_scenarios, results_table

setup_page("Tyre Lifetime Simulator", "🛣️")
if not require_models():
    st.stop()
st.caption("Set the tyre and driving conditions in the sidebar, then review the estimated wear and remaining life.")
cfg, phys = get_config()
meta = get_metadata() or {}
models = available_models()
default_model = meta.get("primary_hybrid") if meta.get("primary_hybrid") in models else models[0]

with st.sidebar:
    st.header("Main settings")
    model_name = st.selectbox("Model", models, index=models.index(default_model))
    tread = st.slider("New tyre tread depth [mm]", 5.0, 10.0, 8.0, 0.1)
    worn = st.slider("Wear already used [mm]", 0.0, 5.0, 0.0, 0.1)
    load = st.slider("Wheel load [N]", 2500, 6500, 4000, 100)
    pressure = st.slider("Tyre pressure [kPa]", 150, 320, 230, 5)
    ambient = st.slider("Air temperature [°C]", -10, 45, 15)
    speed = st.slider("Average speed [km/h]", 20, 140, 80, 5)
    style = st.selectbox("Driving style", list(cfg["simulation"]["driving_styles"]), index=1)
    with st.expander("More settings"):
        rec_p = st.slider("Recommended pressure [kPa]", 200, 280, 230, 5)
        road = st.selectbox("Road condition", list(cfg["simulation"]["road_conditions"]), index=1)
        compound = st.selectbox("Tyre compound", ["eco", "standard", "sport"], index=1)
        ttype = st.selectbox("Tyre type", ["summer", "all_season", "winter"])
        distance = st.slider("Maximum simulation distance [km]", 10000, 120000, 80000, 5000)
        step = st.select_slider("Simulation step [km]", [100, 250, 500, 1000], value=250)
        thr = st.number_input("Replacement threshold [mm]", 0.5, 4.0, float(cfg["simulation"]["replacement_threshold_mm"]), 0.1,
                              help="This setting is configurable and is not a universal legal or engineering limit.")

sc = Scenario(name="Selected scenario", initial_tread_depth_mm=tread, initial_wear_mm=worn, vehicle_load_n=float(load),
              inflation_pressure_kpa=float(pressure), recommended_pressure_kpa=float(rec_p), avg_speed_kmh=float(speed),
              ambient_temperature_c=float(ambient), driving_style=style, road_condition=road, tyre_compound=compound, tyre_type=ttype,
              distance_km=float(distance), step_km=float(step), replacement_threshold_mm=float(thr))


@st.cache_data(show_spinner="Simulating…")
def run(sc_dict: dict, model_name: str):
    return simulate(Scenario(**sc_dict), get_model(model_name), cfg, phys, get_model("domain"), model_name)


try:
    res = run(sc.__dict__.copy(), model_name)
except ValueError as e:
    st.error(f"Invalid scenario: {e}")
    st.stop()

c = st.columns(4)
kpi(c[0], "Remaining life", f"{res.remaining_life_km:,.0f} km" + (" (extrap.)" if res.life_extrapolated else ""))
kpi(c[1], "Final tread depth", f"{res.final_tread_depth_mm:.2f} mm")
kpi(c[2], "Predicted total wear", f"{res.total_wear_mm:.2f} mm")
kpi(c[3], "Mean wear rate", f"{res.mean_wear_rate_mm_per_1000km:.3f} mm/1000 km")
st.caption("These are estimates from simulated data, not validated predictions for real tyres.")
for w in res.warnings:
    st.warning(w)

t = res.trajectory
f = go.Figure()
f.add_trace(go.Scatter(x=t["distance_km"], y=t["tread_depth_mm"], name="tread depth", line=dict(color="#f2a900", width=3)))
f.add_hline(y=thr, line_dash="dot", line_color="#ff5c5c", annotation_text=f"replacement threshold {thr:.1f} mm")
f.update_layout(template="plotly_dark", xaxis_title="distance from now [km]", yaxis_title="tread depth [mm]", title="Wear evolution")
st.plotly_chart(f, width="stretch")

with st.expander("More charts"):
    a, b = st.columns(2)
    with a:
        f2 = go.Figure(go.Scatter(x=t["distance_km"], y=t["wear_rate_mm_per_1000km"], line=dict(color="#4aa3ff")))
        f2.update_layout(template="plotly_dark", title="Wear rate [mm/1000 km]", xaxis_title="distance [km]")
        st.plotly_chart(f2, width="stretch")
    with b:
        if t["physics_wear_mm"].notna().any():
            f3 = go.Figure()
            f3.add_trace(go.Scatter(x=t["distance_km"], y=t["physics_wear_mm"], name="physics (calibrated)"))
            f3.add_trace(go.Scatter(x=t["distance_km"], y=t["ml_residual_mm"], name="ML residual correction"))
            f3.update_layout(template="plotly_dark", title="Physics and ML correction per step [mm]", xaxis_title="distance [km]")
            st.plotly_chart(f3, width="stretch")

with st.expander("Compare standard driving scenarios"):
    st.caption("Compare seven driving conditions using the same starting tyre and settings.")
    if st.button("Run comparison (about 20 seconds)"):
        with st.spinner("Running scenarios…"):
            comp = compare_scenarios(standard_scenarios(sc.with_(step_km=max(sc.step_km, 250.0))), get_model(model_name), cfg, phys, get_model("domain"))
        fc = go.Figure()
        for n, r in comp.items():
            fc.add_trace(go.Scatter(x=r.trajectory["distance_km"], y=r.trajectory["tread_depth_mm"], name=f"{n} ({r.remaining_life_km:,.0f} km)"))
        fc.add_hline(y=thr, line_dash="dot", line_color="#ff5c5c")
        fc.update_layout(template="plotly_dark", xaxis_title="distance [km]", yaxis_title="tread depth [mm]")
        st.plotly_chart(fc, width="stretch")
        st.dataframe(results_table(comp), hide_index=True, width="stretch")

with st.expander("Estimate model uncertainty (optional)"):
    ens_path = models_dir(cfg) / "bootstrap_ensemble.joblib"
    if ens_path.exists():
        st.caption("Runs several trained models to show how much their remaining-life estimates differ. This is not a guaranteed confidence range.")
        if st.button("Run uncertainty estimate (about 20 seconds)"):
            with st.spinner("Running models…"):
                u = simulate_with_ensemble(sc.with_(step_km=max(sc.step_km, 500.0)), load_model(ens_path), cfg, phys)
            st.info(f"Remaining-life estimates across {len(u['life_km_members'])} models: "
                    f"{u['life_km_lo']:,.0f} – {u['life_km_hi']:,.0f} km (average {u['life_km_mean']:,.0f}). "
                    "This shows model variation only; it is not a guaranteed confidence range.")
    else:
        st.caption("No bootstrap ensemble found (train without `--no-uncertainty`).")
