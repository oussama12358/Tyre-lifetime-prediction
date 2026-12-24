"""One-variable-at-a-time sensitivity analysis with physical-expectation checks."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.simulation.engine import Scenario, step_record
from src.utils.config import load_config, load_physics_parameters

# variable -> (scenario field, expected direction of wear when the variable INCREASES)
VARIABLES = {
    "normal_load_n": ("vehicle_load_n", +1, "higher load -> more wear"),
    "inflation_pressure_kpa": ("inflation_pressure_kpa", "u", "under-inflation increases wear (U-shape around the recommended pressure)"),
    "ambient_temperature_c": ("ambient_temperature_c", +1, "hotter -> softer, faster wear"),
    "speed_kmh": ("avg_speed_kmh", +1, "higher speed -> more wear"),
    "slip_ratio": ("slip_ratio", +1, "more slip -> more sliding -> more wear"),
    "road_roughness_index": ("road_roughness_index", +1, "rougher road -> more abrasion"),
}


def baseline_scenario() -> Scenario:
    return Scenario(name="baseline", initial_tread_depth_mm=8.0, initial_wear_mm=2.0, initial_mileage_km=15000.0,
                    vehicle_load_n=4200.0, inflation_pressure_kpa=230.0, recommended_pressure_kpa=230.0,
                    avg_speed_kmh=80.0, ambient_temperature_c=15.0, slip_ratio=0.022, road_roughness_index=0.35,
                    step_km=300.0, distance_km=3000.0)


def predicted_rate(model, sc: Scenario, cfg: dict, phys: dict) -> float:
    """Predicted wear rate [mm / 1000 km] for the scenario's operating point (one step)."""
    rec = step_record(sc, sc.initial_tread_depth_mm - sc.initial_wear_mm, sc.initial_mileage_km, sc.step_km, cfg, phys)
    return float(model.predict(rec)[0]) / sc.step_km * 1000.0


def oat_sweep(models: dict, domain, n_points: int = 15, cfg: dict | None = None, phys: dict | None = None,
              base: Scenario | None = None) -> pd.DataFrame:
    """Sweep each variable across its training-domain range (q_lo..q_hi) holding the others at baseline."""
    cfg, phys, base = cfg or load_config(), phys or load_physics_parameters(), base or baseline_scenario()
    rows = []
    for var, (field_name, _d, _txt) in VARIABLES.items():
        b = domain.bounds[var]
        for v in np.linspace(b["q_lo"], b["q_hi"], n_points):
            sc = base.with_(**{field_name: float(v)})
            for mname, m in models.items():
                rows.append({"variable": var, "value": float(v), "model": mname, "wear_rate_mm_per_1000km": predicted_rate(m, sc, cfg, phys)})
    return pd.DataFrame(rows)


def check_expectations(sweep: pd.DataFrame, tol: float = 1e-6, rec_pressure: float = 230.0) -> pd.DataFrame:
    """Compare model behaviour with physical expectations; report monotonicity and violations."""
    out = []
    for (var, model), g in sweep.groupby(["variable", "model"]):
        g = g.sort_values("value")
        d = np.diff(g["wear_rate_mm_per_1000km"].to_numpy())
        exp = VARIABLES[var][1]
        if exp == "u":
            low, mid = g.iloc[0]["wear_rate_mm_per_1000km"], g.iloc[(g["value"] - rec_pressure).abs().argmin()]["wear_rate_mm_per_1000km"]
            ok = bool(low > mid)
            viol = float(np.mean(d[g["value"].to_numpy()[:-1] < rec_pressure] > tol)) if (g["value"] < rec_pressure).sum() > 1 else 0.0
            out.append({"variable": var, "model": model, "expectation": VARIABLES[var][2], "pass": ok,
                        "violating_step_fraction": viol, "relative_range_pct": float((g["wear_rate_mm_per_1000km"].max() / g["wear_rate_mm_per_1000km"].min() - 1) * 100)})
        else:
            viol = float(np.mean(d < -tol))
            out.append({"variable": var, "model": model, "expectation": VARIABLES[var][2], "pass": bool(viol == 0.0),
                        "violating_step_fraction": viol, "relative_range_pct": float((g["wear_rate_mm_per_1000km"].max() / g["wear_rate_mm_per_1000km"].min() - 1) * 100)})
    return pd.DataFrame(out)


def plot_sweep(sweep: pd.DataFrame, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.evaluation.plots import PALETTE
    vars_ = list(sweep["variable"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, v in zip(axes.ravel(), vars_):
        for m, g in sweep[sweep.variable == v].groupby("model"):
            g = g.sort_values("value")
            ax.plot(g["value"], g["wear_rate_mm_per_1000km"], marker="o", ms=3, label=m, color=PALETTE.get(m))
        ax.set(title=v, xlabel=v, ylabel="wear rate [mm/1000 km]")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("One-at-a-time sensitivity (others fixed at baseline)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
