"""Iterative tyre lifetime simulation engine.

At every step: read operating conditions -> physics wear -> ML residual correction -> hybrid wear
-> update tread depth -> check physical constraints -> store -> continue until the horizon or the
(configurable) replacement threshold.  The replacement threshold is a user parameter; it is NOT a
universal legal/engineering limit.  Simulated remaining kilometres are model outputs conditioned on
the training data (simulated) and calibration - not validated real-world life predictions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np
import pandas as pd

from src.physics.archard import apply_wear_to_tread
from src.physics.thermal import estimate_tyre_temperature
from src.utils.config import load_config, load_physics_parameters


@dataclass
class Scenario:
    """Operating scenario of ONE tyre (all quantities in SI-like engineering units, see field comments)."""
    name: str = "Normal driving"
    initial_tread_depth_mm: float = 8.0          # mm, depth of the NEW tyre
    initial_wear_mm: float = 0.0                 # mm already worn at simulation start (initial tyre condition)
    initial_mileage_km: float = 0.0              # km already driven at start
    vehicle_load_n: float = 4000.0               # N per wheel
    inflation_pressure_kpa: float = 230.0
    recommended_pressure_kpa: float = 230.0
    avg_speed_kmh: float = 80.0
    ambient_temperature_c: float = 15.0
    driving_style: str = "normal"                # eco | normal | aggressive
    road_condition: str = "average"              # smooth | average | rough
    tyre_compound: str = "standard"              # eco | standard | sport
    tyre_type: str = "summer"                    # summer | all_season | winter
    camber_angle_deg: float = -1.0
    humidity_percent: float = 55.0
    distance_km: float = 60000.0                 # simulation horizon
    step_km: float = 250.0
    replacement_threshold_mm: float = 1.6
    slip_ratio: float | None = None              # overrides the driving-style slip when set
    road_roughness_index: float | None = None    # overrides the road-condition roughness when set

    def validate(self) -> None:
        if self.initial_tread_depth_mm <= 0:
            raise ValueError("initial_tread_depth_mm must be > 0.")
        if not 0 <= self.initial_wear_mm < self.initial_tread_depth_mm:
            raise ValueError("initial_wear_mm must be in [0, initial_tread_depth_mm).")
        if self.vehicle_load_n <= 0 or self.inflation_pressure_kpa <= 0 or self.recommended_pressure_kpa <= 0:
            raise ValueError("Load and pressures must be > 0.")
        if self.step_km <= 0 or self.distance_km <= 0:
            raise ValueError("step_km and distance_km must be > 0.")
        if self.step_km > self.distance_km:
            raise ValueError("step_km cannot exceed distance_km.")
        if self.avg_speed_kmh < 0:
            raise ValueError("avg_speed_kmh must be >= 0.")
        if self.replacement_threshold_mm >= self.initial_tread_depth_mm - self.initial_wear_mm:
            raise ValueError("Replacement threshold is already reached at the initial condition.")

    def with_(self, **kw) -> "Scenario":
        return replace(self, **kw)


@dataclass
class SimulationResult:
    scenario: Scenario
    model_name: str
    trajectory: pd.DataFrame
    threshold_reached: bool
    remaining_life_km: float                 # km from the simulation start until the threshold
    life_extrapolated: bool                  # True if beyond the simulated horizon (linear extrapolation)
    final_tread_depth_mm: float
    total_wear_mm: float
    mean_wear_rate_mm_per_1000km: float
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {"scenario": self.scenario.name, "model": self.model_name,
                "remaining_life_km": round(self.remaining_life_km, 0), "threshold_reached": self.threshold_reached,
                "extrapolated": self.life_extrapolated, "final_tread_depth_mm": round(self.final_tread_depth_mm, 3),
                "total_wear_mm": round(self.total_wear_mm, 3),
                "mean_wear_rate_mm_per_1000km": round(self.mean_wear_rate_mm_per_1000km, 4),
                "n_warnings": len(self.warnings)}


def scenario_conditions(sc: Scenario, cfg: dict) -> tuple[float, float, float]:
    """Resolve (slip_ratio, speed_kmh, roughness) from style / road condition / overrides."""
    sim = cfg["simulation"]
    if sc.driving_style not in sim["driving_styles"]:
        raise ValueError(f"Unknown driving_style '{sc.driving_style}'. Options: {list(sim['driving_styles'])}")
    if sc.road_condition not in sim["road_conditions"]:
        raise ValueError(f"Unknown road_condition '{sc.road_condition}'. Options: {list(sim['road_conditions'])}")
    st = sim["driving_styles"][sc.driving_style]
    slip = sc.slip_ratio if sc.slip_ratio is not None else st["slip_ratio"]
    speed = sc.avg_speed_kmh * st["speed_factor"]
    rough = sc.road_roughness_index if sc.road_roughness_index is not None else sim["road_conditions"][sc.road_condition]
    return float(slip), float(speed), float(rough)


def step_record(sc: Scenario, depth_mm: float, mileage_km: float, step_km: float, cfg: dict, phys: dict) -> pd.DataFrame:
    """One-row operating record (same schema as the dataset) for the current simulation state."""
    slip, speed, rough = scenario_conditions(sc, cfg)
    t_tyre = float(estimate_tyre_temperature(sc.ambient_temperature_c, speed, sc.vehicle_load_n, sc.inflation_pressure_kpa,
                                             slip, sc.recommended_pressure_kpa, phys))
    return pd.DataFrame([{
        "distance_increment_km": step_km, "cumulative_mileage_km": mileage_km,
        "initial_tread_depth_mm": sc.initial_tread_depth_mm, "current_tread_depth_mm": depth_mm,
        "normal_load_n": sc.vehicle_load_n, "inflation_pressure_kpa": sc.inflation_pressure_kpa,
        "recommended_pressure_kpa": sc.recommended_pressure_kpa, "speed_kmh": speed,
        "ambient_temperature_c": sc.ambient_temperature_c, "tyre_temperature_c": t_tyre,
        "humidity_percent": sc.humidity_percent, "slip_ratio": slip, "road_roughness_index": rough,
        "camber_angle_deg": sc.camber_angle_deg, "tyre_type": sc.tyre_type, "tyre_compound": sc.tyre_compound,
    }])


def simulate(sc: Scenario, model, cfg: dict | None = None, phys: dict | None = None, domain=None,
             model_name: str | None = None) -> SimulationResult:
    """Run the iterative lifetime simulation of ``sc`` with any model exposing ``predict(df)``."""
    cfg = cfg or load_config()
    phys = phys or load_physics_parameters()
    sc.validate()
    name = model_name or getattr(model, "name", type(model).__name__)
    depth = sc.initial_tread_depth_mm - sc.initial_wear_mm
    mileage = sc.initial_mileage_km
    start_depth, start_mileage = depth, mileage
    thr = sc.replacement_threshold_mm
    has_breakdown = hasattr(model, "predict_breakdown")
    rows, records = [], []
    reached, life_km = False, np.nan
    travelled = 0.0
    while travelled < sc.distance_km - 1e-9 and not reached:
        step = min(sc.step_km, sc.distance_km - travelled)
        rec = step_record(sc, depth, mileage, step, cfg, phys)
        records.append(rec)
        if has_breakdown:
            b = model.predict_breakdown(rec).iloc[0]
            inc, phys_mm, res_mm = float(b["hybrid_mm"]), float(b["physics_mm"]), float(b["ml_residual_mm"])
        else:
            inc, phys_mm, res_mm = float(model.predict(rec)[0]), np.nan, np.nan
        if not np.isfinite(inc):
            raise FloatingPointError("Model returned a non-finite wear increment.")
        inc = max(inc, 0.0)                                       # constraint: wear never negative
        new_depth = apply_wear_to_tread(depth, inc)               # constraint: 0 <= depth <= previous depth
        inc_eff = depth - new_depth
        if new_depth <= thr:                                       # replacement threshold crossed inside this step
            frac = (depth - thr) / inc_eff if inc_eff > 0 else 1.0
            life_km = (mileage - start_mileage) + step * float(np.clip(frac, 0, 1))
            reached = True
        rows.append({
            "step": len(rows) + 1, "mileage_km": mileage + step, "distance_km": travelled + step,
            "wear_increment_mm": inc_eff, "cumulative_wear_mm": start_depth - new_depth + sc.initial_wear_mm,
            "tread_depth_mm": new_depth, "wear_rate_mm_per_1000km": inc_eff / step * 1000.0,
            "physics_wear_mm": phys_mm, "ml_residual_mm": res_mm, "tyre_temperature_c": float(rec["tyre_temperature_c"].iloc[0]),
        })
        depth, mileage, travelled = new_depth, mileage + step, travelled + step
    traj = pd.DataFrame(rows)
    extrapolated = False
    if not reached:
        tail = traj.tail(5)
        rate = tail["wear_increment_mm"].sum() / max(tail["distance_km"].diff().fillna(tail["distance_km"].iloc[0]).sum(), 1e-9)
        life_km = travelled + max(depth - thr, 0.0) / max(rate, 1e-9)
        extrapolated = True
    # physical-consistency assertions
    assert (traj["wear_increment_mm"] >= -1e-12).all() and (traj["tread_depth_mm"] >= -1e-12).all()
    assert (traj["tread_depth_mm"].diff().dropna() <= 1e-12).all() and traj["tread_depth_mm"].max() <= sc.initial_tread_depth_mm + 1e-9
    warnings = []
    if domain is not None:
        warnings = domain.warnings(pd.concat(records, ignore_index=True))
    if extrapolated:
        warnings.append("Threshold not reached within the simulated horizon: remaining life is a linear extrapolation.")
    total = float(traj["wear_increment_mm"].sum())
    return SimulationResult(sc, name, traj, reached, float(life_km), extrapolated, float(depth), total,
                            total / max(travelled, 1e-9) * 1000.0, warnings)


def simulate_with_ensemble(sc: Scenario, ensemble, cfg: dict | None = None, phys: dict | None = None,
                           alpha: float = 0.10) -> dict:
    """Propagate bootstrap-ensemble members through the simulation: empirical life spread (NOT a guaranteed bound)."""
    lives = np.array([simulate(sc, m, cfg, phys).remaining_life_km for m in ensemble.members])
    return {"life_km_members": lives, "life_km_mean": float(lives.mean()),
            "life_km_lo": float(np.quantile(lives, alpha / 2)), "life_km_hi": float(np.quantile(lives, 1 - alpha / 2)),
            "alpha": alpha}


def standard_scenarios(base: Scenario | None = None) -> list[Scenario]:
    """Normal / aggressive / high temperature / under-inflated / heavy load / compounds, same initial conditions."""
    b = base or Scenario()
    return [
        b.with_(name="Normal driving"),
        b.with_(name="Aggressive driving", driving_style="aggressive"),
        b.with_(name="High temperature (38 °C)", ambient_temperature_c=38.0),
        b.with_(name="Under-inflated (-25 %)", inflation_pressure_kpa=0.75 * b.recommended_pressure_kpa),
        b.with_(name="Heavy load (+35 %)", vehicle_load_n=1.35 * b.vehicle_load_n),
        b.with_(name="Compound: eco", tyre_compound="eco"),
        b.with_(name="Compound: sport", tyre_compound="sport"),
    ]


def compare_scenarios(scenarios: list[Scenario], model, cfg=None, phys=None, domain=None) -> dict[str, SimulationResult]:
    return {s.name: simulate(s, model, cfg, phys, domain) for s in scenarios}


def results_table(results: dict[str, SimulationResult]) -> pd.DataFrame:
    return pd.DataFrame([r.summary() for r in results.values()])
