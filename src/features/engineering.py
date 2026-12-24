"""Reusable feature engineering (prediction-time information only).

Leakage policy
--------------
Allowed: operating conditions of the current step, the state at the START of the step
(mileage, gauge-measured tread depth) and quantities derived deterministically from them.
Forbidden: observed/true wear of the current or future steps, cumulative wear AFTER the step,
remaining tread depth/remaining life (target-derived).  :func:`assert_no_forbidden` enforces it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.physics.archard import ArchardWearModel

ENGINEERED = [
    "contact_area_m2", "sliding_distance_m", "estimated_contact_pressure_kpa", "load_per_contact_area_kpa",
    "normalized_load", "pressure_deviation", "thermal_stress_indicator", "speed_factor", "slip_severity",
    "cumulative_usage_ratio", "worn_depth_mm", "operating_severity_index",
]
PHYSICS_FEATURE = "physics_predicted_wear_mm"


class LeakageError(ValueError):
    """Raised when a forbidden (target-derived/future) column is used as a feature."""


def feature_columns(cfg: dict, use_physics_feature: bool) -> tuple[list[str], list[str]]:
    """Return (numeric_columns, categorical_columns) of a feature set."""
    fcfg = cfg["features"]
    num = list(fcfg["numeric_inputs"]) + ENGINEERED + ([PHYSICS_FEATURE] if use_physics_feature else [])
    cat = list(fcfg["categorical"])
    assert_no_forbidden(num + cat, cfg)
    return num, cat


def assert_no_forbidden(columns, cfg: dict) -> None:
    bad = sorted(set(columns) & set(cfg["features"]["forbidden"]))
    if bad:
        raise LeakageError(f"Forbidden target-derived/future columns used as features: {bad}")


def build_features(df: pd.DataFrame, physics: ArchardWearModel, cfg: dict, use_physics_feature: bool = False) -> pd.DataFrame:
    """Create the model matrix from raw operating records (works for dataset rows and simulation steps).

    Missing optional inputs stay NaN (imputed inside the model pipeline); the physics engine
    applies its configured defaults internally.
    """
    ref = physics.p["reference"]
    num, cat = feature_columns(cfg, use_physics_feature)
    out = pd.DataFrame(index=df.index)
    for c in cfg["features"]["numeric_inputs"]:
        out[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
    comp = physics.components(df)           # uses ONLY inputs, never the target
    out["contact_area_m2"] = comp["contact_area_m2"]
    out["sliding_distance_m"] = comp["sliding_distance_m"]
    out["estimated_contact_pressure_kpa"] = comp["contact_pressure_kpa"]
    out["load_per_contact_area_kpa"] = out["normal_load_n"] / comp["contact_area_m2"] / 1000.0
    out["normalized_load"] = out["normal_load_n"] / ref["load_n"]
    rec = out["recommended_pressure_kpa"].fillna(physics.p["defaults"]["recommended_pressure_kpa"])
    out["pressure_deviation"] = (out["inflation_pressure_kpa"] - rec) / rec
    t_ref = physics.p["temperature"]["reference_c"]
    t_tyre = out["tyre_temperature_c"].fillna(pd.Series(comp["temperature_factor"].index.map(lambda _: np.nan), index=out.index))
    out["thermal_stress_indicator"] = (t_tyre - t_ref) / 20.0
    out["speed_factor"] = (out["speed_kmh"] / ref["speed_kmh"]) ** 2
    out["slip_severity"] = out["slip_ratio"] / 0.03
    out["cumulative_usage_ratio"] = 1.0 - out["current_tread_depth_mm"] / out["initial_tread_depth_mm"]
    out["worn_depth_mm"] = out["initial_tread_depth_mm"] - out["current_tread_depth_mm"]
    # Heuristic composite (documented weights, NOT a validated index)
    out["operating_severity_index"] = (
        0.30 * out["normalized_load"] + 0.25 * out["slip_severity"] + 0.20 * out["thermal_stress_indicator"].clip(lower=0)
        + 0.15 * out["speed_factor"] + 0.10 * out["road_roughness_index"].fillna(0.35)
    )
    if use_physics_feature:
        out[PHYSICS_FEATURE] = physics.predict(df)
    for c in cat:
        out[c] = df[c].astype(str) if c in df.columns else "unknown"
    return out[num + cat]
