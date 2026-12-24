"""Modular, configurable Archard-type tyre wear model (simplified, interpretable).

Law (SI units)::

    V  = k_eff * F * s / H                  wear volume          [m^3]
    A  = A_ref (F/F_ref)^g (p_ref/p)^d      contact patch area   [m^2]   (assumed power law)
    dh = V / A                              tread depth lost     [m]  -> x1000 for mm

``k_eff`` bundles the base wear coefficient with multiplicative influence factors
(temperature, speed, road roughness, under-inflation).  This is NOT a complete tribology
model: rubber wear involves abrasion, fatigue, thermo-oxidative ageing and rolling-contact
mechanics that are deliberately out of scope.  All constants are ASSUMED/demonstration values.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
import pandas as pd

from src.physics.thermal import estimate_tyre_temperature
from src.utils.config import load_physics_parameters
from src.utils.units import km_to_m, kpa_to_pa, m_to_mm

REQUIRED_COLUMNS = [
    "distance_increment_km", "normal_load_n", "inflation_pressure_kpa",
    "speed_kmh", "slip_ratio", "tyre_compound",
]


class PhysicsInputError(ValueError):
    """Raised when physics inputs are missing or physically invalid."""


@dataclass(frozen=True)
class PhysicsParameters:
    """Typed view of ``config/physics_parameters.yaml``."""

    raw: Mapping = field(default_factory=dict, repr=False)

    @classmethod
    def from_yaml(cls, path=None) -> "PhysicsParameters":
        return cls(raw=load_physics_parameters(path))

    @classmethod
    def from_dict(cls, d: Mapping) -> "PhysicsParameters":
        return cls(raw=dict(d))

    def __getitem__(self, key: str):
        return self.raw[key]


class ArchardWearModel:
    """Physics-only wear predictor operating on DataFrames of operating conditions.

    ``scale`` is an optional single scalar fitted on TRAINING data only
    (:meth:`fit_scale`), turning the raw model into a calibrated physics baseline.
    """

    def __init__(self, params: PhysicsParameters | Mapping | None = None, scale: float = 1.0):
        if params is None:
            params = PhysicsParameters.from_yaml()
        elif not isinstance(params, PhysicsParameters):
            params = PhysicsParameters.from_dict(params)
        self.params = params
        self.p = params.raw
        self.scale = float(scale)

    # ------------------------------------------------------------------ geometry
    def contact_area_m2(self, load_n, pressure_kpa):
        """Contact patch area [m^2] from an assumed power-law patch model."""
        ref, cp = self.p["reference"], self.p["contact_patch"]
        area = ref["contact_area_m2"] * (np.asarray(load_n, float) / ref["load_n"]) ** cp["load_exponent"] \
            * (ref["pressure_kpa"] / np.asarray(pressure_kpa, float)) ** cp["pressure_exponent"]
        return np.clip(area, cp["min_area_m2"], cp["max_area_m2"])

    def mean_contact_pressure_kpa(self, load_n, pressure_kpa):
        """Effective mean contact pressure F/A [kPa]."""
        return np.asarray(load_n, float) / self.contact_area_m2(load_n, pressure_kpa) / 1000.0

    def sliding_distance_m(self, distance_km, slip_ratio):
        """Sliding distance s = d * (micro_slip + slip_ratio)  [m]."""
        return km_to_m(distance_km) * (self.p["wear"]["micro_slip"] + np.asarray(slip_ratio, float))

    # ------------------------------------------------------------------ influence factors
    def temperature_factor(self, tyre_temp_c):
        t = self.p["temperature"]
        f = 1.0 + t["linear_coeff_per_c"] * (np.asarray(tyre_temp_c, float) - t["reference_c"])
        return np.clip(f, *t["factor_bounds"])

    def speed_factor(self, speed_kmh):
        s = self.p["speed"]
        return 1.0 + s["coeff"] * (np.asarray(speed_kmh, float) / self.p["reference"]["speed_kmh"]) ** s["exponent"]

    def roughness_factor(self, roughness):
        return 1.0 + self.p["road"]["roughness_coeff"] * np.asarray(roughness, float)

    def pressure_factor(self, pressure_kpa, recommended_kpa):
        rec = np.asarray(recommended_kpa, float)
        under = np.maximum(0.0, (rec - np.asarray(pressure_kpa, float)) / rec)
        return 1.0 + self.p["pressure"]["underinflation_coeff"] * under

    def hardness_pa(self, compound) -> np.ndarray:
        table = {k: float(v["hardness_pa"]) for k, v in self.p["compounds"].items()}
        comp = pd.Series(np.asarray(compound, dtype=object))
        unknown = sorted(set(comp.dropna()) - set(table))
        if unknown:
            raise PhysicsInputError(f"Unknown tyre_compound {unknown}. Known: {sorted(table)}")
        return comp.map(table).to_numpy(dtype=float)

    # ------------------------------------------------------------------ inputs
    def _prepare(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise PhysicsInputError(f"Missing required physics inputs: {missing}")
        d = self.p["defaults"]

        def col(name, default=None):
            if name in df.columns:
                v = pd.to_numeric(df[name], errors="coerce").to_numpy(float)
                if default is not None:
                    v = np.where(np.isnan(v), default, v)
                return v
            return np.full(len(df), default if default is not None else np.nan)

        out = {
            "distance": col("distance_increment_km"), "load": col("normal_load_n"),
            "pressure": col("inflation_pressure_kpa"), "speed": col("speed_kmh"),
            "slip": col("slip_ratio"),
            "rough": col("road_roughness_index", d["road_roughness_index"]),
            "p_rec": col("recommended_pressure_kpa", d["recommended_pressure_kpa"]),
            "ambient": col("ambient_temperature_c", 15.0),
        }
        for name in ("distance", "load", "pressure", "speed", "slip"):
            if np.isnan(out[name]).any():
                raise PhysicsInputError(f"NaN found in required input '{name}'.")
        if (out["distance"] < 0).any():
            raise PhysicsInputError("distance_increment_km must be >= 0.")
        if (out["load"] <= 0).any() or (out["pressure"] <= 0).any():
            raise PhysicsInputError("normal_load_n and inflation_pressure_kpa must be > 0.")
        if (out["speed"] < 0).any() or (out["slip"] < 0).any():
            raise PhysicsInputError("speed_kmh and slip_ratio must be >= 0.")
        tt = col("tyre_temperature_c")
        est = estimate_tyre_temperature(out["ambient"], out["speed"], out["load"], out["pressure"],
                                        out["slip"], out["p_rec"], self.p)
        out["tyre_temp"] = np.where(np.isnan(tt), est, tt)
        out["hardness"] = self.hardness_pa(df["tyre_compound"].to_numpy())
        return out

    # ------------------------------------------------------------------ prediction
    def components(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return every intermediate quantity (SI units) plus the RAW wear increment [mm]."""
        x = self._prepare(df)
        area = self.contact_area_m2(x["load"], x["pressure"])
        s = self.sliding_distance_m(x["distance"], x["slip"])
        f_t = self.temperature_factor(x["tyre_temp"])
        f_v = self.speed_factor(x["speed"])
        f_r = self.roughness_factor(x["rough"])
        f_p = self.pressure_factor(x["pressure"], x["p_rec"])
        k_eff = self.p["wear"]["base_wear_coefficient"] * f_t * f_v * f_r * f_p
        volume = k_eff * x["load"] * s / x["hardness"]            # m^3
        depth_mm = np.maximum(m_to_mm(volume / area), 0.0)         # mm, never negative
        return pd.DataFrame({
            "contact_area_m2": area,
            "contact_pressure_kpa": x["load"] / area / 1000.0,
            "sliding_distance_m": s,
            "temperature_factor": f_t, "speed_factor": f_v,
            "roughness_factor": f_r, "pressure_factor": f_p,
            "effective_wear_coefficient": k_eff,
            "hardness_pa": x["hardness"],
            "wear_volume_mm3": volume * 1e9,
            "physics_wear_increment_mm": depth_mm,
        }, index=df.index)

    def predict_raw(self, df: pd.DataFrame) -> np.ndarray:
        """Uncalibrated wear increment [mm] using config parameters only (no target information)."""
        return self.components(df)["physics_wear_increment_mm"].to_numpy()

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Wear increment [mm] = scale * raw prediction (scale=1 until :meth:`fit_scale`)."""
        return np.maximum(self.scale * self.predict_raw(df), 0.0)

    def fit_scale(self, df_train: pd.DataFrame, y_train) -> float:
        """Total-wear (mass-balance) scalar calibration ``s = sum(y) / sum(raw)`` on TRAINING data only.

        Chosen over least squares because lifetime prediction depends on cumulative wear: this
        estimator makes the calibrated physics unbiased in total wear and is not dominated by
        the heavy tail of severe-operation rows.
        """
        raw = self.predict_raw(df_train)
        y = np.asarray(y_train, float)
        denom = float(np.sum(raw))
        if denom <= 0:
            raise PhysicsInputError("Cannot calibrate: physics predictions are all zero.")
        self.scale = float(np.sum(y) / denom)
        return self.scale


def apply_wear_to_tread(depth_mm: float, increment_mm: float) -> float:
    """Update tread depth enforcing 0 <= depth <= previous depth."""
    return float(min(depth_mm, max(0.0, depth_mm - max(increment_mm, 0.0))))
