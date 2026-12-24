"""Training-domain tracking: warn (never silently extrapolate) when inputs leave the training range."""
from __future__ import annotations

import numpy as np
import pandas as pd

CHECKED = [
    "normal_load_n", "inflation_pressure_kpa", "speed_kmh", "ambient_temperature_c", "tyre_temperature_c",
    "slip_ratio", "road_roughness_index", "camber_angle_deg", "humidity_percent", "initial_tread_depth_mm",
    "current_tread_depth_mm", "cumulative_mileage_km", "distance_increment_km",
]
CATEGORICAL = ["tyre_type", "tyre_compound"]
# state/bookkeeping variables span the full physical range of a tyre life (new tyre = rare in quantile terms): use min/max
FULL_RANGE = {"initial_tread_depth_mm", "current_tread_depth_mm", "cumulative_mileage_km", "distance_increment_km"}


class DomainChecker:
    """Records per-feature training ranges (robust quantile bounds + absolute min/max)."""

    def __init__(self, quantiles=(0.005, 0.995)):
        self.quantiles = tuple(quantiles)
        self.bounds: dict[str, dict[str, float]] = {}
        self.levels: dict[str, list[str]] = {}

    def fit(self, df: pd.DataFrame) -> "DomainChecker":
        for c in CHECKED:
            if c in df.columns:
                v = pd.to_numeric(df[c], errors="coerce").dropna()
                lo, hi = (v.min(), v.max()) if c in FULL_RANGE else (v.quantile(self.quantiles[0]), v.quantile(self.quantiles[1]))
                self.bounds[c] = {"min": float(v.min()), "max": float(v.max()), "q_lo": float(lo), "q_hi": float(hi)}
        for c in CATEGORICAL:
            if c in df.columns:
                self.levels[c] = sorted(df[c].astype(str).unique())
        return self

    def warnings(self, df: pd.DataFrame) -> list[str]:
        """Aggregated human-readable warnings for a batch of rows."""
        msgs: list[str] = []
        for c, b in self.bounds.items():
            if c not in df.columns:
                continue
            v = pd.to_numeric(df[c], errors="coerce")
            tol = 0.02 * (b["q_hi"] - b["q_lo"])           # 2 % tolerance: edge-of-domain values are not extrapolation
            below, above = int((v < b["q_lo"] - tol).sum()), int((v > b["q_hi"] + tol).sum())
            if below or above:
                worst = v.min() if below >= above else v.max()
                msgs.append(f"{c}: {below + above}/{len(v)} value(s) outside the training domain "
                            f"[{b['q_lo']:.4g}, {b['q_hi']:.4g}] (e.g. {worst:.4g}) - extrapolation, results unreliable.")
        for c, lv in self.levels.items():
            if c in df.columns:
                unk = sorted(set(df[c].astype(str)) - set(lv))
                if unk:
                    msgs.append(f"{c}: unseen categories {unk} (training had {lv}).")
        return msgs

    def row_flags(self, df: pd.DataFrame) -> pd.Series:
        """Boolean series: True where any checked feature is outside the training quantile bounds."""
        flag = pd.Series(False, index=df.index)
        for c, b in self.bounds.items():
            if c in df.columns:
                v = pd.to_numeric(df[c], errors="coerce")
                tol = 0.02 * (b["q_hi"] - b["q_lo"])
                flag |= (v < b["q_lo"] - tol) | (v > b["q_hi"] + tol)
        return flag
