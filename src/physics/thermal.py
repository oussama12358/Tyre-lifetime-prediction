"""Simplified tyre operating-temperature estimator (assumed coefficients, not a thermal model)."""
from __future__ import annotations

import numpy as np

from src.utils.config import load_physics_parameters


def estimate_tyre_temperature(
    ambient_c,
    speed_kmh,
    load_n,
    pressure_kpa,
    slip_ratio,
    recommended_pressure_kpa=230.0,
    params: dict | None = None,
):
    """Estimate tyre surface temperature [degC] from operating conditions.

    ``T = T_amb + offset + a*v + b*(F-F_ref) + c*max(0, p_rec - p) + d*slip``

    Coefficients live in ``config/physics_parameters.yaml`` (section ``thermal``) and are
    ASSUMED demonstration values.
    """
    th = (params or load_physics_parameters())["thermal"]
    under = np.maximum(0.0, np.asarray(recommended_pressure_kpa, float) - np.asarray(pressure_kpa, float))
    return (
        np.asarray(ambient_c, float)
        + th["base_offset_c"]
        + th["speed_coeff_c_per_kmh"] * np.asarray(speed_kmh, float)
        + th["load_coeff_c_per_n"] * (np.asarray(load_n, float) - th["load_reference_n"])
        + th["underinflation_coeff_c_per_kpa"] * under
        + th["slip_coeff_c"] * np.asarray(slip_ratio, float)
    )
