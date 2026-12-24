"""Regression metrics in physical units (mm)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score


def regression_metrics(y_true, y_pred, mape_floor: float = 0.01) -> dict[str, float]:
    """MAE, RMSE, R2, MedAE and MAPE (only where |y| >= ``mape_floor`` mm, else undefined)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    mask = np.abs(y_true) >= mape_floor
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100) if mask.any() else float("nan")
    return {
        "mae_mm": float(mean_absolute_error(y_true, y_pred)),
        "rmse_mm": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "medae_mm": float(median_absolute_error(y_true, y_pred)),
        "mape_pct": mape,
        "bias_mm": float(np.mean(y_pred - y_true)),
    }
