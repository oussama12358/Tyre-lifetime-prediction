"""Tyre-level (trajectory) evaluation: cumulative wear and predicted tyre life from per-step predictions.

Open-loop protocol: for each held-out tyre, per-step increments are predicted from the RECORDED
operating conditions and accumulated; compared to the simulated truth.  (Closed-loop simulation,
where the model's own predicted tread depth feeds the next step, lives in ``src/simulation``.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def predicted_tyre_life_km(mileage_start, distance, pred_inc, initial_depth, threshold) -> float:
    """Mileage at which predicted cumulative wear reaches ``initial_depth - threshold`` (extrapolated if needed)."""
    need = initial_depth - threshold
    cum = np.cumsum(pred_inc)
    m_end = np.asarray(mileage_start) + np.asarray(distance)
    if cum[-1] >= need:
        k = int(np.argmax(cum >= need))
        prev = cum[k - 1] if k > 0 else 0.0
        frac = (need - prev) / max(pred_inc[k], 1e-12)
        return float(np.asarray(mileage_start)[k] + np.asarray(distance)[k] * frac)
    tail = slice(max(0, len(pred_inc) - 10), None)
    rate = np.sum(pred_inc[tail]) / max(np.sum(np.asarray(distance)[tail]), 1e-9)   # mm/km
    return float(m_end[-1] + (need - cum[-1]) / max(rate, 1e-9))


def tyre_level_evaluation(df: pd.DataFrame, preds: dict[str, np.ndarray], threshold: float) -> pd.DataFrame:
    """Per-model, per-tyre errors in final cumulative wear [mm] and total tyre life [km]."""
    d = df.reset_index(drop=True).copy()
    rows = []
    for name, p in preds.items():
        d["_pred"] = np.asarray(p, float)
        for tid, g in d.sort_values(["tyre_id", "cumulative_mileage_km"]).groupby("tyre_id"):
            if len(g) < 5:
                continue
            true_cum = float(g["cumulative_wear_mm"].iloc[-1])
            pred_cum = float(g["_pred"].sum())
            true_life = float(g["cumulative_mileage_km"].iloc[-1] + g["distance_increment_km"].iloc[-1]
                              + g["remaining_life_km"].iloc[-1])
            pred_life = predicted_tyre_life_km(g["cumulative_mileage_km"].to_numpy(), g["distance_increment_km"].to_numpy(),
                                               g["_pred"].to_numpy(), float(g["initial_tread_depth_mm"].iloc[0]), threshold)
            rows.append({"model": name, "tyre_id": tid, "n_records": len(g), "true_cum_wear_mm": true_cum,
                         "pred_cum_wear_mm": pred_cum, "true_life_km": true_life, "pred_life_km": pred_life})
    out = pd.DataFrame(rows)
    out["cum_wear_abs_err_mm"] = (out.pred_cum_wear_mm - out.true_cum_wear_mm).abs()
    out["life_abs_err_km"] = (out.pred_life_km - out.true_life_km).abs()
    out["life_rel_err_pct"] = out.life_abs_err_km / out.true_life_km * 100
    return out


def summarize_tyre_level(tl: pd.DataFrame) -> pd.DataFrame:
    return tl.groupby("model").agg(
        n_tyres=("tyre_id", "nunique"),
        cum_wear_mae_mm=("cum_wear_abs_err_mm", "mean"),
        life_mae_km=("life_abs_err_km", "mean"),
        life_median_ape_pct=("life_rel_err_pct", "median"),
        life_mean_ape_pct=("life_rel_err_pct", "mean"),
    ).reset_index()
