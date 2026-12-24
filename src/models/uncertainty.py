"""Uncertainty estimation: tyre-level bootstrap ensemble + residual-distribution intervals.

These are EMPIRICAL spread / prediction intervals under the training distribution.
They are NOT guaranteed confidence bounds and do not cover out-of-domain inputs or model bias.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.hybrid import HybridResidualModel
from src.physics.archard import ArchardWearModel


class BootstrapHybridEnsemble:
    """Ensemble of hybrid models trained on tyre-level (group) bootstrap resamples."""

    def __init__(self, cfg: dict, phys_params, residual_name: str = "lightgbm", n_models: int = 10,
                 params: dict | None = None, seed: int = 42, group_col: str = "vehicle_id"):
        self.cfg, self.phys_params, self.residual_name = cfg, phys_params, residual_name
        self.n_models, self.params, self.seed, self.group_col = n_models, params, seed, group_col
        self.members: list[HybridResidualModel] = []

    def fit(self, df: pd.DataFrame, y_col: str) -> "BootstrapHybridEnsemble":
        rng = np.random.default_rng(self.seed)
        groups = df[self.group_col].unique()
        by_group = {g: idx for g, idx in df.groupby(self.group_col).indices.items()}
        self.members = []
        for b in range(self.n_models):
            chosen = rng.choice(groups, size=len(groups), replace=True)
            idx = np.concatenate([by_group[g] for g in chosen])
            sub = df.iloc[idx]
            m = HybridResidualModel(self.residual_name, self.cfg, ArchardWearModel(self.phys_params), self.params,
                                    seed=self.seed + b)
            m.fit(sub, sub[y_col].to_numpy())
            self.members.append(m)
        return self

    def predict_members(self, df: pd.DataFrame) -> np.ndarray:
        return np.vstack([m.predict(df) for m in self.members])

    def predict_interval(self, df: pd.DataFrame, alpha: float = 0.10):
        P = self.predict_members(df)
        return P.mean(0), np.quantile(P, alpha / 2, axis=0), np.quantile(P, 1 - alpha / 2, axis=0)


class ResidualIntervalCalibrator:
    """Split-conformal-style relative interval from validation residuals: pred * (1 + [q_lo, q_hi])."""

    def __init__(self, alpha: float = 0.10, floor_mm: float = 0.005):
        self.alpha, self.floor = alpha, floor_mm
        self.q_lo = self.q_hi = None

    def fit(self, y_true, y_pred) -> "ResidualIntervalCalibrator":
        y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
        rel = (y_true - y_pred) / np.maximum(y_pred, self.floor)
        self.q_lo, self.q_hi = np.quantile(rel, [self.alpha / 2, 1 - self.alpha / 2])
        return self

    def interval(self, y_pred):
        y_pred = np.asarray(y_pred, float)
        base = np.maximum(y_pred, self.floor)
        return np.maximum(y_pred + base * self.q_lo, 0.0), y_pred + base * self.q_hi


def coverage(y_true, lo, hi) -> float:
    y_true = np.asarray(y_true)
    return float(np.mean((y_true >= lo) & (y_true <= hi)))
