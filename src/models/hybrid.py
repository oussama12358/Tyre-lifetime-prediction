"""Hybrid residual-learning model: ``hybrid = physics + f(features, physics)``.

The ML component is trained on ``residual = observed - physics_prediction`` where the physics
prediction is computed from INPUT features only (no target information), after fitting a single
scalar calibration of the physics model on training data.  It is a genuinely independent model
(not an average of two predictions): the learner sees the physics prediction as a feature and
learns a correction.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from src.models.base import TARGET_SCALE, WearRegressor
from src.physics.archard import ArchardWearModel


class HybridResidualModel:
    def __init__(self, residual_name: str, cfg: dict, physics: ArchardWearModel, params: dict | None = None,
                 seed: int = 42, calibrate_physics: bool = True, clip_nonnegative: bool = True):
        self.residual_name = residual_name
        self.name = f"hybrid_{residual_name}"
        self.cfg, self.seed = cfg, seed
        self.physics = copy.deepcopy(physics)
        self.calibrate_physics, self.clip_nonnegative = calibrate_physics, clip_nonnegative
        self.residual_model = WearRegressor(residual_name, cfg, self.physics, params, use_physics_feature=True, seed=seed,
                                            clip_nonnegative=False)

    def fit(self, df: pd.DataFrame, y) -> "HybridResidualModel":
        y = np.asarray(y, float)
        if self.calibrate_physics:
            self.physics.fit_scale(df, y)             # training data only
        phys = self.physics.predict(df)               # input-only, no target leakage
        self.residual_model.physics = self.physics
        self.residual_model.fit(df, y - phys)         # learn observed - physics
        return self

    def predict_residual(self, df: pd.DataFrame) -> np.ndarray:
        return self.residual_model.predict_raw(df)

    def predict_physics(self, df: pd.DataFrame) -> np.ndarray:
        return self.physics.predict(df)

    def predict_unclipped(self, df: pd.DataFrame) -> np.ndarray:
        return self.predict_physics(df) + self.predict_residual(df)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Physics + residual, constrained to be >= 0 (wear is never negative)."""
        p = self.predict_unclipped(df)
        return np.maximum(p, 0.0) if self.clip_nonnegative else p

    def predict_breakdown(self, df: pd.DataFrame) -> pd.DataFrame:
        ph, res = self.predict_physics(df), self.predict_residual(df)
        return pd.DataFrame({"physics_mm": ph, "ml_residual_mm": res, "hybrid_mm": np.maximum(ph + res, 0.0)}, index=df.index)

    @property
    def feature_importance(self):
        return self.residual_model.feature_importance()
