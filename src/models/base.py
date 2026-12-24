"""Unified regressor wrappers: raw operating records in, wear increment [mm] out."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features.engineering import build_features, feature_columns
from src.physics.archard import ArchardWearModel

TARGET_SCALE = 1000.0   # models are fitted in micrometres internally (better numerical conditioning)
MODEL_NAMES = ("dummy", "linear_regression", "random_forest", "xgboost", "lightgbm")


def make_estimator(name: str, params: dict | None = None, seed: int = 42):
    params = dict(params or {})
    if name == "dummy":
        return DummyRegressor(strategy="mean")
    if name == "linear_regression":
        return LinearRegression()
    if name == "random_forest":
        return RandomForestRegressor(random_state=seed, n_jobs=-1, **params)
    if name == "xgboost":
        from xgboost import XGBRegressor
        return XGBRegressor(random_state=seed, tree_method="hist", n_jobs=-1, verbosity=0, **params)
    if name == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(random_state=seed, n_jobs=-1, verbose=-1, **params)
    raise ValueError(f"Unknown model '{name}'. Available: {MODEL_NAMES}")


class WearRegressor:
    """Feature builder + sklearn pipeline for ONE estimator.

    ``predict`` returns wear increments in mm, clipped at 0 (wear is never negative).
    """

    def __init__(self, name: str, cfg: dict, physics: ArchardWearModel, params: dict | None = None,
                 use_physics_feature: bool = False, seed: int = 42, clip_nonnegative: bool = True):
        self.name, self.cfg, self.physics = name, cfg, physics
        self.params = dict(params or {})
        self.use_physics_feature = use_physics_feature
        self.seed, self.clip_nonnegative = seed, clip_nonnegative
        self.num_cols, self.cat_cols = feature_columns(cfg, use_physics_feature)
        self.pipeline: Pipeline | None = None

    def _pipeline(self) -> Pipeline:
        scale = self.name == "linear_regression"
        num_steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
        pre = ColumnTransformer([
            ("num", Pipeline(num_steps), self.num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self.cat_cols),
        ])
        return Pipeline([("pre", pre), ("est", make_estimator(self.name, self.params, self.seed))])

    # --- API
    def features(self, df: pd.DataFrame) -> pd.DataFrame:
        return build_features(df, self.physics, self.cfg, self.use_physics_feature)

    def fit(self, df: pd.DataFrame, y) -> "WearRegressor":
        self.pipeline = self._pipeline()
        self.pipeline.fit(self.features(df), np.asarray(y, float) * TARGET_SCALE)
        self.domain_ = None
        return self

    def predict_raw(self, df: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("Model is not fitted.")
        return self.pipeline.predict(self.features(df)) / TARGET_SCALE

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        p = self.predict_raw(df)
        return np.maximum(p, 0.0) if self.clip_nonnegative else p

    # --- explainability helpers
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline.named_steps["pre"].transform(self.features(df))

    @property
    def feature_names_(self) -> list[str]:
        names = self.pipeline.named_steps["pre"].get_feature_names_out()
        return [n.split("__", 1)[1] for n in names]

    @property
    def estimator_(self) -> Any:
        return self.pipeline.named_steps["est"]

    def feature_importance(self) -> pd.DataFrame | None:
        est = self.estimator_
        if hasattr(est, "feature_importances_"):
            imp = np.asarray(est.feature_importances_, float)
        elif hasattr(est, "coef_"):
            imp = np.abs(np.ravel(est.coef_))
        else:
            return None
        imp = imp / imp.sum() if imp.sum() > 0 else imp
        return pd.DataFrame({"feature": self.feature_names_, "importance": imp}).sort_values("importance", ascending=False)


class PhysicsOnlyModel:
    """Physics baseline with optional scalar calibration fitted on TRAINING data only."""

    name = "physics_only"

    def __init__(self, physics: ArchardWearModel, calibrate: bool):
        self.physics, self.calibrate = physics, calibrate
        if not calibrate:
            self.name = "physics_raw"
        else:
            self.name = "physics_calibrated"

    def fit(self, df, y):
        if self.calibrate:
            self.physics.fit_scale(df, y)
        return self

    def predict(self, df):
        return self.physics.predict(df)
