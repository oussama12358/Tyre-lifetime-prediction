"""Model factory, tuned-parameter lookup, and serialization."""
from __future__ import annotations

from pathlib import Path

import joblib

from src.models.base import MODEL_NAMES, PhysicsOnlyModel, WearRegressor
from src.models.hybrid import HybridResidualModel
from src.physics.archard import ArchardWearModel, PhysicsParameters
from src.utils.config import artifacts_dir
from src.utils.io import load_json


def default_params(cfg: dict, name: str) -> dict:
    return dict(cfg["models"].get(name, {}))


def tuned_params(cfg: dict, key: str) -> dict:
    """Best Optuna parameters (``key`` = model name or ``hybrid_<residual>``) when available."""
    if not cfg["models"].get("use_tuned_params", True):
        return {}
    path = artifacts_dir(cfg) / "optuna" / "best_params.json"
    if path.exists():
        return dict(load_json(path).get(key, {}).get("params", {}))
    return {}


def resolved_params(cfg: dict, key: str) -> dict:
    base_name = key.replace("hybrid_", "")
    return {**default_params(cfg, base_name), **tuned_params(cfg, key)}


def build_model(name: str, cfg: dict, phys_params: PhysicsParameters | dict, seed: int | None = None,
                params: dict | None = None):
    """Create an unfitted model by registry name.

    Names: physics_raw, physics_calibrated, dummy, linear_regression, random_forest, xgboost,
    lightgbm, hybrid_lightgbm, hybrid_xgboost, hybrid_random_forest.
    """
    seed = cfg["project"]["seed"] if seed is None else seed
    physics = ArchardWearModel(phys_params)
    if name == "physics_raw":
        return PhysicsOnlyModel(physics, calibrate=False)
    if name == "physics_calibrated":
        return PhysicsOnlyModel(physics, calibrate=True)
    if name.startswith("hybrid_"):
        res = name.split("hybrid_", 1)[1]
        return HybridResidualModel(res, cfg, physics, params if params is not None else resolved_params(cfg, name), seed)
    if name in MODEL_NAMES:
        return WearRegressor(name, cfg, physics, params if params is not None else resolved_params(cfg, name), seed=seed)
    raise ValueError(f"Unknown model name '{name}'.")


def save_model(model, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)
    return path


def load_model(path: str | Path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}. Run `python scripts/train.py` first.")
    return joblib.load(path)


def models_dir(cfg: dict) -> Path:
    return artifacts_dir(cfg) / "models"


def list_trained_models(cfg: dict) -> list[str]:
    d = models_dir(cfg)
    return sorted(p.stem for p in d.glob("*.joblib")) if d.exists() else []
