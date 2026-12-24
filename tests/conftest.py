import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.synthetic import generate_synthetic_dataset  # noqa: E402
from src.utils.config import load_config, load_physics_parameters  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    c = load_config(mode="fast")
    c["models"]["random_forest"] = {"n_estimators": 20, "max_depth": 8}
    c["models"]["xgboost"] = {"n_estimators": 40, "learning_rate": 0.1}
    c["models"]["lightgbm"] = {"n_estimators": 40, "learning_rate": 0.1}
    c["models"]["use_tuned_params"] = False
    return c


@pytest.fixture(scope="session")
def phys():
    return load_physics_parameters()


@pytest.fixture(scope="session")
def small_df(cfg, phys):
    return generate_synthetic_dataset(cfg, phys, n_records=2500, seed=7)


@pytest.fixture(scope="session")
def splits(small_df, cfg):
    from src.data.splitting import group_split
    return group_split(small_df, "vehicle_id", 0.15, 0.2, 7)
