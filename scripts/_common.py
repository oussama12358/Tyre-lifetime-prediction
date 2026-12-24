"""Shared helpers for CLI scripts (path bootstrap, data loading, split handling)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.data.splitting import group_split  # noqa: E402
from src.data.synthetic import generate_synthetic_dataset  # noqa: E402
from src.data.validation import assert_valid  # noqa: E402
from src.utils.config import get_path, load_physics_parameters  # noqa: E402
from src.utils.io import read_table, write_table  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402

log = get_logger("common")


def load_dataset(cfg: dict, path: str | None = None, generate_if_missing: bool = True) -> pd.DataFrame:
    p = Path(path) if path else get_path(cfg, "synthetic_file")
    if not p.exists():
        if not generate_if_missing:
            raise FileNotFoundError(f"{p} not found. Run `python scripts/generate_data.py`.")
        log.info("Dataset %s not found - generating synthetic data (seed=%s)", p, cfg["project"]["seed"])
        write_table(generate_synthetic_dataset(cfg, load_physics_parameters()), p)
    df = read_table(p)
    assert_valid(df, cfg)
    return df


def make_splits(df: pd.DataFrame, cfg: dict):
    s = cfg["splits"]
    return group_split(df, s["group_column"], s["val_size"], s["test_size"], cfg["project"]["seed"])
