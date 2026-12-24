#!/usr/bin/env python
"""Optuna hyper-parameter optimisation (train -> validation only).

Usage: python scripts/optimize.py [--models xgboost lightgbm hybrid_lightgbm ...] [--n-trials N] [--mode fast]
Results: artifacts/optuna/best_params.json (+ per-model history CSVs, reports/figures/optuna_history.png)
"""
from __future__ import annotations

import argparse

from _common import make_splits, load_dataset, ROOT  # noqa: F401  (also bootstraps sys.path)

from src.optimization.tuning import plot_optimization_history, tune_model  # noqa: E402
from src.utils.config import load_config, load_physics_parameters, reports_dir  # noqa: E402
from src.utils.logging_utils import setup_logging  # noqa: E402

ALL = ["random_forest", "xgboost", "lightgbm", "hybrid_lightgbm", "hybrid_xgboost"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=ALL, choices=ALL)
    ap.add_argument("--n-trials", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=None, help="seconds per model")
    ap.add_argument("--mode", default=None, choices=["full", "fast"])
    ap.add_argument("--data", default=None)
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(mode=args.mode)
    df = load_dataset(cfg, args.data)
    train, val, _test = make_splits(df, cfg)           # test rows are never used here
    y = cfg["features"]["target"]
    phys = load_physics_parameters()
    for key in args.models:
        tune_model(key, cfg, phys, train, val, y, args.n_trials, args.timeout)
    plot_optimization_history(cfg, reports_dir(cfg) / "figures" / "optuna_history.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
