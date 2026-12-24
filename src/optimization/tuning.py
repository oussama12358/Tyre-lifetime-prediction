"""Optuna hyper-parameter optimisation (validation RMSE in mm; the test set is never touched)."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from src.evaluation.metrics import regression_metrics
from src.models.registry import build_model
from src.utils.config import artifacts_dir
from src.utils.io import load_json, save_json
from src.utils.logging_utils import get_logger

log = get_logger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def suggest_params(base: str, trial: optuna.Trial) -> dict:
    """Search spaces (kept deliberately compact for laptop-class hardware)."""
    if base == "random_forest":
        return {"n_estimators": trial.suggest_int("n_estimators", 60, 200), "max_depth": trial.suggest_int("max_depth", 6, 18),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 2, 20),
                "max_features": trial.suggest_float("max_features", 0.3, 1.0)}
    if base == "xgboost":
        return {"n_estimators": trial.suggest_int("n_estimators", 150, 600),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 9),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True)}
    if base == "lightgbm":
        return {"n_estimators": trial.suggest_int("n_estimators", 150, 600),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 127),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0), "subsample_freq": 1,
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 10.0, log=True)}
    raise ValueError(f"No search space for '{base}'.")


def tune_model(key: str, cfg: dict, phys_params, train: pd.DataFrame, val: pd.DataFrame, y_col: str,
               n_trials: int | None = None, timeout: float | None = None) -> dict:
    """Optimise ``key`` (model name or ``hybrid_<residual>``) on train -> validation; persist results."""
    base = key.replace("hybrid_", "")
    n_trials = n_trials or cfg["optimization"]["n_trials"].get("hybrid" if key.startswith("hybrid_") else key, 10)
    timeout = timeout or cfg["optimization"].get("timeout_s_per_model")
    seed = cfg["project"]["seed"]

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(base, trial)
        model = build_model(key, cfg, phys_params, seed=seed, params=params)
        model.fit(train, train[y_col])
        return regression_metrics(val[y_col], model.predict(val))["rmse_mm"]

    t0 = time.time()
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed),
                                study_name=f"{key}_rmse")
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    out_dir = artifacts_dir(cfg) / "optuna"
    out_dir.mkdir(parents=True, exist_ok=True)
    hist = study.trials_dataframe()
    hist.to_csv(out_dir / f"{key}_history.csv", index=False)
    try:
        importance = optuna.importance.get_param_importances(study)
    except Exception as exc:  # too few trials / constant params
        log.warning("Parameter importance unavailable for %s: %s", key, exc)
        importance = {}
    result = {"params": study.best_params, "best_val_rmse_mm": float(study.best_value),
              "n_trials_completed": len([t for t in study.trials if t.state.name == "COMPLETE"]),
              "param_importance": importance, "seed": seed, "elapsed_s": round(time.time() - t0, 1),
              "metric": "validation RMSE [mm]"}
    best_path = out_dir / "best_params.json"
    allbest = load_json(best_path) if best_path.exists() else {}
    allbest[key] = result
    save_json(allbest, best_path)
    log.info("%s: best val RMSE %.5f mm after %d trials (%.0fs)", key, study.best_value, result["n_trials_completed"], result["elapsed_s"])
    return result


def plot_optimization_history(cfg: dict, path: Path) -> Path | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = artifacts_dir(cfg) / "optuna"
    files = sorted(d.glob("*_history.csv"))
    if not files:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    for f in files:
        h = pd.read_csv(f)
        ax.plot(h["number"] + 1, h["value"].cummin(), marker="o", ms=3, label=f.stem.replace("_history", ""))
    ax.set(xlabel="trial", ylabel="best validation RMSE so far [mm]", title="Optuna optimisation history")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return Path(path)
