#!/usr/bin/env python
"""Train every model on the TRAIN split, select on VALIDATION, report on the held-out TEST split.

Usage: python scripts/train.py [--mode fast] [--only lightgbm hybrid_lightgbm] [--no-uncertainty]
Run `python scripts/optimize.py` beforehand to use Optuna-tuned parameters (optional).
"""
from __future__ import annotations

import argparse
import json
import platform
import time

from _common import ROOT, load_dataset, make_splits  # bootstraps sys.path

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.evaluation.metrics import regression_metrics  # noqa: E402
from src.models.domain import DomainChecker  # noqa: E402
from src.models.registry import build_model, models_dir, resolved_params, save_model  # noqa: E402
from src.models.uncertainty import BootstrapHybridEnsemble, ResidualIntervalCalibrator, coverage  # noqa: E402
from src.utils.config import artifacts_dir, load_config, load_physics_parameters, reports_dir  # noqa: E402
from src.utils.io import save_json  # noqa: E402
from src.utils.logging_utils import get_logger, setup_logging  # noqa: E402

DEFAULT_MODELS = ["physics_raw", "physics_calibrated", "dummy", "linear_regression", "random_forest",
                  "xgboost", "lightgbm", "hybrid_lightgbm", "hybrid_xgboost"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", default=None, choices=["full", "fast"])
    ap.add_argument("--only", nargs="+", default=None, choices=DEFAULT_MODELS)
    ap.add_argument("--data", default=None)
    ap.add_argument("--no-uncertainty", action="store_true")
    args = ap.parse_args(argv)
    setup_logging()
    log = get_logger("train")
    cfg = load_config(mode=args.mode)
    phys = load_physics_parameters()
    y_col = cfg["features"]["target"]
    t_start = time.time()

    df = load_dataset(cfg, args.data)
    train, val, test = make_splits(df, cfg)
    log.info("Split by %s -> train %d / val %d / test %d rows (%d/%d/%d tyres)", cfg["splits"]["group_column"],
             len(train), len(val), len(test), train.tyre_id.nunique(), val.tyre_id.nunique(), test.tyre_id.nunique())
    names = args.only or DEFAULT_MODELS
    mdir = models_dir(cfg)
    mdir.mkdir(parents=True, exist_ok=True)

    val_rows, test_rows, timing, params_used = [], [], {}, {}
    preds_test = pd.DataFrame({"tyre_id": test.tyre_id.to_numpy(), "vehicle_id": test.vehicle_id.to_numpy(),
                               "observed": test[y_col].to_numpy(),
                               "ground_truth": test["ground_truth_wear_increment_mm"].to_numpy()})
    preds_val = pd.DataFrame({"observed": val[y_col].to_numpy()})
    fitted = {}
    for name in names:
        t0 = time.time()
        try:
            model = build_model(name, cfg, phys)
            model.fit(train, train[y_col])
            pv, pt = model.predict(val), model.predict(test)
        except Exception as exc:                     # report, never hide
            log.error("Model %s FAILED: %s", name, exc)
            test_rows.append({"model": name, "status": f"failed: {exc}"})
            continue
        timing[name] = round(time.time() - t0, 2)
        params_used[name] = resolved_params(cfg, name) if name not in ("physics_raw", "physics_calibrated", "dummy", "linear_regression") else {}
        val_rows.append({"model": name, **regression_metrics(val[y_col], pv)})
        test_rows.append({"model": name, "status": "ok", **regression_metrics(test[y_col], pt)})
        preds_test[name], preds_val[name] = pt, pv
        save_model(model, mdir / f"{name}.joblib")
        fitted[name] = model
        log.info("%-20s test RMSE %.5f mm | R2 %.3f | %.1fs", name, test_rows[-1]["rmse_mm"], test_rows[-1]["r2"], timing[name])

    val_df, test_df = pd.DataFrame(val_rows), pd.DataFrame(test_rows)
    # primary hybrid = best validation RMSE among hybrids
    hyb = val_df[val_df.model.str.startswith("hybrid_")].sort_values("rmse_mm")
    primary = hyb.iloc[0]["model"] if len(hyb) else None
    mdet = reports_dir(cfg) / "metrics"
    mdet.mkdir(parents=True, exist_ok=True)
    val_df.to_csv(mdet / "validation_metrics.csv", index=False)
    test_df.to_csv(mdet / "test_metrics.csv", index=False)
    preds_test.to_csv(mdet / "test_predictions.csv.gz", index=False)
    preds_val.to_csv(mdet / "validation_predictions.csv.gz", index=False)

    # noise floor: simulated truth vs observed (best any model could reach vs the noisy target)
    save_json({"noise_floor_test": regression_metrics(test[y_col], test["ground_truth_wear_increment_mm"])},
              mdet / "noise_floor.json")

    # clipping trade-off analysis for hybrids
    clip = {}
    for name, m in fitted.items():
        if name.startswith("hybrid_"):
            raw = m.predict_unclipped(test)
            clip[name] = {"fraction_negative_raw_predictions": float(np.mean(raw < 0)),
                          "unclipped": regression_metrics(test[y_col], raw),
                          "clipped": regression_metrics(test[y_col], np.maximum(raw, 0.0)),
                          "physics_scale": float(m.physics.scale)}
    save_json(clip, mdet / "clipping_analysis.json")

    # domain checker + uncertainty
    domain = DomainChecker(cfg["uncertainty"]["ood_quantiles"]).fit(train)
    save_model(domain, mdir / "domain.joblib")
    unc_meta = {}
    if primary and not args.no_uncertainty:
        base = primary.replace("hybrid_", "")
        cal = ResidualIntervalCalibrator(cfg["uncertainty"]["interval_alpha"]).fit(val[y_col], preds_val[primary])
        lo, hi = cal.interval(preds_test[primary].to_numpy())
        save_model(cal, mdir / "interval_calibrator.joblib")
        unc_meta["residual_interval"] = {"alpha": cfg["uncertainty"]["interval_alpha"],
                                         "test_coverage": coverage(test[y_col], lo, hi),
                                         "mean_width_mm": float(np.mean(hi - lo))}
        ens = BootstrapHybridEnsemble(cfg, phys, base, cfg["uncertainty"]["n_bootstrap"], resolved_params(cfg, primary),
                                      cfg["project"]["seed"], cfg["splits"]["group_column"]).fit(train, y_col)
        save_model(ens, mdir / "bootstrap_ensemble.joblib")
        elo, ehi = ens.predict_interval(test, cfg["uncertainty"]["interval_alpha"])[1:]
        unc_meta["bootstrap_ensemble"] = {"n_models": ens.n_models, "test_coverage_of_observed": coverage(test[y_col], elo, ehi),
                                          "note": "epistemic spread only; narrower than observation noise by design"}
        log.info("Uncertainty artefacts saved (%s)", unc_meta)

    # metadata
    import lightgbm, sklearn, xgboost  # noqa: E401
    meta = {
        "created_utc": pd.Timestamp.now("UTC").isoformat(), "mode": cfg["project"]["mode"], "seed": cfg["project"]["seed"],
        "python": platform.python_version(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "lightgbm": lightgbm.__version__},
        "n_rows": len(df), "split": {"group_column": cfg["splits"]["group_column"], "train": len(train),
                                      "val": len(val), "test": len(test),
                                      "train_tyres": train.tyre_id.nunique(), "val_tyres": val.tyre_id.nunique(),
                                      "test_tyres": test.tyre_id.nunique()},
        "models": list(fitted), "primary_hybrid": primary, "fit_seconds": timing, "params_used": params_used,
        "physics_calibration_scale": {n: float(m.physics.scale) for n, m in fitted.items()
                                      if hasattr(m, "physics")},
        "uncertainty": unc_meta, "total_seconds": round(time.time() - t_start, 1),
        "disclaimer": "Independent prototype trained on SIMULATED data. Not Michelin software or data.",
    }
    save_json(meta, artifacts_dir(cfg) / "training_metadata.json")
    save_json({"train_tyre_ids": sorted(train.tyre_id.unique()), "val_tyre_ids": sorted(val.tyre_id.unique()),
               "test_tyre_ids": sorted(test.tyre_id.unique())}, artifacts_dir(cfg) / "split_tyre_ids.json")
    (artifacts_dir(cfg) / "config_used.yaml").write_text(yaml.safe_dump({"config": cfg, "physics": phys}, sort_keys=False), encoding="utf-8")
    print("\nTEST METRICS (held-out, unseen vehicles/tyres)")
    cols = ["model", "mae_mm", "rmse_mm", "r2", "medae_mm", "mape_pct"]
    print(test_df[[c for c in cols if c in test_df]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    log.info("Done in %.0fs. Primary hybrid on validation: %s", time.time() - t_start, primary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
