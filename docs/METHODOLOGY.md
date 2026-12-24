# Methodology (summary)

1. **Data**: simulated longitudinal records (`src/data/synthetic.py`); hidden ground-truth process richer than the physics model; recorded inputs carry measurement noise; target = noisy observed wear increment per record.
2. **Validation**: schema, dtypes, missing values, duplicates, IQR outliers, physical ranges, unit sanity (bar vs kPa, kgf vs N, m/s vs km/h), monotonicity inside tyres. Report: `reports/metrics/data_quality.{json,md}`.
3. **Splitting**: group split by `vehicle_id` (70/15/15). Temporal protocol (first 70 % of every tyre → train, last 15 % → test) and a deliberately leaky random split (demonstration only).
4. **Models**: physics (raw / 1-scalar calibrated), Dummy, Linear, RF, XGBoost, LightGBM, hybrid residual (LightGBM / XGBoost).
5. **Tuning**: Optuna TPE on validation RMSE; test untouched; best parameters in `artifacts/optuna/best_params.json`.
6. **Metrics**: MAE, RMSE, R², MedAE, MAPE (rows with observed wear ≥ 0.01 mm) in mm; tyre-level cumulative wear and total life error; 5-fold group CV.
7. **Simulation**: closed loop on predicted tread depth; configurable threshold; domain warnings; empirical bootstrap spread of life.
8. **Sensitivity**: one-at-a-time sweeps over the training-domain quantile range with directional expectation checks.
9. **Uncertainty**: relative residual-quantile interval and tyre-level bootstrap ensemble (not guaranteed bounds).
10. **Assumptions**: every physical constant in `config/physics_parameters.yaml` is assumed/demonstration, never experimentally validated.
