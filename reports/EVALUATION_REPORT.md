# Evaluation report (auto-generated from actual execution)

> Independent prototype on SIMULATED data. Metrics measure how well each *method* recovers a known simulated process; they are NOT evidence of real-world accuracy and NOT Michelin results.

- Mode: `full` - seed `42` - rows: 50000
- Split (vehicle_id): {'group_column': 'vehicle_id', 'train': 34432, 'val': 7815, 'test': 7753, 'train_tyres': 336, 'val_tyres': 72, 'test_tyres': 71}
- Primary hybrid (best validation RMSE): `hybrid_lightgbm`

## 1. Test metrics (held-out unseen vehicles/tyres; units: mm of wear per record)
| model              |   mae_mm |   rmse_mm |      r2 |   medae_mm |   mape_pct |   bias_mm |
|:-------------------|---------:|----------:|--------:|-----------:|-----------:|----------:|
| physics_raw        |   0.0130 |    0.0272 |  0.7168 |     0.0067 |    20.4777 |   -0.0053 |
| physics_calibrated |   0.0133 |    0.0247 |  0.7666 |     0.0089 |    25.8212 |    0.0007 |
| dummy              |   0.0345 |    0.0512 | -0.0068 |     0.0285 |    86.5487 |    0.0042 |
| linear_regression  |   0.0129 |    0.0213 |  0.8255 |     0.0098 |    28.4590 |   -0.0014 |
| random_forest      |   0.0090 |    0.0148 |  0.9164 |     0.0057 |    16.4251 |    0.0014 |
| xgboost            |   0.0081 |    0.0136 |  0.9292 |     0.0051 |    14.7538 |    0.0013 |
| lightgbm           |   0.0081 |    0.0141 |  0.9243 |     0.0052 |    14.7389 |    0.0010 |
| hybrid_lightgbm    |   0.0078 |    0.0131 |  0.9343 |     0.0050 |    14.1778 |    0.0006 |
| hybrid_xgboost     |   0.0079 |    0.0132 |  0.9327 |     0.0051 |    14.4518 |    0.0007 |

Noise floor (simulated ground truth vs noisy observed target): `{"mae_mm": 0.00421, "rmse_mm": 0.00663, "r2": 0.98315, "medae_mm": 0.00285, "mape_pct": 7.95957, "bias_mm": -0.00033}`

## 2. Tyre-level (trajectory) evaluation - cumulative wear and total life from accumulated per-step predictions
| model              |   n_tyres |   cum_wear_mae_mm |   life_mae_km |   life_median_ape_pct |   life_mean_ape_pct |
|:-------------------|----------:|------------------:|--------------:|----------------------:|--------------------:|
| hybrid_lightgbm    |        71 |             0.577 |      3658.632 |                 7.307 |               8.867 |
| hybrid_xgboost     |        71 |             0.603 |      3842.244 |                 7.817 |               9.242 |
| lightgbm           |        71 |             0.606 |      3824.824 |                 7.047 |               9.178 |
| linear_regression  |        71 |             0.827 |      7004.893 |                 9.613 |              15.271 |
| physics_calibrated |        71 |             1.132 |      6486.198 |                15.564 |              17.975 |
| physics_raw        |        71 |             1.085 |      5948.619 |                14.575 |              20.601 |
| random_forest      |        71 |             0.678 |      3926.114 |                 9.157 |               9.745 |
| xgboost            |        71 |             0.605 |      3627.132 |                 7.618 |               8.866 |

## 3. Group-aware cross-validation (train+validation tyres)
| model              |   rmse_mean |   rmse_std |   mae_mean |   r2_mean |   r2_std |
|:-------------------|------------:|-----------:|-----------:|----------:|---------:|
| hybrid_lightgbm    |      0.0125 |     0.0012 |     0.0078 |    0.9271 |   0.0096 |
| hybrid_xgboost     |      0.0127 |     0.0013 |     0.0078 |    0.9254 |   0.0104 |
| lightgbm           |      0.0135 |     0.0019 |     0.0081 |    0.9148 |   0.0189 |
| linear_regression  |      0.0198 |     0.0024 |     0.0126 |    0.8164 |   0.0312 |
| physics_calibrated |      0.0218 |     0.0017 |     0.0128 |    0.7795 |   0.0205 |
| random_forest      |      0.0155 |     0.0021 |     0.0093 |    0.8868 |   0.0257 |
| xgboost            |      0.0137 |     0.0020 |     0.0082 |    0.9119 |   0.0205 |

## 4. Temporal evaluation (seen tyres, future usage)
| model              | protocol                            |   mae_mm |   rmse_mm |     r2 |   medae_mm |   mape_pct |   bias_mm |
|:-------------------|:------------------------------------|---------:|----------:|-------:|-----------:|-----------:|----------:|
| physics_calibrated | temporal (seen tyres, future usage) |   0.0131 |    0.0206 | 0.8039 |     0.0099 |    26.9257 |    0.0033 |
| linear_regression  | temporal (seen tyres, future usage) |   0.0124 |    0.0188 | 0.8373 |     0.0095 |    26.2887 |    0.0000 |
| lightgbm           | temporal (seen tyres, future usage) |   0.0065 |    0.0115 | 0.9386 |     0.0040 |    10.9858 |    0.0001 |
| hybrid_lightgbm    | temporal (seen tyres, future usage) |   0.0065 |    0.0104 | 0.9497 |     0.0042 |    11.4167 |    0.0007 |

## 5. Leakage demonstration (why row-level splits are invalid here)
| protocol                       | model           |   tyres_shared_train_test |   mae_mm |   rmse_mm |     r2 |   medae_mm |   mape_pct |   bias_mm |
|:-------------------------------|:----------------|--------------------------:|---------:|----------:|-------:|-----------:|-----------:|----------:|
| random row split (LEAKY)       | lightgbm        |                       479 |   0.0065 |    0.0114 | 0.9445 |     0.0041 |    10.6278 |   -0.0003 |
| random row split (LEAKY)       | hybrid_lightgbm |                       479 |   0.0065 |    0.0109 | 0.9492 |     0.0042 |    10.9142 |   -0.0003 |
| group split by vehicle (valid) | lightgbm        |                         0 |   0.0081 |    0.0141 | 0.9243 |     0.0052 |    14.7389 |    0.0010 |
| group split by vehicle (valid) | hybrid_lightgbm |                         0 |   0.0078 |    0.0131 | 0.9343 |     0.0050 |    14.1778 |    0.0006 |

## 6. Clipping trade-off of the hybrid (physical constraint wear >= 0)
- `hybrid_lightgbm`: negative raw predictions 0.00%; RMSE unclipped 0.01309 mm vs clipped 0.01309 mm; physics scale 1.111
- `hybrid_xgboost`: negative raw predictions 0.00%; RMSE unclipped 0.01324 mm vs clipped 0.01324 mm; physics scale 1.111

## 7. Sensitivity - physical-expectation checks
| variable               | model              | expectation                                                              | pass   |   violating_step_fraction |   relative_range_pct |
|:-----------------------|:-------------------|:-------------------------------------------------------------------------|:-------|--------------------------:|---------------------:|
| ambient_temperature_c  | hybrid_lightgbm    | hotter -> softer, faster wear                                            | True   |                     0.000 |              100.454 |
| ambient_temperature_c  | lightgbm           | hotter -> softer, faster wear                                            | True   |                     0.000 |              102.960 |
| ambient_temperature_c  | physics_calibrated | hotter -> softer, faster wear                                            | True   |                     0.000 |               60.769 |
| inflation_pressure_kpa | hybrid_lightgbm    | under-inflation increases wear (U-shape around the recommended pressure) | True   |                     0.143 |               12.723 |
| inflation_pressure_kpa | lightgbm           | under-inflation increases wear (U-shape around the recommended pressure) | True   |                     0.286 |               13.053 |
| inflation_pressure_kpa | physics_calibrated | under-inflation increases wear (U-shape around the recommended pressure) | True   |                     0.143 |               10.410 |
| normal_load_n          | hybrid_lightgbm    | higher load -> more wear                                                 | True   |                     0.000 |               57.809 |
| normal_load_n          | lightgbm           | higher load -> more wear                                                 | True   |                     0.000 |               75.613 |
| normal_load_n          | physics_calibrated | higher load -> more wear                                                 | True   |                     0.000 |               33.336 |
| road_roughness_index   | hybrid_lightgbm    | rougher road -> more abrasion                                            | True   |                     0.000 |               67.224 |
| road_roughness_index   | lightgbm           | rougher road -> more abrasion                                            | True   |                     0.000 |               83.174 |
| road_roughness_index   | physics_calibrated | rougher road -> more abrasion                                            | True   |                     0.000 |               32.203 |
| slip_ratio             | hybrid_lightgbm    | more slip -> more sliding -> more wear                                   | True   |                     0.000 |              656.988 |
| slip_ratio             | lightgbm           | more slip -> more sliding -> more wear                                   | True   |                     0.000 |              691.488 |
| slip_ratio             | physics_calibrated | more slip -> more sliding -> more wear                                   | True   |                     0.000 |              382.641 |
| speed_kmh              | hybrid_lightgbm    | higher speed -> more wear                                                | True   |                     0.000 |              169.588 |
| speed_kmh              | lightgbm           | higher speed -> more wear                                                | True   |                     0.000 |              153.959 |
| speed_kmh              | physics_calibrated | higher speed -> more wear                                                | True   |                     0.000 |              107.785 |

## 8. Scenario comparison (closed-loop simulation)
| scenario                 | model              |   remaining_life_km | threshold_reached   | extrapolated   |   final_tread_depth_mm |   total_wear_mm |   mean_wear_rate_mm_per_1000km |   n_warnings |
|:-------------------------|:-------------------|--------------------:|:--------------------|:---------------|-----------------------:|----------------:|-------------------------------:|-------------:|
| Normal driving           | physics_calibrated |           33498.000 | True                | False          |                  1.600 |           6.400 |                          0.191 |            0 |
| Aggressive driving       | physics_calibrated |           17076.000 | True                | False          |                  1.535 |           6.465 |                          0.375 |            0 |
| High temperature (38 °C) | physics_calibrated |           26272.000 | True                | False          |                  1.545 |           6.455 |                          0.244 |            1 |
| Under-inflated (-25 %)   | physics_calibrated |           28953.000 | True                | False          |                  1.590 |           6.410 |                          0.221 |            1 |
| Heavy load (+35 %)       | physics_calibrated |           29622.000 | True                | False          |                  1.572 |           6.428 |                          0.216 |            0 |
| Compound: eco            | physics_calibrated |           38857.000 | True                | False          |                  1.576 |           6.424 |                          0.165 |            0 |
| Compound: sport          | physics_calibrated |           28138.000 | True                | False          |                  1.575 |           6.425 |                          0.228 |            0 |
| Normal driving           | hybrid_lightgbm    |           39385.000 | True                | False          |                  1.582 |           6.418 |                          0.163 |            0 |
| Aggressive driving       | hybrid_lightgbm    |           15122.000 | True                | False          |                  1.548 |           6.452 |                          0.423 |            0 |
| High temperature (38 °C) | hybrid_lightgbm    |           24918.000 | True                | False          |                  1.580 |           6.420 |                          0.257 |            1 |
| Under-inflated (-25 %)   | hybrid_lightgbm    |           32032.000 | True                | False          |                  1.558 |           6.442 |                          0.200 |            1 |
| Heavy load (+35 %)       | hybrid_lightgbm    |           30854.000 | True                | False          |                  1.571 |           6.429 |                          0.207 |            0 |
| Compound: eco            | hybrid_lightgbm    |           45811.000 | True                | False          |                  1.575 |           6.425 |                          0.140 |            0 |
| Compound: sport          | hybrid_lightgbm    |           32362.000 | True                | False          |                  1.574 |           6.426 |                          0.198 |            0 |

## 9. Robustness
- **clean**: physics_calibrated: RMSE 0.02467 mm, R² 0.767; lightgbm: RMSE 0.01405 mm, R² 0.924; hybrid_lightgbm: RMSE 0.01309 mm, R² 0.934
- **noisy_inputs (load/pressure/speed 5%, slip 10%, tyre temp +-3C)**: physics_calibrated: RMSE 0.02528 mm, R² 0.755; lightgbm: RMSE 0.01780 mm, R² 0.878; hybrid_lightgbm: RMSE 0.01719 mm, R² 0.887
- **missing_optional_features (humidity, camber, roughness, recommended pressure)**: physics_calibrated: RMSE 0.02617 mm, R² 0.737; lightgbm: RMSE 0.01769 mm, R² 0.880; hybrid_lightgbm: RMSE 0.01715 mm, R² 0.887
- **extreme_but_valid_subset (top-5% slip or load)**: physics_calibrated: RMSE 0.05902 mm, R² 0.619; lightgbm: RMSE 0.03128 mm, R² 0.893; hybrid_lightgbm: RMSE 0.02755 mm, R² 0.917
- **out_of_distribution**: 9 domain warnings, flagged row fraction 100.00%, finite & non-negative: {'physics_calibrated': True, 'lightgbm': True, 'hybrid_lightgbm': True}

## 10. Figures
- `reports/figures/actual_vs_predicted.png`
- `reports/figures/error_by_slip.png`
- `reports/figures/feature_importance_hybrid.png`
- `reports/figures/feature_importance_lightgbm.png`
- `reports/figures/feature_importance_random_forest.png`
- `reports/figures/feature_importance_xgboost.png`
- `reports/figures/model_comparison.png`
- `reports/figures/optuna_history.png`
- `reports/figures/residuals.png`
- `reports/figures/scenario_comparison.png`
- `reports/figures/sensitivity_oat.png`
- `reports/figures/shap_summary_residual.png`
- `reports/figures/wear_progression.png`