# Tyre Lifetime Prediction — Hybrid Physics-Informed Machine Learning

**Tyre wear prediction, lifetime simulation and simulation optimisation** · 🇫🇷 [Version française](README_FR.md)

> ⚠️ **Independent engineering prototype.** This is **not** Michelin software, it was **not** trained on Michelin data and it is **not** an official Michelin product. **All data are simulated.** Physical constants are *assumed / demonstration values*, not validated material data. Reported metrics measure how well each *method* recovers a known simulated process — not real-world accuracy.

---

## 1. Engineering summary

A reproducible, modular pipeline that compares three ways of predicting tyre tread wear and remaining life:

| | Approach | In this repo |
|---|---|---|
| **A** | Physics-only | Archard-type wear law with configurable effective parameters (+ optional 1-scalar calibration) |
| **B** | ML-only | DummyRegressor, Linear Regression, Random Forest, XGBoost, LightGBM |
| **C** | **Hybrid residual** | `wear = physics + ML(features, physics)` — a genuine independent model |

Everything runs on a laptop (1 CPU core / 4 GB RAM were enough for the full 50 000-row run), without credentials or paid services.

## 2. Problem statement & motivation
Tyre lifetime depends on load, pressure, temperature, speed, slip, road and compound. Pure physics is interpretable but simplified; pure ML is flexible but may break physical expectations and extrapolate badly. The scientific question: **does residual learning on top of physics improve accuracy *and* physical consistency?**

## 3. Objectives
Estimate wear increment, cumulative wear, remaining tread depth and remaining life (km); compare A/B/C on a leakage-free split; tune with Optuna (validation only); simulate lifetimes under driving scenarios; analyse sensitivity, uncertainty and robustness; expose everything in a Streamlit dashboard.

## 4. Architecture

```mermaid
flowchart LR
  CFG[config/*.yaml] --> GEN[Synthetic generator<br/>longitudinal + noise]
  GEN --> VAL[Validation & quality report]
  EXT[Optional external CSV<br/>column mapping] -.-> VAL
  VAL --> SPLIT[Group split by vehicle<br/>unseen tyres]
  PHYS[Physics engine<br/>Archard] --> FE[Feature engineering]
  SPLIT --> FE --> ML[ML baselines]
  FE --> HYB[Hybrid residual model]
  PHYS --> HYB
  OPT[Optuna - validation only] --> ML
  OPT --> HYB
  ML --> EVAL[Evaluation: metrics, tyre-level, CV,<br/>temporal, robustness]
  HYB --> EVAL
  HYB --> SIM[Lifetime simulator<br/>closed loop]
  PHYS --> SIM
  SIM --> SENS[Sensitivity / scenarios / uncertainty]
  EVAL --> APP[Streamlit dashboard]
  SENS --> APP
```

## 5. Physics model (Archard approximation)
In SI units (`src/physics/archard.py`, parameters in `config/physics_parameters.yaml`):

$$V=\frac{k_{\mathrm{eff}}\,F\,s}{H},\qquad A=A_{\mathrm{ref}}\Big(\tfrac{F}{F_{\mathrm{ref}}}\Big)^{\gamma}\Big(\tfrac{p_{\mathrm{ref}}}{p}\Big)^{\delta},\qquad \Delta h=\frac{V}{A},\qquad s=d\,(\mu_s+\sigma)$$

`k_eff = k₀·f_T·f_v·f_r·f_p` bundles temperature, speed, road-roughness and under-inflation factors. `F` load [N], `s` sliding distance [m], `H` effective hardness [Pa], `A` contact area [m²], `σ` slip ratio. Constraints enforced and unit-tested: wear ≥ 0, tread depth ∈ [0, previous depth], monotone cumulative wear, numerically stable. **This is not a full tribology model** (no abrasion/fatigue/ageing mechanics); every constant is flagged as assumed.

## 6. ML baselines & residual hybrid
* Baselines share one pipeline: median imputation → (scaling for linear) → one-hot categoricals → estimator. Targets are fitted in µm internally for conditioning; outputs are mm.
* **Hybrid**: (1) scalar `s = Σy/Σŷ_phys` fitted on *training* data; (2) physics prediction from inputs only; (3) learner trained on `observed − s·physics` with the physics prediction as an extra feature; (4) `prediction = max(0, physics + residual)`. Two residual learners (LightGBM, XGBoost); the **primary** one is selected on *validation* RMSE.

## 7. Dataset (synthetic) — disclaimer
`python scripts/generate_data.py` creates **50 000 rows, 479 tyres, 240 vehicles** (seed 42): longitudinal trajectories (200–500 km per record) with seasonal temperature, slow pressure leak/refill, payload variation, measurement noise and a latent per-tyre multiplier. A hidden *ground-truth* process (non-linear slip, exponential temperature effect, camber, tyre-type heat sensitivity, tread-depth and humidity effects, non-linear inflation penalty) is **richer than the physics model**, so the physics has structured model error. `ground_truth_wear_increment_mm` (noise-free) is kept separate from `observed_wear_increment_mm` (the noisy target). Full documentation: `data/metadata/SYNTHETIC_DATASET_METADATA.md`. **Never describe it as real or Michelin data.**

An optional external dataset can be ingested through `config/external_mapping.example.yaml` + `src/data/external.py` (no downloads, no credentials, explicit column mapping, clear errors). If none is provided the project uses the built-in data. No external dataset was used for the reported results.

## 8. Feature engineering & leakage prevention
Derived features: contact area, sliding distance, estimated contact pressure, load per contact area, normalised load, pressure deviation, thermal-stress indicator, speed factor, slip severity, usage ratio, worn depth, a heuristic operating-severity index (weights documented, *not* a validated index), and — for the hybrid only — the physics prediction.
* State is the **start-of-step** state (mileage, gauge-read tread depth). Cumulative wear, remaining depth, remaining life and observed/true wear are **forbidden** features (`config: features.forbidden`, enforced by `assert_no_forbidden`, unit-tested including a test proving the feature matrix is independent of those columns).
* **Group split by `vehicle_id`** (each vehicle owns its tyres ⇒ no tyre *and* no vehicle crosses splits): 70/15/15 % → 336/72/71 tyres. A temporal protocol (train on first 70 % of each tyre, test on the last 15 %) is also provided. Interpolation (seen tyres) ≠ generalisation (unseen tyres); a demonstration is in the report (§11).
* Optuna uses train→validation only; the test split is never touched.

## 9. Hyper-parameter optimisation
`python scripts/optimize.py` (Optuna TPE, seed 42, objective = validation RMSE in mm): 20 trials for XGBoost, LightGBM and both hybrids, 6 for Random Forest; best parameters, histories and parameter importance in `artifacts/optuna/`. Honest note: tuning *lowered validation* RMSE but the tuned LightGBM scored slightly **worse** on the test split than its defaults (0.0141 vs 0.0134 mm in an untuned run) — a mild validation over-fit with 72 validation tyres.

## 10. Lifetime simulation & sensitivity
`src/simulation/engine.py` runs an iterative closed loop (conditions → physics → ML residual → hybrid wear → update tread depth → constraint checks → store) until the horizon or a **configurable** replacement threshold (default 1.6 mm — *not* universally valid across countries/regulations/tyre types). Scenarios: normal, aggressive, high temperature, under-inflated, heavy load, compounds; out-of-domain inputs raise warnings; remaining life beyond the horizon is flagged as extrapolated. One-variable-at-a-time sensitivity sweeps six variables over the training domain and checks them against physical expectations.

## 11. Results (actual execution; held-out test = 71 unseen tyres / 7 753 records; simulated data)

| Model | MAE [mm] | RMSE [mm] | R² |
|---|---:|---:|---:|
| Dummy (mean) | 0.0345 | 0.0512 | −0.007 |
| Physics, raw parameters | 0.0130 | 0.0272 | 0.717 |
| Physics, calibrated (1 scalar) | 0.0133 | 0.0247 | 0.767 |
| Linear regression | 0.0129 | 0.0213 | 0.826 |
| Random forest | 0.0090 | 0.0148 | 0.916 |
| XGBoost | 0.0081 | 0.0136 | 0.929 |
| LightGBM | 0.0081 | 0.0141 | 0.924 |
| **Hybrid (physics + LightGBM residual)** | **0.0078** | **0.0131** | **0.934** |
| Hybrid (physics + XGBoost residual) | 0.0079 | 0.0132 | 0.933 |

Noise floor (simulated truth vs noisy target): RMSE 0.0066 mm. **Reading the table honestly:** the hybrid has the lowest error, but its margin over the best ML-only model is small (≈4 % vs XGBoost, ≈7 % vs LightGBM on test; ≈8 % in 5-fold group CV: 0.01265 ± 0.0012 vs 0.01375 ± 0.0018 mm) and with 71 test tyres it should not be over-interpreted. The clear gains are over physics-only and linear baselines.

* **Tyre level** (accumulating per-step predictions on unseen tyres): median absolute error of predicted total life — hybrid-LightGBM 7.3 %, LightGBM 7.0 %, XGBoost 7.5 %, calibrated physics 15.6 %; mean error 8.9 % / 9.2 % / 8.8 % / 18.0 %.
* **Temporal protocol** (RMSE): physics-cal. 0.0206, linear 0.0188, LightGBM 0.0115, hybrid 0.0104 mm.
* **Leakage demo**: a random row split reports LightGBM RMSE 0.0114 mm (shares all 479 tyres) vs 0.0141 mm with the valid group split — ≈19 % too optimistic.
* **Clipping** at 0 changed nothing on this data (0 % negative raw hybrid predictions); it remains as a safety constraint.
* **Robustness** (RMSE hybrid / LightGBM / physics): noisy inputs 0.0172 / 0.0178 / 0.0253; missing optional features 0.0172 / 0.0177 / 0.0262; extreme-severity subset 0.0276 / 0.0313 / 0.0590. Out-of-distribution inputs trigger domain warnings (9, all rows flagged) and predictions stay finite and non-negative.
* **Sensitivity**: all 18 directional checks pass (load, speed, slip, roughness, temperature ↑ ⇒ wear ↑; under-inflation ⇒ more wear). Finding: the pressure sweep is not perfectly monotone below nominal for any model (14–29 % of steps), see the report.
* **Uncertainty**: residual-based 90 % interval reached 88.5 % test coverage (mean width 0.033 mm); the 10-model bootstrap spread captures only epistemic variability (27 % coverage of noisy observations) — it is **not** a confidence bound.
* **Simulated lives** (hybrid, 8 mm new tyre, 4 000 N, 230 kPa, 80 km/h, 15 °C): normal ≈ 39 400 km, aggressive ≈ 15 100, 38 °C ≈ 24 900, −25 % pressure ≈ 32 000, +35 % load ≈ 30 900, eco ≈ 45 800, sport ≈ 32 400 km — *simulated, not real-world predictions*.

Full auto-generated tables: [`reports/EVALUATION_REPORT.md`](reports/EVALUATION_REPORT.md); raw files in `reports/metrics/`.

## 12. Dashboard (6 pages)
Overview · Data Explorer · Model Comparison · Tyre Lifetime Simulator · Sensitivity Analysis · Technical Documentation. It launches without trained models and then shows training instructions instead of numbers. All pages were executed headlessly with `streamlit.testing.AppTest` (no exceptions).

**Screenshots:** the build sandbox had no browser, so *no dashboard screenshots are included* (none were fabricated). Real generated figures are in `reports/figures/` (`actual_vs_predicted.png`, `model_comparison.png`, `wear_progression.png`, `sensitivity_oat.png`, `scenario_comparison.png`, `shap_summary_residual.png`, …). To capture the app: run it and take screenshots, saving them to `docs/screenshots/`.

## 13. Repository structure
```
app/ (Home.py, pages/, components/)   config/ (config.yaml, physics_parameters.yaml, external_mapping.example.yaml)
data/ (synthetic/, metadata/, raw/, processed/)   src/ (data, features, physics, models, simulation, evaluation, optimization, utils)
scripts/ (generate_data, optimize, train, evaluate, run_simulation)   tests/   notebooks/   artifacts/ (models, optuna)
reports/ (figures, metrics, EVALUATION_REPORT.md)   docs/ (METHODOLOGY.md, interview/)   Dockerfile  docker-compose.yml  Makefile
```

## 14. Installation
**Windows:** `setup_windows.bat` (or `setup_windows.bat fast`), then `.venv\Scripts\activate` and `streamlit run app\Home.py`.
**Linux/macOS:** `./setup.sh` (or `./setup.sh fast`) then `source .venv/bin/activate`.
**Manual:** `python -m venv .venv && pip install -r requirements.txt` (Python ≥ 3.10; developed on 3.12; Dockerfile uses 3.11).

## 15. Commands
```bash
python scripts/generate_data.py            # synthetic dataset + metadata + quality report (≈ 3 s)
python scripts/optimize.py                 # optional Optuna tuning, train→validation only (≈ 7 min total, run per model with --models)
python scripts/train.py                    # fits all models, saves artefacts + metrics (≈ 100 s)
python scripts/evaluate.py --sections all  # figures, tyre-level, CV, temporal, leakage, robustness, sensitivity, scenarios, SHAP
python scripts/run_simulation.py --compare # scenario comparison;  --style aggressive --ambient 30 --pressure 190 --uncertainty
streamlit run app/Home.py                  # dashboard
python -m pytest -q                        # 68 tests
```
Fast dev mode: add `--mode fast` (12 000 rows, smaller models). Resources (measured, full mode): ≈ 1 CPU-core, ≈ 0.5 GB peak RAM (measured for training); generation 3 s, training 100 s, evaluation ≈ 40 s (+ ≈ 2 min CV).

## 16. Example use cases
Compare lifetimes of driving styles; quantify the effect of under-inflation; check whether a hybrid respects physical trends; study unseen-tyre generalisation vs interpolation; use the code as a template to plug in real wear data via the external-mapping pathway.

## 17. Technical assumptions
Effective (not measured) Archard coefficient and hardness; power-law contact patch; linear temperature factor; micro-slip floor; simplified thermal estimator; wear measured per record (200–500 km); a single replacement threshold; independent records given the state.

## 18. Limitations
Simulated data (the generator is in the same family as the physics → optimistic); no validated material constants; no wet/aquaplaning, ageing, rotation, alignment dynamics or temperature history; unobservable per-tyre variability bounds accuracy (≈ 7 % median life error here); small test set (71 tyres); simulated lives depend on the step size (≈ 3–8 % shorter lives with 500 km vs 250 km steps because the model is evaluated at the step start state) — use ≤ 250 km steps for reporting; remaining kilometres are not validated real-world predictions; bootstrap intervals are not guaranteed bounds. Real use needs real wear data, calibration and expert validation.

## 19. Future improvements
Real fleet / test-bench data and compound calibration; physics-constrained learners (monotone constraints, differentiable physics); hierarchical per-tyre latent effects; conformal intervals on lifetime; quantile models; Bayesian calibration of Archard parameters; richer thermal/wet modelling.

## 20. Reproducibility & testing
Seed 42 everywhere (data, splits, Optuna, models); config snapshot in `artifacts/config_used.yaml`; versions in `artifacts/training_metadata.json`. `python -m pytest -q` → **68 passed** (data generation/validation/splits, physics constraints & units, features/leakage, all models, hybrid residual logic, serialization, simulation & threshold logic, sensitivity, config, scripts, dashboard imports).

## 21. Technologies
Python, NumPy, pandas, scikit-learn, XGBoost, LightGBM, Optuna, SHAP, Streamlit, Plotly, Matplotlib, PyYAML, pytest, Docker.

> **Note on shipped artefacts:** the 42 MB `random_forest.joblib` is excluded from the ZIP to keep it small; `python scripts/train.py` recreates it (≈ 70 s). The dashboard and all other scripts work without it. Optuna-tuned parameters (`artifacts/optuna/best_params.json`) are included, so retraining reproduces the reported numbers.

## 22. License & data provenance
MIT (see `LICENSE`). Data: 100 % synthetic, generated locally. No Michelin data, code or confidential information was used. Interview material (French): `docs/interview/`.
