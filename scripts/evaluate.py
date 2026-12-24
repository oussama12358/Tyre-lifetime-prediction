#!/usr/bin/env python
"""Evaluate trained models on the held-out test split and produce figures + reports from ACTUAL results.

Sections (default: core): core | cv | temporal | leakage | robustness | sensitivity | scenarios | shap
Usage: python scripts/evaluate.py [--sections core robustness sensitivity scenarios shap cv temporal leakage]
"""
from __future__ import annotations

import argparse
import json

from _common import ROOT, load_dataset, make_splits  # bootstraps sys.path

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data.splitting import random_row_split, temporal_split  # noqa: E402
from src.evaluation import plots  # noqa: E402
from src.evaluation.metrics import regression_metrics  # noqa: E402
from src.evaluation.trajectory import summarize_tyre_level, tyre_level_evaluation  # noqa: E402
from src.models.registry import build_model, load_model, models_dir  # noqa: E402
from src.simulation.engine import Scenario, compare_scenarios, results_table, standard_scenarios  # noqa: E402
from src.simulation.sensitivity import check_expectations, oat_sweep, plot_sweep  # noqa: E402
from src.utils.config import artifacts_dir, load_config, load_physics_parameters, reports_dir  # noqa: E402
from src.utils.io import load_json, save_json  # noqa: E402
from src.utils.logging_utils import get_logger, setup_logging  # noqa: E402

log = get_logger("evaluate")
ALL_SECTIONS = ["core", "cv", "temporal", "leakage", "robustness", "sensitivity", "scenarios", "shap"]


def _load(cfg, names):
    d = models_dir(cfg)
    out = {}
    for n in names:
        try:
            out[n] = load_model(d / f"{n}.joblib")
        except FileNotFoundError:
            log.warning("Model %s not found - skipped (run scripts/train.py)", n)
    return out


def section_core(cfg, test, y, M, fig, met, primary):
    preds = {n: m.predict(test) for n, m in M.items()}
    rows = [{"model": n, **regression_metrics(test[y], p)} for n, p in preds.items()]
    tm = pd.DataFrame(rows)
    tm.to_csv(met / "test_metrics.csv", index=False)
    show = [n for n in ["physics_calibrated", "linear_regression", "random_forest", "xgboost", "lightgbm", primary] if n in preds]
    obs = test[y].to_numpy()
    plots.actual_vs_predicted(obs, {n: preds[n] for n in show}, fig / "actual_vs_predicted.png")
    plots.residual_plots(obs, {n: preds[n] for n in show}, fig / "residuals.png")
    plots.model_comparison(tm[tm.model != "dummy"], fig / "model_comparison.png")
    plots.error_by_bins(test, {n: preds[n] for n in show if n != "linear_regression"}, y, fig / "error_by_slip.png", "slip_ratio")
    plots.wear_progression(test, {n: preds[n] for n in ["physics_calibrated", "lightgbm", primary] if n in preds}, fig / "wear_progression.png")
    for n in ("lightgbm", "random_forest", "xgboost"):
        if n in M and M[n].feature_importance() is not None:
            plots.feature_importance_plot(M[n].feature_importance(), f"Feature importance - {n}", fig / f"feature_importance_{n}.png")
    if primary in M:
        imp = M[primary].feature_importance
        plots.feature_importance_plot(imp, f"Residual-model feature importance - {primary}", fig / "feature_importance_hybrid.png")
        imp.to_csv(met / "feature_importance_hybrid.csv", index=False)
    # tyre-level
    thr = cfg["simulation"]["replacement_threshold_mm"]
    use = {n: preds[n] for n in ["physics_raw", "physics_calibrated", "linear_regression", "random_forest", "xgboost", "lightgbm", "hybrid_lightgbm", "hybrid_xgboost"] if n in preds}
    tl = tyre_level_evaluation(test, use, thr)
    tl.to_csv(met / "tyre_level_evaluation.csv", index=False)
    summarize_tyre_level(tl).to_csv(met / "tyre_level_summary.csv", index=False)
    # error distribution by tyre type / compound for primary
    if primary in preds:
        e = (pd.Series(preds[primary] - obs, index=test.index)).abs()
        by = pd.concat([e.groupby(test["tyre_compound"]).mean().rename("mae_mm").to_frame().assign(group="compound"),
                        e.groupby(test["tyre_type"]).mean().rename("mae_mm").to_frame().assign(group="tyre_type")])
        by.to_csv(met / "error_by_group.csv")
    log.info("core: figures + metrics written")


def section_cv(cfg, trainval, y, phys, met):
    from sklearn.model_selection import GroupKFold
    n = cfg["cross_validation"]["n_splits"]
    gkf = GroupKFold(n_splits=n)
    names = ["physics_calibrated", "linear_regression", "random_forest", "xgboost", "lightgbm", "hybrid_lightgbm", "hybrid_xgboost"]
    rows = []
    for k, (tr, te) in enumerate(gkf.split(trainval, groups=trainval[cfg["splits"]["group_column"]])):
        a, b = trainval.iloc[tr], trainval.iloc[te]
        for nm in names:
            params = {"n_estimators": cfg["cross_validation"]["rf_n_estimators"], "max_depth": 14, "min_samples_leaf": 5, "max_features": 0.5} if nm == "random_forest" else None
            m = build_model(nm, cfg, phys, params=params).fit(a, a[y])
            rows.append({"fold": k, "model": nm, **regression_metrics(b[y], m.predict(b))})
        log.info("CV fold %d/%d done", k + 1, n)
    df = pd.DataFrame(rows)
    df.to_csv(met / "cv_folds.csv", index=False)
    agg = df.groupby("model").agg(rmse_mean=("rmse_mm", "mean"), rmse_std=("rmse_mm", "std"), mae_mean=("mae_mm", "mean"),
                                  r2_mean=("r2", "mean"), r2_std=("r2", "std")).reset_index()
    agg.to_csv(met / "cv_summary.csv", index=False)
    log.info("cv:\n%s", agg.to_string(index=False))


def section_temporal(cfg, df, y, phys, met):
    t = cfg["splits"]["temporal"]
    tr, va, te = temporal_split(df, t["train_fraction"], t["val_fraction"])
    rows = []
    for nm in ["physics_calibrated", "linear_regression", "lightgbm", "hybrid_lightgbm"]:
        m = build_model(nm, cfg, phys).fit(tr, tr[y])
        rows.append({"model": nm, "protocol": "temporal (seen tyres, future usage)", **regression_metrics(te[y], m.predict(te))})
    pd.DataFrame(rows).to_csv(met / "temporal_metrics.csv", index=False)
    log.info("temporal done")


def section_leakage(cfg, df, y, phys, met):
    s = cfg["splits"]
    rows = []
    for label, fn in (("random row split (LEAKY)", lambda: random_row_split(df, s["val_size"], s["test_size"], cfg["project"]["seed"])),
                      ("group split by vehicle (valid)", lambda: make_splits(df, cfg))):
        tr, va, te = fn()
        for nm in ("lightgbm", "hybrid_lightgbm"):
            m = build_model(nm, cfg, phys).fit(tr, tr[y])
            rows.append({"protocol": label, "model": nm, "tyres_shared_train_test": len(set(tr.tyre_id) & set(te.tyre_id)),
                         **regression_metrics(te[y], m.predict(te))})
    pd.DataFrame(rows).to_csv(met / "leakage_demo.csv", index=False)
    log.info("leakage demo:\n%s", pd.DataFrame(rows)[["protocol", "model", "tyres_shared_train_test", "rmse_mm", "r2"]].to_string(index=False))


def section_robustness(cfg, test, y, M, domain, met, primary):
    rng = np.random.default_rng(0)
    names = [n for n in ("physics_calibrated", "lightgbm", primary) if n in M]
    out = {}
    def run(label, df):
        out[label] = {n: regression_metrics(test[y], M[n].predict(df)) for n in names} if len(df) == len(test) else None
    run("clean", test)
    noisy = test.copy()
    for c, rel in (("normal_load_n", 0.05), ("inflation_pressure_kpa", 0.05), ("speed_kmh", 0.05), ("slip_ratio", 0.10)):
        noisy[c] = noisy[c] * (1 + rng.normal(0, rel, len(noisy)))
    noisy["tyre_temperature_c"] += rng.normal(0, 3.0, len(noisy))
    noisy["slip_ratio"] = noisy["slip_ratio"].clip(lower=0)
    run("noisy_inputs (load/pressure/speed 5%, slip 10%, tyre temp +-3C)", noisy)
    miss = test.copy()
    for c in ("humidity_percent", "camber_angle_deg", "road_roughness_index", "recommended_pressure_kpa"):
        miss[c] = np.nan
    run("missing_optional_features (humidity, camber, roughness, recommended pressure)", miss)
    # extreme but valid: top 5% severity rows
    thr_q = test["slip_ratio"].quantile(0.95)
    ext = test[(test["slip_ratio"] >= thr_q) | (test["normal_load_n"] >= test["normal_load_n"].quantile(0.95))]
    out["extreme_but_valid_subset (top-5% slip or load)"] = {n: regression_metrics(ext[y], M[n].predict(ext)) for n in names}
    # OOD: push inputs out of the training domain
    ood = test.copy()
    ood["normal_load_n"] *= 1.8
    ood["inflation_pressure_kpa"] *= 0.55
    ood["speed_kmh"] = ood["speed_kmh"] * 1.5 + 30
    w = domain.warnings(ood)
    preds = {n: M[n].predict(ood) for n in names}
    out["out_of_distribution"] = {"domain_warnings": w, "flagged_row_fraction": float(domain.row_flags(ood).mean()),
                                  "predictions_finite_nonnegative": {n: bool(np.isfinite(p).all() and (p >= 0).all()) for n, p in preds.items()},
                                  "mean_pred_rate_mm_per_1000km": {n: float(np.mean(p / ood["distance_increment_km"] * 1000)) for n, p in preds.items()},
                                  "mean_clean_rate_mm_per_1000km": float(np.mean(M[primary].predict(test) / test["distance_increment_km"] * 1000))}
    save_json(out, met / "robustness.json")
    log.info("robustness done (OOD warnings: %d)", len(w))


def section_sensitivity(cfg, phys, M, domain, fig, met, primary):
    use = {n: M[n] for n in ("physics_calibrated", "lightgbm", primary) if n in M}
    sw = oat_sweep(use, domain, 15, cfg, phys)
    sw.to_csv(met / "sensitivity_sweep.csv", index=False)
    chk = check_expectations(sw)
    chk.to_csv(met / "sensitivity_expectation_checks.csv", index=False)
    plot_sweep(sw, fig / "sensitivity_oat.png")
    log.info("sensitivity: %d/%d expectation checks passed", int(chk["pass"].sum()), len(chk))


def section_scenarios(cfg, phys, M, domain, fig, met, primary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    base = Scenario(distance_km=90000.0, step_km=250.0)
    tabs, curves = [], {}
    for n in ("physics_calibrated", primary):
        if n not in M:
            continue
        res = compare_scenarios(standard_scenarios(base), M[n], cfg, phys, domain)
        tabs.append(results_table(res))
        if n == primary:
            curves = res
    pd.concat(tabs).to_csv(met / "scenario_comparison.csv", index=False)
    fig_, ax = plt.subplots(figsize=(8, 4.6))
    for name, r in curves.items():
        ax.plot(r.trajectory["mileage_km"] - base.initial_mileage_km, r.trajectory["tread_depth_mm"], label=f"{name} ({r.remaining_life_km:,.0f} km)")
    ax.axhline(base.replacement_threshold_mm, color="r", ls=":", lw=1)
    ax.set(xlabel="distance [km]", ylabel="tread depth [mm]", title=f"Simulated tread depth - {primary} (simulated data/assumptions)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig_.tight_layout()
    fig_.savefig(fig / "scenario_comparison.png", dpi=110)
    plt.close(fig_)
    log.info("scenarios done")


def section_shap(cfg, test, M, fig, met, primary):
    try:
        import shap
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("shap not installed - skipped")
        return
    m = M[primary].residual_model
    sample = test.sample(n=min(1500, len(test)), random_state=0)
    X = m.transform(sample)
    ex = shap.TreeExplainer(m.estimator_)
    sv = ex.shap_values(X)
    names = m.feature_names_
    pd.DataFrame({"feature": names, "mean_abs_shap_um": np.abs(sv).mean(0)}).sort_values("mean_abs_shap_um", ascending=False).to_csv(met / "shap_importance_residual.csv", index=False)
    shap.summary_plot(sv, X, feature_names=names, show=False, max_display=15)
    plt.title("SHAP - residual (ML correction) model, units: um of wear")
    plt.tight_layout()
    plt.savefig(fig / "shap_summary_residual.png", dpi=110, bbox_inches="tight")
    plt.close()
    np.savez_compressed(artifacts_dir(cfg) / "shap_sample.npz", values=sv, X=X, names=np.array(names))
    log.info("shap done")


def build_report(cfg, met, fig):
    def md(name, **kw):
        p = met / name
        return pd.read_csv(p).to_markdown(index=False, floatfmt=kw.get("fmt", ".4f")) if p.exists() else "_not generated (run the corresponding section)_"
    meta = load_json(artifacts_dir(cfg) / "training_metadata.json") if (artifacts_dir(cfg) / "training_metadata.json").exists() else {}
    nf = load_json(met / "noise_floor.json")["noise_floor_test"] if (met / "noise_floor.json").exists() else {}
    clip = load_json(met / "clipping_analysis.json") if (met / "clipping_analysis.json").exists() else {}
    rob = load_json(met / "robustness.json") if (met / "robustness.json").exists() else {}
    lines = ["# Evaluation report (auto-generated from actual execution)", "",
             "> Independent prototype on SIMULATED data. Metrics measure how well each *method* recovers a known simulated process; "
             "they are NOT evidence of real-world accuracy and NOT Michelin results.", "",
             f"- Mode: `{meta.get('mode')}` - seed `{meta.get('seed')}` - rows: {meta.get('n_rows')}",
             f"- Split ({meta.get('split', {}).get('group_column')}): {meta.get('split')}",
             f"- Primary hybrid (best validation RMSE): `{meta.get('primary_hybrid')}`", "",
             "## 1. Test metrics (held-out unseen vehicles/tyres; units: mm of wear per record)", md("test_metrics.csv"), "",
             f"Noise floor (simulated ground truth vs noisy observed target): `{json.dumps({k: round(v, 5) for k, v in nf.items()})}`", "",
             "## 2. Tyre-level (trajectory) evaluation - cumulative wear and total life from accumulated per-step predictions",
             md("tyre_level_summary.csv", fmt=".3f"), "",
             "## 3. Group-aware cross-validation (train+validation tyres)", md("cv_summary.csv"), "",
             "## 4. Temporal evaluation (seen tyres, future usage)", md("temporal_metrics.csv"), "",
             "## 5. Leakage demonstration (why row-level splits are invalid here)", md("leakage_demo.csv"), "",
             "## 6. Clipping trade-off of the hybrid (physical constraint wear >= 0)"]
    for k, v in clip.items():
        lines.append(f"- `{k}`: negative raw predictions {v['fraction_negative_raw_predictions']:.2%}; RMSE unclipped "
                     f"{v['unclipped']['rmse_mm']:.5f} mm vs clipped {v['clipped']['rmse_mm']:.5f} mm; physics scale {v['physics_scale']:.3f}")
    lines += ["", "## 7. Sensitivity - physical-expectation checks", md("sensitivity_expectation_checks.csv", fmt=".3f"), "",
              "## 8. Scenario comparison (closed-loop simulation)", md("scenario_comparison.csv", fmt=".3f"), "",
              "## 9. Robustness"]
    for k, v in rob.items():
        if k == "out_of_distribution":
            lines.append(f"- **{k}**: {len(v['domain_warnings'])} domain warnings, flagged row fraction {v['flagged_row_fraction']:.2%}, "
                         f"finite & non-negative: {v['predictions_finite_nonnegative']}")
        elif v:
            lines.append(f"- **{k}**: " + "; ".join(f"{n}: RMSE {r['rmse_mm']:.5f} mm, R² {r['r2']:.3f}" for n, r in v.items()))
    lines += ["", "## 10. Figures", *[f"- `reports/figures/{p.name}`" for p in sorted(fig.glob('*.png'))]]
    (reports_dir(cfg) / "EVALUATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sections", nargs="+", default=["core", "robustness", "sensitivity", "scenarios", "shap"], choices=ALL_SECTIONS + ["all"])
    ap.add_argument("--mode", default=None, choices=["full", "fast"])
    ap.add_argument("--data", default=None)
    args = ap.parse_args(argv)
    setup_logging()
    cfg = load_config(mode=args.mode)
    secs = ALL_SECTIONS if "all" in args.sections else args.sections
    phys, y = load_physics_parameters(), cfg["features"]["target"]
    df = load_dataset(cfg, args.data, generate_if_missing=False)
    train, val, test = make_splits(df, cfg)
    meta = load_json(artifacts_dir(cfg) / "training_metadata.json")
    primary = meta["primary_hybrid"]
    M = _load(cfg, ["physics_raw", "physics_calibrated", "dummy", "linear_regression", "random_forest", "xgboost", "lightgbm", "hybrid_lightgbm", "hybrid_xgboost"])
    domain = load_model(models_dir(cfg) / "domain.joblib")
    fig, met = reports_dir(cfg) / "figures", reports_dir(cfg) / "metrics"
    fig.mkdir(parents=True, exist_ok=True)
    met.mkdir(parents=True, exist_ok=True)
    if "core" in secs: section_core(cfg, test, y, M, fig, met, primary)
    if "robustness" in secs: section_robustness(cfg, test, y, M, domain, met, primary)
    if "sensitivity" in secs: section_sensitivity(cfg, phys, M, domain, fig, met, primary)
    if "scenarios" in secs: section_scenarios(cfg, phys, M, domain, fig, met, primary)
    if "shap" in secs: section_shap(cfg, test, M, fig, met, primary)
    if "cv" in secs: section_cv(cfg, pd.concat([train, val]), y, phys, met)
    if "temporal" in secs: section_temporal(cfg, df, y, phys, met)
    if "leakage" in secs: section_leakage(cfg, df, y, phys, met)
    build_report(cfg, met, fig)
    print((reports_dir(cfg) / "EVALUATION_REPORT.md").read_text(encoding="utf-8")[:3500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
