#!/usr/bin/env python
"""Run a tyre lifetime simulation (single scenario or the standard scenario comparison).

Examples:
  python scripts/run_simulation.py --compare
  python scripts/run_simulation.py --style aggressive --ambient 30 --pressure 190 --distance 80000
  python scripts/run_simulation.py --model physics_calibrated --uncertainty
"""
from __future__ import annotations

import argparse

from _common import ROOT  # bootstraps sys.path

import pandas as pd  # noqa: E402

from src.models.registry import list_trained_models, load_model, models_dir  # noqa: E402
from src.simulation.engine import Scenario, compare_scenarios, results_table, simulate, simulate_with_ensemble, standard_scenarios  # noqa: E402
from src.utils.config import load_config, load_physics_parameters, reports_dir  # noqa: E402
from src.utils.logging_utils import setup_logging  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="trained model name (default: primary hybrid)")
    ap.add_argument("--compare", action="store_true", help="run the standard scenario comparison")
    ap.add_argument("--uncertainty", action="store_true", help="propagate the bootstrap ensemble (empirical spread)")
    ap.add_argument("--tread", type=float, default=8.0, help="initial (new) tread depth [mm]")
    ap.add_argument("--worn", type=float, default=0.0, help="already worn [mm]")
    ap.add_argument("--load", type=float, default=4000.0, help="wheel load [N]")
    ap.add_argument("--pressure", type=float, default=230.0, help="inflation pressure [kPa]")
    ap.add_argument("--recommended-pressure", type=float, default=230.0)
    ap.add_argument("--speed", type=float, default=80.0, help="average speed [km/h]")
    ap.add_argument("--ambient", type=float, default=15.0, help="ambient temperature [degC]")
    ap.add_argument("--style", default="normal", choices=["eco", "normal", "aggressive"])
    ap.add_argument("--road", default="average", choices=["smooth", "average", "rough"])
    ap.add_argument("--compound", default="standard", choices=["eco", "standard", "sport"])
    ap.add_argument("--tyre-type", default="summer", choices=["summer", "all_season", "winter"])
    ap.add_argument("--distance", type=float, default=80000.0, help="simulation horizon [km]")
    ap.add_argument("--step", type=float, default=250.0, help="step size [km]")
    ap.add_argument("--threshold", type=float, default=1.6, help="replacement threshold [mm] (configurable, not universal)")
    ap.add_argument("--mode", default=None, choices=["full", "fast"])
    ap.add_argument("--output", default=None, help="CSV output path")
    args = ap.parse_args(argv)
    setup_logging()
    cfg, phys = load_config(mode=args.mode), load_physics_parameters()
    trained = list_trained_models(cfg)
    if not trained:
        print("No trained models found. Run:  python scripts/generate_data.py && python scripts/train.py")
        return 1
    import json
    name = args.model
    if name is None:
        meta = models_dir(cfg).parent / "training_metadata.json"
        name = json.loads(meta.read_text())["primary_hybrid"] if meta.exists() else "physics_calibrated"
    model, domain = load_model(models_dir(cfg) / f"{name}.joblib"), load_model(models_dir(cfg) / "domain.joblib")
    sc = Scenario(initial_tread_depth_mm=args.tread, initial_wear_mm=args.worn, vehicle_load_n=args.load,
                  inflation_pressure_kpa=args.pressure, recommended_pressure_kpa=args.recommended_pressure,
                  avg_speed_kmh=args.speed, ambient_temperature_c=args.ambient, driving_style=args.style,
                  road_condition=args.road, tyre_compound=args.compound, tyre_type=args.tyre_type,
                  distance_km=args.distance, step_km=args.step, replacement_threshold_mm=args.threshold)
    out_dir = reports_dir(cfg) / "simulations"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)
    if args.compare:
        res = compare_scenarios(standard_scenarios(sc), model, cfg, phys, domain)
        tab = results_table(res)
        print(f"\nScenario comparison with '{name}' (SIMULATED data/assumptions - not validated real-world life)\n")
        print(tab.to_string(index=False))
        tab.to_csv(args.output or out_dir / "scenario_comparison_cli.csv", index=False)
        for r in res.values():
            for w in r.warnings:
                print(f"[warning:{r.scenario.name}] {w}")
        return 0
    r = simulate(sc, model, cfg, phys, domain)
    print(f"\nModel: {name}\n{pd.Series(r.summary()).to_string()}")
    for w in r.warnings:
        print(f"[warning] {w}")
    if args.uncertainty:
        ens_path = models_dir(cfg) / "bootstrap_ensemble.joblib"
        if ens_path.exists():
            u = simulate_with_ensemble(sc.with_(step_km=max(sc.step_km, 500.0)), load_model(ens_path), cfg, phys)
            print(f"\nEmpirical bootstrap spread of remaining life: {u['life_km_lo']:,.0f} - {u['life_km_hi']:,.0f} km "
                  f"(mean {u['life_km_mean']:,.0f}); NOT a guaranteed confidence bound.")
        else:
            print("Bootstrap ensemble not found (train without --no-uncertainty).")
    r.trajectory.to_csv(args.output or out_dir / "simulation_trajectory.csv", index=False)
    print(f"\nTrajectory written to {args.output or out_dir / 'simulation_trajectory.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
