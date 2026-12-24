"""Physically informed, longitudinal SYNTHETIC tyre-wear data generator.

The generator contains a hidden "ground truth" wear process that is deliberately RICHER than the
simplified physics model of :mod:`src.physics.archard` (non-linear slip response, exponential
temperature dependence, camber, tyre-type heat sensitivity, tread-depth effect, humidity, a
latent per-tyre multiplier, under/over-inflation non-linearity).  The physics model therefore has
structured model error that a residual learner can legitimately try to capture.

THE DATA ARE SIMULATED.  They are not measurements and not Michelin data.
Tyres are simulated in parallel (vectorised over tyres) step by step, so each tyre has a
consistent wear trajectory: mileage increases, tread depth never increases, pressure drifts, etc.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.physics.archard import ArchardWearModel, PhysicsParameters
from src.physics.thermal import estimate_tyre_temperature
from src.utils.logging_utils import get_logger

log = get_logger(__name__)

VEHICLE_CLASSES = {  # name: (mean wheel load N, recommended pressure kPa, probability)
    "compact": (3300.0, 220.0, 0.30), "sedan": (3900.0, 230.0, 0.35),
    "suv": (4800.0, 250.0, 0.25), "van": (5400.0, 270.0, 0.10),
}
TYRE_TYPES = ("summer", "all_season", "winter")
TYRE_TYPE_P = (0.45, 0.40, 0.15)
COMPOUNDS = ("eco", "standard", "sport")
COMPOUND_P = (0.30, 0.50, 0.20)
WINTER_HEAT_SENS = {"summer": 0.0, "all_season": 0.08, "winter": 0.25}


@dataclass(frozen=True)
class GroundTruthParams:
    """Hidden coefficients of the simulated 'reality' (generator only)."""
    k_scale: float = 0.70            # true base coefficient vs physics model (non-linear terms add on top)
    area_load_exp: float = 0.75
    area_pressure_exp: float = 0.45
    slip_load_exp: float = 0.60
    slip_quadratic: float = 10.0
    temp_exp_coeff: float = 0.018
    speed_coeff: float = 0.30
    speed_exp: float = 2.5
    rough_coeff: float = 0.45
    rough_slip_coeff: float = 0.80
    camber_coeff: float = 0.07
    camber_exp: float = 1.6
    under_coeff: float = 2.5
    over_coeff: float = 1.0
    depth_effect: float = 0.12       # wear rate decreases by this fraction when fully worn
    humidity_coeff: float = 0.0006


def ground_truth_wear_increment_mm(
    *, distance_km, load_n, pressure_kpa, p_rec_kpa, speed_kmh, tyre_temp_c, ambient_c, humidity,
    slip, rough, camber, depth_mm, initial_depth_mm, hardness_pa, winter_sens, latent,
    phys: dict, gt: GroundTruthParams,
):
    """Simulated TRUE wear increment [mm] (vectorised). Not available to any model."""
    ref = phys["reference"]
    area = ref["contact_area_m2"] * (load_n / ref["load_n"]) ** gt.area_load_exp \
        * (ref["pressure_kpa"] / pressure_kpa) ** gt.area_pressure_exp
    area = np.clip(area, phys["contact_patch"]["min_area_m2"], phys["contact_patch"]["max_area_m2"])
    s = distance_km * 1000.0 * (phys["wear"]["micro_slip"]
                                + slip * (load_n / ref["load_n"]) ** gt.slip_load_exp
                                + gt.slip_quadratic * slip ** 2)
    k = phys["wear"]["base_wear_coefficient"] * gt.k_scale * latent
    volume = k * load_n * s / hardness_pa
    f_t = np.exp(gt.temp_exp_coeff * (tyre_temp_c - phys["temperature"]["reference_c"]))
    f_type = 1.0 + winter_sens * np.maximum(0.0, ambient_c - 15.0) / 10.0
    f_v = 1.0 + gt.speed_coeff * (speed_kmh / ref["speed_kmh"]) ** gt.speed_exp
    f_r = 1.0 + gt.rough_coeff * rough + gt.rough_slip_coeff * rough * slip / 0.03
    f_c = 1.0 + gt.camber_coeff * np.abs(camber) ** gt.camber_exp
    under = np.clip((p_rec_kpa - pressure_kpa) / p_rec_kpa, 0.0, 1.0)
    over = np.clip((pressure_kpa - p_rec_kpa) / p_rec_kpa, 0.0, 1.0)
    f_p = 1.0 + gt.under_coeff * under ** 1.5 + gt.over_coeff * over ** 1.5
    wear_frac = np.clip(1.0 - depth_mm / initial_depth_mm, 0.0, 1.0)
    f_d = 1.0 - gt.depth_effect * wear_frac
    f_h = 1.0 - gt.humidity_coeff * (humidity - 50.0)
    return np.maximum(volume / area * 1000.0 * f_t * f_type * f_v * f_r * f_c * f_p * f_d * f_h, 0.0)


def _simulate_batch(rng, n_tyres: int, tyre_offset: int, cfg: dict, phys: dict, threshold: float, gt) -> pd.DataFrame:
    d = cfg["data"]
    noise = d["measurement_noise"]
    obs_noise = d["wear_observation_noise"]
    physics = ArchardWearModel(PhysicsParameters.from_dict(phys))
    n_veh = int(math.ceil(n_tyres / 2))
    veh = np.arange(n_tyres) // 2                      # two tyres (one axle) per vehicle
    cls_names = list(VEHICLE_CLASSES)
    cls = rng.choice(len(cls_names), size=n_veh, p=[VEHICLE_CLASSES[c][2] for c in cls_names])
    load_base_v = np.array([VEHICLE_CLASSES[cls_names[i]][0] for i in cls]) * rng.uniform(0.93, 1.07, n_veh)
    p_rec_v = np.array([VEHICLE_CLASSES[cls_names[i]][1] for i in cls]) * rng.uniform(0.98, 1.02, n_veh)
    aggr_v = rng.beta(2, 5, n_veh)
    speed_base_v = rng.uniform(40, 105, n_veh) * (1 + 0.15 * aggr_v)
    rough_base_v = np.clip(rng.beta(2, 3, n_veh) * 0.8 + 0.05, 0, 1)
    tmean_v = rng.uniform(8, 24, n_veh)
    phase_v = rng.uniform(0, 2 * np.pi, n_veh)
    # tyre-level
    type_idx = rng.choice(len(TYRE_TYPES), size=n_veh, p=TYRE_TYPE_P)[veh]
    comp_idx = rng.choice(len(COMPOUNDS), size=n_veh, p=COMPOUND_P)[veh]
    camber = rng.normal(-1.0, 0.7, n_tyres)
    latent = rng.lognormal(0.0, d["latent_tyre_sigma"], n_tyres)
    h0 = rng.uniform(*d["initial_tread_depth_mm"], n_tyres)
    load_base, p_rec, aggr = load_base_v[veh], p_rec_v[veh], aggr_v[veh]
    slip_base = 0.010 + 0.040 * aggr
    speed_base, rough_base = speed_base_v[veh], rough_base_v[veh]
    tmean, phase = tmean_v[veh], phase_v[veh]
    tyre_type = np.array(TYRE_TYPES)[type_idx]
    compound = np.array(COMPOUNDS)[comp_idx]
    winter_sens = np.array([WINTER_HEAT_SENS[t] for t in tyre_type])
    hardness = physics.hardness_pa(compound)

    depth = h0.copy()
    mileage = np.zeros(n_tyres)
    pressure = p_rec * (1 + rng.normal(0, 0.02, n_tyres))
    done = np.zeros(n_tyres, bool)
    life_km = np.full(n_tyres, np.nan)
    rows: list[dict] = []
    step_idx = np.zeros(n_tyres, int)
    cum_wear = np.zeros(n_tyres)
    lo, hi = d["step_km"]

    for j in range(d["max_simulated_steps"]):
        idx = np.where(~done)[0]
        if idx.size == 0:
            break
        m = idx.size
        dist = rng.uniform(lo, hi, m)
        m0 = mileage[idx]
        ambient = tmean[idx] + 10 * np.sin(2 * np.pi * m0 / d["annual_km"] + phase[idx]) + rng.normal(0, 3, m)
        speed = np.clip(speed_base[idx] * rng.lognormal(0, 0.15, m), 15, 160)
        load = load_base[idx] * (1 + rng.normal(0, 0.04, m))
        # slow leak + occasional refill
        pressure[idx] -= 0.6 * dist / 1000.0 * rng.uniform(0.3, 1.7, m)
        refill = rng.random(m) < 0.03
        pressure[idx] = np.where(refill, p_rec[idx] * (1 + rng.normal(0, 0.02, m)), pressure[idx])
        pressure[idx] = np.clip(pressure[idx], 0.6 * p_rec[idx], 1.15 * p_rec[idx])
        pr = pressure[idx]
        slip = np.clip(slip_base[idx] * rng.lognormal(0, 0.25, m), 0.002, 0.12)
        rough = np.clip(rough_base[idx] + rng.normal(0, 0.08, m), 0, 1)
        humidity = np.clip(60 + rng.normal(0, 15, m) - 0.5 * (ambient - 15), 15, 100)
        t_tyre = estimate_tyre_temperature(ambient, speed, load, pr, slip, p_rec[idx], phys) + rng.normal(0, 2.0, m)
        depth_start = depth[idx]
        inc = ground_truth_wear_increment_mm(
            distance_km=dist, load_n=load, pressure_kpa=pr, p_rec_kpa=p_rec[idx], speed_kmh=speed,
            tyre_temp_c=t_tyre, ambient_c=ambient, humidity=humidity, slip=slip, rough=rough,
            camber=camber[idx], depth_mm=depth_start, initial_depth_mm=h0[idx], hardness_pa=hardness[idx],
            winter_sens=winter_sens[idx], latent=latent[idx], phys=phys, gt=gt)
        depth_end = np.maximum(depth_start - inc, 0.0)
        inc_eff = depth_start - depth_end
        cum_wear[idx] += inc_eff
        crossed = depth_end <= threshold
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = np.where(inc_eff > 0, np.clip((depth_start - threshold) / inc_eff, 0, 1), 1.0)
        newly = idx[crossed]
        life_km[newly] = (m0 + dist * frac)[crossed]
        if j < d["max_records_per_tyre"]:
            obs_inc = np.maximum(inc_eff * rng.lognormal(0, obs_noise["multiplicative_sigma"], m)
                                 + rng.normal(0, obs_noise["additive_mm"], m), 0.0)
            rows.append({
                "idx": idx.copy(), "step": step_idx[idx].copy(), "dist": dist, "m0": m0, "ambient": ambient,
                "speed": speed, "load": load, "pressure": pr, "slip": slip, "rough": rough,
                "humidity": humidity, "t_tyre": t_tyre, "depth_start": depth_start, "depth_end": depth_end,
                "inc_true": inc_eff, "inc_obs": obs_inc, "cum": cum_wear[idx].copy(),
            })
        depth[idx] = depth_end
        mileage[idx] = m0 + dist
        step_idx[idx] += 1
        done[idx[crossed]] = True
        if j >= d["max_records_per_tyre"] - 1 and not np.isnan(life_km[idx]).all():
            pass
    # tyres that never crossed: extrapolate with their average rate (rare)
    nan = np.isnan(life_km)
    if nan.any():
        rate = np.maximum(cum_wear[nan] / np.maximum(mileage[nan], 1.0), 1e-9)
        life_km[nan] = mileage[nan] + (depth[nan] - threshold) / rate

    recs = []
    for r in rows:
        i = r["idx"]
        recs.append(pd.DataFrame({
            "_i": i, "step_index": r["step"], "distance_increment_km": r["dist"],
            "cumulative_mileage_km": r["m0"], "ambient_true": r["ambient"], "speed_true": r["speed"],
            "load_true": r["load"], "pressure_true": r["pressure"], "slip_true": r["slip"],
            "rough": r["rough"], "humidity": r["humidity"], "t_tyre_true": r["t_tyre"],
            "depth_start": r["depth_start"], "depth_end": r["depth_end"],
            "ground_truth_wear_increment_mm": r["inc_true"], "observed_wear_increment_mm": r["inc_obs"],
            "cumulative_wear_mm": r["cum"],
        }))
    df = pd.concat(recs, ignore_index=True)
    i = df["_i"].to_numpy()
    df["tyre_id"] = [f"T{tyre_offset + k:06d}" for k in i]
    df["vehicle_id"] = [f"V{(tyre_offset + k) // 2:06d}" for k in i]
    df["tyre_type"] = tyre_type[i]
    df["tyre_compound"] = compound[i]
    df["initial_tread_depth_mm"] = h0[i]
    df["recommended_pressure_kpa"] = p_rec[i]
    df["camber_angle_deg"] = camber[i]
    # measured (noisy) operating inputs
    g = lambda s: rng.normal(0, s, len(df))
    df["normal_load_n"] = df["load_true"] * (1 + g(noise["load_rel"]))
    df["inflation_pressure_kpa"] = df["pressure_true"] + g(noise["pressure_kpa"])
    df["speed_kmh"] = np.clip(df["speed_true"] * (1 + g(noise["speed_rel"])), 0, None)
    df["ambient_temperature_c"] = df["ambient_true"] + g(noise["ambient_c"])
    df["tyre_temperature_c"] = df["t_tyre_true"] + g(noise["tyre_temp_c"])
    df["humidity_percent"] = np.clip(df["humidity"], 0, 100)
    df["slip_ratio"] = np.clip(df["slip_true"] * (1 + g(noise["slip_rel"])), 0, None)
    df["road_roughness_index"] = df["rough"]
    df["current_tread_depth_mm"] = df["depth_start"] + g(noise["tread_gauge_mm"])  # gauge reading at step start
    df["remaining_tread_depth_mm"] = df["depth_end"]
    df["remaining_life_km"] = np.maximum(life_km[i] - (df["cumulative_mileage_km"] + df["distance_increment_km"]), 0.0)
    # physics columns computed from RECORDED inputs, no target information
    comp = physics.components(df)
    df["contact_area_m2"] = comp["contact_area_m2"].to_numpy()
    df["sliding_distance_m"] = comp["sliding_distance_m"].to_numpy()
    df["physics_wear_increment_mm"] = comp["physics_wear_increment_mm"].to_numpy()
    return df.sort_values(["tyre_id", "step_index"]).reset_index(drop=True)


OUTPUT_COLUMNS = [
    "tyre_id", "vehicle_id", "step_index", "tyre_type", "tyre_compound", "cumulative_mileage_km",
    "distance_increment_km", "initial_tread_depth_mm", "current_tread_depth_mm", "normal_load_n",
    "inflation_pressure_kpa", "recommended_pressure_kpa", "speed_kmh", "ambient_temperature_c",
    "tyre_temperature_c", "humidity_percent", "slip_ratio", "road_roughness_index", "camber_angle_deg",
    "contact_area_m2", "sliding_distance_m", "physics_wear_increment_mm",
    "ground_truth_wear_increment_mm", "observed_wear_increment_mm", "cumulative_wear_mm",
    "remaining_tread_depth_mm", "remaining_life_km",
]


def generate_synthetic_dataset(cfg: dict, phys: dict | None = None, n_records: int | None = None,
                               seed: int | None = None) -> pd.DataFrame:
    """Generate exactly ``n_records`` longitudinal rows (whole tyres; the last one may be truncated)."""
    from src.utils.config import load_physics_parameters
    phys = phys or load_physics_parameters()
    n_records = int(n_records or cfg["data"]["n_records"])
    seed = cfg["project"]["seed"] if seed is None else seed
    rng = np.random.default_rng(seed)
    threshold = cfg["simulation"]["replacement_threshold_mm"]
    gt = GroundTruthParams()
    per = cfg["data"]["expected_records_per_tyre"]
    frames, total, offset = [], 0, 0
    n_t = int(math.ceil(n_records / per * 1.15)) + 2
    while total < n_records:
        n_t += n_t % 2
        batch = _simulate_batch(rng, n_t, offset, cfg, phys, threshold, gt)
        frames.append(batch)
        total += len(batch)
        offset += n_t
        n_t = max(10, int(math.ceil((n_records - total) / per * 1.2)))
    df = pd.concat(frames, ignore_index=True).iloc[:n_records]
    df = df[OUTPUT_COLUMNS].copy()
    log.info("Generated %d rows, %d tyres, %d vehicles", len(df), df.tyre_id.nunique(), df.vehicle_id.nunique())
    return df.reset_index(drop=True)


METADATA_MD = """# Synthetic dataset metadata

## Origin
**This dataset is entirely SIMULATED.** It was generated by `src/data/synthetic.py`. It contains no
real-world measurements, no Michelin data and no data of any manufacturer.

## Generation methodology
* Vehicles (compact / sedan / SUV / van) own two tyres; each vehicle draws a base load, recommended pressure,
  driving aggressiveness, mean speed, road roughness, climate and season phase.
* Tyres are simulated **in parallel, step by step** (200-500 km per record). At every step operating conditions are
  drawn (seasonal temperature, speed, payload fluctuation, slow pressure leak + occasional refill, slip, roughness).
* A hidden *ground-truth* wear process (richer than the physics model: non-linear slip, exponential temperature
  effect, tyre-type heat sensitivity, camber, tread-depth effect, humidity, under/over-inflation non-linearity and a
  latent tyre multiplier) produces `ground_truth_wear_increment_mm`.
* `observed_wear_increment_mm` = ground truth x log-normal noise + additive noise (the modelling target).
* Recorded inputs carry controlled measurement noise (see `config/config.yaml: data.measurement_noise`).
* A tyre is simulated until its tread depth crosses the replacement threshold; `remaining_life_km` is
  computed from that simulated crossing (interpolated inside the last step).

## Units
mm (depths, wear) - km (distances) - N (loads) - kPa (pressures) - km/h (speed) - degC (temperatures) -
% (humidity) - slip ratio and roughness index are dimensionless - camber in degrees - areas in m^2 - sliding distance in m.

## Timing convention (leakage-relevant)
* `cumulative_mileage_km`, `current_tread_depth_mm` = state at the **START** of the step (known at prediction time).
* `cumulative_wear_mm`, `remaining_tread_depth_mm`, `remaining_life_km` = state at the **END** of the step
  (target-derived: never used as features).
* `ground_truth_wear_increment_mm` is the noise-free simulated truth (evaluation only).

## Targets
* Primary: `observed_wear_increment_mm` (mm of tread lost during the step).
* Derived by integration / simulation: remaining tread depth, remaining life (km).

## Limitations
Simulated physics-inspired behaviour, not real tribology. Metrics on this dataset say how well the
*method* recovers a known simulated process; they are not evidence of real-world accuracy.
"""
