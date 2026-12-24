import numpy as np
import pytest

from src.models.domain import DomainChecker
from src.models.registry import build_model
from src.simulation.engine import Scenario, compare_scenarios, simulate, standard_scenarios
from src.simulation.sensitivity import baseline_scenario, check_expectations, oat_sweep

Y = "observed_wear_increment_mm"


@pytest.fixture(scope="module")
def hybrid(cfg, phys, splits):
    tr, _, _ = splits
    return build_model("hybrid_lightgbm", cfg, phys).fit(tr, tr[Y])


@pytest.fixture(scope="module")
def physics(cfg, phys, splits):
    tr, _, _ = splits
    return build_model("physics_calibrated", cfg, phys).fit(tr, tr[Y])


def test_simulation_trajectory_is_coherent(hybrid, cfg, phys):
    r = simulate(Scenario(distance_km=80000, step_km=500), hybrid, cfg, phys)
    t = r.trajectory
    assert (t.tread_depth_mm.diff().dropna() <= 1e-12).all() and t.tread_depth_mm.min() >= 0
    assert (t.wear_increment_mm >= 0).all() and t.tread_depth_mm.max() <= 8.0
    assert np.isclose(t.cumulative_wear_mm.iloc[-1], 8.0 - t.tread_depth_mm.iloc[-1])


def test_replacement_threshold_logic(physics, cfg, phys):
    r = simulate(Scenario(distance_km=150000, step_km=500, replacement_threshold_mm=1.6), physics, cfg, phys)
    assert r.threshold_reached and not r.life_extrapolated and 0 < r.remaining_life_km < 150000
    assert r.final_tread_depth_mm <= 1.6 + 1e-9
    higher = simulate(Scenario(distance_km=150000, step_km=500, replacement_threshold_mm=3.0), physics, cfg, phys)
    assert higher.remaining_life_km < r.remaining_life_km      # earlier replacement with a higher threshold


def test_horizon_shorter_than_life_extrapolates_with_warning(physics, cfg, phys):
    r = simulate(Scenario(distance_km=2000, step_km=500), physics, cfg, phys)
    assert not r.threshold_reached and r.life_extrapolated and any("extrapolation" in w for w in r.warnings)


def test_scenario_ordering_is_physical(physics, cfg, phys):
    res = compare_scenarios(standard_scenarios(Scenario(distance_km=120000, step_km=500)), physics, cfg, phys)
    life = {k: v.remaining_life_km for k, v in res.items()}
    assert life["Aggressive driving"] < life["Normal driving"]
    assert life["Heavy load (+35 %)"] < life["Normal driving"]
    assert life["Under-inflated (-25 %)"] < life["Normal driving"]
    assert life["Compound: sport"] < life["Compound: eco"]


def test_initial_wear_reduces_remaining_life(physics, cfg, phys):
    a = simulate(Scenario(distance_km=120000, step_km=500), physics, cfg, phys)
    b = simulate(Scenario(distance_km=120000, step_km=500, initial_wear_mm=3.0), physics, cfg, phys)
    assert b.remaining_life_km < a.remaining_life_km


@pytest.mark.parametrize("kw", [dict(initial_tread_depth_mm=-1), dict(step_km=0), dict(initial_wear_mm=9.0), dict(vehicle_load_n=0),
                                dict(step_km=1000, distance_km=500), dict(replacement_threshold_mm=9.0)])
def test_invalid_scenarios_rejected(physics, cfg, phys, kw):
    with pytest.raises(ValueError):
        simulate(Scenario(**kw), physics, cfg, phys)


def test_unknown_style_rejected(physics, cfg, phys):
    with pytest.raises(ValueError):
        simulate(Scenario(driving_style="drift"), physics, cfg, phys)


def test_ood_scenario_warns(hybrid, cfg, phys, small_df):
    dom = DomainChecker().fit(small_df)
    r = simulate(Scenario(vehicle_load_n=9000, distance_km=3000, step_km=500), hybrid, cfg, phys, dom)
    assert any("normal_load_n" in w for w in r.warnings)


def test_sensitivity_expectations_physics(physics, small_df, cfg, phys):
    dom = DomainChecker().fit(small_df)
    sw = oat_sweep({"physics": physics}, dom, 6, cfg, phys)
    chk = check_expectations(sw)
    assert chk["pass"].all() and set(chk.variable) == {"normal_load_n", "inflation_pressure_kpa", "ambient_temperature_c", "speed_kmh", "slip_ratio", "road_roughness_index"}
