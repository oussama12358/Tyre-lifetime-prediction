import numpy as np
import pandas as pd
import pytest

from src.physics.archard import ArchardWearModel, PhysicsInputError, apply_wear_to_tread
from src.physics.thermal import estimate_tyre_temperature
from src.utils import units


def _row(**kw):
    base = dict(distance_increment_km=1000.0, normal_load_n=4000.0, inflation_pressure_kpa=230.0, speed_kmh=80.0,
                slip_ratio=0.02, tyre_compound="standard", ambient_temperature_c=15.0)
    base.update(kw)
    return pd.DataFrame([base])


def test_unit_conversions():
    assert units.km_to_m(1.5) == 1500 and units.kpa_to_pa(230) == 230000 and units.m_to_mm(0.001) == 1
    assert units.celsius_to_kelvin(0) == pytest.approx(273.15) and units.bar_to_kpa(2.3) == pytest.approx(230)
    assert units.kgf_to_newton(1) == pytest.approx(9.80665)


def test_archard_dimensional_consistency(phys):
    m = ArchardWearModel(phys)
    c = m.components(_row()).iloc[0]
    # dh [m] = k F s / (H A)
    expected = c.effective_wear_coefficient * 4000 * c.sliding_distance_m / (c.hardness_pa * c.contact_area_m2) * 1000
    assert c.physics_wear_increment_mm == pytest.approx(expected, rel=1e-9)
    assert 0.02 < c.physics_wear_increment_mm / 1.0 < 1.0   # plausible order of magnitude mm per 1000 km


def test_wear_never_negative_and_zero_distance(phys):
    m = ArchardWearModel(phys)
    df = pd.concat([_row(distance_increment_km=d, slip_ratio=s) for d in (0, 1, 500) for s in (0, 0.01, 0.1)], ignore_index=True)
    w = m.predict(df)
    assert (w >= 0).all() and np.isfinite(w).all()
    assert m.predict(_row(distance_increment_km=0.0))[0] == 0.0


@pytest.mark.parametrize("col,lo,hi", [("normal_load_n", 3000, 6000), ("speed_kmh", 40, 140), ("slip_ratio", 0.01, 0.06),
                                       ("road_roughness_index", 0.1, 0.9), ("ambient_temperature_c", 0, 40)])
def test_monotonic_influences(phys, col, lo, hi):
    m = ArchardWearModel(phys)
    assert m.predict(_row(**{col: hi}))[0] > m.predict(_row(**{col: lo}))[0]


def test_underinflation_increases_wear(phys):
    m = ArchardWearModel(phys)
    assert m.predict(_row(inflation_pressure_kpa=170.0, recommended_pressure_kpa=230.0))[0] > m.predict(_row(recommended_pressure_kpa=230.0))[0]


def test_softer_compound_wears_faster(phys):
    m = ArchardWearModel(phys)
    assert m.predict(_row(tyre_compound="sport"))[0] > m.predict(_row(tyre_compound="eco"))[0]


def test_cumulative_wear_non_decreasing(phys):
    m = ArchardWearModel(phys)
    df = pd.concat([_row()] * 50, ignore_index=True)
    assert (np.diff(np.cumsum(m.predict(df))) >= 0).all()


@pytest.mark.parametrize("kw", [dict(normal_load_n=-5.0), dict(inflation_pressure_kpa=0.0), dict(distance_increment_km=-1.0),
                                dict(slip_ratio=-0.1), dict(tyre_compound="unobtainium")])
def test_invalid_inputs_raise(phys, kw):
    with pytest.raises(PhysicsInputError):
        ArchardWearModel(phys).predict(_row(**kw))


def test_missing_required_column_raises(phys):
    with pytest.raises(PhysicsInputError):
        ArchardWearModel(phys).predict(_row().drop(columns=["slip_ratio"]))


def test_missing_optional_inputs_use_defaults(phys):
    m = ArchardWearModel(phys)
    assert np.isfinite(m.predict(_row())[0])   # no roughness / temperature / recommended pressure given


def test_calibration_scale_is_unbiased_in_total(phys, small_df):
    m = ArchardWearModel(phys)
    s = m.fit_scale(small_df, small_df.observed_wear_increment_mm)
    assert s > 0 and m.predict(small_df).sum() == pytest.approx(small_df.observed_wear_increment_mm.sum(), rel=1e-3)


def test_tread_update_constraints():
    assert apply_wear_to_tread(5.0, 0.3) == pytest.approx(4.7)
    assert apply_wear_to_tread(5.0, -1.0) == 5.0      # negative wear ignored: tread cannot grow
    assert apply_wear_to_tread(0.2, 5.0) == 0.0       # cannot go negative


def test_thermal_monotonic(phys):
    t1 = estimate_tyre_temperature(15, 50, 4000, 230, 0.02, 230, phys)
    t2 = estimate_tyre_temperature(15, 120, 4000, 230, 0.02, 230, phys)
    assert t2 > t1
