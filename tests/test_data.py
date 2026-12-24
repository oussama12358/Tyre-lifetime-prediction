import numpy as np
import pandas as pd
import pytest

from src.data.external import ExternalDatasetError, ingest_external_dataset
from src.data.splitting import assert_no_group_overlap, group_split, random_row_split, temporal_split
from src.data.synthetic import generate_synthetic_dataset
from src.data.validation import DataValidationError, assert_valid, validate_dataframe


def test_generation_exact_size_and_reproducible(cfg, phys):
    a = generate_synthetic_dataset(cfg, phys, n_records=800, seed=3)
    b = generate_synthetic_dataset(cfg, phys, n_records=800, seed=3)
    assert len(a) == 800
    pd.testing.assert_frame_equal(a, b)


def test_longitudinal_and_consistent_trajectories(small_df):
    assert small_df.groupby("tyre_id").size().min() >= 1 and small_df.tyre_id.nunique() > 10
    for _, g in small_df.groupby("tyre_id"):
        assert (g.cumulative_mileage_km.diff().dropna() > 0).all()
        assert (g.cumulative_wear_mm.diff().dropna() >= -1e-9).all()
        assert (g.remaining_tread_depth_mm.diff().dropna() <= 1e-9).all()


def test_ground_truth_vs_observed_distinct(small_df):
    assert not np.allclose(small_df.ground_truth_wear_increment_mm, small_df.observed_wear_increment_mm)
    assert (small_df.observed_wear_increment_mm >= 0).all()


def test_validation_ok(small_df, cfg):
    assert validate_dataframe(small_df, cfg)["status"] in ("ok", "warning")


def test_validation_detects_problems(small_df, cfg):
    bad = small_df.drop(columns=["slip_ratio"])
    with pytest.raises(DataValidationError):
        assert_valid(bad, cfg)
    bad = small_df.copy()
    bad["inflation_pressure_kpa"] = bad["inflation_pressure_kpa"] / 100.0       # bar instead of kPa
    assert validate_dataframe(bad, cfg)["status"] == "error"
    bad = small_df.copy()
    bad.loc[bad.index[5], "cumulative_wear_mm"] = -1
    bad.loc[bad.index[6], "cumulative_wear_mm"] = 99
    assert validate_dataframe(bad, cfg)["monotonicity_violations"] >= 1


def test_group_split_no_leakage(small_df):
    tr, va, te = group_split(small_df, "vehicle_id", 0.15, 0.2, 1)
    for a, b in ((tr, va), (tr, te), (va, te)):
        assert_no_group_overlap(a, b, "tyre_id")
        assert_no_group_overlap(a, b, "vehicle_id")
    assert len(tr) + len(va) + len(te) == len(small_df)


def test_random_split_leaks_by_design(small_df):
    tr, _, te = random_row_split(small_df, 0.15, 0.2, 1)
    with pytest.raises(AssertionError):
        assert_no_group_overlap(tr, te, "tyre_id")


def test_temporal_split_order(small_df):
    tr, va, te = temporal_split(small_df, 0.7, 0.15)
    assert len(tr) > len(te) > 0
    m = pd.concat([tr, te]).groupby("tyre_id").cumulative_mileage_km
    assert (tr.groupby("tyre_id").cumulative_mileage_km.max() <= te.groupby("tyre_id").cumulative_mileage_km.min().reindex(tr.tyre_id.unique()).fillna(1e12)).all()


def test_external_missing_file_clear_error(tmp_path):
    m = tmp_path / "m.yaml"
    m.write_text("source_file: does_not_exist.csv\nrequired: {tyre_id: id}\n")
    with pytest.raises(ExternalDatasetError, match="not found"):
        ingest_external_dataset(m)


def test_external_missing_column_clear_error(tmp_path):
    (tmp_path / "x.csv").write_text("id,foo\n1,2\n")
    m = tmp_path / "m.yaml"
    m.write_text(f"source_file: {tmp_path / 'x.csv'}\nrequired: {{tyre_id: id, normal_load_n: load}}\n")
    with pytest.raises(ExternalDatasetError, match="load"):
        ingest_external_dataset(m)


def test_external_mapping_and_units(tmp_path):
    (tmp_path / "x.csv").write_text("id,load\nA,100\nB,200\n")
    m = tmp_path / "m.yaml"
    m.write_text(f"source_file: {tmp_path / 'x.csv'}\nrequired: {{tyre_id: id, normal_load_n: load}}\nunit_conversions: {{normal_load_n: 9.81}}\n")
    out = ingest_external_dataset(m)
    assert list(out.columns) == ["tyre_id", "normal_load_n"] and out.normal_load_n.iloc[0] == pytest.approx(981.0)
