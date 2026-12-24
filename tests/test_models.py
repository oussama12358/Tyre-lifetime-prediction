import numpy as np
import pytest

from src.evaluation.metrics import regression_metrics
from src.features.engineering import LeakageError, assert_no_forbidden, build_features, feature_columns
from src.models.domain import DomainChecker
from src.models.registry import build_model, load_model, save_model
from src.physics.archard import ArchardWearModel
from src.utils.config import deep_merge, load_config

Y = "observed_wear_increment_mm"


def test_config_loading_and_modes():
    c = load_config(mode="fast")
    assert c["project"]["mode"] == "fast" and c["data"]["n_records"] == 12000 and c["simulation"]["replacement_threshold_mm"] > 0
    assert load_config(mode="full")["data"]["n_records"] == 50000
    with pytest.raises(ValueError):
        load_config(mode="nope")
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 9}}) == {"a": {"b": 9, "c": 2}}


def test_no_forbidden_features(cfg):
    for use_phys in (False, True):
        num, cat = feature_columns(cfg, use_phys)
        assert not set(num + cat) & set(cfg["features"]["forbidden"])
    with pytest.raises(LeakageError):
        assert_no_forbidden(["slip_ratio", "remaining_life_km"], cfg)


def test_features_do_not_depend_on_target(cfg, phys, small_df):
    p = ArchardWearModel(phys)
    X1 = build_features(small_df, p, cfg, True)
    d2 = small_df.copy()
    for c in cfg["features"]["forbidden"]:
        d2[c] = 12345.0
    X2 = build_features(d2, p, cfg, True)
    assert X1.equals(X2)


def test_feature_building_handles_missing_optional(cfg, phys, small_df):
    d = small_df.head(20).copy()
    for c in ("humidity_percent", "camber_angle_deg", "road_roughness_index", "recommended_pressure_kpa"):
        d[c] = np.nan
    assert len(build_features(d, ArchardWearModel(phys), cfg, True)) == 20


@pytest.mark.parametrize("name", ["physics_raw", "physics_calibrated", "dummy", "linear_regression", "random_forest", "xgboost", "lightgbm",
                                  "hybrid_lightgbm", "hybrid_xgboost"])
def test_all_models_train_and_predict(name, cfg, phys, splits):
    tr, _, te = splits
    m = build_model(name, cfg, phys).fit(tr, tr[Y])
    p = m.predict(te)
    assert p.shape == (len(te),) and np.isfinite(p).all() and (p >= 0).all()


def test_hybrid_is_residual_learner_not_average(cfg, phys, splits):
    tr, _, te = splits
    h = build_model("hybrid_lightgbm", cfg, phys).fit(tr, tr[Y])
    assert np.allclose(h.predict_unclipped(te), h.predict_physics(te) + h.predict_residual(te))
    assert h.residual_model.use_physics_feature and not np.allclose(h.predict_residual(te), 0)
    # residual target = observed - physics computed from inputs only
    assert h.physics.scale > 0


def test_hybrid_beats_dummy_and_raw_physics(cfg, phys, splits):
    tr, _, te = splits
    r = {n: regression_metrics(te[Y], build_model(n, cfg, phys).fit(tr, tr[Y]).predict(te))["rmse_mm"] for n in ("dummy", "physics_raw", "hybrid_lightgbm")}
    assert r["hybrid_lightgbm"] < r["dummy"] and r["hybrid_lightgbm"] < r["physics_raw"]


def test_model_serialization_roundtrip(tmp_path, cfg, phys, splits):
    tr, _, te = splits
    m = build_model("hybrid_xgboost", cfg, phys).fit(tr, tr[Y])
    path = save_model(m, tmp_path / "m.joblib")
    assert np.allclose(load_model(path).predict(te), m.predict(te))
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "missing.joblib")


def test_unknown_model_name(cfg, phys):
    with pytest.raises(ValueError):
        build_model("transformer", cfg, phys)


def test_metrics_values():
    m = regression_metrics([0.1, 0.2, 0.3], [0.1, 0.2, 0.3])
    assert m["mae_mm"] == 0 and m["rmse_mm"] == 0 and m["r2"] == 1.0


def test_domain_checker_warns_out_of_distribution(cfg, small_df):
    dc = DomainChecker().fit(small_df)
    ok = small_df.head(50)
    assert not dc.warnings(ok.iloc[[0]])
    bad = small_df.head(5).copy()
    bad["normal_load_n"] = 20000.0
    bad["tyre_compound"] = "mystery"
    w = " ".join(dc.warnings(bad))
    assert "normal_load_n" in w and "unseen categories" in w
