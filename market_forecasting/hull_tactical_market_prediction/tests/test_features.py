"""Feature engineering tests: causality boundary, schema, and feature ordering."""
import numpy as np
from hull_tactical_market_prediction.config import DEFAULT_CONFIG
from hull_tactical_market_prediction.features import create_features, feature_columns
from hull_tactical_market_prediction.synthetic import make_synthetic_market


def test_feature_engineering_is_complete_and_finite():
    raw = make_synthetic_market(days=90, seed=3)
    original_columns = list(raw.columns)
    frame = create_features(raw, DEFAULT_CONFIG["features"])
    assert list(raw.columns) == original_columns  # input is not mutated
    for name in ("M4_lag_1", "M4_roll_mean_5", "M4_roll_std_5", "M1_ema_10", "M1_div_M2", "M1_minus_M2"):
        assert name in frame.columns
    assert len(frame.columns) > len(raw.columns)
    numeric = frame.select_dtypes(include=[np.number])
    assert np.isfinite(numeric.to_numpy()).all()
    features = feature_columns(frame, DEFAULT_CONFIG["target"], DEFAULT_CONFIG["drop_columns"])
    assert DEFAULT_CONFIG["target"] not in features
    assert "date_id" not in features
    assert "forward_returns" not in features


def test_lag_uses_only_past_values():
    raw = make_synthetic_market(days=30, seed=1)
    frame = create_features(raw, DEFAULT_CONFIG["features"])
    np.testing.assert_allclose(frame["M4_lag_1"].iloc[1:].to_numpy(), raw["M4"].iloc[:-1].to_numpy())
    assert frame["M4_lag_1"].iloc[0] == 0.0  # the initial undefined lag is filled with zero
