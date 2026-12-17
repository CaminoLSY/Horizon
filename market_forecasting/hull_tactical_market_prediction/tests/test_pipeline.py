"""Unit test for the purged-CV regression pipeline on synthetic data."""
from hull_tactical_market_prediction.config import DEFAULT_CONFIG
from hull_tactical_market_prediction.features import create_features, feature_columns
from hull_tactical_market_prediction.model import evaluate_purged_cv
from hull_tactical_market_prediction.synthetic import make_synthetic_market


def test_purged_cv_runs_and_reports_folds():
    raw = make_synthetic_market(days=120, seed=9)
    frame = create_features(raw, DEFAULT_CONFIG["features"])
    features = feature_columns(frame, DEFAULT_CONFIG["target"], DEFAULT_CONFIG["drop_columns"])
    model_cfg = {"n_estimators": 15, "learning_rate": 0.1, "num_leaves": 15, "max_depth": 4}
    folds, final_model = evaluate_purged_cv(
        frame, features, DEFAULT_CONFIG["target"],
        {"n_splits": 3, "embargo": 3, "min_train": 30}, model_cfg, seed=42,
    )
    assert len(folds) == 3
    assert folds["purge_gap"].min() >= 3
    assert folds["n_val"].sum() > 0
    importance = final_model.booster_.feature_importance(importance_type="gain")
    assert len(importance) == len(features)
