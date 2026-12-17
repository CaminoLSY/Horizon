"""Tests for synthetic data, preprocessing, threshold selection, and the rolling runner."""

import numpy as np

from cost_sensitive_bandit_fraud.config import default_config
from cost_sensitive_bandit_fraud.experiment import RollingWindowExperiment, select_threshold_min_cost
from cost_sensitive_bandit_fraud.preprocessing import FraudDataPreprocessor
from cost_sensitive_bandit_fraud.synthetic import make_synthetic_transactions


def test_synthetic_stream_has_expected_columns_and_classes():
    df = make_synthetic_transactions(days=4, rows_per_day=120, seed=11)
    assert len(df) == 120 * 5  # one high-volume day doubles the row count
    assert {"TransactionDT", "TransactionAmt", "isFraud", "ProductCD", "P_emaildomain"} <= set(df.columns)
    assert set(df["isFraud"].unique()) <= {0, 1}
    assert df["isFraud"].sum() > 0


def test_preprocessor_produces_finite_matrix():
    df = make_synthetic_transactions(days=3, rows_per_day=100, seed=5)
    prep = FraudDataPreprocessor()
    features, names = prep.fit_transform(df, model_type="tree")
    assert features.dtype == np.float32
    assert features.shape[1] == len(names)
    assert np.isfinite(features).all()
    transformed, _ = prep.transform(df.iloc[:20], model_type="tree")
    assert transformed.shape[1] == features.shape[1]


def test_threshold_minimizes_cost():
    y = np.array([0, 0, 0, 1, 1, 1])
    proba = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
    threshold = select_threshold_min_cost(y, proba, c_fn=100, c_fp=1)
    assert 0.4 < threshold <= 0.6


def test_small_rolling_experiment_runs():
    config = default_config()
    config["experiment"].update(
        {
            "data_mode": "synthetic",
            "synthetic": {"seed": 3, "days": 10, "rows_per_day": 180},
            "train_days": 4,
            "val_days": 1,
            "test_days": 1,
            "n_windows": 2,
            "warmup_rounds": 1,
            "save_figures": False,
        }
    )
    config["model"]["lightgbm"]["model_params"].update({"n_estimators": 10, "num_leaves": 7, "max_depth": 3})
    config["model"]["mlp"]["model_params"].update({"hidden_layer_sizes": (16,), "max_iter": 25, "batch_size": 128})
    data = make_synthetic_transactions(**config["experiment"]["synthetic"])
    result = RollingWindowExperiment(data, config).run(verbose=False)
    assert len(result["windows"]) == 2
    for method in ("Linear TS", "Simple TS", "Random", "RoundRobin", "Oracle"):
        assert method in result["summary"]
        assert len(result["summary"][method]["reward_history"]) == 2
