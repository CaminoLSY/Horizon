"""Default configurations and YAML loading for the fraud model-selection study."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

RANDOM_STATE: int = 42
SECONDS_PER_DAY: int = 86400
SECONDS_PER_HOUR: int = 3600
MODEL_NAMES: list[str] = ["logistic_regression", "lightgbm", "mlp"]
CONTEXT_FEATURES: list[str] = ["is_high_risk", "is_high_volume", "is_cost_sensitive", "intercept"]

SCENARIO_THRESHOLDS: dict[str, float] = {
    "fraud_rate_high": 0.04,
    "volume_high": 100000,
    "amount_low": 70.0,
}

DEFAULT_PREPROCESS_CONFIG: dict[str, Any] = {
    "use_identity": False,
    "drop_columns": {
        "by_missing_rate": 0.90,
        "manual_drop": ["R_emaildomain", "TransactionID", "day", "dist2", "D7"],
    },
    "missing_fill": {"numeric": "median", "categorical": "__MISSING__"},
    "encoding": {
        "onehot_cols": ["ProductCD", "card4", "card6", "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9"],
        "frequency_cols": ["P_emaildomain"],
        "frequency_min_count": 1000,
    },
    "time_features": {
        "base_col": "TransactionDT",
        "extract": ["hour", "day_of_week", "is_weekend"],
        "drop_original": True,
    },
    "scaling": {"tree_models": None, "deep_models": {"method": "standard", "log_cols": ["TransactionAmt"]}},
}

DEFAULT_MODEL_CONFIG: dict[str, dict[str, Any]] = {
    "logistic_regression": {
        "model_params": {
            "C": 0.5,
            "solver": "lbfgs",
            "max_iter": 500,
            "tol": 1e-3,
            "random_state": RANDOM_STATE,
        },
        "meta": {"training_cost": 0.5, "inference_cost": 0.1, "interpretability": 1.0},
    },
    "lightgbm": {
        "model_params": {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "num_leaves": 63,
            "max_depth": 6,
            "learning_rate": 0.05,
            "n_estimators": 300,
            "min_child_samples": 30,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": RANDOM_STATE,
            "verbose": -1,
            "n_jobs": 1,
            "deterministic": False,
            "force_row_wise": False,
            "bagging_seed": RANDOM_STATE,
            "feature_fraction_seed": RANDOM_STATE,
            "data_random_seed": RANDOM_STATE,
        },
        "meta": {"training_cost": 3.0, "inference_cost": 0.5, "interpretability": 0.6},
    },
    "mlp": {
        "model_params": {
            "hidden_layer_sizes": (64,),
            "activation": "relu",
            "solver": "adam",
            "alpha": 0.001,
            "batch_size": 2048,
            "learning_rate": "adaptive",
            "learning_rate_init": 0.005,
            "max_iter": 80,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "n_iter_no_change": 5,
            "tol": 1e-4,
            "random_state": RANDOM_STATE,
        },
        "use_oversample": False,
        "oversample_ratio": 1.5,
        "meta": {"training_cost": 8.0, "inference_cost": 0.3, "interpretability": 0.2},
    },
}

DEFAULT_CLASS_WEIGHT_CONFIG: dict[str, Any] = {"strategy": "fixed", "fixed_weight": 15}

DEFAULT_REWARD_CONFIG: dict[str, Any] = {
    "c_fn": 100,
    "c_fp": 1,
    "time_cost_scale": 10000.0,
    "include_model_cost": True,
    "training_cost_weight": 0.003,
    "inference_cost_weight": 0.8,
    "include_interpretability": True,
    "interpretability_weight": 0.2,
    "include_constraint_penalty": False,
    "scenario_cost_multipliers": {
        "high_risk": {"training": 0.1, "inference": 0.1},
        "normal": {"training": 1.0, "inference": 1.0},
        "high_volume": {"training": 0.5, "inference": 6.0},
        "cost_sensitive": {"training": 0.5, "inference": 15.0},
    },
}

DEFAULT_EXPERIMENT_CONFIG: dict[str, Any] = {
    "data_mode": "csv",
    "data_path": "data/train_transaction.csv",
    "output_dir": "results",
    "train_days": 30,
    "test_days": 3,
    "n_windows": 60,
    "random_seed": RANDOM_STATE,
    "warmup_rounds": 2,
    "context_dim": 4,
    "prefit_context_normalizer": False,
    "val_days": 7,
    "save_figures": True,
    "parallel": False,
    "n_workers_model": 1,
    "parallel_threshold": 20000,
    "synthetic": {"seed": 7, "days": 12, "rows_per_day": 500},
}

# Public module-level aliases kept for the study's modules and notebooks.
PREPROCESS_CONFIG = DEFAULT_PREPROCESS_CONFIG
MODEL_CONFIG = DEFAULT_MODEL_CONFIG
CLASS_WEIGHT_CONFIG = DEFAULT_CLASS_WEIGHT_CONFIG
REWARD_CONFIG = DEFAULT_REWARD_CONFIG
EXPERIMENT_CONFIG = DEFAULT_EXPERIMENT_CONFIG


def _cpu_cores() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 4


def adjust_lightgbm_n_jobs(n_workers: int = 1) -> int:
    """Calculate LightGBM n_jobs to avoid CPU oversubscription."""
    return max(1, _cpu_cores() // max(1, n_workers))


def default_config() -> dict[str, Any]:
    """Return a deep copy of the full default configuration tree."""
    return copy.deepcopy(
        {
            "experiment": DEFAULT_EXPERIMENT_CONFIG,
            "preprocess": DEFAULT_PREPROCESS_CONFIG,
            "model": DEFAULT_MODEL_CONFIG,
            "reward": DEFAULT_REWARD_CONFIG,
        }
    )


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config, filling missing top-level entries from defaults."""
    with open(path, encoding="utf-8") as handle:
        user = yaml.safe_load(handle) or {}
    if not isinstance(user, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    config = _merge(default_config(), user)
    for section in ("experiment", "preprocess", "model", "reward"):
        if section not in config:
            raise ValueError(f"Missing config section: {section}")
    # YAML turns tuples into lists; restore the tuple expected by scikit-learn.
    for model_cfg in config["model"].values():
        hidden = model_cfg.get("model_params", {}).get("hidden_layer_sizes")
        if isinstance(hidden, list):
            model_cfg["model_params"]["hidden_layer_sizes"] = tuple(hidden)
    return config
