"""Configuration defaults and loader for the Hull Tactical market-prediction study."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "data_mode": "csv",
    "data_path": "data/train.csv",
    "output_dir": "results",
    "min_date_id": 2000,
    "seed": 42,
    "target": "market_forward_excess_returns",
    "drop_columns": ["forward_returns", "risk_free_rate", "excess_return", "E7", "V10", "S3", "M1", "M14"],
    "features": {
        "top_features": ["M4", "V13", "S5", "S2", "D2", "E19", "P7", "P6", "P3", "P13", "P4", "P5", "M2", "V5"],
        "lag_periods": [1, 2, 3, 5, 7, 10, 15, 20],
        "rolling_windows": [2, 5, 10, 20, 60],
        "ema_windows": [10, 30, 60],
        "base_features": ["M1", "E1", "V1", "S1", "T1", "P1", "D1"],
        "feature_pairs": [
            ["M1", "M2"], ["E1", "E2"], ["V1", "V2"], ["S1", "S2"],
            ["T1", "T2"], ["P1", "P2"], ["D1", "D2"],
        ],
    },
    "cv": {"n_splits": 4, "embargo": 10, "min_train": 200},
    "model": {
        "n_estimators": 250,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "reg_alpha": 0.1,
    },
    "signal": {"bound": 0.006, "scale": 3.0},
    "synthetic": {"seed": 5, "days": 160},
    "save_figures": True,
}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        user = yaml.safe_load(handle) or {}
    if not isinstance(user, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return _merge(DEFAULT_CONFIG, user)
