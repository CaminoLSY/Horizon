"""Causal feature engineering for daily market-return prediction.

Lags, rolling statistics, EMAs, and pairwise interactions use only current and
past rows. Missing values are forward-filled and any remaining gaps are filled
with zero rather than backward-filled or globally median-imputed, which would
leak future information into earlier rows.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def create_features(df: pd.DataFrame, feature_cfg: dict[str, Any]) -> pd.DataFrame:
    """Return a copy of ``df`` with lagged, rolling, EMA, and pairwise features."""
    out = df.copy()
    new: dict[str, pd.Series] = {}
    for col in feature_cfg["top_features"]:
        if col not in out.columns:
            continue
        series = out[col]
        for lag in feature_cfg["lag_periods"]:
            new[f"{col}_lag_{lag}"] = series.shift(lag)
        for window in feature_cfg["rolling_windows"]:
            rolling = series.rolling(window=window, min_periods=1)
            new[f"{col}_roll_mean_{window}"] = rolling.mean()
            new[f"{col}_roll_std_{window}"] = rolling.std()
    for window in feature_cfg["ema_windows"]:
        for col in feature_cfg["base_features"]:
            if col in out.columns:
                new[f"{col}_ema_{window}"] = out[col].ewm(span=window, adjust=False).mean()
    for col1, col2 in feature_cfg["feature_pairs"]:
        if col1 in out.columns and col2 in out.columns:
            new[f"{col1}_div_{col2}"] = out[col1] / (out[col2].replace(0, 1e-6) + 1e-6)
            new[f"{col1}_minus_{col2}"] = out[col1] - out[col2]
    if new:
        out = pd.concat([out, pd.DataFrame(new, index=out.index)], axis=1)
    out = out.ffill()
    numeric = out.select_dtypes(include=[np.number]).columns
    return out.fillna({column: 0.0 for column in numeric})


def feature_columns(frame: pd.DataFrame, target: str, drop_columns: list[str]) -> list[str]:
    """Feature column order: every numeric column except date id, target, and dropped columns."""
    excluded = set(drop_columns) | {"date_id", target}
    return [col for col in frame.columns if col not in excluded and pd.api.types.is_numeric_dtype(frame[col])]
