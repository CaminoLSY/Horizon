"""LightGBM regression and purged-CV evaluation."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .validation import purged_time_series_splits


def build_regressor(model_cfg: dict[str, Any], seed: int) -> Any:
    from lightgbm import LGBMRegressor

    params = {
        "objective": "regression",
        "metric": "rmse",
        "random_state": seed,
        "n_jobs": 1,
        "verbosity": -1,
        **model_cfg,
    }
    return LGBMRegressor(**params)


def fit_regressor(X: pd.DataFrame, y: pd.Series, model_cfg: dict[str, Any], seed: int) -> Any:
    model = build_regressor(model_cfg, seed)
    model.fit(X, y)
    return model


def evaluate_purged_cv(
    frame: pd.DataFrame,
    features: list[str],
    target: str,
    cv_cfg: dict[str, Any],
    model_cfg: dict[str, Any],
    seed: int,
) -> tuple[pd.DataFrame, Any]:
    """Evaluate LightGBM with purged time-series CV and return fold table + final model."""
    X = frame[features]
    y = frame[target]
    rows = []
    for fold, (train_idx, val_idx) in enumerate(
        purged_time_series_splits(
            len(frame),
            n_splits=int(cv_cfg.get("n_splits", 4)),
            embargo=int(cv_cfg.get("embargo", 10)),
            min_train=int(cv_cfg.get("min_train", 200)),
        )
    ):
        model = fit_regressor(X.iloc[train_idx], y.iloc[train_idx], model_cfg, seed + fold)
        preds = model.predict(X.iloc[val_idx])
        score = spearmanr(y.iloc[val_idx], preds).statistic
        rows.append({
            "fold": fold,
            "n_train": len(train_idx),
            "n_val": len(val_idx),
            "train_last_index": int(train_idx[-1]),
            "val_first_index": int(val_idx[0]),
            "purge_gap": int(val_idx[0] - train_idx[-1] - 1),
            "spearman": float(score) if np.isfinite(score) else float("nan"),
        })
    if not rows:
        raise RuntimeError("Not enough rows for a single purged CV fold; increase synthetic days or lower min_train.")
    final_model = fit_regressor(X, y, model_cfg, seed)
    return pd.DataFrame(rows), final_model
