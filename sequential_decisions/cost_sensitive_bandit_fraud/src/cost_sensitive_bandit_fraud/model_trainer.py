"""Model training module for fraud detection.

Trains LR, LightGBM, MLP with class imbalance handling.
"""

from __future__ import annotations

import copy
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, Optional, Tuple

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier

from .config import (
    DEFAULT_CLASS_WEIGHT_CONFIG as CLASS_WEIGHT_CONFIG,
)
from .config import (
    DEFAULT_MODEL_CONFIG as MODEL_CONFIG,
)
from .config import (
    RANDOM_STATE,
)

warnings.filterwarnings("ignore", category=FutureWarning)

__all__ = ["ModelTrainer", "get_model_size_bytes", "format_size", "recall_at_precision"]


def get_model_size_bytes(model: Any, model_name: str) -> int:
    """Estimate model memory footprint in bytes."""
    if model_name == "logistic_regression":
        return model.coef_.nbytes + model.intercept_.nbytes
    elif model_name == "lightgbm":
        return model.n_estimators_ * model.get_params().get("num_leaves", 31) * 50
    elif model_name == "mlp":
        return sum(c.nbytes for c in model.coefs_) + sum(i.nbytes for i in model.intercepts_)
    return 0


def recall_at_precision(y_true: np.ndarray, y_proba: np.ndarray, min_precision: float = 0.9) -> float:
    """Calculate recall at a given minimum precision threshold."""
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2 or (y_true == 1).sum() == 0:
        return 0.0
    prec, rec, _ = precision_recall_curve(y_true, y_proba)
    valid = prec >= min_precision
    return float(rec[valid].max()) if valid.any() else 0.0


def format_size(size_bytes: int) -> str:
    """Format byte size to human-readable string."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def _train_single_model(args: Tuple) -> Tuple[str, Any, float]:
    """Worker for parallel training."""
    name, X_train, y_train, X_scaled, pos_weight, class_weight_dict, config, seed = args
    import time
    import warnings

    import numpy as np

    np.random.seed(seed)
    start = time.perf_counter()

    if name == "logistic_regression":
        params = config[name]["model_params"].copy()
        params["class_weight"] = class_weight_dict
        model = LogisticRegression(**params)
        model.fit(X_scaled if X_scaled is not None else X_train, y_train)

    elif name == "lightgbm":
        params = config[name]["model_params"].copy()
        params["scale_pos_weight"] = pos_weight
        if hasattr(X_train, "values"):
            X_train = X_train.values
        if hasattr(y_train, "values"):
            y_train = y_train.values
        X_train = np.asarray(X_train) if not isinstance(X_train, np.ndarray) else X_train
        y_train = np.asarray(y_train) if not isinstance(y_train, np.ndarray) else y_train
        try:
            model = lgb.LGBMClassifier(**params)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "X does not have valid feature names")
                model.fit(X_train, y_train, feature_name="auto")
        except TypeError:
            params.pop("deterministic", None)
            params.pop("force_row_wise", None)
            model = lgb.LGBMClassifier(**params)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "X does not have valid feature names")
                model.fit(X_train, y_train, feature_name="auto")

    elif name == "mlp":
        params = config[name]["model_params"].copy()
        if X_scaled is None:
            X_scaled = X_train
        if config[name].get("use_oversample", False):
            rng = np.random.default_rng(seed)
            pos_idx = np.where(y_train == 1)[0]
            if len(pos_idx) > 0 and pos_weight > 1.0:
                max_ratio = config[name].get("oversample_ratio", 3.0)
                target_ratio = min(float(pos_weight), max_ratio)
                repeat = max(0, int(np.ceil(target_ratio)) - 1)
                if repeat > 0:
                    pos_X, pos_y = X_scaled[pos_idx], y_train[pos_idx]
                    X_use = np.vstack([X_scaled] + [pos_X] * repeat)
                    y_use = np.hstack([y_train] + [pos_y] * repeat)
                    idx = rng.permutation(len(y_use))
                    X_use, y_use = X_use[idx], y_use[idx]
                else:
                    X_use, y_use = X_scaled, y_train
            else:
                X_use, y_use = X_scaled, y_train
        else:
            X_use, y_use = X_scaled, y_train
        model = MLPClassifier(**params)
        model.fit(X_use, y_use)
    else:
        raise ValueError(f"Unknown model: {name}")

    return name, model, time.perf_counter() - start


class ModelTrainer:
    """Unified interface for model training and evaluation."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        weight_config: Optional[Dict[str, Any]] = None,
        verbose: bool = False,
        seed: int = RANDOM_STATE,
    ) -> None:
        self.config = config or MODEL_CONFIG
        self.weight_config = weight_config or CLASS_WEIGHT_CONFIG
        self.verbose, self.seed = verbose, seed
        self.models: Dict[str, Any] = {}
        self.training_times: Dict[str, float] = {}
        self.rng = np.random.default_rng(seed)

    def train_all(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_train_scaled: Optional[np.ndarray] = None,
        verbose: Optional[bool] = None,
        n_workers: int = 3,
        parallel_threshold: int = 20000,
    ) -> Tuple[Dict[str, Any], Dict[str, float]]:
        """Train all candidate models."""
        verbose = verbose if verbose is not None else self.verbose
        if len(np.unique(y_train)) < 2:
            raise ValueError("Training set has only one class")

        pos_weight = self._get_pos_weight(y_train)
        class_weight_dict = {0: 1, 1: pos_weight}
        if verbose:
            print(f"  Train: pos={(y_train == 1).sum()}, neg={(y_train == 0).sum()}, weight={pos_weight:.2f}")

        X_scaled = X_train_scaled if X_train_scaled is not None else X_train
        n_samples = len(y_train)
        use_parallel = (n_workers > 1) and (n_samples >= parallel_threshold)

        config_copy = copy.deepcopy(self.config)
        if use_parallel and "lightgbm" in config_copy:
            from .config import adjust_lightgbm_n_jobs

            config_copy["lightgbm"]["model_params"]["n_jobs"] = adjust_lightgbm_n_jobs(n_workers)

        args_list = [
            ("logistic_regression", X_train, y_train, X_scaled, pos_weight, class_weight_dict, config_copy, self.seed),
            ("lightgbm", X_train, y_train, X_scaled, pos_weight, class_weight_dict, config_copy, self.seed + 1),
            ("mlp", X_train, y_train, X_scaled, pos_weight, class_weight_dict, config_copy, self.seed + 2),
        ]

        if use_parallel:
            if verbose:
                print(f"  Parallel training: {n_workers} workers")
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                results = list(ex.map(_train_single_model, args_list))
        else:
            if verbose:
                print("  Sequential training")
            results = [_train_single_model(a) for a in args_list]

        self.models, self.training_times = {}, {}
        for name, model, elapsed in results:
            self.models[name], self.training_times[name] = model, elapsed
            if verbose:
                print(f"    {name:20s}: {elapsed:.2f}s")
        return self.models, self.training_times

    def _get_pos_weight(self, y_train: np.ndarray) -> float:
        if self.weight_config["strategy"] == "dynamic":
            n_pos, n_neg = (y_train == 1).sum(), (y_train == 0).sum()
            return float(n_neg / n_pos) if n_pos > 0 else 1.0
        return float(self.weight_config["fixed_weight"])

    def predict_proba(self, model_name: str, X: np.ndarray) -> np.ndarray:
        if model_name == "lightgbm":
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", "X does not have valid feature names")
                return self.models[model_name].predict_proba(X)[:, 1]
        return self.models[model_name].predict_proba(X)[:, 1]

    def predict_proba_timed(self, model_name: str, X: np.ndarray) -> Tuple[np.ndarray, float]:
        start = time.perf_counter()
        return self.predict_proba(model_name, X), time.perf_counter() - start

    def predict(self, model_name: str, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(model_name, X) >= threshold).astype(int)

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        X_test_scaled: Optional[np.ndarray] = None,
        threshold: Optional[float] = None,
        c_fn: float = 100.0,
        c_fp: float = 1.0,
    ) -> Dict[str, Dict[str, Any]]:
        results = {}
        for name in self.models:
            X_eval = X_test_scaled if name in ["logistic_regression", "mlp"] and X_test_scaled is not None else X_test
            y_proba = self.predict_proba(name, X_eval)
            size = get_model_size_bytes(self.models[name], name)
            entry: Dict[str, Any] = {
                "roc_auc": self._safe_metric(roc_auc_score, y_test, y_proba),
                "pr_auc": self._safe_metric(average_precision_score, y_test, y_proba),
                "recall_at_p90": recall_at_precision(y_test, y_proba, 0.9),
                "train_time": self.training_times[name],
                "model_size_bytes": size,
                "model_size_str": format_size(size),
            }
            if threshold is not None:
                y_pred = (y_proba >= threshold).astype(int)
                entry["recall"] = recall_score(y_test, y_pred, zero_division=0)
                entry["precision"] = precision_score(y_test, y_pred, zero_division=0)
            results[name] = entry
        return results

    @staticmethod
    def _safe_metric(fn, y_true, y_score):
        if len(np.unique(y_true)) < 2:
            return np.nan
        try:
            return fn(y_true, y_score)
        except (ValueError, ZeroDivisionError):
            return np.nan

    def get_model_meta(self, model_name: str) -> Dict[str, Any]:
        return self.config[model_name]["meta"]
