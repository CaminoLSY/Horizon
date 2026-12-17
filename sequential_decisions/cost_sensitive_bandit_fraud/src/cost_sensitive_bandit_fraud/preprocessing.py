"""Data preprocessing for fraud detection.

Transforms raw transaction data into feature matrices.
Supports 'tree' (no scaling) and 'deep' (with StandardScaler) model types.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from .config import DEFAULT_PREPROCESS_CONFIG as PREPROCESS_CONFIG
from .config import SECONDS_PER_DAY, SECONDS_PER_HOUR

warnings.filterwarnings("ignore", category=FutureWarning)

__all__ = ["FraudDataPreprocessor"]


class FraudDataPreprocessor:
    """Fraud detection data preprocessor with fit/transform API."""

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or PREPROCESS_CONFIG
        self.columns_to_drop_: Optional[List[str]] = None
        self.dropped_by_missing_: Optional[List[str]] = None
        self.dropped_manual_: Optional[List[str]] = None
        self.median_values_: Optional[Dict[str, float]] = None
        self.categorical_fill_value_: Optional[str] = None
        self.frequency_maps_: Optional[Dict[str, Dict[str, float]]] = None
        self.onehot_categories_: Optional[Dict[str, List[str]]] = None
        self.feature_names_: Optional[List[str]] = None
        self.scaler_: Optional[StandardScaler] = None
        self.model_type_: Optional[str] = None
        self.numeric_cols_: Optional[List[str]] = None
        self.categorical_cols_: Optional[List[str]] = None
        self.is_fitted_: bool = False

    def fit(
        self, df: pd.DataFrame, y: Optional[np.ndarray] = None, identity_df: Optional[pd.DataFrame] = None
    ) -> "FraudDataPreprocessor":
        if df.empty:
            raise ValueError("Input DataFrame is empty.")
        df = self._maybe_merge_identity(df, identity_df)
        self._fit_drop_columns(df)
        df_reduced = df[[c for c in df.columns if c not in self.columns_to_drop_]].copy()
        df_reduced = self._transform_time_features(df_reduced)
        self._identify_column_types(df_reduced)
        self._fit_missing_fill(df_reduced)
        self._fit_frequency_encoding(df_reduced)
        self._fit_onehot_encoding(df_reduced)
        self.is_fitted_ = True
        return self

    def transform(
        self, df: pd.DataFrame, model_type: str = "tree", identity_df: Optional[pd.DataFrame] = None
    ) -> Tuple[np.ndarray, List[str]]:
        if not self.is_fitted_:
            raise ValueError("Call fit() first.")
        if model_type not in ("tree", "deep"):
            raise ValueError(f"model_type must be 'tree' or 'deep', got: {model_type}")
        if self.model_type_ is None:
            self.model_type_ = model_type

        df = self._maybe_merge_identity(df, identity_df)
        df = df[[c for c in df.columns if c not in self.columns_to_drop_]].copy()
        df = (
            df.pipe(self._transform_time_features)
            .pipe(self._transform_frequency_encoding)
            .pipe(self._transform_missing_fill)
            .pipe(self._transform_onehot_encoding)
        )
        if "isFraud" in df.columns:
            df = df.drop(columns=["isFraud"])
        df = self._align_columns(df)

        obj_cols = df.select_dtypes(include=["object"]).columns.tolist()
        if obj_cols:
            raise ValueError(f"Object columns after preprocessing: {obj_cols}")

        X = df.values.astype(np.float32)
        if model_type == "deep":
            X = self._transform_scaling(X, df.columns.tolist())
        if not np.isfinite(X).all():
            bad = [c for i, c in enumerate(self.feature_names_) if not np.isfinite(X[:, i]).all()]
            raise ValueError(f"Non-finite values in: {bad}")
        return X, self.feature_names_

    def fit_transform(
        self,
        df: pd.DataFrame,
        y: Optional[np.ndarray] = None,
        model_type: str = "tree",
        identity_df: Optional[pd.DataFrame] = None,
    ) -> Tuple[np.ndarray, List[str]]:
        return self.fit(df, y, identity_df).transform(df, model_type, identity_df)

    def _fit_drop_columns(self, df: pd.DataFrame) -> None:
        cfg = self.config["drop_columns"]
        missing = df.isnull().mean()
        high_miss = set(missing[missing > cfg["by_missing_rate"]].index) - {"isFraud"}
        manual = (set(cfg.get("manual_drop", [])) & set(df.columns)) - {"isFraud"}
        self.dropped_by_missing_ = sorted(high_miss)
        self.dropped_manual_ = sorted(manual)
        self.columns_to_drop_ = sorted(high_miss | manual)

    def _identify_column_types(self, df: pd.DataFrame) -> None:
        exclude = {"isFraud", self.config["time_features"]["base_col"], "day"}
        sub = df.drop(columns=list(exclude & set(df.columns)), errors="ignore")
        self.categorical_cols_ = sub.select_dtypes(include=["object"]).columns.tolist()
        self.numeric_cols_ = sub.select_dtypes(include=[np.number]).columns.tolist()

    def _fit_missing_fill(self, df: pd.DataFrame) -> None:
        cols = [c for c in self.numeric_cols_ if c in df.columns]
        self.median_values_ = df[cols].median().to_dict()
        self.categorical_fill_value_ = self.config["missing_fill"]["categorical"]

    def _fit_frequency_encoding(self, df: pd.DataFrame) -> None:
        self.frequency_maps_ = {}
        for col in self.config["encoding"].get("frequency_cols", []):
            if col not in df.columns:
                continue
            freq = df[col].value_counts()
            freq = freq[freq >= self.config["encoding"].get("frequency_min_count", 100)]
            mx = freq.max() if len(freq) > 0 else 0
            self.frequency_maps_[col] = (freq / mx).to_dict() if mx > 0 else {}

    def _fit_onehot_encoding(self, df: pd.DataFrame) -> None:
        self.onehot_categories_ = {}
        fill = self.categorical_fill_value_
        for col in self.config["encoding"].get("onehot_cols", []):
            if col in df.columns:
                cats = set(df[col].dropna().unique()) | {fill}
                self.onehot_categories_[col] = sorted(cats, key=str)

    def _transform_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        tcol = self.config["time_features"]["base_col"]
        if tcol not in df.columns:
            return df
        extract = set(self.config["time_features"].get("extract", []))
        if not extract:
            if self.config["time_features"].get("drop_original", False):
                df = df.drop(columns=[tcol])
            return df

        tv = df[tcol].values
        new_cols = {}
        # 预计算所需的中间变量
        sec_in_day = tv % SECONDS_PER_DAY
        days = tv // SECONDS_PER_DAY

        if "hour" in extract:
            new_cols["hour"] = sec_in_day // SECONDS_PER_HOUR
        if "day_of_week" in extract:
            new_cols["day_of_week"] = days % 7
        if "is_weekend" in extract:
            new_cols["is_weekend"] = ((days % 7) >= 5).astype(np.int8)
        if new_cols:
            df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
        if self.config["time_features"].get("drop_original", False):
            df = df.drop(columns=[tcol])
        return df

    def _transform_frequency_encoding(self, df: pd.DataFrame) -> pd.DataFrame:
        for col, fmap in self.frequency_maps_.items():
            if col in df.columns:
                df = df.assign(**{col: df[col].map(fmap).fillna(0).astype(np.float32)})
        return df

    def _transform_missing_fill(self, df: pd.DataFrame) -> pd.DataFrame:
        num_fill = {c: v for c, v in self.median_values_.items() if c in df.columns}
        if num_fill:
            df = df.fillna(num_fill)
        freq_cols = set(self.config["encoding"].get("frequency_cols", []))
        cat_fill = [c for c in self.categorical_cols_ if c in df.columns and c not in freq_cols]
        if cat_fill:
            df = df.fillna({c: self.categorical_fill_value_ for c in cat_fill})
        return df

    def _transform_onehot_encoding(self, df: pd.DataFrame) -> pd.DataFrame:
        drop = []
        new_columns = {}
        for col, cats in self.onehot_categories_.items():
            if col not in df.columns:
                continue
            vals = df[col].fillna(self.categorical_fill_value_)
            for cat in cats:
                safe = str(cat).replace(" ", "_").replace("/", "_").replace("\\", "_")[:50]
                new_columns[f"{col}_{safe}"] = (vals == cat).astype(np.int8)
            drop.append(col)
        if new_columns:
            df = pd.concat([df, pd.DataFrame(new_columns, index=df.index)], axis=1)
        if drop:
            df = df.drop(columns=drop)
        return df

    def _align_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.feature_names_ is None:
            self.feature_names_ = [c for c in df.columns if c != "isFraud"]
        missing = [c for c in self.feature_names_ if c not in df.columns]
        if missing:
            df = pd.concat([df, pd.DataFrame(0, index=df.index, columns=missing, dtype=np.float32)], axis=1)
        return df[self.feature_names_]

    def _transform_scaling(self, X: np.ndarray, columns: List[str]) -> np.ndarray:
        cfg = self.config["scaling"].get("deep_models", {})
        if not cfg:
            return X
        log_cols = cfg.get("log_cols", [])
        if log_cols:
            idx = [columns.index(c) for c in log_cols if c in set(columns)]
            if idx:
                X[:, idx] = np.log1p(np.clip(X[:, idx], 0, None))
        if cfg.get("method") == "standard":
            if self.scaler_ is None:
                self.scaler_ = StandardScaler()
                X = self.scaler_.fit_transform(X)
            else:
                X = self.scaler_.transform(X)
        return X.astype(np.float32)

    def _maybe_merge_identity(self, df: pd.DataFrame, identity_df: Optional[pd.DataFrame]) -> pd.DataFrame:
        if not self.config.get("use_identity", False) or identity_df is None or identity_df.empty:
            return df
        key = "TransactionID"
        if key not in df.columns or key not in identity_df.columns:
            return df
        return df.merge(identity_df.drop_duplicates(subset=[key]), on=key, how="left")

    def get_params(self) -> Dict[str, Any]:
        return {
            "columns_to_drop": self.columns_to_drop_,
            "median_values": self.median_values_,
            "frequency_maps": self.frequency_maps_,
            "onehot_categories": self.onehot_categories_,
            "feature_names": self.feature_names_,
            "is_fitted": self.is_fitted_,
        }

    def __repr__(self) -> str:
        status = "fitted" if self.is_fitted_ else "not fitted"
        n = len(self.feature_names_) if self.feature_names_ else 0
        return f"FraudDataPreprocessor({status}, n_features={n})"
