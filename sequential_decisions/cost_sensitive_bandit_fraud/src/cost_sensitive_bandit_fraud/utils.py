"""Utility functions for timing, seed management, and file I/O."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

__all__ = [
    "RANDOM_STATE",
    "set_global_seed",
    "Timer",
    "save_config",
    "save_results",
    "save_window_details",
    "ensure_dir",
    "format_duration",
]

try:
    from .config import RANDOM_STATE
except ImportError:
    RANDOM_STATE: int = 42


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.2f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}min"
    return f"{seconds / 3600:.1f}h"


class Timer:
    """Context manager for timing code blocks."""

    def __init__(self, name: Optional[str] = None, verbose: bool = False) -> None:
        self.name, self.verbose = name, verbose
        self.start, self.elapsed = 0.0, 0.0

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args: Any) -> None:
        self.elapsed = time.perf_counter() - self.start
        if self.verbose and self.name:
            print(f"{self.name}: {self.elapsed_str}")

    @property
    def elapsed_str(self) -> str:
        return format_duration(self.elapsed)


def ensure_dir(path: Union[str, Path]) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_config(config: Dict[str, Any], output_dir: Union[str, Path], filename: str = "experiment_config.json") -> Path:
    def convert(obj: Any) -> Any:
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [convert(v) for v in obj]
        return obj

    path = ensure_dir(output_dir) / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(convert(config), f, indent=2, ensure_ascii=False)
    return path


def save_results(
    summary: Dict[str, Dict[str, Any]], output_dir: Union[str, Path], filename: str = "experiment_results.csv"
) -> Path:
    rows = []
    for method, data in summary.items():
        if method == "oracle":
            continue
        c = data.get("selection_counts", {})
        rows.append(
            {
                "method": method,
                "total_reward": data.get("total_reward", 0),
                "avg_reward": data.get("avg_reward", 0),
                "LR_count": c.get("logistic_regression", 0),
                "LGB_count": c.get("lightgbm", 0),
                "MLP_count": c.get("mlp", 0),
            }
        )
    path = ensure_dir(output_dir) / filename
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def save_window_details(
    window_results: List[Dict[str, Any]],
    context_features: List[str],
    model_names: List[str],
    output_dir: Union[str, Path],
    filename: str = "window_details.csv",
) -> Path:
    rows = []
    for wr in window_results:
        row = {
            "window": wr["window"],
            "train_start": wr.get("train_start"),
            "train_end": wr.get("train_end"),
            "test_end": wr.get("test_end"),
            "n_train": wr.get("n_train"),
            "n_test": wr.get("n_test"),
            "fraud_rate_train": wr.get("fraud_rate_train"),
            "fraud_rate_test": wr.get("fraud_rate_test"),
        }
        ctx = wr.get("context", [])
        for i, feat in enumerate(context_features):
            if i < len(ctx):
                row[f"context_{feat}"] = ctx[i]
        for name in model_names:
            row[f"reward_{name}"] = wr.get("model_rewards", {}).get(name, 0)
        for method, sel in wr.get("selections", {}).items():
            row[f"selection_{method}"] = sel
        rows.append(row)
    path = ensure_dir(output_dir) / filename
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
