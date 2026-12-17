"""Purged, embargoed time-series cross-validation splits (new in this refactor)."""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np


def purged_time_series_splits(
    n_samples: int,
    n_splits: int = 4,
    embargo: int = 10,
    min_train: int = 200,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield expanding-window (train_idx, val_idx) splits with a purge gap.

    The rows in ``(train_end, val_start)`` are excluded from both sides, so a
    validation period never overlaps or directly abuts the training block.
    """
    if n_samples <= 0:
        return
    fold_size = max(1, (n_samples - min_train) // n_splits)
    for fold in range(n_splits):
        train_end = min_train + fold * fold_size
        val_start = train_end + max(0, embargo)
        val_end = min(n_samples, val_start + fold_size)
        if train_end <= 1 or val_start >= val_end:
            break
        yield np.arange(0, train_end), np.arange(val_start, val_end)


def return_to_allocation(prediction: float, bound: float = 0.006, scale: float = 3.0) -> float:
    """Map a predicted excess return to a bounded tactical allocation in (0, 2)."""
    clipped = float(np.clip(prediction, -bound, bound))
    normalized = clipped / bound if bound > 0 else 0.0
    return float(np.tanh(normalized * scale) + 1.0)
