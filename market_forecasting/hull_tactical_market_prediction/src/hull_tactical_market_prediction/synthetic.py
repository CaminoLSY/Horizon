"""Deterministic synthetic market-feature table for smoke runs and tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

_FEATURE_GROUPS = {
    "D": 9,
    "E": 20,
    "I": 9,
    "M": 18,
    "P": 13,
    "S": 12,
    "V": 13,
}


def make_synthetic_market(days: int = 160, seed: int = 5) -> pd.DataFrame:
    """Generate anonymized daily features and a target driven by lagged signals."""
    rng = np.random.default_rng(seed)
    data: dict[str, np.ndarray] = {"date_id": np.arange(days)}
    latent = np.zeros(days)
    shock = rng.normal(0.0, 1.0, size=days)
    for t in range(1, days):
        latent[t] = 0.85 * latent[t - 1] + 0.25 * shock[t]
    for group, count in _FEATURE_GROUPS.items():
        for i in range(1, count + 1):
            base = rng.normal(0.0, 1.0, size=days)
            values = np.empty(days)
            values[0] = base[0]
            for t in range(1, days):
                values[t] = 0.6 * values[t - 1] + 0.4 * base[t]
            if i <= 2:
                values = values + latent
            data[f"{group}{i}"] = values.astype(np.float32)
    signal = 0.012 * latent + 0.006 * np.roll(latent, 1) - 0.004 * np.roll(latent, 3)
    target = signal + rng.normal(0.0, 0.006, size=days)
    data["forward_returns"] = (target + 0.001).astype(np.float32)
    data["risk_free_rate"] = np.full(days, 0.001, dtype=np.float32)
    data["market_forward_excess_returns"] = target.astype(np.float32)
    return pd.DataFrame(data)
