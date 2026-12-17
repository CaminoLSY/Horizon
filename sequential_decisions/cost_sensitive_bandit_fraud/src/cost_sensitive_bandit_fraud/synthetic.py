"""Deterministic synthetic transaction stream for fast smoke runs."""

from __future__ import annotations

import numpy as np
import pandas as pd

SECONDS_PER_DAY = 86400
_AMOUNT_MEDIANS = {"normal": 180.0, "high_risk": 220.0, "high_volume": 160.0, "cost_sensitive": 45.0}
_FRAUD_RATES = {"normal": 0.015, "high_risk": 0.065, "high_volume": 0.020, "cost_sensitive": 0.025}
_MODES = ["normal", "high_risk", "high_volume", "cost_sensitive"]


def make_synthetic_transactions(*, days: int = 12, rows_per_day: int = 500, seed: int = 7) -> pd.DataFrame:
    """Generate a schema-compatible synthetic IEEE-CIS-like transaction table.

    The generator cycles through normal, high-risk, high-volume, and
    cost-sensitive days so the scenario-aware context switches across windows.
    Labels depend on observable features plus noise, so candidate models trade
    off differently across scenarios.
    """
    rng = np.random.default_rng(seed)
    frames = []
    for day in range(days):
        mode = _MODES[day % len(_MODES)]
        n = rows_per_day * (2 if mode == "high_volume" else 1)
        fraud_rate = _FRAUD_RATES[mode]
        amount = rng.lognormal(mean=np.log(_AMOUNT_MEDIANS[mode]), sigma=0.8, size=n)
        c1 = rng.normal(0.0, 1.0, size=n)
        c2 = rng.normal(0.0, 1.0, size=n)
        signal = 1.1 * c1 - 0.7 * c2 + 0.6 * np.log1p(amount) / 5.0
        threshold = np.quantile(signal, 1.0 - fraud_rate)
        is_fraud = (signal + rng.logistic(0.0, 0.6, size=n) > threshold).astype(int)
        frames.append(
            pd.DataFrame(
                {
                    "TransactionDT": day * SECONDS_PER_DAY + rng.integers(0, SECONDS_PER_DAY, size=n),
                    "TransactionAmt": amount.astype(np.float32),
                    "ProductCD": rng.choice(["W", "C", "R", "H", "S"], size=n),
                    "card4": rng.choice(["visa", "mastercard", "discover", "american express"], size=n),
                    "card6": rng.choice(["debit", "credit"], size=n),
                    "M1": rng.choice(["T", "F"], size=n),
                    "M2": rng.choice(["T", "F"], size=n),
                    "M3": rng.choice(["T", "F"], size=n),
                    "M4": rng.choice(["M0", "M1", "M2"], size=n),
                    "P_emaildomain": rng.choice(
                        ["gmail.com", "yahoo.com", "hotmail.com", "anonymous.com"], size=n, p=[0.45, 0.25, 0.2, 0.1]
                    ),
                    "C1": c1.astype(np.float32),
                    "C2": c2.astype(np.float32),
                    "C3": rng.normal(0.0, 1.0, size=n).astype(np.float32),
                    "D1": rng.normal(1.0, 0.5, size=n).astype(np.float32),
                    "D2": rng.normal(2.0, 0.8, size=n).astype(np.float32),
                    "V1": rng.normal(0.0, 1.0, size=n).astype(np.float32),
                    "V2": rng.normal(0.0, 1.0, size=n).astype(np.float32),
                    "isFraud": is_fraud,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
