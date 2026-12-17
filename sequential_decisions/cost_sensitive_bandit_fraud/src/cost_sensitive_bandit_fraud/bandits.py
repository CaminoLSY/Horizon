"""MAB framework for dynamic model selection in fraud detection.

Implements Linear/Simple Thompson Sampling with scenario-aware cost adjustment.
Context: 4D vector [is_high_risk, is_high_volume, is_cost_sensitive, intercept].
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .config import (
    DEFAULT_REWARD_CONFIG as REWARD_CONFIG,
)
from .config import (
    MODEL_NAMES,
    RANDOM_STATE,
    SCENARIO_THRESHOLDS,
)

warnings.filterwarnings("ignore", category=FutureWarning)

EPS_STD = 1e-8
EPS_COV = 1e-6
MIN_NOISE_SAMPLES = 3
MIN_NOISE_VAR = 0.01
LEGACY_CONTINUOUS_DIM = 6

__all__ = [
    "get_bayes_threshold",
    "compute_interpretability_score",
    "extract_context",
    "get_scenario_from_context",
    "compute_reward",
    "ContextNormalizer",
    "RewardNormalizer",
    "SimpleThompsonSampling",
    "LinearThompsonSampling",
    "MABModelSelector",
    "BaselineBase",
    "AlwaysBestBaseline",
    "RandomBaseline",
    "RoundRobinBaseline",
    "OracleBaseline",
]


def get_bayes_threshold(c_fn: float, c_fp: float) -> float:
    """Calculate Bayes-optimal threshold: c_fp / (c_fn + c_fp)."""
    c_fn, c_fp = max(float(c_fn), 0.0), max(float(c_fp), 0.0)
    return c_fp / (c_fn + c_fp) if (c_fn + c_fp) > 0 else 0.5


def compute_interpretability_score(
    model: Any, model_name: str, feature_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """Compute model interpretability metrics."""
    result = {"model_name": model_name, "interpretability_score": 0.0, "details": {}}
    if model_name == "logistic_regression":
        coef = model.coef_.flatten()
        result["interpretability_score"] = 1.0
        result["details"] = {"coef_mean": float(np.mean(np.abs(coef))), "n_features": len(coef)}
    elif model_name == "lightgbm":
        result["interpretability_score"] = 0.6
        result["details"] = {"n_estimators": model.n_estimators_}
    elif model_name == "mlp":
        result["interpretability_score"] = 0.2
        n_params = sum(w.size for w in model.coefs_) + sum(b.size for b in model.intercepts_)
        result["details"] = {"n_params": int(n_params)}
    return result


def extract_context(df: pd.DataFrame, time_col: str = "TransactionDT") -> np.ndarray:
    """Extract 4D context vector: [is_high_risk, is_high_volume, is_cost_sensitive, intercept]."""
    required = ["isFraud", "TransactionAmt"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    fraud_rate = float(df["isFraud"].mean())
    n_samples = len(df)
    avg_amount = float(df["TransactionAmt"].median())

    is_high_risk = 1.0 if fraud_rate >= SCENARIO_THRESHOLDS["fraud_rate_high"] else 0.0
    is_high_volume = 1.0 if n_samples >= SCENARIO_THRESHOLDS["volume_high"] else 0.0
    is_cost_sensitive = 1.0 if avg_amount <= SCENARIO_THRESHOLDS.get("amount_low", 150.0) else 0.0

    return np.array([is_high_risk, is_high_volume, is_cost_sensitive, 1.0], dtype=np.float64)


def get_scenario_from_context(context: np.ndarray) -> str:
    """Determine scenario from context. Priority: high_risk > high_volume > cost_sensitive > normal."""
    if len(context) == 4:
        is_high_risk, is_high_volume, is_cost_sensitive = context[0] > 0.5, context[1] > 0.5, context[2] > 0.5
    elif len(context) >= 10:
        # Legacy 10D context: [0-5]=continuous, [6-8]=scenario flags, [9]=bias
        is_high_risk, is_high_volume, is_cost_sensitive = context[6] > 0.5, context[7] > 0.5, context[8] > 0.5
    else:
        return "normal"

    if is_high_risk:
        return "high_risk"
    if is_high_volume:
        return "high_volume"
    if is_cost_sensitive:
        return "cost_sensitive"
    return "normal"


def compute_reward(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_meta: Dict[str, float],
    config: Optional[Dict[str, Any]] = None,
    context: Optional[np.ndarray] = None,
    n_samples: Optional[int] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Compute reward (negative cost per transaction) with scenario-aware adjustment."""
    config = config or REWARD_CONFIG
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)

    TP = int(((y_pred == 1) & (y_true == 1)).sum())
    FP = int(((y_pred == 1) & (y_true == 0)).sum())
    TN = int(((y_pred == 0) & (y_true == 0)).sum())
    FN = int(((y_pred == 0) & (y_true == 1)).sum())
    N = len(y_true)

    if N == 0:
        return 0.0, {
            "TP": 0,
            "FP": 0,
            "TN": 0,
            "FN": 0,
            "N": 0,
            "cost_per_txn": 0.0,
            "reward": 0.0,
            "scenario": "normal",
        }

    n_inference = n_samples if (n_samples is not None and n_samples > 0) else N
    scenario, training_mult, inference_mult = "normal", 1.0, 1.0
    cost_multiplier: Union[float, Dict[str, float]] = 1.0

    if context is not None:
        scenario = get_scenario_from_context(context)
        multipliers = config.get("scenario_cost_multipliers", {})
        sm = multipliers.get(scenario, 1.0)
        if isinstance(sm, dict):
            training_mult = float(sm.get("training", 1.0))
            inference_mult = float(sm.get("inference", 1.0))
            cost_multiplier = {"training": training_mult, "inference": inference_mult}
        else:
            training_mult = inference_mult = float(sm)
            cost_multiplier = float(sm)

    cls_cost = (FN * config["c_fn"] + FP * config["c_fp"]) / N

    if config.get("include_model_cost"):
        scale = float(config.get("time_cost_scale", 1.0))
        train_w = config.get("training_cost_weight", config.get("model_cost_weight", 0.01))
        infer_w = config.get("inference_cost_weight", config.get("model_cost_weight", 0.01))

        base_train = model_meta.get("training_cost", 0) * scale * train_w
        base_infer = model_meta.get("inference_cost", 0) * scale * infer_w
        if n_inference and n_inference != N:
            base_infer = base_infer * (N / n_inference)
        model_cost_total = base_train * training_mult + base_infer * inference_mult
    else:
        model_cost_total = 0.0

    interp_bonus = (
        model_meta.get("interpretability", 0.5) * config.get("interpretability_weight", 0.1)
        if config.get("include_interpretability")
        else 0.0
    )

    model_cost = model_cost_total / N
    cost_per_txn = cls_cost + model_cost - interp_bonus
    reward = -cost_per_txn

    return reward, {
        "TP": TP,
        "FP": FP,
        "TN": TN,
        "FN": FN,
        "N": N,
        "n_samples_inference": n_inference,
        "cost_per_txn": cost_per_txn,
        "cls_cost": cls_cost,
        "model_cost": model_cost,
        "model_cost_total": model_cost_total,
        "cost_multiplier": cost_multiplier,
        "scenario": scenario,
        "reward": reward,
    }


class ContextNormalizer:
    """Online context normalizer using Welford's algorithm."""

    def __init__(self, n_continuous: int = 0) -> None:
        self.n, self.n_continuous = 0, n_continuous
        self.mean_: Optional[np.ndarray] = None
        self.M2_: Optional[np.ndarray] = None
        self.is_fitted_ = False

    def partial_fit(self, context: np.ndarray) -> "ContextNormalizer":
        context = np.asarray(context).flatten()[: self.n_continuous]
        if self.mean_ is None:
            self.mean_ = np.zeros(self.n_continuous, dtype=np.float64)
            self.M2_ = np.zeros(self.n_continuous, dtype=np.float64)
        self.n += 1
        delta = context - self.mean_
        self.mean_ += delta / self.n
        self.M2_ += delta * (context - self.mean_)
        self.is_fitted_ = True
        return self

    def fit(self, contexts: np.ndarray) -> "ContextNormalizer":
        for ctx in np.atleast_2d(contexts):
            self.partial_fit(ctx)
        return self

    def transform(self, context: np.ndarray) -> np.ndarray:
        context = np.asarray(context).flatten()
        if not self.is_fitted_ or self.n < 2 or self.n_continuous == 0:
            return context
        std = np.sqrt(self.M2_ / (self.n - 1))
        std[std < EPS_STD] = 1.0
        result = context.copy()
        k = min(self.n_continuous, len(result))
        if k > 0 and self.mean_ is not None:
            result[:k] = (context[:k] - self.mean_[:k]) / std[:k]
        return result


class RewardNormalizer:
    """Online reward normalizer using Welford's algorithm."""

    def __init__(self, min_samples: int = 3) -> None:
        self.n, self.mean_, self.M2_, self.min_samples = 0, 0.0, 0.0, min_samples

    def update(self, reward: float) -> None:
        self.n += 1
        delta = reward - self.mean_
        self.mean_ += delta / self.n
        self.M2_ += delta * (reward - self.mean_)

    def normalize(self, reward: float) -> float:
        if self.n < self.min_samples:
            return reward
        var = self.M2_ / (self.n - 1) if self.n > 1 else 1.0
        std = np.sqrt(var) if var > EPS_STD else 1.0
        return (reward - self.mean_) / std

    def get_stats(self) -> Dict[str, float]:
        var = self.M2_ / (self.n - 1) if self.n > 1 else 0.0
        return {"n": self.n, "mean": self.mean_, "std": np.sqrt(var) if var > 0 else 0.0}


class SimpleThompsonSampling:
    """Simple Thompson Sampling with Normal-Gamma conjugate prior."""

    def __init__(
        self,
        n_arms: int,
        prior_mu: float = 0.0,
        prior_kappa: float = 1.0,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        seed: Optional[int] = None,
    ) -> None:
        self.n_arms = n_arms
        self.mu = np.ones(n_arms) * prior_mu
        self.kappa = np.ones(n_arms) * prior_kappa
        self.alpha = np.ones(n_arms) * prior_alpha
        self.beta = np.ones(n_arms) * prior_beta
        self.n_pulls = np.zeros(n_arms, dtype=int)
        self.rng = np.random.default_rng(seed)

    def select_arm(self, context: Optional[np.ndarray] = None) -> int:
        samples = []
        for arm in range(self.n_arms):
            tau = self.rng.gamma(self.alpha[arm], 1.0 / self.beta[arm])
            mu_sample = self.rng.normal(self.mu[arm], 1.0 / np.sqrt(self.kappa[arm] * tau))
            samples.append(mu_sample)
        return int(np.argmax(samples))

    def update(self, arm: int, reward: float, context: Optional[np.ndarray] = None) -> None:
        k0, m0, a0, b0 = self.kappa[arm], self.mu[arm], self.alpha[arm], self.beta[arm]
        self.kappa[arm] = k0 + 1
        self.mu[arm] = (k0 * m0 + reward) / self.kappa[arm]
        self.alpha[arm] = a0 + 0.5
        self.beta[arm] = b0 + 0.5 * (k0 / self.kappa[arm]) * (reward - m0) ** 2
        self.n_pulls[arm] += 1


class LinearThompsonSampling:
    """Linear Thompson Sampling with Bayesian linear regression and adaptive noise."""

    def __init__(
        self,
        n_arms: int,
        context_dim: int,
        lambda_prior: float = 0.01,
        noise_var: float = 0.1,
        seed: Optional[int] = None,
        exploration_bonus: float = 0.1,
    ) -> None:
        self.n_arms, self.context_dim = n_arms, context_dim
        self.noise_var, self.exploration_bonus = noise_var, exploration_bonus
        self.B = [lambda_prior * np.eye(context_dim) for _ in range(n_arms)]
        self.f = [np.zeros(context_dim) for _ in range(n_arms)]
        self.mu = [np.zeros(context_dim) for _ in range(n_arms)]
        self.n_updates = np.zeros(n_arms, dtype=int)
        self.total_updates = 0
        self.rng = np.random.default_rng(seed)
        self._reward_sum = np.zeros(n_arms)
        self._reward_sq_sum = np.zeros(n_arms)

    def _get_adaptive_noise_var(self, arm: int) -> float:
        if self.n_updates[arm] < MIN_NOISE_SAMPLES:
            return self.noise_var
        n = self.n_updates[arm]
        mean = self._reward_sum[arm] / n
        var = max(0.0, (self._reward_sq_sum[arm] / n) - mean**2)
        return max(var, MIN_NOISE_VAR)

    def select_arm(self, context: np.ndarray) -> int:
        context = np.asarray(context).flatten()
        sampled = []
        for arm in range(self.n_arms):
            nv = self._get_adaptive_noise_var(arm)
            try:
                L = np.linalg.cholesky(self.B[arm])
                z = self.rng.standard_normal(self.context_dim)
                theta = self.mu[arm] + np.sqrt(nv) * np.linalg.solve(L.T, z)
            except np.linalg.LinAlgError:
                Sigma = nv * np.linalg.pinv(self.B[arm]) + EPS_COV * np.eye(self.context_dim)
                theta = self.rng.multivariate_normal(self.mu[arm], Sigma)
            exp_reward = float(context @ theta)
            if self.exploration_bonus > 0 and self.total_updates > 0:
                exp_reward += self.exploration_bonus * np.sqrt(
                    np.log(self.total_updates + 1) / (self.n_updates[arm] + 1)
                )
            sampled.append(exp_reward)
        return int(np.argmax(sampled))

    def update(self, arm: int, reward: float, context: np.ndarray) -> None:
        context = np.asarray(context).flatten()
        # Use historical reward stats for current noise estimate.
        nv = self._get_adaptive_noise_var(arm)
        self.B[arm] += np.outer(context, context) / nv
        self.f[arm] += context * reward / nv
        try:
            self.mu[arm] = np.linalg.solve(self.B[arm], self.f[arm])
        except np.linalg.LinAlgError:
            self.mu[arm] = np.linalg.lstsq(self.B[arm], self.f[arm], rcond=None)[0]
        self._reward_sum[arm] += reward
        self._reward_sq_sum[arm] += reward**2
        self.n_updates[arm] += 1
        self.total_updates += 1

    def get_weights(self) -> Dict[int, np.ndarray]:
        return {arm: self.mu[arm].copy() for arm in range(self.n_arms)}


class MABModelSelector:
    """MAB model selector with warmup mechanism."""

    def __init__(
        self,
        bandit_type: str = "linear",
        context_dim: int = 4,
        reward_config: Optional[Dict[str, Any]] = None,
        model_names: Optional[List[str]] = None,
        warmup_rounds: int = 1,
        seed: Optional[int] = RANDOM_STATE,
        normalize_rewards: bool = False,
        exploration_bonus: float = 0.1,
    ) -> None:
        self.bandit_type, self.context_dim = bandit_type, context_dim
        self.reward_config = reward_config or REWARD_CONFIG
        self.model_names = model_names or MODEL_NAMES
        self.n_arms = len(self.model_names)
        self.warmup_rounds, self.normalize_rewards = warmup_rounds, normalize_rewards

        n_continuous = LEGACY_CONTINUOUS_DIM if context_dim >= 10 else 0
        self.context_normalizer = ContextNormalizer(n_continuous=n_continuous)

        if bandit_type == "linear":
            self.bandit = LinearThompsonSampling(
                self.n_arms,
                context_dim,
                lambda_prior=0.01,
                noise_var=0.1,
                seed=seed,
                exploration_bonus=exploration_bonus,
            )
        else:
            self.bandit = SimpleThompsonSampling(self.n_arms, prior_mu=-1.0, prior_kappa=0.1, seed=seed)

        self.reward_normalizer = RewardNormalizer(min_samples=3)
        self.selection_history: List[int] = []
        self.reward_history: List[float] = []
        self.scenario_history: List[str] = []
        self.arm_counts = np.zeros(self.n_arms, dtype=int)

    def select_model(self, context: np.ndarray) -> Tuple[int, str]:
        if len(self.selection_history) < self.warmup_rounds * self.n_arms:
            arm = int(np.argmin(self.arm_counts))
        else:
            arm = self.bandit.select_arm(self.context_normalizer.transform(context))
        return arm, self.model_names[arm]

    def update(
        self,
        arm: int,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_meta: Dict[str, float],
        context: np.ndarray,
        n_samples: Optional[int] = None,
    ) -> None:
        reward, details = compute_reward(
            y_true, y_pred, model_meta, self.reward_config, context=context, n_samples=n_samples
        )
        self.context_normalizer.partial_fit(context)

        reward_for_bandit = reward
        if self.normalize_rewards:
            self.reward_normalizer.update(reward)
            reward_for_bandit = self.reward_normalizer.normalize(reward)

        self.bandit.update(arm, reward_for_bandit, self.context_normalizer.transform(context))
        self.selection_history.append(arm)
        self.reward_history.append(reward)
        self.scenario_history.append(details.get("scenario", "normal"))
        self.arm_counts[arm] += 1

    def fit_context_normalizer(self, contexts: np.ndarray) -> None:
        self.context_normalizer.fit(contexts)

    def get_cumulative_reward(self) -> np.ndarray:
        return np.cumsum(self.reward_history)

    def get_selection_counts(self) -> Dict[str, int]:
        counts = np.bincount(self.selection_history, minlength=self.n_arms)
        return dict(zip(self.model_names, counts.tolist()))

    def get_summary(self) -> Dict[str, Any]:
        summary = {
            "n_rounds": len(self.selection_history),
            "total_reward": sum(self.reward_history),
            "avg_reward": np.mean(self.reward_history) if self.reward_history else 0,
            "selection_counts": self.get_selection_counts(),
        }
        if self.scenario_history:
            sc, sr = {}, {}
            for s, r in zip(self.scenario_history, self.reward_history):
                sc[s] = sc.get(s, 0) + 1
                sr.setdefault(s, []).append(r)
            summary["scenario_counts"] = sc
            summary["scenario_avg_rewards"] = {s: np.mean(r) for s, r in sr.items()}
        return summary

    def get_context_weights(self) -> Dict[str, np.ndarray]:
        if self.bandit_type != "linear":
            return {}
        return {self.model_names[arm]: w for arm, w in self.bandit.get_weights().items()}


class BaselineBase:
    """Base class for all baselines."""

    def __init__(self, model_names: Optional[List[str]] = None, reward_config: Optional[Dict[str, Any]] = None) -> None:
        self.model_names = model_names or MODEL_NAMES
        self.reward_config = reward_config or REWARD_CONFIG
        self.selection_history: List[int] = []
        self.reward_history: List[float] = []

    def _update_history(
        self,
        arm: int,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_meta: Dict[str, float],
        context: Optional[np.ndarray],
        n_samples: Optional[int],
    ) -> None:
        reward, _ = compute_reward(y_true, y_pred, model_meta, self.reward_config, context=context, n_samples=n_samples)
        self.selection_history.append(arm)
        self.reward_history.append(reward)

    def get_cumulative_reward(self) -> np.ndarray:
        return np.cumsum(self.reward_history)

    def get_selection_counts(self) -> Dict[str, int]:
        counts = np.bincount(self.selection_history, minlength=len(self.model_names))
        return dict(zip(self.model_names, counts.tolist()))

    def get_summary(self) -> Dict[str, Any]:
        return {
            "n_rounds": len(self.selection_history),
            "total_reward": sum(self.reward_history),
            "avg_reward": np.mean(self.reward_history) if self.reward_history else 0,
            "selection_counts": self.get_selection_counts(),
        }


class AlwaysBestBaseline(BaselineBase):
    """Always select a fixed model."""

    def __init__(
        self, best_arm: int, model_names: Optional[List[str]] = None, reward_config: Optional[Dict[str, Any]] = None
    ) -> None:
        super().__init__(model_names, reward_config)
        self.best_arm = best_arm

    def select_model(self, context: Optional[np.ndarray] = None) -> Tuple[int, str]:
        return self.best_arm, self.model_names[self.best_arm]

    def update(
        self,
        arm: int,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_meta: Dict[str, float],
        context: Optional[np.ndarray] = None,
        n_samples: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        self._update_history(arm, y_true, y_pred, model_meta, context, n_samples)


class RandomBaseline(BaselineBase):
    """Random model selection."""

    def __init__(
        self,
        n_arms: int = 3,
        model_names: Optional[List[str]] = None,
        seed: Optional[int] = None,
        reward_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(model_names, reward_config)
        self.n_arms = n_arms
        self.rng = np.random.default_rng(seed)

    def select_model(self, context: Optional[np.ndarray] = None) -> Tuple[int, str]:
        arm = int(self.rng.integers(self.n_arms))
        return arm, self.model_names[arm]

    def update(
        self,
        arm: int,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_meta: Dict[str, float],
        context: Optional[np.ndarray] = None,
        n_samples: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        self._update_history(arm, y_true, y_pred, model_meta, context, n_samples)


class RoundRobinBaseline(BaselineBase):
    """Round robin model selection."""

    def __init__(
        self, n_arms: int = 3, model_names: Optional[List[str]] = None, reward_config: Optional[Dict[str, Any]] = None
    ) -> None:
        super().__init__(model_names, reward_config)
        self.n_arms, self.current = n_arms, 0

    def select_model(self, context: Optional[np.ndarray] = None) -> Tuple[int, str]:
        arm = self.current
        self.current = (self.current + 1) % self.n_arms
        return arm, self.model_names[arm]

    def update(
        self,
        arm: int,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        model_meta: Dict[str, float],
        context: Optional[np.ndarray] = None,
        n_samples: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        self._update_history(arm, y_true, y_pred, model_meta, context, n_samples)


class OracleBaseline(BaselineBase):
    """Oracle baseline (hindsight optimal)."""

    def __init__(
        self, n_arms: int = 3, model_names: Optional[List[str]] = None, reward_config: Optional[Dict[str, Any]] = None
    ) -> None:
        super().__init__(model_names, reward_config)
        self.n_arms = n_arms
        self._pending_rewards: Optional[Dict[str, float]] = None
        self._selected_model: Optional[str] = None

    def set_all_rewards(self, all_rewards: Dict[str, float]) -> None:
        self._pending_rewards = all_rewards.copy()

    def select_model(self, context: Optional[np.ndarray] = None) -> Tuple[int, str]:
        if self._pending_rewards is None:
            return 0, self.model_names[0]
        best = max(self._pending_rewards, key=self._pending_rewards.get)
        self._selected_model = best
        return self.model_names.index(best), best

    def update(
        self,
        arm: int,
        y_true: Optional[np.ndarray] = None,
        y_pred: Optional[np.ndarray] = None,
        model_meta: Optional[Dict[str, float]] = None,
        context: Optional[np.ndarray] = None,
        n_samples: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        if self._pending_rewards is not None and self._selected_model is not None:
            reward = self._pending_rewards[self._selected_model]
        else:
            if y_true is None or y_pred is None or model_meta is None:
                raise ValueError("y_true, y_pred, model_meta required when _pending_rewards not set")
            reward, _ = compute_reward(y_true, y_pred, model_meta, self.reward_config, n_samples=n_samples)
        self.selection_history.append(arm)
        self.reward_history.append(reward)
        self._pending_rewards = None
        self._selected_model = None
