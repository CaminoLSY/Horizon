"""Unit tests for reward accounting, context extraction, and bandit selectors."""

import numpy as np
import pandas as pd
import pytest

from cost_sensitive_bandit_fraud.bandits import (
    LinearThompsonSampling,
    MABModelSelector,
    RandomBaseline,
    compute_reward,
    extract_context,
    get_bayes_threshold,
    get_scenario_from_context,
)
from cost_sensitive_bandit_fraud.config import DEFAULT_REWARD_CONFIG

NO_MODEL_COST = {
    **DEFAULT_REWARD_CONFIG,
    "include_model_cost": False,
    "include_interpretability": False,
}
META = {"training_cost": 0.0, "inference_cost": 0.0, "interpretability": 0.0}


def test_bayes_threshold_is_cost_ratio():
    assert get_bayes_threshold(100, 1) == pytest.approx(1 / 101)
    assert get_bayes_threshold(0, 0) == 0.5


def test_reward_zero_for_perfect_predictions():
    y = np.array([0, 1, 0, 1, 0, 1])
    reward, details = compute_reward(y, y.copy(), META, NO_MODEL_COST)
    assert reward == pytest.approx(0.0)
    assert (details["TP"], details["FP"], details["FN"]) == (3, 0, 0)


def test_false_negative_costs_more_than_false_positive():
    y = np.array([1, 0])
    fn_reward, _ = compute_reward(y, np.array([0, 0]), META, NO_MODEL_COST)
    fp_reward, _ = compute_reward(y, np.array([1, 1]), META, NO_MODEL_COST)
    assert fn_reward < fp_reward


def test_scenario_priority_order():
    assert get_scenario_from_context(np.array([1.0, 1.0, 1.0, 1.0])) == "high_risk"
    assert get_scenario_from_context(np.array([0.0, 1.0, 1.0, 1.0])) == "high_volume"
    assert get_scenario_from_context(np.array([0.0, 0.0, 1.0, 1.0])) == "cost_sensitive"
    assert get_scenario_from_context(np.array([0.0, 0.0, 0.0, 1.0])) == "normal"


def test_extract_context_flags_high_risk_and_cost_sensitive():
    df = pd.DataFrame(
        {
            "isFraud": [1] * 6 + [0] * 94,
            "TransactionAmt": [40.0] * 100,
        }
    )
    ctx = extract_context(df)
    assert ctx.tolist() == [1.0, 0.0, 1.0, 1.0]
    assert get_scenario_from_context(ctx) == "high_risk"


def test_linear_thompson_sampling_prefers_best_arm():
    bandit = LinearThompsonSampling(n_arms=3, context_dim=4, seed=0)
    context = np.array([0.0, 0.0, 0.0, 1.0])
    for _ in range(80):
        arm = bandit.select_arm(context)
        bandit.update(arm, 1.0 if arm == 2 else -1.0, context)
    picks = [bandit.select_arm(context) for _ in range(40)]
    assert picks.count(2) >= 25


def test_selector_warmup_covers_every_arm_once():
    selector = MABModelSelector("linear", context_dim=4, warmup_rounds=1, seed=0, reward_config=NO_MODEL_COST)
    context = np.zeros(4)
    arms = []
    for _ in range(3):
        arm, _ = selector.select_model(context)
        selector.update(arm, np.array([0, 1]), np.array([0, 0]), META, context, n_samples=2)
        arms.append(arm)
    assert sorted(arms) == [0, 1, 2]


def test_random_baseline_selects_valid_arms():
    baseline = RandomBaseline(n_arms=3, seed=3, reward_config=NO_MODEL_COST)
    arms = [baseline.select_model()[0] for _ in range(30)]
    assert set(arms) <= {0, 1, 2}
    baseline.update(arms[0], np.array([0, 1]), np.array([0, 1]), META)
    counts = baseline.get_selection_counts()
    assert counts["logistic_regression"] + counts["lightgbm"] + counts["mlp"] == 1
