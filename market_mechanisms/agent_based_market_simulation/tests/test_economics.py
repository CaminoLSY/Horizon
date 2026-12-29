"""Economic mechanism tests computed from recorded seeded Monte Carlo runs."""

from __future__ import annotations

import numpy as np
from agent_based_market_simulation import (
    MarketParams,
    generate_batch_inputs,
    make_mix_seeds,
    run_batch_rust,
)

MIXES = {
    "all_zi_c": {"zi_c": 1.0},
    "zi_c_value": {"zi_c": 0.5, "smart_value": 0.5},
    "all_value": {"smart_value": 1.0},
    "all_zi_u": {"zi_u": 1.0},
    "zi_u_value": {"zi_u": 0.5, "smart_value": 0.5},
}
MIX_ORDER = list(MIXES)


def full_params() -> MarketParams:
    return MarketParams(
        n_traders=40,
        steps_per_trader=2,
        v_min=100,
        v_max=200,
        c_min=50,
        c_max=150,
        price_floor=0,
        price_cap=300,
        value_margin=6,
        reference_price=125,
        reference_half_width=12,
    )


def record_market(mix_name: str, replications: int = 500):
    params = full_params()
    seeds = make_mix_seeds(42, MIX_ORDER.index(mix_name), replications)
    batch = generate_batch_inputs(seeds, MIXES[mix_name], params)
    result = run_batch_rust(batch, params, threads=4)
    return batch, result


def test_invariants_hold_for_every_trader_mix() -> None:
    for mix_name in MIX_ORDER:
        _, result = record_market(mix_name)
        realized = result["realized_surplus"]
        max_surplus = result["max_surplus"]
        assert np.all(realized <= max_surplus)
        assert np.all(result["cash_residual"] == 0)
        assert np.all(
            result["submitted_orders"]
            == 2 * result["trades"] + result["cancelled_orders"] + result["resting_orders"]
        )
        # Sum of trader utilities equals realized surplus exactly for every session.
        utilities = result["utilities"]
        assert np.array_equal(utilities.sum(axis=1), realized)
        assert np.array_equal(utilities.min(axis=1), result["min_utility"])
        assert np.array_equal((utilities < 0).sum(axis=1), result["negative_utility_count"])
        # First-best benchmarks are positive and finite on this design.
        assert np.all(max_surplus > 0)
        assert np.all(result["k_star"] >= 1)
        assert np.all(result["equilibrium_lower"] <= result["equilibrium_upper"])


def test_zi_c_and_smart_value_never_generate_negative_individual_utility() -> None:
    for mix_name in ("all_zi_c", "zi_c_value", "all_value"):
        _, result = record_market(mix_name)
        assert np.all(result["min_utility"] >= 0)
        assert np.all(result["negative_utility_count"] == 0)
    # ZI-U ignores budget/cost constraints and does produce losses.
    _, zi_u = record_market("all_zi_u")
    assert np.all(zi_u["negative_utility_count"] > 0)
    assert np.all(zi_u["min_utility"] < 0)
    assert np.mean(zi_u["negative_utility_count"] / 40.0) > 0.20
    _, mixed_u = record_market("zi_u_value")
    assert np.any(mixed_u["negative_utility_count"] > 0)
    assert np.mean(mixed_u["negative_utility_count"] / 40.0) > 0.05


def test_gode_sunder_efficiency_ordering_and_smart_value_gain() -> None:
    means: dict[str, float] = {}
    spreads: dict[str, float] = {}
    neg_fracs: dict[str, float] = {}
    for mix_name in MIX_ORDER:
        _, result = record_market(mix_name)
        efficiency = result["realized_surplus"] / result["max_surplus"]
        means[mix_name] = float(np.mean(efficiency))
        spreads[mix_name] = float(np.mean(result["spread_sum"] / np.maximum(result["spread_count"], 1)))
        neg_fracs[mix_name] = float(np.mean(result["negative_utility_count"] / 40.0))
    # Budget-constrained ZI already achieves high efficiency, far above unconstrained ZI-U.
    assert means["all_zi_c"] > means["all_zi_u"] + 0.10
    # Replacing some ZI-C with smart-value traders raises efficiency, up to pure smart value.
    assert means["zi_c_value"] > means["all_zi_c"] + 0.005
    assert means["all_value"] > means["zi_c_value"]
    assert means["all_value"] > means["all_zi_c"] + 0.01
    # Smart value also improves the unconstrained population but does not undo its losses.
    assert means["zi_u_value"] > means["all_zi_u"] + 0.03
    assert means["zi_u_value"] < means["all_zi_c"]
    assert 0.0 < neg_fracs["zi_u_value"] < neg_fracs["all_zi_u"]
    assert neg_fracs["all_zi_c"] == neg_fracs["zi_c_value"] == neg_fracs["all_value"] == 0.0
    # ZI-C quotes far from the touch; smart-value quotes cluster near the public reference.
    assert spreads["all_zi_u"] > spreads["all_zi_c"] > spreads["all_value"]
    assert spreads["zi_u_value"] > spreads["all_zi_c"]


def test_volume_and_equilibrium_price_stability_across_mixes() -> None:
    trades = {}
    intervals = {}
    for mix_name in MIX_ORDER:
        _, result = record_market(mix_name, replications=300)
        trades[mix_name] = float(np.mean(result["trades"]))
        intervals[mix_name] = (
            float(np.mean(result["equilibrium_lower"])),
            float(np.mean(result["equilibrium_upper"])),
        )
        # First-best k* is defined on the same valuations/costs, so its mean should be
        # close across mixes for the same seed blocks (identical distribution).
        assert 13.0 < float(np.mean(result["k_star"])) < 17.0
        assert 120.0 < intervals[mix_name][0] <= intervals[mix_name][1] < 131.0
    # All markets trade substantial volume; constrained/smart mixes trade near k*.
    for mix_name, value in trades.items():
        assert 13.0 < value < 19.0, mix_name
    assert abs(trades["all_zi_c"] - trades["all_value"]) < 2.5
    assert trades["all_zi_u"] > trades["all_zi_c"] - 1.0


def test_same_seed_valuations_are_comparable_across_mixes() -> None:
    """With common seeds, valuation draws depend only on the seed and market parameters."""
    params = full_params()
    inputs_c = generate_batch_inputs(make_mix_seeds(42, 0, 5), MIXES["all_zi_c"], params)
    inputs_v = generate_batch_inputs(make_mix_seeds(42, 0, 5), MIXES["all_value"], params)
    # Values are drawn before kind permutations, so the private valuation vectors coincide.
    assert np.array_equal(inputs_c.values, inputs_v.values)
    assert not np.array_equal(inputs_c.kinds, inputs_v.kinds)
    # Uniform streams are also drawn after the same number of RNG calls.
    assert np.array_equal(inputs_c.uniforms, inputs_v.uniforms)
