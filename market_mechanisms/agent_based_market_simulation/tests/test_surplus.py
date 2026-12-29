"""Exact welfare, apportionment, seeded generation and reference order book tests."""

from __future__ import annotations

import agent_based_market_simulation as abm
import numpy as np
import pytest
from agent_based_market_simulation import (
    KIND_NAMES,
    MarketParams,
    Welfare,
    allocative_efficiency,
    apportion_counts,
    apportion_counts_core,
    compute_welfare,
    compute_welfare_core,
    generate_batch_inputs,
    generate_session_inputs,
    make_mix_seeds,
    normalize_weights,
)
from agent_based_market_simulation.reference import ReferenceBook


def full_params(**overrides: int) -> MarketParams:
    values = {
        "n_traders": 40,
        "steps_per_trader": 2,
        "v_min": 100,
        "v_max": 200,
        "c_min": 50,
        "c_max": 150,
        "price_floor": 0,
        "price_cap": 300,
        "value_margin": 6,
        "reference_price": 125,
        "reference_half_width": 12,
    }
    values.update(overrides)
    return MarketParams(**values)


def test_hand_computed_welfare_examples() -> None:
    result = compute_welfare([90, 80, 70, 60], [40, 55, 65, 95])
    expected = Welfare(k_star=3, max_surplus=80, equilibrium_lower=65, equilibrium_upper=70)
    assert result == expected
    assert compute_welfare_core([90, 80, 70, 60], [40, 55, 65, 95]) == expected

    # Input order must not matter.
    shuffled = compute_welfare([60, 70, 80, 90], [95, 65, 40, 55])
    assert shuffled == expected

    # No feasible trade: k* = 0, W* = 0, no-trade price band [v_(1), c_(1)].
    none = compute_welfare([50, 40], [60, 80])
    assert none == Welfare(k_star=0, max_surplus=0, equilibrium_lower=50, equilibrium_upper=60)
    assert compute_welfare_core([50, 40], [60, 80]) == none

    # Every pair has positive gain: k* = B, interval bounded by marginal cost/value.
    every = compute_welfare([100, 90], [10, 20])
    assert every == Welfare(k_star=2, max_surplus=160, equilibrium_lower=20, equilibrium_upper=90)
    assert compute_welfare_core([100, 90], [10, 20]) == every

    # Zero-gain tie at the margin is excluded (strict v > c), pinning price to 80.
    tie = compute_welfare([100, 80], [70, 80])
    assert tie == Welfare(k_star=1, max_surplus=30, equilibrium_lower=80, equilibrium_upper=80)
    assert compute_welfare_core([100, 80], [70, 80]) == tie


def test_welfare_core_matches_independent_python_on_random_markets() -> None:
    rng = np.random.default_rng(2026)
    for _ in range(200):
        buyers = rng.integers(100, 201, size=20).tolist()
        sellers = rng.integers(50, 151, size=20).tolist()
        py = compute_welfare(buyers, sellers, 0, 300)
        core = compute_welfare_core(buyers, sellers, 0, 300)
        assert py == core
        assert 0 <= py.k_star <= 20
        assert py.equilibrium_lower <= py.equilibrium_upper
        if py.k_star == 0:
            assert py.max_surplus == 0
        else:
            assert py.max_surplus > 0


def test_allocative_efficiency_ratio_and_zero_denominator() -> None:
    assert allocative_efficiency(80, 100) == pytest.approx(0.8)
    assert allocative_efficiency(0, 0) == 0.0
    assert allocative_efficiency(-15, 100) == pytest.approx(-0.15)
    with pytest.raises(ValueError):
        allocative_efficiency(1, -1)


def test_apportion_counts_python_and_rust_agree() -> None:
    cases = [
        ({"zi_c": 1.0}, 20, (20, 0, 0)),
        ({"zi_c": 0.5, "smart_value": 0.5}, 20, (10, 0, 10)),
        ({"zi_c": 0.5, "zi_u": 0.25, "smart_value": 0.25}, 20, (10, 5, 5)),
        ({"zi_c": 0.34, "zi_u": 0.33, "smart_value": 0.33}, 20, (7, 7, 6)),
        ({"zi_c": 0.4, "zi_u": 0.35, "smart_value": 0.25}, 10, (4, 4, 2)),
        ({"zi_c": 0.6, "zi_u": 0.2, "smart_value": 0.2}, 7, (4, 2, 1)),
    ]
    for weights, seats, expected in cases:
        py_counts = apportion_counts(weights, seats)
        assert py_counts == expected
        assert sum(py_counts) == seats
        assert apportion_counts_core(weights, seats) == expected
    for weights, seats, _ in cases:
        assert normalize_weights(weights) == tuple(
            float(weights.get(kind, 0.0)) for kind in KIND_NAMES
        )


def test_generation_is_deterministic_and_respects_contract() -> None:
    params = full_params()
    weights = {"zi_c": 0.5, "zi_u": 0.25, "smart_value": 0.25}
    first = generate_session_inputs(12345, weights, params)
    second = generate_session_inputs(12345, weights, params)
    other = generate_session_inputs(12346, weights, params)
    assert np.array_equal(first.kinds, second.kinds)
    assert np.array_equal(first.values, second.values)
    assert np.array_equal(first.orders, second.orders)
    assert np.array_equal(first.uniforms, second.uniforms)
    assert not np.array_equal(first.values, other.values)
    assert first.kinds.shape == (40,)
    assert first.kinds.dtype == np.int8
    assert first.values.dtype == np.int64
    assert first.orders.shape == (2, 40)
    assert first.uniforms.shape == (80, 4)
    assert np.all((first.uniforms >= 0.0) & (first.uniforms < 1.0))
    half = params.n_traders // 2
    assert np.all((first.values[:half] >= params.v_min) & (first.values[:half] <= params.v_max))
    assert np.all((first.values[half:] >= params.c_min) & (first.values[half:] <= params.c_max))
    # Per-side quotas: 10 zi_c, 5 zi_u, 5 smart_value on each side.
    for side_slice in (first.kinds[:half], first.kinds[half:]):
        counts = np.bincount(side_slice, minlength=3)
        assert counts.tolist() == [10, 5, 5]
    # Each round is a full permutation of traders.
    for row in first.orders:
        assert sorted(row.tolist()) == list(range(params.n_traders))


def test_batch_generation_and_seed_blocks() -> None:
    params = full_params(n_traders=20)
    weights = {"zi_c": 0.5, "smart_value": 0.5}
    seeds = make_mix_seeds(42, 2, 7)
    assert seeds.tolist() == [42 + 2 * 1_000_003 + i for i in range(7)]
    batch = generate_batch_inputs(seeds, weights, params)
    assert batch.n_sessions == 7
    assert batch.kinds.shape == (7, 20)
    assert batch.values.shape == (7, 20)
    assert batch.orders.shape == (7, 2, 20)
    assert batch.uniforms.shape == (7, 40, 4)
    single = generate_session_inputs(int(seeds[3]), weights, params)
    assert np.array_equal(batch.uniforms[3], single.uniforms)
    assert np.array_equal(batch.orders[3], single.orders)
    assert np.array_equal(batch.kinds[3], single.kinds)
    other = generate_batch_inputs(make_mix_seeds(42, 3, 7), weights, params)
    assert not np.array_equal(batch.uniforms, other.uniforms)
    with pytest.raises(ValueError):
        make_mix_seeds(42, 0, 0)
    with pytest.raises(ValueError):
        generate_batch_inputs([], weights, params)


def test_reference_limit_order_book_price_time_priority_and_cancel() -> None:
    book = ReferenceBook()
    assert book.submit_limit_order(1, 1, 1, 105, 1) == []
    assert book.submit_limit_order(2, 2, 1, 101, 1) == []
    assert book.submit_limit_order(3, 3, 1, 101, 1) == []
    assert book.best_ask() == 101 and book.best_bid() is None
    fills = book.submit_limit_order(4, 0, 0, 105, 1)
    assert fills == [(2, 4, 2, 0, 101, 1)]
    assert book.best_ask() == 101
    # FIFO between orders 3 and later order at the same ask price.
    book.submit_limit_order(5, 4, 1, 101, 1)
    fills = book.submit_limit_order(6, 5, 0, 101, 2)
    assert [(f[0], f[1], f[4], f[5]) for f in fills] == [(3, 6, 101, 1), (5, 6, 101, 1)]
    assert book.best_ask() == 105
    # Cancel only the selected resting order.
    book.submit_limit_order(7, 6, 0, 99, 1)
    book.submit_limit_order(8, 7, 0, 99, 1)
    removed = book.cancel_order(7)
    assert removed == (7, 6, 99, 1)
    assert book.cancel_order(7) is None
    assert book.cancel_order(999) is None
    assert book.best_bid() == 99
    fills = book.submit_limit_order(9, 8, 1, 99, 1)
    assert fills[0][0] == 8 and fills[0][4] == 99
    assert book.best_bid() is None


def test_reference_limit_order_book_partial_fill_and_multi_level_sweep() -> None:
    book = ReferenceBook()
    book.submit_limit_order(1, 1, 1, 100, 2)
    book.submit_limit_order(2, 2, 1, 102, 3)
    fills = book.submit_limit_order(3, 7, 0, 102, 4)
    assert [(f[0], f[4], f[5]) for f in fills] == [(1, 100, 2), (2, 102, 2)]
    assert book.resting_count == 1 and book.best_ask() == 102
    assert book.loc == {2: (1, 102)}
    # Remaining 1 unit of order 2 fronts the 102 ask queue after partial fill.
    book.submit_limit_order(4, 9, 1, 102, 1)
    fills = book.submit_limit_order(5, 10, 0, 102, 1)
    assert fills == [(2, 5, 2, 10, 102, 1)]
    assert book.resting_count == 1
    with pytest.raises(ValueError):
        book.submit_limit_order(6, 11, 0, 100, 0)


def test_core_info_version() -> None:
    info = abm.core_info()
    assert info["version"] == abm.__version__
    assert info["format_version"] == "horizon-abm-v1"
