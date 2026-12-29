"""Cross-language exact parity and Rayon thread-invariance tests."""

from __future__ import annotations

import numpy as np
import pytest
from agent_based_market_simulation import (
    MarketParams,
    SessionInputs,
    digest_batch_result,
    exact_batch_parity,
    exact_detail_parity,
    generate_batch_inputs,
    generate_session_inputs,
    make_mix_seeds,
    run_batch_rust,
    run_reference_batch,
    run_reference_session,
    run_session,
)

MIXES = {
    "all_zi_c": {"zi_c": 1.0},
    "zi_c_value": {"zi_c": 0.5, "smart_value": 0.5},
    "all_value": {"smart_value": 1.0},
    "all_zi_u": {"zi_u": 1.0},
    "zi_u_value": {"zi_u": 0.5, "smart_value": 0.5},
}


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


def test_hand_computed_smart_value_session_maker_price_execution() -> None:
    """Buyer bids 137 (capped at R+delta), seller asks 113 (floored at R-delta).

    With buyer-first order the seller crosses the resting bid at 137: buyer utility = 150-137
    = 13, seller utility = 137-100 = 37. With seller-first order the buyer crosses the resting
    ask at 113: buyer utility = 37, seller utility = 13. Total surplus is 50 either way.
    """
    params = full_params(n_traders=2, steps_per_trader=1)
    kinds = np.array([2, 2], dtype=np.int8)
    values = np.array([150, 100], dtype=np.int64)
    uniforms = np.full((2, 4), 0.5, dtype=np.float64)
    for order, prices in (
        (np.array([[0, 1]], dtype=np.int64), [137]),
        (np.array([[1, 0]], dtype=np.int64), [113]),
    ):
        rust = run_session(kinds, values, order, uniforms, params, record_trace=True)
        reference = run_reference_session(kinds, values, order, uniforms, params, record_trace=True)
        assert exact_detail_parity(rust, reference)["exact"]
        assert rust["trades_detail"][0][3] == prices[0]
        assert rust["realized_surplus"] == 50
        assert rust["max_surplus"] == 50
        assert (rust["k_star"], rust["equilibrium_lower"], rust["equilibrium_upper"]) == (1, 100, 150)
        assert rust["cash_residual"] == 0
        assert sum(rust["utilities"]) == 50
        assert sum(rust["cash_deltas"]) == 0
        assert sorted(rust["utilities"]) == [13, 37]
        if prices[0] == 137:
            assert rust["utilities"] == [13, 37]
        else:
            assert rust["utilities"] == [37, 13]
        assert len(rust["order_ledger"]) == 2
        for entry in rust["order_ledger"]:
            assert entry[5] + entry[6] + entry[7] == entry[4] == 1
        assert rust["trades"] == len(rust["trades_detail"]) == 1


@pytest.mark.parametrize("mix_name", list(MIXES))
def test_batch_exact_parity_all_mixes(mix_name: str) -> None:
    params = full_params()
    seeds = make_mix_seeds(42, list(MIXES).index(mix_name), 6)
    batch = generate_batch_inputs(seeds, MIXES[mix_name], params)
    rust = run_batch_rust(batch, params, threads=1)
    reference = run_reference_batch(batch, params)
    report = exact_batch_parity(rust, reference)
    assert report["exact"], report["mismatches"]
    assert digest_batch_result(rust) == digest_batch_result(reference)
    assert rust["trades"].shape == (6,)
    assert rust["utilities"].shape == (6, params.n_traders)
    assert np.all(rust["cash_residual"] == 0)
    assert np.all(rust["realized_surplus"] <= rust["max_surplus"])
    # Verify exact detailed trade/ledger parity on every session of the mix.
    for idx in range(6):
        inputs = SessionInputs(
            seed=int(batch.seeds[idx]),
            kinds=batch.kinds[idx],
            values=batch.values[idx],
            orders=batch.orders[idx],
            uniforms=batch.uniforms[idx],
        )
        rust_detail = run_session(inputs.kinds, inputs.values, inputs.orders, inputs.uniforms, params)
        reference_detail = run_reference_session(
            inputs.kinds, inputs.values, inputs.orders, inputs.uniforms, params
        )
        detail_report = exact_detail_parity(rust_detail, reference_detail)
        assert detail_report["exact"], detail_report["mismatches"]
        assert len(rust_detail["trades_detail"]) == int(rust["trades"][idx])
        assert rust_detail["sum_exec_price"] == int(rust["sum_exec_price"][idx])


def test_detail_trace_parity_includes_trade_sequence_and_order_ledger() -> None:
    params = full_params(n_traders=20, steps_per_trader=5)
    weights = {"zi_c": 0.34, "zi_u": 0.33, "smart_value": 0.33}
    batch = generate_batch_inputs(make_mix_seeds(7, 0, 4), weights, params)
    reference = run_reference_batch(batch, params)
    rust = run_batch_rust(batch, params, threads=2)
    assert exact_batch_parity(rust, reference)["exact"]
    for idx in range(4):
        inputs = SessionInputs(
            seed=int(batch.seeds[idx]),
            kinds=batch.kinds[idx],
            values=batch.values[idx],
            orders=batch.orders[idx],
            uniforms=batch.uniforms[idx],
        )
        rd = run_session(inputs.kinds, inputs.values, inputs.orders, inputs.uniforms, params)
        pd_ = run_reference_session(inputs.kinds, inputs.values, inputs.orders, inputs.uniforms, params)
        assert exact_detail_parity(rd, pd_)["exact"]
        assert rd["trades_detail"] == pd_["trades_detail"]
        assert rd["order_ledger"] == pd_["order_ledger"]
        assert rd["cash_deltas"] == pd_["cash_deltas"]
        assert rd["utilities"] == pd_["utilities"]
        # Per-order accounting: remaining + filled + cancelled == initial (1).
        for entry in rd["order_ledger"]:
            assert entry[5] + entry[6] + entry[7] == entry[4] == 1
        # Global order accounting: submitted == 2 * trades + cancelled + resting.
        assert rd["submitted_orders"] == 2 * rd["trades"] + rd["cancelled_orders"] + rd["resting_orders"]
        # Trade sequence identifies valid opposite sides and exact cash conservation.
        assert sum(rd["cash_deltas"]) == 0
        assert sum(rd["utilities"]) == rd["realized_surplus"]
        assert sum(t[4] for t in rd["trades_detail"]) == rd["trades"]


def test_thread_count_invariance_and_digest() -> None:
    params = full_params()
    weights = {"zi_c": 0.5, "zi_u": 0.25, "smart_value": 0.25}
    batch = generate_batch_inputs(make_mix_seeds(99, 4, 24), weights, params)
    baseline = run_batch_rust(batch, params, threads=1)
    baseline_digest = digest_batch_result(baseline)
    for threads in (2, 4, 8):
        result = run_batch_rust(batch, params, threads=threads)
        assert digest_batch_result(result) == baseline_digest
        assert exact_batch_parity(result, baseline)["exact"]
    reference = run_reference_batch(batch, params)
    assert digest_batch_result(reference) == baseline_digest
    assert exact_batch_parity(baseline, reference)["exact"]


def test_digest_and_parity_detects_single_tampered_entry() -> None:
    params = full_params(n_traders=20)
    weights = {"zi_c": 0.5, "smart_value": 0.5}
    batch = generate_batch_inputs(make_mix_seeds(3, 0, 3), weights, params)
    rust = run_batch_rust(batch, params, threads=1)
    reference = run_reference_batch(batch, params)
    assert exact_batch_parity(rust, reference)["exact"]
    tampered = {key: value.copy() for key, value in rust.items()}
    tampered["utilities"][0, 0] += 1
    report = exact_batch_parity(tampered, reference)
    assert not report["exact"]
    assert any(mismatch.startswith("utilities:") for mismatch in report["mismatches"])
    assert digest_batch_result(tampered) != digest_batch_result(rust)

    tampered_summary = {key: value.copy() for key, value in rust.items()}
    tampered_summary["sum_exec_price"][1] += 3
    assert not exact_batch_parity(tampered_summary, reference)["exact"]


def test_single_session_parity_minimal_market_and_all_zi_u_losses() -> None:
    params = full_params(n_traders=4, steps_per_trader=3)
    weights = {"zi_u": 1.0}
    found_negative = False
    for seed in range(12):
        inputs = generate_session_inputs(seed, weights, params)
        rust = run_session(inputs.kinds, inputs.values, inputs.orders, inputs.uniforms, params)
        reference = run_reference_session(
            inputs.kinds, inputs.values, inputs.orders, inputs.uniforms, params
        )
        assert exact_detail_parity(rust, reference)["exact"]
        if rust["min_utility"] < 0:
            assert rust["negative_utility_count"] > 0
            found_negative = True
    assert found_negative
