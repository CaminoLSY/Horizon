"""Order-flow profile tests: baseline stability, cancel_stress determinism and shape."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from limit_order_book_audit import ReferenceEngine
from limit_order_book_audit.synthetic import PROFILES, generate_order_flow

COLUMN_NAMES = ("event_type", "order_id", "side", "price_ticks", "qty")


def _digest(columns: dict[str, np.ndarray]) -> str:
    hasher = hashlib.sha256()
    for name in COLUMN_NAMES:
        hasher.update(np.ascontiguousarray(columns[name], dtype=np.int64).tobytes())
    return hasher.hexdigest()


def test_baseline_profile_is_byte_identical_to_original_generator():
    expected = {
        (1000, 42): "646df6b2d0c4fab6b54cf5aab5b929ea00a904bc0d27ad62fb489968affe1ba2",
        (4000, 7): "388f9bdaa52ec3777f109c30d8c91d557e059bbb80f9198f42bde7291115dcb9",
        (6000, 2026): "a8dcf69a3397f70b23dfa453a2b64a7a5bee3f61b621c3bc7a7a0fcd3baccc71",
    }
    for (n_events, seed), digest in expected.items():
        assert _digest(generate_order_flow(n_events, seed=seed)) == digest
        assert _digest(generate_order_flow(n_events, seed=seed, profile="baseline")) == digest


def test_profile_registry_documents_and_validates_arguments():
    assert set(PROFILES) == {"baseline", "cancel_stress"}
    required = {
        "description",
        "cancel_fraction",
        "aggressive_fraction",
        "touch_offsets",
        "cross_offsets",
        "block_fraction",
        "mid_move_prob",
        "min_qty",
        "max_qty",
        "max_block_qty",
    }
    for params in PROFILES.values():
        assert required <= set(params)
        assert params["description"]
    assert PROFILES["baseline"]["cancel_fraction"] == pytest.approx(0.30)
    assert PROFILES["cancel_stress"]["cancel_fraction"] == pytest.approx(0.50)
    assert PROFILES["cancel_stress"]["aggressive_fraction"] == pytest.approx(0.02)
    with pytest.raises(ValueError, match="unknown order-flow profile"):
        generate_order_flow(10, profile="missing")
    with pytest.raises(ValueError, match="n_events"):
        generate_order_flow(-1, profile="cancel_stress")
    with pytest.raises(ValueError, match="start_price_ticks"):
        generate_order_flow(10, start_price_ticks=200, profile="cancel_stress")
    with pytest.raises(ValueError, match="max_recent_pool"):
        generate_order_flow(10, max_recent_pool=0, profile="cancel_stress")


def test_cancel_stress_is_deterministic_and_has_prefix_property():
    first = generate_order_flow(25_000, seed=7, profile="cancel_stress")
    second = generate_order_flow(25_000, seed=7, profile="cancel_stress")
    prefix = generate_order_flow(2_500, seed=7, profile="cancel_stress")
    for name in COLUMN_NAMES:
        assert first[name].dtype == np.int64
        assert first[name].flags["C_CONTIGUOUS"]
        assert first[name].shape == (25_000,)
        assert np.array_equal(first[name], second[name])
        assert np.array_equal(first[name][:2500], prefix[name])
    other_seed = generate_order_flow(25_000, seed=8, profile="cancel_stress")
    assert _digest(first) != _digest(other_seed)
    assert _digest(first) != _digest(generate_order_flow(25_000, seed=7, profile="baseline"))


def test_cancel_stress_schema_mix_and_tight_price_clustering():
    n_events = 20_000
    columns = generate_order_flow(n_events, seed=42, profile="cancel_stress")
    baseline = generate_order_flow(n_events, seed=42, profile="baseline")
    limit_types = columns["event_type"] == 1
    cancel_types = columns["event_type"] == 2
    assert limit_types.sum() + cancel_types.sum() == n_events
    cancel_fraction = float(cancel_types.mean())
    baseline_cancel_fraction = float((baseline["event_type"] == 2).mean())
    assert 0.45 < cancel_fraction < 0.55
    assert cancel_fraction > baseline_cancel_fraction + 0.15
    assert 0.45 < float(limit_types.mean()) < 0.55

    limit_ids = columns["order_id"][limit_types]
    assert len(limit_ids) == len(np.unique(limit_ids))
    assert int(limit_ids.min()) >= 1
    assert set(np.unique(columns["side"][limit_types]).tolist()) == {0, 1}
    assert int(columns["qty"][limit_types].min()) >= 1
    assert int(columns["qty"][limit_types].max()) <= 100  # no block orders in cancel_stress
    assert int(columns["qty"][limit_types].max()) < int(baseline["qty"][baseline["event_type"] == 1].max())

    # Cancels carry sentinel fields and reference an earlier limit order id.
    assert np.all(columns["side"][cancel_types] == -1)
    assert np.all(columns["price_ticks"][cancel_types] == 0)
    assert np.all(columns["qty"][cancel_types] == 0)
    first_limit_position = {}
    for position in np.flatnonzero(limit_types):
        first_limit_position[int(columns["order_id"][position])] = int(position)
    for position in np.flatnonzero(cancel_types)[:: max(1, int(cancel_types.sum()) // 200)]:
        cancelled_id = int(columns["order_id"][position])
        assert cancelled_id in first_limit_position
        assert first_limit_position[cancelled_id] < int(position)

    # Fixed mid and two-tick touch clustering keep all limit prices on four price levels.
    limit_prices = set(columns["price_ticks"][limit_types].tolist())
    assert limit_prices <= {1_000_000 - 2, 1_000_000 - 1, 1_000_000 + 1, 1_000_000 + 2}
    assert len(limit_prices) == 4
    baseline_limit_prices = set(baseline["price_ticks"][baseline["event_type"] == 1].tolist())
    assert len(baseline_limit_prices) > 20


def test_cancel_stress_concentrates_resting_depth_on_few_levels():
    n_events = 10_000
    stats = {}
    for profile in ("baseline", "cancel_stress"):
        columns = generate_order_flow(n_events, seed=42, profile=profile)
        engine = ReferenceEngine(hash_chain=False)
        engine.process_batch({name: columns[name].tolist() for name in COLUMN_NAMES}, collect=False)
        summary = engine.snapshot_summary()
        report = engine.check_invariants()
        levels = report["bid_levels"] + report["ask_levels"]
        depths = [len(level) for level in engine.bids.values()] + [len(level) for level in engine.asks.values()]
        stats[profile] = {
            "levels": levels,
            "open_orders": summary["open_orders"],
            "mean_depth": summary["open_orders"] / levels,
            "max_depth": max(depths),
            "trade_count": summary["trade_count"],
        }
    assert stats["cancel_stress"]["levels"] == 4
    assert stats["baseline"]["levels"] > 40
    assert stats["cancel_stress"]["mean_depth"] > 1.5 * stats["baseline"]["mean_depth"]
    assert stats["cancel_stress"]["trade_count"] < stats["baseline"]["trade_count"]
