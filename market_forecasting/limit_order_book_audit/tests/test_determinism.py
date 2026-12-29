"""Determinism, serialization stability and synthetic generator properties."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from limit_order_book_audit import OrderBookEngine, ReferenceEngine, to_columns
from limit_order_book_audit.synthetic import generate_order_flow


def _events_from_columns(columns):
    names = ("event_type", "order_id", "side", "price_ticks", "qty")
    return list(zip(*(columns[name].tolist() for name in names)))


def test_two_independent_runs_are_byte_identical():
    columns = generate_order_flow(3000, seed=42)
    events = _events_from_columns(columns)

    first = OrderBookEngine()
    records_a, hashes_a, final_a = first.process_batch(events)
    second = OrderBookEngine()
    records_b, hashes_b, final_b = second.process_batch(to_columns(events))

    assert records_a is not None and records_b is not None
    assert hashes_a == hashes_b
    assert final_a == final_b
    assert first.snapshot_summary() == second.snapshot_summary()
    # Byte-identical serialization of the fills and the full hash log.
    payload_a = json.dumps({"hashes": hashes_a, "fills": [r["fills"] for r in records_a]}, separators=(",", ":"))
    payload_b = json.dumps({"hashes": hashes_b, "fills": [r["fills"] for r in records_b]}, separators=(",", ":"))
    assert hashlib.sha256(payload_a.encode()).hexdigest() == hashlib.sha256(payload_b.encode()).hexdigest()

    # The pure-Python reference reproduces the same digest log bit for bit.
    reference = ReferenceEngine()
    py_records, py_hashes, py_final = reference.process_batch(events)
    assert py_hashes == hashes_a and py_final == final_a
    assert py_records == records_a

    # Per-event processing yields the same records and chain as one batch.
    stepped = OrderBookEngine()
    stepped_records = [stepped.process_event(event) for event in events]
    assert stepped_records == records_a
    assert stepped.current_chain_hex == final_a


def test_different_seeds_produce_different_traces_and_digests():
    a = generate_order_flow(1000, seed=1)
    b = generate_order_flow(1000, seed=2)
    assert not np.array_equal(a["order_id"], b["order_id"]) or not np.array_equal(a["price_ticks"], b["price_ticks"])
    engine_a = OrderBookEngine()
    engine_a.process_batch(a, collect=False)
    engine_b = OrderBookEngine()
    engine_b.process_batch(b, collect=False)
    assert engine_a.current_chain_hex != engine_b.current_chain_hex


def test_generator_dtypes_prefix_property_and_schema():
    full = generate_order_flow(5000, seed=42)
    prefix = generate_order_flow(500, seed=42)
    for name in ("event_type", "order_id", "side", "price_ticks", "qty"):
        assert full[name].dtype == np.int64
        assert full[name].flags["C_CONTIGUOUS"]
        assert full[name].shape == (5000,)
        assert np.array_equal(full[name][:500], prefix[name])
    limit_types = full["event_type"] == 1
    cancel_types = full["event_type"] == 2
    assert limit_types.sum() + cancel_types.sum() == 5000
    assert set(np.unique(full["event_type"]).tolist()) == {1, 2}
    # Limit orders: unique positive ids, side in {0, 1}, positive price and quantity.
    limit_ids = full["order_id"][limit_types]
    assert len(limit_ids) == len(np.unique(limit_ids))
    assert int(limit_ids.min()) >= 1
    assert set(np.unique(full["side"][limit_types]).tolist()) <= {0, 1}
    assert int(full["price_ticks"][limit_types].min()) > 0
    assert int(full["qty"][limit_types].min()) >= 1
    assert int(full["qty"][limit_types].max()) <= 500
    # Cancels: side -1, zero price and quantity, and the id refers to an earlier limit order.
    assert np.all(full["side"][cancel_types] == -1)
    assert np.all(full["price_ticks"][cancel_types] == 0)
    assert np.all(full["qty"][cancel_types] == 0)
    cancel_positions = np.flatnonzero(cancel_types)
    first_limit_by_id = {}
    for position in np.flatnonzero(limit_types):
        first_limit_by_id[int(full["order_id"][position])] = int(position)
    for position in cancel_positions[:: max(1, len(cancel_positions) // 50)]:
        cancelled_id = int(full["order_id"][position])
        assert cancelled_id in first_limit_by_id
        assert first_limit_by_id[cancelled_id] < int(position)
    # Empty trace is valid.
    empty = generate_order_flow(0, seed=42)
    assert all(empty[name].shape == (0,) for name in empty)


def test_generator_rejects_invalid_arguments():
    with pytest.raises(ValueError, match="n_events"):
        generate_order_flow(-1)
    with pytest.raises(ValueError, match="start_price_ticks"):
        generate_order_flow(10, start_price_ticks=200)
    with pytest.raises(ValueError, match="max_recent_pool"):
        generate_order_flow(10, max_recent_pool=0)
