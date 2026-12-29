"""Hand-constructed matching, cancel and integer-exactness tests for both engines."""

from __future__ import annotations

import pytest
from limit_order_book_audit import OrderBookEngine, ReferenceEngine

ENGINES = (OrderBookEngine, ReferenceEngine)


def limit(order_id: int, side: int, price_ticks: int, qty: int) -> tuple[int, int, int, int, int]:
    return (1, order_id, side, price_ticks, qty)


def cancel(order_id: int) -> tuple[int, int, int, int, int]:
    return (2, order_id, -1, 0, 0)


def run(engine_cls, events):
    engine = engine_cls()
    records, hashes, final_hex = engine.process_batch(events)
    assert records is not None
    assert len(records) == len(events)
    assert len(hashes) == len(events)
    return engine, records, hashes, final_hex


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_multi_level_sweep_fifo_and_price_priority(engine_cls):
    setup = [
        limit(1, 1, 101, 4),
        limit(2, 1, 101, 3),  # same price as order 1, later arrival
        limit(3, 1, 102, 6),
        limit(4, 1, 105, 2),
        limit(5, 0, 100, 10),  # non-crossing bid rests
    ]
    engine, records, _hashes, _final = run(engine_cls, setup)
    assert all(record["fills"] == [] for record in records)
    assert [record["cancelled_qty"] for record in records] == [0] * 5
    summary = engine.snapshot_summary()
    assert summary["best_bid"] == 100
    assert summary["best_ask"] == 101

    # Buy 12 @ 103 walks levels: 101 (orders 1 then 2, FIFO) then 102 (order 3, partial).
    sweep = engine.process_event(limit(6, 0, 103, 12))
    assert sweep["seq"] == 5
    assert sweep["fills"] == [(1, 6, 101, 4), (2, 6, 101, 3), (3, 6, 102, 5)]
    assert engine.ledger_entry(3) == {"initial_qty": 6, "remaining_resting": 1, "filled": 5, "cancelled": 0}
    summary = engine.snapshot_summary()
    assert summary["best_ask"] == 102
    assert summary["best_bid"] == 100

    # Buy 2 @ 104 lifts the remaining 1 @ 102 and rests 1 @ 104.
    lift = engine.process_event(limit(8, 0, 104, 2))
    assert lift["fills"] == [(3, 8, 102, 1)]
    assert engine.ledger_entry(8) == {"initial_qty": 2, "remaining_resting": 1, "filled": 1, "cancelled": 0}

    # Order 9 @ 103 arrives after order 8 @ 104; price priority selects 104 first.
    rest = engine.process_event(limit(9, 0, 103, 2))
    assert rest["fills"] == []
    assert engine.snapshot_summary()["best_bid"] == 104
    hit = engine.process_event(limit(10, 1, 103, 3))
    assert hit["fills"] == [(8, 10, 104, 1), (9, 10, 103, 2)]
    summary = engine.snapshot_summary()
    assert summary["best_bid"] == 100
    assert summary["best_ask"] == 105

    # Sell 3 @ 105 rests; a buy @ 105 then hits ask 4 (105) and ask 11 (105) in FIFO order.
    ask_rest = engine.process_event(limit(11, 1, 105, 3))
    assert ask_rest["fills"] == []
    ask_hit = engine.process_event(limit(12, 0, 105, 3))
    assert ask_hit["fills"] == [(4, 12, 105, 2), (11, 12, 105, 1)]
    assert engine.ledger_entry(11) == {"initial_qty": 3, "remaining_resting": 2, "filled": 1, "cancelled": 0}
    summary = engine.snapshot_summary()
    assert summary["best_bid"] == 100
    assert summary["best_ask"] == 105
    assert engine.next_seq == 11
    engine.check_invariants()


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_fifo_tie_breaking_and_non_crossing_rest(engine_cls):
    engine, _records, _hashes, _final = run(engine_cls, [limit(2, 1, 200, 2), limit(3, 1, 200, 2)])
    out = engine.process_event(limit(4, 0, 200, 3))
    assert out["fills"] == [(2, 4, 200, 2), (3, 4, 200, 1)]

    # Non-crossing bid rests at 150; a later ask at 200 queues behind order 3.
    rest = engine.process_event(limit(5, 0, 150, 7))
    assert rest["fills"] == []
    assert engine.snapshot_summary()["best_bid"] == 150
    assert engine.snapshot_summary()["best_ask"] == 200
    assert engine.process_event(limit(6, 1, 200, 3))["fills"] == []
    out = engine.process_event(limit(7, 0, 200, 2))
    assert out["fills"] == [(3, 7, 200, 1), (6, 7, 200, 1)]
    assert engine.ledger_entry(6) == {"initial_qty": 3, "remaining_resting": 2, "filled": 1, "cancelled": 0}
    engine.check_invariants()


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_partial_fill_remainder_rests_and_trades_again(engine_cls):
    engine = engine_cls()
    engine.process_batch([limit(1, 1, 100, 2), limit(2, 1, 101, 3)], collect=False)
    buy = engine.process_event(limit(3, 0, 101, 8))
    assert buy["fills"] == [(1, 3, 100, 2), (2, 3, 101, 3)]
    # The unfilled remainder of the aggressive order rests as a bid at its limit price.
    assert engine.ledger_entry(3) == {"initial_qty": 8, "remaining_resting": 3, "filled": 5, "cancelled": 0}
    assert engine.snapshot_summary()["best_bid"] == 101
    assert engine.snapshot_summary()["best_ask"] is None
    sell = engine.process_event(limit(4, 1, 101, 1))
    assert sell["fills"] == [(3, 4, 101, 1)]
    assert engine.ledger_entry(3)["remaining_resting"] == 2
    assert engine.snapshot_summary()["best_bid"] == 101
    engine.check_invariants()


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_cancel_semantics(engine_cls):
    events = [
        limit(1, 0, 100, 5),
        limit(2, 0, 100, 7),
        limit(3, 0, 99, 4),
        limit(4, 1, 100, 3),  # partially fills order 1 (maker) for 3
        cancel(1),  # cancels the remaining 2
        cancel(1),  # already cancelled: deterministic no-op
        cancel(99),  # unknown id: deterministic no-op
        limit(5, 1, 105, 10),
        limit(6, 0, 105, 4),  # partially fills order 5 (maker) for 4
        cancel(5),  # cancels the remaining 6
    ]
    engine, records, _hashes, _final = run(engine_cls, events)
    assert records[3]["fills"] == [(1, 4, 100, 3)]
    assert records[4]["cancelled_qty"] == 2
    assert records[5]["cancelled_qty"] == 0
    assert records[6]["cancelled_qty"] == 0
    assert records[8]["fills"] == [(5, 6, 105, 4)]
    assert records[9]["cancelled_qty"] == 6
    assert engine.ledger_entry(5) == {"initial_qty": 10, "remaining_resting": 0, "filled": 4, "cancelled": 6}
    assert engine.ledger_entry(1) == {"initial_qty": 5, "remaining_resting": 0, "filled": 3, "cancelled": 2}
    assert engine.ledger_entry(99) is None
    summary = engine.snapshot_summary()
    assert summary["best_bid"] == 100
    assert summary["best_ask"] is None
    assert summary["open_orders"] == 2
    assert summary["total_cancelled_qty"] == 8
    engine.check_invariants()


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_duplicate_order_id_rejected_without_mutating_state(engine_cls):
    engine = engine_cls()
    engine.process_event(limit(1, 0, 100, 5))
    before = engine.snapshot_summary()
    with pytest.raises(ValueError, match="duplicate order_id 1"):
        engine.process_event(limit(1, 1, 101, 5))
    # Duplicate inside a batch is detected before any event of that batch is applied.
    with pytest.raises(ValueError, match="duplicate order_id 2"):
        engine.process_batch([limit(2, 0, 100, 1), limit(3, 0, 100, 1), limit(2, 1, 101, 1)])
    # Ids are never reused, even after the original order has been fully filled or cancelled.
    engine.process_event(limit(4, 1, 100, 5))  # fills order 1 completely
    with pytest.raises(ValueError, match="duplicate order_id 1"):
        engine.process_event(limit(1, 0, 100, 1))
    after = engine.snapshot_summary()
    assert after["events_processed"] == before["events_processed"] + 1
    assert after["submitted_orders"] == 2
    assert engine.ledger_entry(2) is None
    assert engine.ledger_entry(3) is None
    engine.check_invariants()


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_integer_exactness_with_large_ticks_and_quantities(engine_cls):
    huge_tick = 4_000_000_000_000_000_001
    huge_qty = 123_456_789_012
    events = [
        limit(1, 1, 1_000_000_001, 10**9),
        limit(2, 1, 1_000_000_002, 5 * 10**8),
        limit(3, 0, 1_500_000_000, 1_500_000_000),
        limit(4, 1, huge_tick + 7, huge_qty),
        limit(5, 0, huge_tick + 7, huge_qty - 1),
        limit(6, 0, huge_tick + 7, 1),
    ]
    engine, records, hashes, final_hex = run(engine_cls, events)
    assert records[2]["fills"] == [
        (1, 3, 1_000_000_001, 10**9),
        (2, 3, 1_000_000_002, 500_000_000),
    ]
    assert records[4]["fills"] == [(4, 5, huge_tick + 7, huge_qty - 1)]
    assert records[5]["fills"] == [(4, 6, huge_tick + 7, 1)]
    # Every resting unit of order 4 was consumed; no floating-point rounding anywhere.
    assert engine.ledger_entry(4) == {
        "initial_qty": huge_qty,
        "remaining_resting": 0,
        "filled": huge_qty,
        "cancelled": 0,
    }
    summary = engine.snapshot_summary()
    assert summary["total_traded_qty"] == 1_500_000_000 + huge_qty
    assert summary["total_filled_qty"] == 2 * summary["total_traded_qty"]
    assert summary["qty_residual"] == 0
    assert summary["best_bid"] is None
    assert summary["best_ask"] is None
    assert summary["open_orders"] == 0
    assert summary["total_limit_qty_submitted"] == summary["total_filled_qty"]
    assert len(final_hex) == 64 and final_hex == final_hex.lower()
    assert all(len(value) == 64 for value in hashes)
    engine.check_invariants()
