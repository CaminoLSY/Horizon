"""Quantity-conservation, per-order ledger and market-hygiene invariants on long traces."""

from __future__ import annotations

from limit_order_book_audit import OrderBookEngine, ReferenceEngine
from limit_order_book_audit.synthetic import generate_order_flow

TRACE_EVENTS = 10_000
SEED = 42
FULL_AUDIT_EVERY = 250


def _trace_events():
    columns = generate_order_flow(TRACE_EVENTS, seed=SEED)
    names = ("event_type", "order_id", "side", "price_ticks", "qty")
    return list(zip(*(columns[name].tolist() for name in names)))


def _check_summary_conservation(summary, step):
    assert summary["events_processed"] == step + 1
    assert summary["qty_residual"] == 0, f"residual at event {step}"
    assert (
        summary["total_limit_qty_submitted"]
        == summary["total_filled_qty"] + summary["total_open_resting_qty"] + summary["total_cancelled_qty"]
    ), f"global conservation violated at event {step}"
    assert summary["total_filled_qty"] == 2 * summary["total_traded_qty"]
    assert summary["total_open_resting_qty"] >= 0
    assert summary["total_cancelled_qty"] >= 0
    assert summary["open_orders"] >= 0
    if summary["best_bid"] is not None and summary["best_ask"] is not None:
        assert summary["best_bid"] < summary["best_ask"], f"crossed book at event {step}"


def _check_touched_orders(engine, event, record, step):
    event_type, order_id, _side, price_ticks, qty = event
    entry = engine.ledger_entry(order_id)
    if event_type == 1:
        assert entry is not None, f"missing ledger for order {order_id} at event {step}"
        assert entry["initial_qty"] == qty
    else:
        # A cancel either removed the resting remainder or targeted an unknown/finished order.
        if entry is not None:
            assert entry["remaining_resting"] == 0, f"cancelled order {order_id} still resting at event {step}"
    if entry is not None:
        _check_order_entry(entry, order_id, step)
    for fill in record["fills"]:
        maker_id, taker_id, price, trade_qty = fill
        assert maker_id != taker_id and trade_qty > 0 and price > 0
        for touched_id in (maker_id, taker_id):
            touched = engine.ledger_entry(touched_id)
            assert touched is not None, f"missing ledger for touched order {touched_id} at event {step}"
            _check_order_entry(touched, touched_id, step)
            assert touched["filled"] <= touched["initial_qty"]


def _check_order_entry(entry, order_id, step):
    assert entry["initial_qty"] > 0, f"order {order_id}: non-positive initial qty at event {step}"
    assert entry["remaining_resting"] >= 0 and entry["filled"] >= 0 and entry["cancelled"] >= 0
    assert entry["remaining_resting"] + entry["filled"] + entry["cancelled"] == entry["initial_qty"], (
        f"order {order_id}: per-order conservation violated at event {step}: {entry}"
    )
    assert entry["filled"] <= entry["initial_qty"], f"order {order_id}: overfilled at event {step}"
    assert entry["cancelled"] <= entry["initial_qty"]


def test_rust_engine_conservation_and_hygiene_after_every_event():
    events = _trace_events()
    engine = OrderBookEngine(hash_chain=True)
    saw_trade = False
    saw_cancel = False
    for step, event in enumerate(events):
        record = engine.process_event(event)
        assert record["seq"] == step
        summary = engine.snapshot_summary()
        _check_summary_conservation(summary, step)
        _check_touched_orders(engine, event, record, step)
        if record["fills"]:
            saw_trade = True
        if record["cancelled_qty"] > 0:
            saw_cancel = True
        if step % FULL_AUDIT_EVERY == 0 or step == len(events) - 1:
            report = engine.check_invariants()
            assert report["ok"] is True
            assert report["orders"] == summary["submitted_orders"]
            assert report["open_orders"] == summary["open_orders"]
    assert saw_trade and saw_cancel
    final = engine.snapshot_summary()
    assert final["events_processed"] == TRACE_EVENTS
    assert final["trade_count"] > 500
    assert final["total_cancelled_qty"] > 500
    assert final["open_orders"] > 0


def test_python_reference_conservation_and_hygiene_after_every_event():
    events = _trace_events()
    engine = ReferenceEngine(hash_chain=True)
    for step, event in enumerate(events):
        record = engine.process_event(event)
        assert record["seq"] == step
        summary = engine.snapshot_summary()
        _check_summary_conservation(summary, step)
        _check_touched_orders(engine, event, record, step)
        if step % FULL_AUDIT_EVERY == 0 or step == len(events) - 1:
            report = engine.check_invariants()
            assert report["ok"] is True
            assert report["orders"] == summary["submitted_orders"]
            assert report["open_orders"] == summary["open_orders"]
    final = engine.snapshot_summary()
    assert final["events_processed"] == TRACE_EVENTS
    assert final["trade_count"] > 500
    assert final["total_cancelled_qty"] > 500
    assert final["open_orders"] > 0


def test_rust_and_reference_ledgers_and_summaries_agree_on_full_trace():
    columns = generate_order_flow(TRACE_EVENTS, seed=SEED)
    rust = OrderBookEngine(hash_chain=True)
    reference = ReferenceEngine(hash_chain=True)
    rust.process_batch(columns, collect=False)
    reference.process_batch({name: columns[name].tolist() for name in columns}, collect=False)
    assert rust.snapshot_summary() == reference.snapshot_summary()
    assert rust.check_invariants()["ok"] is True
    assert reference.check_invariants()["ok"] is True
    summary = rust.snapshot_summary()
    assert summary["qty_residual"] == 0
    # Every order in the ledger satisfies remaining + filled + cancelled == initial in both engines.
    for order_id in range(1, summary["submitted_orders"] + 1):
        assert rust.ledger_entry(order_id) == reference.ledger_entry(order_id), f"ledger mismatch for {order_id}"
    assert rust.ledger_entry(summary["submitted_orders"] + 1) is None
    assert reference.ledger_entry(summary["submitted_orders"] + 1) is None
