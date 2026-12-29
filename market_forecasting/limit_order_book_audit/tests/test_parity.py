"""Cross-language parity between the Rust core and the pure-Python reference engine."""

from __future__ import annotations

import numpy as np
import pytest
from limit_order_book_audit import OrderBookEngine, ReferenceEngine, _core, to_columns
from limit_order_book_audit.synthetic import generate_order_flow


def limit(order_id: int, side: int, price_ticks: int, qty: int) -> tuple[int, int, int, int, int]:
    return (1, order_id, side, price_ticks, qty)


def cancel(order_id: int) -> tuple[int, int, int, int, int]:
    return (2, order_id, -1, 0, 0)


def burst_trace() -> list[tuple[int, int, int, int, int]]:
    """Deterministic trace with laddered depth, multi-level sweeps, partial fills and cancels."""
    events: list[tuple[int, int, int, int, int]] = []
    order_id = 1
    for price in range(1000, 992, -1):  # bids 1000..993, three orders per level
        for _ in range(3):
            events.append(limit(order_id, 0, price, 5 + (order_id % 4)))
            order_id += 1
    for price in range(1001, 1009):  # asks 1001..1008, three orders per level
        for _ in range(3):
            events.append(limit(order_id, 1, price, 4 + (order_id % 5)))
            order_id += 1
    for qty, price in [(40, 1004), (55, 1006), (30, 1002)]:  # buy sweeps walking several levels
        events.append(limit(order_id, 0, price, qty))
        order_id += 1
    for qty, price in [(35, 996), (60, 993), (25, 999)]:  # sell sweeps walking several levels
        events.append(limit(order_id, 1, price, qty))
        order_id += 1
    # Mix of cancels: partially filled, resting, already filled and never-existing ids.
    for target in [2, 5, 9, 14, 20, 26, 31, 40, 41, 42, 43, 44, 45]:
        events.append(cancel(target))
    for i in range(60):
        side = i % 2
        aggressive = (i % 3) == 0
        if side == 0:
            price = 997 + ((i % 5) - 2) + (2 if aggressive else 0)
        else:
            price = 1004 - ((i % 5) - 2) - (2 if aggressive else 0)
        events.append(limit(order_id, side, price, 3 + (i % 11)))
        order_id += 1
        if i % 7 == 0:
            events.append(cancel(order_id - 1))
    return events


def make_traces():
    burst = burst_trace()
    synthetic_a = generate_order_flow(4000, seed=7)
    synthetic_b = generate_order_flow(6000, seed=2026)
    synthetic_cancel = generate_order_flow(2500, seed=7, profile="cancel_stress")
    return [
        ("burst", burst, None),
        ("synthetic_seed7", None, synthetic_a),
        ("synthetic_seed2026", None, synthetic_b),
        ("synthetic_cancel_stress_seed7", None, synthetic_cancel),
    ]


TRACES = make_traces()


def _run_rust(events=None, columns=None, hash_chain=True):
    engine = OrderBookEngine(hash_chain=hash_chain)
    records, hashes, final_hex = engine.process_batch(columns if columns is not None else to_columns(events))
    return engine, records, hashes, final_hex


def _run_python(events=None, columns=None, hash_chain=True):
    engine = ReferenceEngine(hash_chain=hash_chain)
    if columns is not None:
        payload = {name: columns[name].tolist() for name in columns}
    else:
        payload = events
    records, hashes, final_hex = engine.process_batch(payload)
    return engine, records, hashes, final_hex


def test_burst_trace_exercises_sweeps_partial_fills_and_noop_cancels():
    events = burst_trace()
    engine, records, _hashes, _final = _run_rust(events=events)
    assert any(len(record["fills"]) >= 2 for record in records), "expected multi-level sweeps"
    filled_makers = {fill[0] for record in records for fill in record["fills"]}
    assert any(record["cancelled_qty"] > 0 for record in records)
    assert any(
        record["event_type"] == 2 and record["cancelled_qty"] == 0 and record["order_id"] not in filled_makers
        for record in records
    )
    assert any(order_id in filled_makers for order_id in [2, 5, 9, 14, 20, 26, 31])
    summary = engine.snapshot_summary()
    assert summary["trade_count"] > 30
    assert summary["total_cancelled_qty"] > 0
    engine.check_invariants()


@pytest.mark.parametrize("name,events,columns", TRACES, ids=[trace[0] for trace in TRACES])
def test_fills_and_hashes_match_exactly(name, events, columns):
    if columns is None:
        rust_columns = to_columns(events)
        rust_engine, rust_records, rust_hashes, rust_final = _run_rust(columns=rust_columns)
        py_engine, py_records, py_hashes, py_final = _run_python(events=events)
        event_count = len(events)
    else:
        rust_columns = columns
        rust_engine, rust_records, rust_hashes, rust_final = _run_rust(columns=rust_columns)
        py_engine, py_records, py_hashes, py_final = _run_python(columns=rust_columns)
        event_count = int(columns["event_type"].shape[0])

    assert rust_records is not None and py_records is not None
    assert len(rust_records) == event_count == len(py_records)
    assert rust_final == py_final == rust_hashes[-1] == py_hashes[-1]
    assert rust_engine.snapshot_summary() == py_engine.snapshot_summary()
    for i in range(event_count):
        assert rust_records[i]["seq"] == py_records[i]["seq"] == i
        assert rust_records[i]["fills"] == py_records[i]["fills"], f"fill mismatch at event {i} ({name})"
        assert rust_records[i]["cancelled_qty"] == py_records[i]["cancelled_qty"]
        assert rust_records[i]["chain_hash"] == py_records[i]["chain_hash"], f"hash mismatch at event {i}"
    # Full record equality, including the SHA-256 chain value of every event.
    assert rust_records == py_records
    for order_id in (1, 2, 5, 10, 25, 60):
        assert rust_engine.ledger_entry(order_id) == py_engine.ledger_entry(order_id)
    rust_engine.check_invariants()
    py_engine.check_invariants()


def test_per_event_snapshots_match_step_by_step():
    columns = generate_order_flow(1500, seed=5)
    events = list(zip(*(columns[name].tolist() for name in ("event_type", "order_id", "side", "price_ticks", "qty"))))
    rust = OrderBookEngine()
    python = ReferenceEngine()
    for i, event in enumerate(events):
        rust_record = rust.process_event(event)
        python_record = python.process_event(event)
        assert rust_record == python_record, f"record mismatch at event {i}"
        assert rust.next_seq == python.next_seq == i + 1
        rust_summary = rust.snapshot_summary()
        python_summary = python.snapshot_summary()
        assert rust_summary == python_summary, f"summary mismatch at event {i}"
        assert rust_summary["best_bid"] == python.best_bid
        assert rust_summary["best_ask"] == python.best_ask


def test_core_accepts_list_of_tuples_dicts_and_explicit_seqs():
    events = burst_trace()[:40]
    expected_engine, expected_records, expected_hashes, expected_final = _run_rust(events=events)

    raw = _core.OrderBookEngine(hash_chain=True)
    records, hashes, final_hex = raw.process_batch(list(events))
    assert records == expected_records
    assert hashes == expected_hashes and final_hex == expected_final

    dict_events = []
    for event_type, order_id, side, price_ticks, qty in events:
        if event_type == 2:
            dict_events.append({"type": "cancel", "order_id": order_id})
        else:
            dict_events.append(
                {
                    "event_type": "limit",
                    "order_id": order_id,
                    "side": side,
                    "price_ticks": price_ticks,
                    "qty": qty,
                }
            )
    second = _core.OrderBookEngine(hash_chain=True)
    records2, hashes2, final2 = second.process_batch(dict_events)
    assert records2 == expected_records
    assert hashes2 == expected_hashes and final2 == expected_final

    seq_tuples = [(i, *event) for i, event in enumerate(events)]
    third = _core.OrderBookEngine(hash_chain=True)
    records3, hashes3, final3 = third.process_batch(seq_tuples)
    assert records3 == expected_records
    assert hashes3 == expected_hashes and final3 == expected_final

    # Columnar dict with NumPy arrays and columnar 5-tuple of arrays give identical results.
    columns = to_columns(events)
    fourth = _core.OrderBookEngine(hash_chain=True)
    records4, hashes4, final4 = fourth.process_batch(columns)
    assert records4 == expected_records and hashes4 == expected_hashes and final4 == expected_final
    fifth = _core.OrderBookEngine(hash_chain=True)
    column_tuple = tuple(columns[name] for name in ("event_type", "order_id", "side", "price_ticks", "qty"))
    records5, hashes5, final5 = fifth.process_batch(column_tuple)
    assert records5 == expected_records and hashes5 == expected_hashes and final5 == expected_final


def test_non_contiguous_numpy_columns_are_supported():
    columns = generate_order_flow(500, seed=3)
    doubled = {name: np.repeat(column, 2) for name, column in columns.items()}
    strided = {name: doubled[name][::2] for name in doubled}
    assert not strided["order_id"].flags["C_CONTIGUOUS"]
    engine, records, hashes, final_hex = _run_rust(columns=columns)
    strided_engine, strided_records, strided_hashes, strided_final = _run_rust(columns=strided)
    assert strided_records == records
    assert strided_hashes == hashes and strided_final == final_hex
    assert strided_engine.snapshot_summary() == engine.snapshot_summary()
