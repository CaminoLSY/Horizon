"""Input validation and atomic error semantics for both engines."""

from __future__ import annotations

import numpy as np
import pytest
from limit_order_book_audit import OrderBookEngine, ReferenceEngine, _core, to_columns

ENGINES = (OrderBookEngine, ReferenceEngine)
COLUMN_NAMES = ("event_type", "order_id", "side", "price_ticks", "qty")


def limit(order_id: int, side: int, price_ticks: int, qty: int) -> tuple[int, int, int, int, int]:
    return (1, order_id, side, price_ticks, qty)


def cancel(order_id: int) -> tuple[int, int, int, int, int]:
    return (2, order_id, -1, 0, 0)


def columns_from_rows(rows):
    return {name: np.asarray([row[i] for row in rows], dtype=np.int64) for i, name in enumerate(COLUMN_NAMES)}


@pytest.mark.parametrize("engine_cls", ENGINES)
@pytest.mark.parametrize(
    "bad_event,message",
    [
        (limit(1, 0, 100, 0), "invalid qty"),
        (limit(1, 0, 100, -5), "invalid qty"),
        (limit(1, 0, 0, 5), "invalid price_ticks"),
        (limit(1, 0, -3, 5), "invalid price_ticks"),
        (limit(0, 0, 100, 5), "invalid order_id"),
        (limit(-7, 0, 100, 5), "invalid order_id"),
        (cancel(0), "invalid order_id"),
        (limit(1, 2, 100, 5), "invalid side"),
        (limit(1, -1, 100, 5), "invalid side"),
        ((9, 1, 0, 100, 5), "invalid event_type"),
        ((0, 1, 0, 100, 5), "invalid event_type"),
        ((2, 1, 0, 0, 0), "invalid cancel event fields"),
        ((2, 1, -1, 100, 0), "invalid cancel event fields"),
        ((2, 1, -1, 0, 5), "invalid cancel event fields"),
    ],
)
def test_invalid_event_fields_raise_value_error(engine_cls, bad_event, message):
    engine = engine_cls()
    engine.process_event(limit(1, 0, 100, 5))
    before = engine.snapshot_summary()
    with pytest.raises(ValueError, match=message):
        engine.process_event(bad_event)
    # Exercise the invalid event through a batch as well.
    with pytest.raises(ValueError, match=message):
        engine.process_batch([limit(3, 1, 102, 1), bad_event])
    after = engine.snapshot_summary()
    assert after == before
    assert after["events_processed"] == 1
    engine.check_invariants()


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_non_monotonic_seq_raises_value_error(engine_cls):
    engine = engine_cls()
    engine.process_batch([limit(1, 0, 100, 5), limit(2, 1, 101, 2)])
    before = engine.snapshot_summary()
    # Explicit seq going backwards, skipping ahead, or repeating after a processed batch.
    for bad_seq in (0, 1, 3, 10):
        with pytest.raises(ValueError, match="non-monotonic seq"):
            engine.process_batch([(bad_seq, *limit(3, 0, 100, 1))])
    with pytest.raises(ValueError, match="non-monotonic seq"):
        engine.process_batch([(2, *limit(3, 0, 100, 1)), (2, *limit(4, 0, 100, 1))])
    with pytest.raises(ValueError, match="non-monotonic seq"):
        engine.process_batch([limit(3, 0, 100, 1), (2, *limit(4, 0, 100, 1))])
    with pytest.raises(ValueError, match="non-monotonic seq"):
        engine.process_event(limit(3, 0, 100, 1), seq=5)
    with pytest.raises(ValueError, match="non-monotonic seq"):
        engine.process_event({"type": "cancel", "order_id": 1, "seq": 1})
    assert engine.snapshot_summary() == before
    # A correctly numbered batch (including explicit seq continuation) is accepted.
    engine.process_batch([(2, *limit(3, 0, 100, 1)), (3, *limit(4, 1, 100, 1))])
    assert engine.snapshot_summary()["events_processed"] == 4
    with pytest.raises(ValueError, match="conflicts with event seq"):
        engine.process_event({"type": "cancel", "order_id": 1, "seq": 4}, seq=5)
    engine.check_invariants()


@pytest.mark.parametrize("engine_cls", ENGINES)
def test_malformed_containers_raise_clean_errors(engine_cls):
    engine = engine_cls()
    with pytest.raises(ValueError, match="5 fields"):
        engine.process_batch([(1, 2, 3)])
    with pytest.raises(ValueError, match="5 fields"):
        engine.process_batch([(1, 2, 3, 4, 5, 6, 7)])
    with pytest.raises(TypeError):
        engine.process_batch([12345])
    with pytest.raises(ValueError, match="event_type"):
        engine.process_batch([{"order_id": 1}])
    with pytest.raises(ValueError, match="order_id"):
        engine.process_batch([{"event_type": 1, "side": 0, "price_ticks": 100, "qty": 1}])
    with pytest.raises(ValueError, match="requires 'qty'"):
        engine.process_batch([{"event_type": 1, "order_id": 1, "side": 0, "price_ticks": 100}])
    with pytest.raises(ValueError, match="unknown event type"):
        engine.process_batch([{"type": "modify", "order_id": 1}])
    assert engine.snapshot_summary()["events_processed"] == 0


def test_columnar_length_mismatch_and_dtype_errors():
    engine = OrderBookEngine()
    good = columns_from_rows([limit(1, 0, 100, 5), limit(2, 1, 101, 2)])
    bad = dict(good)
    bad["qty"] = good["qty"][:1]
    with pytest.raises(ValueError, match="column length mismatch"):
        engine.process_batch(bad)
    with pytest.raises(ValueError, match="column length mismatch"):
        _core.OrderBookEngine().process_batch(tuple(bad[name] for name in COLUMN_NAMES))
    with pytest.raises(ValueError, match="missing key 'qty'"):
        engine.process_batch({name: good[name] for name in COLUMN_NAMES[:4]})
    with pytest.raises(TypeError, match="int64"):
        engine.process_batch({name: good[name].astype(np.int32) for name in COLUMN_NAMES})
    with pytest.raises(TypeError, match="int64"):
        engine.process_batch({name: good[name].astype(np.float64) for name in COLUMN_NAMES})
    with pytest.raises(TypeError, match="1-D numpy int64"):
        engine.process_batch({**good, "qty": good["qty"].reshape(2, 1)})
    # Reference engine rejects the same malformed columnar inputs.
    reference = ReferenceEngine()
    with pytest.raises(ValueError, match="column length mismatch"):
        reference.process_batch(bad)
    with pytest.raises(ValueError, match="missing key 'qty'"):
        reference.process_batch({name: good[name].tolist() for name in COLUMN_NAMES[:4]})
    assert engine.snapshot_summary()["events_processed"] == 0
    assert reference.snapshot_summary()["events_processed"] == 0


def test_to_columns_validation():
    with pytest.raises(TypeError, match="integer dtype"):
        to_columns({"event_type": np.array([1.0]), "order_id": [1], "side": [0], "price_ticks": [100], "qty": [1]})
    with pytest.raises(ValueError, match="column length mismatch"):
        to_columns({"event_type": [1, 1], "order_id": [1], "side": [0], "price_ticks": [100], "qty": [1]})
    with pytest.raises(ValueError, match="invalid qty"):
        to_columns([limit(1, 0, 100, 0)])
    with pytest.raises(ValueError, match="outside the int64 range"):
        to_columns({**{name: [1] for name in COLUMN_NAMES}, "price_ticks": np.array([2**63], dtype=np.uint64)})
    with pytest.raises(TypeError, match="integer dtype"):
        to_columns({**{name: [1] for name in COLUMN_NAMES}, "price_ticks": [2**70]})
    columns = to_columns([limit(1, 0, 100, 5), cancel(1)])
    assert all(column.dtype == np.int64 and column.flags["C_CONTIGUOUS"] for column in columns.values())
    assert columns["side"].tolist() == [0, -1]


def test_invalid_columnar_values_fail_atomically():
    for engine in (OrderBookEngine(), OrderBookEngine(hash_chain=False)):
        rows = [limit(1, 0, 100, 5), limit(2, 1, 101, 2), limit(3, 1, 101, 0)]
        with pytest.raises(ValueError, match="invalid qty"):
            engine.process_batch(columns_from_rows(rows))
        assert engine.snapshot_summary()["events_processed"] == 0
        assert engine.snapshot_summary()["open_orders"] == 0

        duplicate_rows = [limit(1, 0, 100, 5), limit(2, 1, 101, 2), limit(1, 0, 99, 1)]
        with pytest.raises(ValueError, match="duplicate order_id 1"):
            engine.process_batch(columns_from_rows(duplicate_rows))
        assert engine.snapshot_summary()["events_processed"] == 0

        negative_price = [limit(1, 0, 100, 5), limit(2, 1, -1, 2)]
        with pytest.raises(ValueError, match="invalid price_ticks"):
            engine.process_batch(columns_from_rows(negative_price))
        assert engine.snapshot_summary()["events_processed"] == 0

        bad_cancel = [limit(1, 0, 100, 5), (2, 1, -1, 100, 0)]
        with pytest.raises(ValueError, match="invalid cancel event fields"):
            engine.process_batch(columns_from_rows(bad_cancel))
        assert engine.snapshot_summary()["events_processed"] == 0

        overflow_rows = [limit(1, 0, 100, 2**62), limit(2, 1, 101, 2**62)]
        with pytest.raises(ValueError, match="cumulative quantity overflow"):
            engine.process_batch(columns_from_rows(overflow_rows))
        assert engine.snapshot_summary()["events_processed"] == 0
        engine.check_invariants()


def test_reference_rejects_non_int_values_and_extends_columns_like_rust():
    reference = ReferenceEngine()
    with pytest.raises(TypeError, match="integer"):
        reference.process_batch([(1, 1, 0, 100, 2.5)])
    with pytest.raises(TypeError, match="integer"):
        reference.process_batch([(True, 1, 0, 100, 5)])
    # NumPy integer scalars are accepted through __index__.
    rows = [
        (np.int64(1), np.int64(1), np.int64(0), np.int64(100), np.int64(5)),
        (np.int64(2), np.int64(1), np.int64(-1), np.int64(0), np.int64(0)),
    ]
    record = reference.process_event(rows[0])
    assert record["fills"] == []
    cancel_record = reference.process_event(rows[1])
    assert cancel_record["cancelled_qty"] == 5
    reference.check_invariants()
