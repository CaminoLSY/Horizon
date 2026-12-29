"""Tamper detection via independent Python re-execution (``verify_chain``)."""

from __future__ import annotations

import copy

from limit_order_book_audit import OrderBookEngine, verify_chain


def limit(order_id: int, side: int, price_ticks: int, qty: int) -> tuple[int, int, int, int, int]:
    return (1, order_id, side, price_ticks, qty)


def cancel(order_id: int) -> tuple[int, int, int, int, int]:
    return (2, order_id, -1, 0, 0)


EVENTS = [
    limit(1, 1, 100, 4),
    limit(2, 1, 100, 3),
    limit(3, 1, 101, 5),
    limit(4, 0, 101, 6),  # index 3: fills (1, 4, 100, 4), (2, 4, 100, 2)
    limit(5, 0, 100, 5),  # index 4: fills (2, 5, 100, 1), rests 4 @ 100
    cancel(3),  # index 5: cancels the 5 left of order 3
    limit(6, 1, 100, 2),  # index 6: fills (5, 6, 100, 2)
    cancel(99),  # index 7: unknown id, no-op
    cancel(5),  # index 8: cancels the 2 left of order 5
]


def _produce_log():
    engine = OrderBookEngine(hash_chain=True)
    records, hashes, final_hex = engine.process_batch(EVENTS)
    assert records is not None
    fills_nested = [record["fills"] for record in records]
    fills_flat = [(record["seq"], *fill) for record in records for fill in record["fills"]]
    return records, hashes, fills_nested, fills_flat, final_hex


def test_untampered_log_verifies_as_none():
    records, hashes, fills_nested, fills_flat, final_hex = _produce_log()
    assert len(hashes) == len(EVENTS) == 9
    assert records[3]["fills"] == [(1, 4, 100, 4), (2, 4, 100, 2)]
    assert records[4]["fills"] == [(2, 5, 100, 1)]
    assert records[5]["cancelled_qty"] == 5
    assert records[6]["fills"] == [(5, 6, 100, 2)]
    assert records[8]["cancelled_qty"] == 2

    assert verify_chain(EVENTS, hashes) is None
    assert verify_chain(EVENTS, hashes, fills_nested) is None
    assert verify_chain(EVENTS, hashes, fills_flat) is None
    assert verify_chain(EVENTS, hashes, records) is None
    assert verify_chain(EVENTS, hashes, fills_nested, final_chain_hex=final_hex) is None


def test_tampering_with_one_fill_quantity_is_detected_at_that_event():
    _records, hashes, fills_nested, fills_flat, _final = _produce_log()
    nested = copy.deepcopy(fills_nested)
    maker, taker, price, qty = nested[3][0]
    nested[3][0] = (maker, taker, price, qty - 1)
    assert verify_chain(EVENTS, hashes, nested) == 3

    flat = list(fills_flat)
    index = flat.index((3, 1, 4, 100, 4))
    flat[index] = (3, 1, 4, 100, 3)
    assert verify_chain(EVENTS, hashes, flat) == 3

    # Changing a fill in the second (partial) fill of event 3 is also caught at index 3.
    nested2 = copy.deepcopy(fills_nested)
    maker, taker, price, qty = nested2[4][0]
    nested2[4][0] = (maker, taker, price, qty + 1)
    assert verify_chain(EVENTS, hashes, nested2) == 4


def test_tampering_with_one_fill_price_is_detected_at_that_event():
    _records, hashes, fills_nested, fills_flat, _final = _produce_log()
    nested = copy.deepcopy(fills_nested)
    maker, taker, _price, qty = nested[4][0]
    nested[4][0] = (maker, taker, 101, qty)
    assert verify_chain(EVENTS, hashes, nested) == 4

    flat = list(fills_flat)
    index = flat.index((4, 2, 5, 100, 1))
    flat[index] = (4, 2, 5, 101, 1)
    assert verify_chain(EVENTS, hashes, flat) == 4


def test_reordering_two_consecutive_events_is_detected_at_first_swapped_index():
    records, hashes, fills_nested, _fills_flat, _final = _produce_log()
    # Swapping two resting limit orders with identical (empty) fills is still caught because the
    # canonical message binds seq, order fields and fills into the digest.
    swapped_early = list(EVENTS)
    swapped_early[1], swapped_early[2] = swapped_early[2], swapped_early[1]
    assert verify_chain(swapped_early, hashes, fills_nested) == 1

    # Swapping a cancel with a crossing limit order: both fills and hashes diverge at index 5.
    swapped_late = list(EVENTS)
    swapped_late[5], swapped_late[6] = swapped_late[6], swapped_late[5]
    assert verify_chain(swapped_late, hashes, fills_nested) == 5
    assert verify_chain(swapped_late, hashes) == 5

    # Reordering the claimed fills inside a multi-fill event is caught at that event.
    nested = copy.deepcopy(fills_nested)
    nested[3] = list(reversed(nested[3]))
    assert verify_chain(EVENTS, hashes, nested) == 3


def test_truncated_and_appended_logs_are_detected():
    _records, hashes, fills_nested, fills_flat, final_hex = _produce_log()
    n = len(EVENTS)

    # Claimed log truncated relative to the input events.
    assert verify_chain(EVENTS, hashes[:-1], fills_nested[:-1]) == n - 1
    assert verify_chain(EVENTS, hashes[:-1]) == n - 1
    assert verify_chain(EVENTS, hashes, fills_nested[:-1]) == n - 1

    # Input trace truncated while the claimed log still contains the dropped event.
    assert verify_chain(EVENTS[:-1], hashes, fills_nested) == n - 1
    assert verify_chain(EVENTS[:-1], hashes[:-1], fills_nested[:-1]) is None  # prefix is self-consistent

    # Forged event appended to the input without extending the claimed log.
    forged_event = limit(10, 0, 100, 1)
    assert verify_chain(EVENTS + [forged_event], hashes, fills_nested) == n
    # Forged digest appended to the claimed log without an input event.
    assert verify_chain(EVENTS, hashes + ["00" * 32]) == n
    # Last digest replaced by a forged value.
    forged_hashes = list(hashes)
    forged_hashes[-1] = "f" * 64
    assert verify_chain(EVENTS, forged_hashes) == n - 1
    # Forged trailing fill in the flat fill log.
    forged_flat = list(fills_flat) + [(n, 5, 10, 100, 1)]
    assert verify_chain(EVENTS, hashes, forged_flat) == n
    # Forged final digest.
    assert verify_chain(EVENTS, hashes, fills_nested, final_chain_hex="0" * 64) == n
    assert final_hex != "0" * 64


def test_modified_input_event_is_detected_against_the_original_log():
    _records, hashes, fills_nested, _fills_flat, _final = _produce_log()
    modified = list(EVENTS)
    modified[3] = limit(4, 0, 101, 7)  # qty changed from 6 to 7
    assert verify_chain(modified, hashes, fills_nested) == 3
    # A no-op cancel replaced by a non-no-op cancel is detected at that event (fresh log).
    modified_cancel = list(EVENTS)
    modified_cancel[7] = cancel(5)
    assert verify_chain(modified_cancel, hashes) == 7
