"""SHA-256 hash-chain tests: layout, cross-language digest parity and batch continuation."""

from __future__ import annotations

import hashlib

import pytest
from limit_order_book_audit import (
    OrderBookEngine,
    ReferenceEngine,
    _core,
    encode_message,
    initial_chain_bytes,
    initial_chain_hex,
    to_columns,
)
from limit_order_book_audit.synthetic import generate_order_flow

INITIAL_HEX = "11b126cb0ecfb40b6104d9d472a17aa372ea3cfbfbd8628557e7cdb89468e1ff"


def _manual_message(
    seq: int,
    event_type: int,
    side: int,
    price_ticks: int,
    qty: int,
    order_id: int,
    fills: list[tuple[int, int, int, int]],
    cancelled_qty: int,
) -> bytes:
    """Independent byte-by-byte reference of the canonical layout using int.to_bytes."""
    parts = [
        seq.to_bytes(8, "little"),
        bytes([event_type]),
        bytes([side & 0xFF]),
        price_ticks.to_bytes(8, "little", signed=True),
        qty.to_bytes(8, "little", signed=True),
        order_id.to_bytes(8, "little"),
        len(fills).to_bytes(4, "little"),
    ]
    for maker, taker, price, trade in fills:
        parts.append(maker.to_bytes(8, "little"))
        parts.append(taker.to_bytes(8, "little"))
        parts.append(price.to_bytes(8, "little", signed=True))
        parts.append(trade.to_bytes(8, "little", signed=True))
    parts.append(cancelled_qty.to_bytes(8, "little"))
    return b"".join(parts)


def test_initial_chain_matches_known_digest():
    assert initial_chain_hex() == INITIAL_HEX
    assert initial_chain_bytes() == bytes.fromhex(INITIAL_HEX)
    assert _core.initial_chain_hex() == INITIAL_HEX
    assert _core.format_version() == "horizon-lob-audit-v1"
    assert len(INITIAL_HEX) == 64


def test_encode_message_byte_layout():
    fills = [(1, 3, 99, 2), (2, 3, 100, 3)]
    message = encode_message(7, 1, 0, 100, 5, 3, fills, 0)
    expected = _manual_message(7, 1, 0, 100, 5, 3, fills, 0)
    assert message == expected
    assert len(message) == 46 + 2 * 32

    cancel_message = encode_message(0, 2, -1, 0, 0, 42, [], 0)
    assert cancel_message == _manual_message(0, 2, -1, 0, 0, 42, [], 0)
    assert len(cancel_message) == 46
    assert cancel_message[8] == 2
    assert cancel_message[9] == 0xFF
    assert cancel_message[-8:] == (0).to_bytes(8, "little")

    partial_cancel = encode_message(1, 2, -1, 0, 0, 9, [], 17)
    assert partial_cancel[-8:] == (17).to_bytes(8, "little")


def _random_traces():
    burst = []
    order_id = 1
    for i in range(12):
        burst.append((1, order_id, 1, 500 + (i % 4), 3 + (i % 5)))
        order_id += 1
    for i in range(6):
        burst.append((1, order_id, 0, 510 - (i % 3), 4 + (i % 6)))
        order_id += 1
    burst.extend([(2, 3, -1, 0, 0), (2, 99, -1, 0, 0), (2, 9, -1, 0, 0), (1, order_id, 0, 520, 30)])
    return [
        ("burst", burst, None),
        ("synthetic_seed11", None, generate_order_flow(3000, seed=11)),
        ("synthetic_seed99", None, generate_order_flow(5000, seed=99)),
    ]


TRACES = _random_traces()


@pytest.mark.parametrize("name,events,columns", TRACES, ids=[trace[0] for trace in TRACES])
def test_cross_language_chain_parity_every_event(name, events, columns):
    rust_engine = OrderBookEngine(hash_chain=True)
    python_engine = ReferenceEngine(hash_chain=True)
    if columns is None:
        rust_payload = to_columns(events)
        py_payload = events
        count = len(events)
    else:
        rust_payload = columns
        py_payload = {name: columns[name].tolist() for name in columns}
        count = int(columns["event_type"].shape[0])

    rust_records, rust_hashes, rust_final = rust_engine.process_batch(rust_payload)
    py_records, py_hashes, py_final = python_engine.process_batch(py_payload)
    assert rust_records is not None and py_records is not None
    assert len(rust_hashes) == len(py_hashes) == count
    assert rust_hashes == py_hashes
    assert rust_final == py_final == rust_hashes[-1]
    assert rust_final == rust_engine.current_chain_hex == python_engine.current_chain_hex

    # Third, independent hash loop built only from int.to_bytes + hashlib (no struct, no Rust).
    chain = hashlib.sha256(b"horizon-lob-audit-v1").digest()
    assert chain.hex() == INITIAL_HEX
    for i, record in enumerate(py_records):
        message = _manual_message(
            record["seq"],
            record["event_type"],
            record["side"],
            record["price_ticks"],
            record["qty"],
            record["order_id"],
            record["fills"],
            record["cancelled_qty"],
        )
        chain = hashlib.sha256(chain + message).digest()
        assert chain.hex() == rust_hashes[i], f"digest mismatch at event {i} ({name})"
    assert chain.hex() == rust_final


def test_hash_chain_continues_across_batches():
    columns = generate_order_flow(2000, seed=77)
    events = list(zip(*(columns[name].tolist() for name in ("event_type", "order_id", "side", "price_ticks", "qty"))))
    cuts = [0, 1, 500, 1300, len(events)]

    one_shot = OrderBookEngine(hash_chain=True)
    full_records, full_hashes, full_final = one_shot.process_batch(events)

    chunked = OrderBookEngine(hash_chain=True)
    combined_records = []
    combined_hashes = []
    for start, stop in zip(cuts[:-1], cuts[1:]):
        chunk = to_columns(events[start:stop])
        records, hashes, _final = chunked.process_batch(chunk)
        assert records is not None
        combined_records.extend(records)
        combined_hashes.extend(hashes)
    assert combined_hashes == full_hashes
    assert combined_records == full_records
    assert chunked.current_chain_hex == full_final
    assert full_final != _core.initial_chain_hex()
    assert chunked.snapshot_summary() == one_shot.snapshot_summary()

    py_chunked = ReferenceEngine(hash_chain=True)
    py_hashes = []
    for start, stop in zip(cuts[:-1], cuts[1:]):
        _records, hashes, _final = py_chunked.process_batch(list(events[start:stop]))
        py_hashes.extend(hashes)
    assert py_hashes == full_hashes
    assert py_chunked.current_chain_hex == full_final


def test_hash_disabled_mode_has_no_digest_and_identical_fills():
    columns = generate_order_flow(1500, seed=13)
    hashed = OrderBookEngine(hash_chain=True)
    hashed_records, hashed_hashes, hashed_final = hashed.process_batch(columns)
    plain = OrderBookEngine(hash_chain=False)
    plain_records, plain_hashes, plain_final = plain.process_batch(columns)
    assert hashed_records is not None and plain_records is not None
    assert plain_hashes == []
    assert plain_final == ""
    assert plain.current_chain_hex == ""
    assert plain.hash_chain_enabled is False
    assert len(hashed_hashes) == 1500
    for hashed_record, plain_record in zip(hashed_records, plain_records):
        assert plain_record["chain_hash"] == ""
        assert len(hashed_record["chain_hash"]) == 64
        assert {key: value for key, value in hashed_record.items() if key != "chain_hash"} == {
            key: value for key, value in plain_record.items() if key != "chain_hash"
        }
    hashed_summary = hashed.snapshot_summary()
    plain_summary = plain.snapshot_summary()
    assert hashed_summary["final_chain_hex"] == hashed_final
    assert plain_summary["final_chain_hex"] == ""
    assert plain_summary["hash_chain_enabled"] is False
    for key in hashed_summary:
        if key not in ("final_chain_hex", "hash_chain_enabled"):
            assert plain_summary[key] == hashed_summary[key]
    plain.check_invariants()
    hashed.check_invariants()

    # The pure-Python reference behaves the same way when hashing is disabled.
    reference = ReferenceEngine(hash_chain=False)
    py_records, py_hashes, py_final = reference.process_batch({name: columns[name].tolist() for name in columns})
    assert py_records == plain_records
    assert py_hashes == [] and py_final == ""
