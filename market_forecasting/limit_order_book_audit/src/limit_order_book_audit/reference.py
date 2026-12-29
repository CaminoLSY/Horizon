"""Pure-Python reference engine and audit hash chain for ``limit_order_book_audit``.

Standard library only (``bisect``, ``collections``, ``hashlib``, ``operator``, ``struct``).
The Rust core in ``src/book.rs`` and ``src/hash_chain.rs`` implements the same matching rules
and the same canonical byte layout. The test-suite asserts that both engines produce identical
fills, identical snapshots and byte-identical SHA-256 digests for every event.

Event rows are ``(event_type, order_id, side, price_ticks, qty)`` with

* ``event_type``: 1 = limit, 2 = cancel
* ``side``: 0 = buy, 1 = sell, -1 = cancel
* cancel rows must carry ``side == -1, price_ticks == 0, qty == 0``

Canonical message for event ``i`` (all integers little-endian)::

    seq            u64
    event_tag      u8    (1 = limit, 2 = cancel)
    side           u8    (0 = buy, 1 = sell, 0xFF = cancel)
    price_ticks    i64
    qty            i64
    order_id       u64
    num_fills      u32
    num_fills x (maker_order_id u64, taker_order_id u64, price_ticks i64, qty i64)
    cancelled_qty  u64

and ``chain_0 = SHA256(b"horizon-lob-audit-v1")``, ``chain_{i+1} = SHA256(chain_i || msg_i)``.
"""

from __future__ import annotations

import hashlib
import operator
import struct
from bisect import bisect_left, insort
from collections import deque
from collections.abc import Mapping
from typing import Any

DOMAIN_SEPARATOR = b"horizon-lob-audit-v1"
EVENT_LIMIT = 1
EVENT_CANCEL = 2
SIDE_BUY = 0
SIDE_SELL = 1
SIDE_CANCEL = -1
COLUMN_NAMES = ("event_type", "order_id", "side", "price_ticks", "qty")

_HEADER = struct.Struct("<QBBqqQI")
_FILL = struct.Struct("<QQqq")
_TAIL = struct.Struct("<Q")
_ZERO_TAIL = _TAIL.pack(0)
_U64_MAX = (1 << 64) - 1
_I64_MAX = (1 << 63) - 1
_INITIAL_CHAIN = hashlib.sha256(DOMAIN_SEPARATOR).digest()


def initial_chain_bytes() -> bytes:
    """32-byte chain state before any event is processed."""
    return _INITIAL_CHAIN


def initial_chain_hex() -> str:
    """Hexadecimal rendering of :func:`initial_chain_bytes`."""
    return _INITIAL_CHAIN.hex()


def encode_message(
    seq: int,
    event_type: int,
    side: int,
    price_ticks: int,
    qty: int,
    order_id: int,
    fills: list[tuple[int, int, int, int]],
    cancelled_qty: int,
) -> bytes:
    """Canonical byte encoding of one processed event."""
    side_byte = side & 0xFF
    header = _HEADER.pack(seq, event_type, side_byte, price_ticks, qty, order_id, len(fills))
    tail = _ZERO_TAIL if cancelled_qty == 0 else _TAIL.pack(cancelled_qty)
    if not fills:
        return header + tail
    parts = [header]
    parts.extend(_FILL.pack(maker, taker, price, trade) for maker, taker, price, trade in fills)
    parts.append(tail)
    return b"".join(parts)


def _coerce_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    try:
        return operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None


def normalize_event_type(value: Any) -> int:
    if isinstance(value, str):
        if value == "limit":
            return EVENT_LIMIT
        if value == "cancel":
            return EVENT_CANCEL
        raise ValueError(f"unknown event type {value!r}: expected 'limit' or 'cancel'")
    return _coerce_int(value, "event_type")


def validate_fields(
    event_type: int, order_id: int, side: int, price_ticks: int, qty: int
) -> tuple[int, int, int, int, int]:
    """Validate one row and return it unchanged; raises ``ValueError`` / ``TypeError``."""
    if order_id <= 0:
        raise ValueError(f"invalid order_id {order_id}: must be a positive integer")
    if event_type == EVENT_LIMIT:
        if side not in (0, 1):
            raise ValueError(f"invalid side {side}: expected 0 (buy) or 1 (sell)")
        if price_ticks <= 0:
            raise ValueError(f"invalid price_ticks {price_ticks}: must be a positive integer")
        if qty <= 0:
            raise ValueError(f"invalid qty {qty}: must be a positive integer")
    elif event_type == EVENT_CANCEL:
        if side != SIDE_CANCEL or price_ticks != 0 or qty != 0:
            raise ValueError(
                f"invalid cancel event fields: side={side}, price_ticks={price_ticks}, qty={qty}; "
                "cancel events require side=-1, price_ticks=0, qty=0"
            )
    else:
        raise ValueError(f"invalid event_type {event_type}: expected 1 (limit) or 2 (cancel)")
    return (event_type, order_id, side, price_ticks, qty)


def raw_from_event(event: Any) -> tuple[int | None, tuple[int, int, int, int, int]]:
    """Parse a dict, 5-tuple or 6-tuple event into ``(seq_or_None, validated_row)``."""
    if isinstance(event, Mapping):
        if "event_type" in event:
            event_type = normalize_event_type(event["event_type"])
        elif "type" in event:
            event_type = normalize_event_type(event["type"])
        else:
            raise ValueError("event dict requires 'event_type' (or 'type')")
        if "order_id" not in event:
            raise ValueError("event dict requires 'order_id'")
        order_id = _coerce_int(event["order_id"], "order_id")
        raw_seq = event.get("seq")
        seq = None if raw_seq is None else _coerce_int(raw_seq, "seq")
        if event_type == EVENT_CANCEL:
            side = _coerce_int(event.get("side", SIDE_CANCEL), "side")
            price_ticks = _coerce_int(event.get("price_ticks", 0), "price_ticks")
            qty = _coerce_int(event.get("qty", 0), "qty")
        else:
            for key in ("side", "price_ticks", "qty"):
                if key not in event:
                    raise ValueError(f"limit event dict requires '{key}'")
            side = _coerce_int(event["side"], "side")
            price_ticks = _coerce_int(event["price_ticks"], "price_ticks")
            qty = _coerce_int(event["qty"], "qty")
        return seq, validate_fields(event_type, order_id, side, price_ticks, qty)
    if isinstance(event, (tuple, list)):
        if len(event) == 5:
            row = tuple(_coerce_int(value, COLUMN_NAMES[i]) for i, value in enumerate(event))
            return None, validate_fields(*row)  # type: ignore[arg-type]
        if len(event) == 6:
            seq = _coerce_int(event[0], "seq")
            row = tuple(_coerce_int(value, COLUMN_NAMES[i]) for i, value in enumerate(event[1:]))
            return seq, validate_fields(*row)  # type: ignore[arg-type]
        raise ValueError(
            "event tuple must have 5 fields (event_type, order_id, side, price_ticks, qty) "
            f"or 6 fields with a leading seq (found {len(event)})"
        )
    raise TypeError("event must be a dict, 5-tuple or 6-tuple")


def normalize_events(events: Any) -> list[tuple[int, int, int, int, int]]:
    """Return validated rows for a columnar mapping or a sequence of events.

    Explicit ``seq`` values (6-tuples or dicts carrying ``seq``) must equal the positional index
    ``0, 1, ...``; columnar inputs and 5-tuples are positional by definition.
    """
    rows: list[tuple[int, int, int, int, int]] = []
    batch_ids: set[int] = set()
    if isinstance(events, Mapping):
        missing = [name for name in COLUMN_NAMES if name not in events]
        if missing:
            raise ValueError(f"columnar input dict is missing key '{missing[0]}'")
        columns = [list(events[name]) for name in COLUMN_NAMES]
        lengths = [len(column) for column in columns]
        if len(set(lengths)) != 1:
            raise ValueError(
                "column length mismatch: "
                + ", ".join(f"{name}={length}" for name, length in zip(COLUMN_NAMES, lengths))
            )
        event_type_col, order_id_col, side_col, price_col, qty_col = columns
        for i in range(lengths[0]):
            event_type = _coerce_int(event_type_col[i], "event_type")
            order_id = _coerce_int(order_id_col[i], "order_id")
            side = _coerce_int(side_col[i], "side")
            price_ticks = _coerce_int(price_col[i], "price_ticks")
            qty = _coerce_int(qty_col[i], "qty")
            row = validate_fields(event_type, order_id, side, price_ticks, qty)
            if event_type == EVENT_LIMIT:
                if order_id in batch_ids:
                    raise ValueError(f"duplicate order_id {order_id}: limit order ids must be unique")
                batch_ids.add(order_id)
            rows.append(row)
        return rows

    for i, event in enumerate(events):
        seq, row = raw_from_event(event)
        if seq is not None and seq != i:
            raise ValueError(f"non-monotonic seq {seq}: expected {i}")
        if row[0] == EVENT_LIMIT:
            if row[1] in batch_ids:
                raise ValueError(f"duplicate order_id {row[1]}: limit order ids must be unique")
            batch_ids.add(row[1])
        rows.append(row)
    return rows


def rows_to_columns(rows: list[tuple[int, int, int, int, int]]) -> dict[str, list[int]]:
    """Split validated rows into the five column lists."""
    return {
        "event_type": [row[0] for row in rows],
        "order_id": [row[1] for row in rows],
        "side": [row[2] for row in rows],
        "price_ticks": [row[3] for row in rows],
        "qty": [row[4] for row in rows],
    }


class ReferenceEngine:
    """Pure-Python price-time priority order book with the same API surface as the Rust engine."""

    def __init__(self, hash_chain: bool = True) -> None:
        self.bids: dict[int, deque[list[int]]] = {}
        self.asks: dict[int, deque[list[int]]] = {}
        self._bid_prices: list[int] = []  # ascending, best bid last
        self._ask_prices: list[int] = []  # ascending, best ask first
        self.index: dict[int, tuple[int, int]] = {}  # order_id -> (side, price_ticks)
        self.seen_ids: set[int] = set()
        self.ledger: dict[int, list[int]] = {}  # order_id -> [initial, remaining_resting, filled, cancelled]
        self.hash_chain_enabled = hash_chain
        self._chain = _INITIAL_CHAIN
        self.next_seq = 0
        self.total_limit_qty_submitted = 0
        self.total_filled_qty = 0
        self.total_traded_qty = 0
        self.total_open_resting_qty = 0
        self.total_cancelled_qty = 0
        self.trade_count = 0
        self.open_orders = 0

    @property
    def current_chain_hex(self) -> str:
        return self._chain.hex() if self.hash_chain_enabled else ""

    @property
    def best_bid(self) -> int | None:
        return self._bid_prices[-1] if self._bid_prices else None

    @property
    def best_ask(self) -> int | None:
        return self._ask_prices[0] if self._ask_prices else None

    def _validate_columns(
        self,
        event_type: list[int],
        order_id: list[int],
        side: list[int],
        price_ticks: list[int],
        qty: list[int],
        explicit_seqs: list[int] | None,
    ) -> set[int]:
        n = len(event_type)
        lengths = [n, len(order_id), len(side), len(price_ticks), len(qty)]
        if explicit_seqs is not None:
            lengths.append(len(explicit_seqs))
        if len(set(lengths)) != 1:
            raise ValueError(
                "column length mismatch: "
                + ", ".join(f"{name}={length}" for name, length in zip(COLUMN_NAMES, lengths))
            )
        seq_start = self.next_seq
        if seq_start + n > _U64_MAX:
            raise ValueError("sequence number overflow")
        seen_ids = self.seen_ids
        batch_ids: set[int] = set()
        submitted = 0
        budget = _I64_MAX - self.total_limit_qty_submitted
        for i in range(n):
            if explicit_seqs is not None:
                seq_value = explicit_seqs[i]
                if type(seq_value) is not int:
                    seq_value = _coerce_int(seq_value, "seq")
                if seq_value != seq_start + i:
                    raise ValueError(f"non-monotonic seq {seq_value}: expected {seq_start + i}")
            et = event_type[i]
            if type(et) is not int:
                et = _coerce_int(et, "event_type")
            oid = order_id[i]
            if type(oid) is not int:
                oid = _coerce_int(oid, "order_id")
            sd = side[i]
            if type(sd) is not int:
                sd = _coerce_int(sd, "side")
            px = price_ticks[i]
            if type(px) is not int:
                px = _coerce_int(px, "price_ticks")
            q = qty[i]
            if type(q) is not int:
                q = _coerce_int(q, "qty")
            validate_fields(et, oid, sd, px, q)
            if et == EVENT_LIMIT:
                if oid in seen_ids or oid in batch_ids:
                    raise ValueError(f"duplicate order_id {oid}: limit order ids must be unique")
                batch_ids.add(oid)
                submitted += q
                if submitted > budget:
                    raise ValueError("cumulative quantity overflow")
        return batch_ids

    def _process_columns(
        self,
        event_type: list[int],
        order_id: list[int],
        side: list[int],
        price_ticks: list[int],
        qty: list[int],
        explicit_seqs: list[int] | None,
        collect: bool,
    ) -> tuple[list[dict[str, Any]] | None, list[str], str]:
        batch_ids = self._validate_columns(event_type, order_id, side, price_ticks, qty, explicit_seqs)
        n = len(event_type)
        if batch_ids:
            self.seen_ids.update(batch_ids)

        bids = self.bids
        asks = self.asks
        bid_prices = self._bid_prices
        ask_prices = self._ask_prices
        index = self.index
        ledger = self.ledger
        hash_on = self.hash_chain_enabled
        chain = self._chain
        next_seq = self.next_seq
        total_submitted = self.total_limit_qty_submitted
        total_filled = self.total_filled_qty
        total_traded = self.total_traded_qty
        total_open = self.total_open_resting_qty
        total_cancelled = self.total_cancelled_qty
        trade_count = self.trade_count
        open_orders = self.open_orders

        records: list[dict[str, Any]] | None = [] if collect else None
        chain_hashes: list[str] = []

        for i in range(n):
            seq = next_seq + i
            et = event_type[i]
            if type(et) is not int:
                et = int(et)
            oid = order_id[i]
            if type(oid) is not int:
                oid = int(oid)
            sd = side[i]
            if type(sd) is not int:
                sd = int(sd)
            px = price_ticks[i]
            if type(px) is not int:
                px = int(px)
            q = qty[i]
            if type(q) is not int:
                q = int(q)
            fills: list[tuple[int, int, int, int]] = []
            cancelled = 0

            if et == EVENT_LIMIT:
                ledger[oid] = [q, 0, 0, 0]
                total_submitted += q
                remaining = q
                if sd == SIDE_BUY:
                    while remaining and ask_prices:
                        best = ask_prices[0]
                        if best > px:
                            break
                        level = asks[best]
                        while remaining and level:
                            maker = level[0]
                            maker_qty = maker[1]
                            maker_id = maker[0]
                            if maker_qty <= remaining:
                                trade = maker_qty
                                level.popleft()
                                del index[maker_id]
                                open_orders -= 1
                            else:
                                trade = remaining
                                maker[1] = maker_qty - trade
                            remaining -= trade
                            fills.append((maker_id, oid, best, trade))
                            maker_entry = ledger[maker_id]
                            maker_entry[1] -= trade
                            maker_entry[2] += trade
                            total_filled += 2 * trade
                            total_traded += trade
                            total_open -= trade
                            trade_count += 1
                        if not level:
                            del asks[best]
                            del ask_prices[0]
                    if remaining:
                        # A buy remainder rests on the bid side at its limit price.
                        level = bids.get(px)
                        if level is None:
                            level = deque()
                            bids[px] = level
                            insort(bid_prices, px)
                        level.append([oid, remaining])
                        index[oid] = (SIDE_BUY, px)
                        open_orders += 1
                        total_open += remaining
                    taker_entry = ledger[oid]
                    taker_entry[1] = remaining
                    taker_entry[2] = q - remaining
                else:
                    while remaining and bid_prices:
                        best = bid_prices[-1]
                        if best < px:
                            break
                        level = bids[best]
                        while remaining and level:
                            maker = level[0]
                            maker_qty = maker[1]
                            maker_id = maker[0]
                            if maker_qty <= remaining:
                                trade = maker_qty
                                level.popleft()
                                del index[maker_id]
                                open_orders -= 1
                            else:
                                trade = remaining
                                maker[1] = maker_qty - trade
                            remaining -= trade
                            fills.append((maker_id, oid, best, trade))
                            maker_entry = ledger[maker_id]
                            maker_entry[1] -= trade
                            maker_entry[2] += trade
                            total_filled += 2 * trade
                            total_traded += trade
                            total_open -= trade
                            trade_count += 1
                        if not level:
                            del bids[best]
                            bid_prices.pop()
                    if remaining:
                        # A sell remainder rests on the ask side at its limit price.
                        level = asks.get(px)
                        if level is None:
                            level = deque()
                            asks[px] = level
                            insort(ask_prices, px)
                        level.append([oid, remaining])
                        index[oid] = (SIDE_SELL, px)
                        open_orders += 1
                        total_open += remaining
                    taker_entry = ledger[oid]
                    taker_entry[1] = remaining
                    taker_entry[2] = q - remaining
            else:
                location = index.get(oid)
                if location is not None:
                    cancel_side, cancel_price = location
                    if cancel_side == SIDE_BUY:
                        level = bids[cancel_price]
                        for j in range(len(level)):
                            order = level[j]
                            if order[0] == oid:
                                cancelled = order[1]
                                del level[j]
                                break
                        if cancelled and not level:
                            del bids[cancel_price]
                            bid_prices.pop(bisect_left(bid_prices, cancel_price))
                    else:
                        level = asks[cancel_price]
                        for j in range(len(level)):
                            order = level[j]
                            if order[0] == oid:
                                cancelled = order[1]
                                del level[j]
                                break
                        if cancelled and not level:
                            del asks[cancel_price]
                            ask_prices.pop(bisect_left(ask_prices, cancel_price))
                    if cancelled:
                        del index[oid]
                        entry = ledger[oid]
                        entry[1] -= cancelled
                        entry[3] += cancelled
                        total_cancelled += cancelled
                        total_open -= cancelled
                        open_orders -= 1

            if hash_on:
                message = encode_message(seq, et, sd, px, q, oid, fills, cancelled)
                hasher = hashlib.sha256(chain)
                hasher.update(message)
                chain = hasher.digest()

            if collect:
                chain_hex = chain.hex() if hash_on else ""
                if hash_on:
                    chain_hashes.append(chain_hex)
                assert records is not None
                records.append(
                    {
                        "seq": seq,
                        "event_type": et,
                        "order_id": oid,
                        "side": sd,
                        "price_ticks": px,
                        "qty": q,
                        "fills": fills,
                        "cancelled_qty": cancelled,
                        "chain_hash": chain_hex,
                    }
                )

        self._chain = chain
        self.next_seq = next_seq + n
        self.total_limit_qty_submitted = total_submitted
        self.total_filled_qty = total_filled
        self.total_traded_qty = total_traded
        self.total_open_resting_qty = total_open
        self.total_cancelled_qty = total_cancelled
        self.trade_count = trade_count
        self.open_orders = open_orders
        final_hex = chain.hex() if hash_on else ""
        return records, chain_hashes, final_hex

    def process_event(self, event: Any, seq: int | None = None) -> dict[str, Any]:
        """Process one event and return its full output record."""
        raw_seq, row = raw_from_event(event)
        if seq is not None:
            seq = _coerce_int(seq, "seq")
            if raw_seq is not None and raw_seq != seq:
                raise ValueError(f"seq argument {seq} conflicts with event seq {raw_seq}")
            raw_seq = seq
        expected = self.next_seq
        if raw_seq is not None and raw_seq != expected:
            raise ValueError(f"non-monotonic seq {raw_seq}: expected {expected}")
        columns = [[row[0]], [row[1]], [row[2]], [row[3]], [row[4]]]
        records, _hashes, _final = self._process_columns(*columns, None, True)
        assert records is not None
        return records[0]

    def process_batch(self, events: Any, collect: bool = True) -> tuple[list[dict[str, Any]] | None, list[str], str]:
        """Process a columnar mapping or a sequence of events.

        Returns ``(records, chain_hashes, final_chain_hex)`` like the Rust engine; with
        ``collect=False`` records is ``None`` and chain_hashes is empty while matching and hash
        chaining still run in full.
        """
        if isinstance(events, Mapping):
            missing = [name for name in COLUMN_NAMES if name not in events]
            if missing:
                raise ValueError(f"columnar input dict is missing key '{missing[0]}'")
            event_type, order_id, side, price_ticks, qty = (events[name] for name in COLUMN_NAMES)
            return self._process_columns(event_type, order_id, side, price_ticks, qty, None, collect)

        event_type: list[int] = []
        order_id: list[int] = []
        side: list[int] = []
        price_ticks: list[int] = []
        qty: list[int] = []
        explicit_seqs: list[int] = []
        explicit = False
        for i, event in enumerate(events):
            raw_seq, row = raw_from_event(event)
            if raw_seq is not None:
                explicit = True
            explicit_seqs.append(self.next_seq + i if raw_seq is None else raw_seq)
            event_type.append(row[0])
            order_id.append(row[1])
            side.append(row[2])
            price_ticks.append(row[3])
            qty.append(row[4])
        return self._process_columns(
            event_type, order_id, side, price_ticks, qty, explicit_seqs if explicit else None, collect
        )

    def snapshot_summary(self) -> dict[str, Any]:
        """O(1) counters, best bid/ask and the running chain hex."""
        return {
            "events_processed": self.next_seq,
            "open_orders": self.open_orders,
            "best_bid": self.best_bid,
            "best_ask": self.best_ask,
            "total_limit_qty_submitted": self.total_limit_qty_submitted,
            "total_open_resting_qty": self.total_open_resting_qty,
            "total_filled_qty": self.total_filled_qty,
            "total_traded_qty": self.total_traded_qty,
            "total_cancelled_qty": self.total_cancelled_qty,
            "qty_residual": (
                self.total_limit_qty_submitted
                - self.total_filled_qty
                - self.total_open_resting_qty
                - self.total_cancelled_qty
            ),
            "submitted_orders": len(self.seen_ids),
            "trade_count": self.trade_count,
            "hash_chain_enabled": self.hash_chain_enabled,
            "final_chain_hex": self.current_chain_hex,
        }

    def ledger_entry(self, order_id: int) -> dict[str, int] | None:
        """Per-order accounting entry, or ``None`` for an unknown order id."""
        entry = self.ledger.get(order_id)
        if entry is None:
            return None
        return {
            "initial_qty": entry[0],
            "remaining_resting": entry[1],
            "filled": entry[2],
            "cancelled": entry[3],
        }

    def check_invariants(self) -> dict[str, Any]:
        """Full O(orders + levels + resting orders) audit of conservation and book hygiene."""
        sum_initial = 0
        sum_filled = 0
        sum_cancelled = 0
        sum_remaining = 0
        ledger_open = 0
        for order_id, entry in self.ledger.items():
            initial, remaining, filled, cancelled = entry
            if initial <= 0:
                raise ValueError(f"order {order_id}: initial qty {initial} is not positive")
            if remaining < 0 or filled < 0 or cancelled < 0:
                raise ValueError(f"order {order_id}: negative ledger quantity {entry!r}")
            if remaining + filled + cancelled != initial:
                raise ValueError(f"order {order_id}: per-order conservation violated {entry!r}")
            if remaining > 0:
                ledger_open += 1
                if order_id not in self.index:
                    raise ValueError(f"order {order_id}: has resting qty but is not indexed")
            elif order_id in self.index:
                raise ValueError(f"order {order_id}: indexed with zero resting qty")
            sum_initial += initial
            sum_filled += filled
            sum_cancelled += cancelled
            sum_remaining += remaining

        if len(self.ledger) != len(self.seen_ids):
            raise ValueError(f"ledger has {len(self.ledger)} orders but {len(self.seen_ids)} order ids were submitted")
        if sum_initial != self.total_limit_qty_submitted:
            raise ValueError(f"submitted total {self.total_limit_qty_submitted} != ledger sum {sum_initial}")
        if sum_filled != self.total_filled_qty:
            raise ValueError(f"filled total {self.total_filled_qty} != ledger sum {sum_filled}")
        if self.total_traded_qty * 2 != self.total_filled_qty:
            raise ValueError(
                f"traded volume {self.total_traded_qty} does not match per-order filled total {self.total_filled_qty}"
            )
        if sum_cancelled != self.total_cancelled_qty:
            raise ValueError(f"cancelled total {self.total_cancelled_qty} != ledger sum {sum_cancelled}")
        if sum_remaining != self.total_open_resting_qty:
            raise ValueError(f"open resting total {self.total_open_resting_qty} != ledger sum {sum_remaining}")
        if ledger_open != self.open_orders or len(self.index) != self.open_orders:
            raise ValueError(
                f"open order count mismatch: ledger={ledger_open}, index={len(self.index)}, counter={self.open_orders}"
            )
        if self.total_limit_qty_submitted != (
            self.total_filled_qty + self.total_open_resting_qty + self.total_cancelled_qty
        ):
            raise ValueError("global quantity conservation violated")

        book_qty = 0
        book_count = 0
        for price, level in self.bids.items():
            if not level:
                raise ValueError(f"empty bid price level {price}")
            for order in level:
                if order[1] <= 0:
                    raise ValueError(f"resting bid {order[0]} has non-positive qty {order[1]}")
                if self.index.get(order[0]) != (SIDE_BUY, price):
                    raise ValueError(f"resting bid {order[0]} is not indexed consistently")
                book_qty += order[1]
                book_count += 1
        for price, level in self.asks.items():
            if not level:
                raise ValueError(f"empty ask price level {price}")
            for order in level:
                if order[1] <= 0:
                    raise ValueError(f"resting ask {order[0]} has non-positive qty {order[1]}")
                if self.index.get(order[0]) != (SIDE_SELL, price):
                    raise ValueError(f"resting ask {order[0]} is not indexed consistently")
                book_qty += order[1]
                book_count += 1
        if book_qty != self.total_open_resting_qty or book_count != self.open_orders:
            raise ValueError(
                f"book totals mismatch: qty={book_qty} vs {self.total_open_resting_qty}, "
                f"orders={book_count} vs {self.open_orders}"
            )
        if len(bid_prices_sorted := self._bid_prices) != len(self.bids) or sorted(self.bids) != bid_prices_sorted:
            raise ValueError("bid price index is inconsistent with the bid levels")
        if len(self._ask_prices) != len(self.asks) or sorted(self.asks) != self._ask_prices:
            raise ValueError("ask price index is inconsistent with the ask levels")
        if self.best_bid is not None and self.best_ask is not None and self.best_bid >= self.best_ask:
            raise ValueError(f"crossed book: best bid {self.best_bid} >= best ask {self.best_ask}")
        return {
            "ok": True,
            "orders": len(self.seen_ids),
            "open_orders": self.open_orders,
            "bid_levels": len(self.bids),
            "ask_levels": len(self.asks),
        }
