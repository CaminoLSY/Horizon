"""Independent pure-Python reference simulator for the agent-based double auction.

This module deliberately does not import the Rust extension. It implements the same
price-time priority limit order book, cancel-and-replace trader rules, exact integer cash and
utility ledgers, spread accounting and first-best welfare calculation as ``src/*.rs``. The
``run_reference_batch_prepared`` entry point consumes Python-list inputs prepared outside the
timed benchmark region so both engines can be compared on identical pre-generated data.
"""

from __future__ import annotations

import math
import numbers
from bisect import bisect_left, insort
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .surplus import (
    KIND_SMART_VALUE,
    KIND_ZI_C,
    KIND_ZI_U,
    MarketParams,
    SessionBatch,
    SessionInputs,
    compute_welfare,
)

SIDE_BUY = 0
SIDE_SELL = 1

SUMMARY_KEYS: tuple[str, ...] = (
    "k_star",
    "max_surplus",
    "equilibrium_lower",
    "equilibrium_upper",
    "realized_surplus",
    "trades",
    "sum_exec_price",
    "submitted_orders",
    "cancelled_orders",
    "resting_orders",
    "spread_sum",
    "spread_count",
    "min_utility",
    "negative_utility_count",
    "cash_residual",
)


class ReferenceBook:
    """Price-time priority limit order book mirroring ``src/lob.rs`` exactly."""

    __slots__ = ("bids", "asks", "bid_prices", "ask_prices", "loc", "resting_count")

    def __init__(self) -> None:
        self.bids: dict[int, deque[tuple[int, int, int, int]]] = {}
        self.asks: dict[int, deque[tuple[int, int, int, int]]] = {}
        self.bid_prices: list[int] = []  # ascending; best bid is the last element
        self.ask_prices: list[int] = []  # ascending; best ask is the first element
        self.loc: dict[int, tuple[int, int]] = {}  # order_id -> (side, price)
        self.resting_count = 0

    def best_bid(self) -> int | None:
        return self.bid_prices[-1] if self.bid_prices else None

    def best_ask(self) -> int | None:
        return self.ask_prices[0] if self.ask_prices else None

    def submit_limit_order(
        self, order_id: int, trader: int, side: int, price: int, qty: int
    ) -> list[tuple[int, int, int, int, int, int]]:
        """Match an incoming limit order and rest any remainder; return fill tuples.

        Fill tuple layout: ``(maker_order_id, taker_order_id, maker_trader, taker_trader,
        price, qty)``. Executions always occur at the resting maker's price.
        """
        if qty <= 0:
            raise ValueError("order quantity must be positive")
        remaining = qty
        fills: list[tuple[int, int, int, int, int, int]] = []
        if side == SIDE_BUY:
            while remaining > 0 and self.ask_prices:
                ask_price = self.ask_prices[0]
                if ask_price > price:
                    break
                queue = self.asks[ask_price]
                maker_id, maker_trader, maker_price, maker_qty = queue[0]
                fill_qty = remaining if remaining < maker_qty else maker_qty
                fills.append((maker_id, order_id, maker_trader, trader, ask_price, fill_qty))
                remaining -= fill_qty
                if maker_qty > fill_qty:
                    queue[0] = (maker_id, maker_trader, maker_price, maker_qty - fill_qty)
                else:
                    queue.popleft()
                    self.loc.pop(maker_id, None)
                    self.resting_count -= 1
                    if not queue:
                        del self.asks[ask_price]
                        self.ask_prices.pop(0)
            if remaining > 0:
                queue_b = self.bids.get(price)
                if queue_b is None:
                    queue_b = deque()
                    self.bids[price] = queue_b
                    insort(self.bid_prices, price)
                queue_b.append((order_id, trader, price, remaining))
                self.loc[order_id] = (SIDE_BUY, price)
                self.resting_count += 1
        else:
            while remaining > 0 and self.bid_prices:
                bid_price = self.bid_prices[-1]
                if bid_price < price:
                    break
                queue = self.bids[bid_price]
                maker_id, maker_trader, maker_price, maker_qty = queue[0]
                fill_qty = remaining if remaining < maker_qty else maker_qty
                fills.append((maker_id, order_id, maker_trader, trader, bid_price, fill_qty))
                remaining -= fill_qty
                if maker_qty > fill_qty:
                    queue[0] = (maker_id, maker_trader, maker_price, maker_qty - fill_qty)
                else:
                    queue.popleft()
                    self.loc.pop(maker_id, None)
                    self.resting_count -= 1
                    if not queue:
                        del self.bids[bid_price]
                        self.bid_prices.pop()
            if remaining > 0:
                queue_a = self.asks.get(price)
                if queue_a is None:
                    queue_a = deque()
                    self.asks[price] = queue_a
                    insort(self.ask_prices, price)
                queue_a.append((order_id, trader, price, remaining))
                self.loc[order_id] = (SIDE_SELL, price)
                self.resting_count += 1
        return fills

    def cancel_order(self, order_id: int) -> tuple[int, int, int, int] | None:
        """Cancel a resting order, returning ``(order_id, trader, price, qty)`` or ``None``."""
        entry = self.loc.pop(order_id, None)
        if entry is None:
            return None
        side, price = entry
        if side == SIDE_BUY:
            book = self.bids
            prices = self.bid_prices
        else:
            book = self.asks
            prices = self.ask_prices
        queue = book[price]
        position = None
        for idx, order in enumerate(queue):
            if order[0] == order_id:
                position = idx
                break
        if position is None:
            raise RuntimeError(f"resting order {order_id} missing from price level {price}")
        removed = queue[position]
        del queue[position]
        if not queue:
            del book[price]
            pos = bisect_left(prices, price)
            prices.pop(pos)
        self.resting_count -= 1
        return removed


@dataclass(frozen=True)
class ReferencePayload:
    """Python-list representation of a batch, prepared outside timed benchmark loops."""

    kinds: list[list[int]]
    values: list[list[int]]
    orders: list[list[list[int]]]
    uniforms: list[list[list[float]]]


def _uniform_int(lo: int, hi: int, u: float) -> int:
    """``lo + floor(u * (hi - lo + 1))`` clamped to ``[lo, hi]`` (cross-language exact)."""
    if lo > hi:
        raise ValueError(f"empty integer price range [{lo}, {hi}]")
    span = hi - lo + 1
    offset = math.floor(u * span)
    if offset < 0:
        offset = 0
    elif offset >= span:
        offset = span - 1
    return lo + offset


def _quote_price(
    kind: int,
    side: int,
    limit_value: int,
    u: float,
    best_bid: int | None,
    best_ask: int | None,
    floor: int,
    cap: int,
    value_margin: int,
    anchor_lo: int,
    anchor_hi: int,
) -> int | None:
    if kind == KIND_ZI_C:
        if side == SIDE_BUY:
            if best_bid is not None and best_bid + 1 <= limit_value:
                lo = max(floor, best_bid + 1)
            else:
                lo = floor
            return _uniform_int(lo, limit_value, u)
        if best_ask is not None and best_ask - 1 >= limit_value:
            hi = min(cap, best_ask - 1)
        else:
            hi = cap
        return _uniform_int(limit_value, hi, u)
    if kind == KIND_ZI_U:
        return _uniform_int(floor, cap, u)
    if kind == KIND_SMART_VALUE:
        if side == SIDE_BUY:
            max_pay = limit_value - value_margin
            if max_pay < anchor_lo:
                return None
            return max_pay if max_pay < anchor_hi else anchor_hi
        min_recv = limit_value + value_margin
        if min_recv > anchor_hi:
            return None
        return min_recv if min_recv > anchor_lo else anchor_lo
    raise RuntimeError(f"unknown trader kind code {kind}")


def _to_python_lists(
    kinds: Any, values: Any, orders: Any, uniforms: Any
) -> tuple[list[int], list[int], list[list[int]], list[list[float]]]:
    kinds_arr = np.asarray(kinds)
    values_arr = np.asarray(values)
    orders_arr = np.asarray(orders)
    uniforms_arr = np.asarray(uniforms)
    if kinds_arr.ndim != 1:
        raise ValueError(f"kinds must be one-dimensional (got shape {kinds_arr.shape})")
    if values_arr.ndim != 1:
        raise ValueError(f"values must be one-dimensional (got shape {values_arr.shape})")
    if orders_arr.ndim != 2:
        raise ValueError(f"orders must have shape (S, N) (got shape {orders_arr.shape})")
    if uniforms_arr.ndim != 2:
        raise ValueError(f"uniforms must have shape (S*N, 4) (got shape {uniforms_arr.shape})")
    return (
        kinds_arr.tolist(),
        values_arr.tolist(),
        orders_arr.tolist(),
        uniforms_arr.tolist(),
    )


def validate_session_lists(
    kinds: list[int],
    values: list[int],
    orders: list[list[int]],
    uniforms: list[list[float]],
    params: MarketParams,
) -> None:
    """Validate Python-list session inputs with the same domain rules as the Rust core."""
    n = params.n_traders
    half = n // 2
    steps = params.steps_per_trader
    if len(kinds) != n:
        raise ValueError(f"kinds length {len(kinds)} != n_traders {n}")
    if len(values) != n:
        raise ValueError(f"values length {len(values)} != n_traders {n}")
    if len(orders) != steps:
        raise ValueError(f"orders length {len(orders)} != steps_per_trader {steps}")
    if len(uniforms) != steps * n:
        raise ValueError(f"uniforms length {len(uniforms)} != steps_per_trader * n_traders {steps * n}")
    for idx, kind in enumerate(kinds):
        if isinstance(kind, bool) or not isinstance(kind, numbers.Integral) or not 0 <= int(kind) <= 2:
            raise ValueError(f"unknown trader kind code {kind!r} at index {idx}")
    for idx, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise ValueError(f"trader value/cost at index {idx} must be an integer (got {value!r})")
        if idx < half:
            if not params.v_min <= int(value) <= params.v_max:
                raise ValueError(
                    f"buyer value {value} at trader {idx} outside configured range "
                    f"[{params.v_min}, {params.v_max}]"
                )
        elif not params.c_min <= int(value) <= params.c_max:
            raise ValueError(
                f"seller cost {value} at trader {idx} outside configured range "
                f"[{params.c_min}, {params.c_max}]"
            )
    for round_idx, row in enumerate(orders):
        if len(row) != n:
            raise ValueError(f"order row {round_idx} length {len(row)} != n_traders {n}")
        seen = [False] * n
        for raw in row:
            if isinstance(raw, bool) or not isinstance(raw, numbers.Integral):
                raise ValueError(f"order entry {raw!r} at round {round_idx} must be an integer")
            trader = int(raw)
            if trader < 0 or trader >= n:
                raise ValueError(f"order entry {trader} at round {round_idx} is not a trader index in [0, {n})")
            if seen[trader]:
                raise ValueError(f"order row {round_idx} contains duplicate trader index {trader}")
            seen[trader] = True
    for idx, row in enumerate(uniforms):
        if len(row) != 4:
            raise ValueError(f"uniforms row {idx} length {len(row)} != 4")
        for u in row:
            if isinstance(u, bool) or not isinstance(u, numbers.Real):
                raise ValueError(f"uniform draw {u!r} at row {idx} must be a real number")
            uf = float(u)
            if not math.isfinite(uf) or not 0.0 <= uf < 1.0:
                raise ValueError(f"uniform draw {u!r} at row {idx} must be finite and in [0, 1)")


def prepare_reference_payload(
    kinds: np.ndarray | SessionBatch,
    values: np.ndarray | None = None,
    orders: np.ndarray | None = None,
    uniforms: np.ndarray | None = None,
) -> ReferencePayload:
    """Convert NumPy batch arrays (or one SessionBatch) into nested Python lists."""
    if isinstance(kinds, SessionBatch):
        batch = kinds
        return ReferencePayload(
            kinds=batch.kinds.tolist(),
            values=batch.values.tolist(),
            orders=batch.orders.tolist(),
            uniforms=batch.uniforms.tolist(),
        )
    return ReferencePayload(
        kinds=np.asarray(kinds).tolist(),
        values=np.asarray(values).tolist(),
        orders=np.asarray(orders).tolist(),
        uniforms=np.asarray(uniforms).tolist(),
    )


def _simulate_session_lists(
    kinds: list[int],
    values: list[int],
    orders: list[list[int]],
    uniforms: list[list[float]],
    params: MarketParams,
    record_trace: bool = False,
) -> dict[str, Any]:
    """Run one validated session using Python lists; mirrors ``run_session_validated`` in Rust."""
    n = params.n_traders
    half = n // 2
    steps = params.steps_per_trader
    floor = params.price_floor
    cap = params.price_cap
    margin = params.value_margin
    anchor_lo = params.anchor_low
    anchor_hi = params.anchor_high

    filled = [False] * n
    cash = [0] * n
    resting: list[int | None] = [None] * n
    book = ReferenceBook()
    submitted = 0
    cancelled = 0
    trades = 0
    sum_exec_price = 0
    spread_sum = 0
    spread_count = 0
    ledger: list[list[int]] = []
    trades_detail: list[tuple[int, int, int, int, int, int, int, int]] = []

    step = 0
    for round_idx in range(steps):
        permutation = orders[round_idx]
        for slot in range(n):
            trader = permutation[slot]
            if not filled[trader]:
                resting_id = resting[trader]
                if resting_id is not None:
                    removed = book.cancel_order(resting_id)
                    if removed is None:
                        raise RuntimeError(f"resting order {resting_id} of trader {trader} missing")
                    if removed[3] != 1:
                        raise RuntimeError("unit-order market expected cancelled qty 1")
                    resting[trader] = None
                    cancelled += 1
                    if record_trace:
                        entry = ledger[resting_id]
                        entry[6] += 1
                        entry[7] -= 1
                side = SIDE_BUY if trader < half else SIDE_SELL
                limit_value = values[trader]
                u = uniforms[step][0]
                quote = _quote_price(
                    kinds[trader],
                    side,
                    limit_value,
                    u,
                    book.best_bid(),
                    book.best_ask(),
                    floor,
                    cap,
                    margin,
                    anchor_lo,
                    anchor_hi,
                )
                if quote is not None:
                    order_id = submitted
                    submitted += 1
                    if record_trace:
                        ledger.append([order_id, trader, side, quote, 1, 0, 0, 1])
                    fills = book.submit_limit_order(order_id, trader, side, quote, 1)
                    if len(fills) > 1:
                        raise RuntimeError(f"unit order {order_id} produced {len(fills)} fills")
                    for maker_oid, taker_oid, maker_trader, _taker_trader, price, qty in fills:
                        if qty != 1 or taker_oid != order_id:
                            raise RuntimeError(f"unexpected fill on unit order {order_id}")
                        if side == SIDE_BUY:
                            buyer, seller = trader, maker_trader
                        else:
                            buyer, seller = maker_trader, trader
                        if filled[maker_trader]:
                            raise RuntimeError(f"maker trader {maker_trader} was already filled")
                        if resting[maker_trader] != maker_oid:
                            raise RuntimeError(f"maker trader {maker_trader} does not own resting order {maker_oid}")
                        cash[buyer] -= price
                        cash[seller] += price
                        filled[trader] = True
                        filled[maker_trader] = True
                        resting[maker_trader] = None
                        if record_trace:
                            taker_entry = ledger[order_id]
                            taker_entry[5] += 1
                            taker_entry[7] -= 1
                            maker_entry = ledger[maker_oid]
                            maker_entry[5] += 1
                            maker_entry[7] -= 1
                            trades_detail.append((step, order_id, maker_oid, price, 1, buyer, seller, side))
                        trades += 1
                        sum_exec_price += price
                    if not fills:
                        resting[trader] = order_id
            bid = book.best_bid()
            ask = book.best_ask()
            if bid is not None and ask is not None:
                if ask < bid:
                    raise RuntimeError(f"crossed book after step {step}: bid {bid} > ask {ask}")
                spread_sum += ask - bid
                spread_count += 1
            step += 1

    if book.resting_count != len(book.loc):
        raise RuntimeError("resting count does not match location index")
    utilities = [0] * n
    for idx in range(n):
        if filled[idx]:
            if idx < half:
                utilities[idx] = values[idx] + cash[idx]
            else:
                utilities[idx] = cash[idx] - values[idx]
    realized_surplus = sum(utilities)
    cash_residual = sum(cash)
    if cash_residual != 0:
        raise RuntimeError(f"cash conservation violated: residual {cash_residual}")
    resting_orders = book.resting_count
    filled_orders = 2 * trades
    if submitted != filled_orders + cancelled + resting_orders:
        raise RuntimeError(
            "order accounting violated: submitted "
            f"{submitted} != 2*trades {filled_orders} + cancelled {cancelled} + resting {resting_orders}"
        )
    welfare = compute_welfare(values[:half], values[half:], floor, cap)
    if realized_surplus > welfare.max_surplus:
        raise RuntimeError(
            f"realized surplus {realized_surplus} exceeded first-best maximum {welfare.max_surplus}"
        )
    if record_trace:
        if len(ledger) != submitted:
            raise RuntimeError("ledger length does not match submitted orders")
        for order_id, entry in enumerate(ledger):
            if entry[0] != order_id or entry[4] != 1 or entry[5] + entry[6] + entry[7] != entry[4]:
                raise RuntimeError(f"per-order accounting violated for order {order_id}")
        if sum(entry[5] for entry in ledger) != filled_orders:
            raise RuntimeError("ledger filled aggregate mismatch")
        if sum(entry[6] for entry in ledger) != cancelled:
            raise RuntimeError("ledger cancelled aggregate mismatch")
        if sum(entry[7] for entry in ledger) != resting_orders:
            raise RuntimeError("ledger remaining aggregate mismatch")
    result: dict[str, Any] = {
        "k_star": welfare.k_star,
        "max_surplus": welfare.max_surplus,
        "equilibrium_lower": welfare.equilibrium_lower,
        "equilibrium_upper": welfare.equilibrium_upper,
        "realized_surplus": realized_surplus,
        "trades": trades,
        "sum_exec_price": sum_exec_price,
        "submitted_orders": submitted,
        "cancelled_orders": cancelled,
        "resting_orders": resting_orders,
        "spread_sum": spread_sum,
        "spread_count": spread_count,
        "min_utility": min(utilities),
        "negative_utility_count": sum(1 for u in utilities if u < 0),
        "cash_residual": cash_residual,
        "utilities": utilities,
    }
    if record_trace:
        result["cash_deltas"] = cash
        result["trades_detail"] = trades_detail
        result["order_ledger"] = [tuple(entry) for entry in ledger]
    return result


def run_reference_session(
    kinds: Any,
    values: Any,
    orders: Any,
    uniforms: Any,
    params: MarketParams,
    *,
    record_trace: bool = True,
    validate: bool = True,
) -> dict[str, Any]:
    """Run one session with the independent pure-Python reference simulator."""
    kind_list, value_list, order_list, uniform_list = _to_python_lists(kinds, values, orders, uniforms)
    if validate:
        validate_session_lists(kind_list, value_list, order_list, uniform_list, params)
    return _simulate_session_lists(kind_list, value_list, order_list, uniform_list, params, record_trace)


def run_reference_inputs(inputs: SessionInputs, params: MarketParams, *, record_trace: bool = True) -> dict[str, Any]:
    """Convenience wrapper around :func:`run_reference_session` for a ``SessionInputs`` object."""
    return run_reference_session(
        inputs.kinds, inputs.values, inputs.orders, inputs.uniforms, params, record_trace=record_trace
    )


def _batch_dict_from_rows(rows: list[dict[str, Any]], n_traders: int) -> dict[str, np.ndarray]:
    r = len(rows)
    result: dict[str, np.ndarray] = {}
    for key in SUMMARY_KEYS:
        result[key] = np.asarray([row[key] for row in rows], dtype=np.int64)
    utilities = np.empty((r, n_traders), dtype=np.int64)
    for idx, row in enumerate(rows):
        utilities[idx] = row["utilities"]
    result["utilities"] = utilities
    return result


def run_reference_batch_prepared(
    payload: ReferencePayload,
    params: MarketParams,
    *,
    validate: bool = False,
) -> dict[str, np.ndarray]:
    """Run all sessions from a prepared Python-list payload (hot benchmark path)."""
    n = params.n_traders
    rows: list[dict[str, Any]] = []
    r = len(payload.kinds)
    for idx in range(r):
        kinds = payload.kinds[idx]
        values = payload.values[idx]
        orders = payload.orders[idx]
        uniforms = payload.uniforms[idx]
        if validate:
            validate_session_lists(kinds, values, orders, uniforms, params)
        rows.append(_simulate_session_lists(kinds, values, orders, uniforms, params, record_trace=False))
    return _batch_dict_from_rows(rows, n)


def run_reference_batch(
    batch: SessionBatch,
    params: MarketParams,
    *,
    validate: bool = True,
) -> dict[str, np.ndarray]:
    """Run a NumPy ``SessionBatch`` with the pure-Python reference simulator."""
    payload = prepare_reference_payload(batch)
    return run_reference_batch_prepared(payload, params, validate=validate)


def reference_digest_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Small helper used by tests to materialise a prepared mapping without NumPy arrays."""
    return {key: value for key, value in payload.items()}
