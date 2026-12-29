"""Seeded synthetic limit-order-flow generator (NumPy ``Generator`` / PCG64).

The generator is a deterministic mock market, not calibrated to any real venue. It produces the
five columnar int64 event arrays consumed by both engines:

* Events are 70% limit orders and 30% cancels. Cancel ids are drawn from a bounded pool of
  recently submitted limit orders, so most cancels target orders the engine has seen recently;
  cancelling an id that has already been filled or cancelled is a valid no-op.
* Half of the limit orders are passive near-touch quotes around the mid-price (at or behind the
  best bid / best ask by a few ticks); the other half are priced through the opposite touch to
  generate trades. A small fraction of orders are larger "block" orders that can walk several
  price levels.
* Quantities are lognormal-rounded and clipped to ``1..100`` lots, with roughly 2% block orders
  in ``101..500`` lots.
* The mid-price is an integer mean-reverting random walk around ``start_price_ticks`` with a
  one-tick half-spread (prices are integer ticks; no floating-point price ever enters matching).

Generation is sequential and depends only on prior state, so for the same seed the first ``k``
events of an ``n``-event trace equal the ``k``-event trace for any ``k < n``.
"""

from __future__ import annotations

from collections import deque

import numpy as np

DEFAULT_START_PRICE_TICKS = 1_000_000
DEFAULT_MAX_RECENT_POOL = 50_000
CANCEL_FRACTION = 0.30
AGGRESSIVE_FRACTION = 0.50
TOUCH_OFFSETS = 4  # passive quotes sit 0..3 ticks behind the touch
CROSS_OFFSETS = 3  # aggressive orders cross by 0..2 ticks
BLOCK_FRACTION = 0.02
MIN_QTY = 1
MAX_QTY = 100
MAX_BLOCK_QTY = 500


def generate_order_flow(
    n_events: int,
    seed: int = 42,
    start_price_ticks: int = DEFAULT_START_PRICE_TICKS,
    max_recent_pool: int = DEFAULT_MAX_RECENT_POOL,
) -> dict[str, np.ndarray]:
    """Generate ``n_events`` seeded synthetic events as five contiguous ``int64`` arrays.

    Returns a dict with keys ``event_type`` (1 limit / 2 cancel), ``order_id`` (positive, unique
    across limit orders), ``side`` (0 buy / 1 sell / -1 cancel), ``price_ticks`` and ``qty``.
    """
    if n_events < 0:
        raise ValueError(f"n_events must be non-negative (got {n_events})")
    if start_price_ticks <= 200:
        raise ValueError(f"start_price_ticks must exceed 200 (got {start_price_ticks})")
    if max_recent_pool < 1:
        raise ValueError(f"max_recent_pool must be positive (got {max_recent_pool})")

    rng = np.random.default_rng(seed)
    event_type = np.empty(n_events, dtype=np.int64)
    order_id = np.empty(n_events, dtype=np.int64)
    side = np.empty(n_events, dtype=np.int64)
    price_ticks = np.empty(n_events, dtype=np.int64)
    qty = np.empty(n_events, dtype=np.int64)

    target = int(start_price_ticks)
    mid = target
    half_spread = 1
    next_id = 1

    pool_ids: list[int] = []
    pool_pos: dict[int, int] = {}
    pool_fifo: deque[int] = deque()

    for i in range(n_events):
        # Mean-reverting integer random walk: step +1 with probability 0.5 + drift.
        drift = (target - mid) / 4000.0
        if drift > 0.45:
            drift = 0.45
        elif drift < -0.45:
            drift = -0.45
        mid += 1 if rng.random() < 0.5 + drift else -1

        u = rng.random()
        if u < CANCEL_FRACTION and pool_ids:
            idx = int(rng.integers(0, len(pool_ids)))
            cancelled_id = pool_ids[idx]
            last = pool_ids.pop()
            del pool_pos[cancelled_id]
            if idx < len(pool_ids):
                pool_ids[idx] = last
                pool_pos[last] = idx
            event_type[i] = 2
            order_id[i] = cancelled_id
            side[i] = -1
            price_ticks[i] = 0
            qty[i] = 0
            continue

        is_buy = rng.random() < 0.5
        aggressive = rng.random() < AGGRESSIVE_FRACTION
        offset = int(rng.integers(0, TOUCH_OFFSETS))
        if aggressive:
            cross = int(rng.integers(0, CROSS_OFFSETS))
            if is_buy:
                price = mid + half_spread + cross
            else:
                price = mid - half_spread - cross
        elif is_buy:
            price = mid - half_spread - offset
        else:
            price = mid + half_spread + offset
        if price < 1:
            price = 1

        if rng.random() < BLOCK_FRACTION:
            quantity = int(rng.integers(MAX_QTY + 1, MAX_BLOCK_QTY + 1))
        else:
            raw = rng.lognormal(mean=2.3, sigma=0.75)
            quantity = int(round(raw))
            if quantity < MIN_QTY:
                quantity = MIN_QTY
            elif quantity > MAX_QTY:
                quantity = MAX_QTY

        oid = next_id
        next_id += 1
        event_type[i] = 1
        order_id[i] = oid
        side[i] = 0 if is_buy else 1
        price_ticks[i] = price
        qty[i] = quantity

        # Bounded pool of recent limit-order ids (swap-remove list + FIFO eviction).
        if len(pool_ids) >= max_recent_pool:
            while pool_fifo:
                old = pool_fifo.popleft()
                j = pool_pos.pop(old, None)
                if j is not None:
                    last = pool_ids.pop()
                    if j < len(pool_ids):
                        pool_ids[j] = last
                        pool_pos[last] = j
                    break
        pool_pos[oid] = len(pool_ids)
        pool_ids.append(oid)
        pool_fifo.append(oid)

    return {
        "event_type": event_type,
        "order_id": order_id,
        "side": side,
        "price_ticks": price_ticks,
        "qty": qty,
    }
