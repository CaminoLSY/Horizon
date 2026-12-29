"""Seeded synthetic limit-order-flow generator (NumPy ``Generator`` / PCG64).

The generator is a deterministic mock market, not calibrated to any real venue. It produces the
five columnar int64 event arrays consumed by both engines:

* Events are mostly limit orders with a cancel fraction; the exact mix depends on the named
  ``profile`` (see :data:`PROFILES`). Cancel ids are drawn from a bounded pool of recently
  submitted limit orders, so most cancels target orders the engine has seen recently;
  cancelling an id that has already been filled or cancelled is a valid no-op.
* Limit orders are split into passive quotes around the mid-price and aggressive orders priced
  through the opposite touch to generate trades. A small fraction of orders are larger "block"
  orders that can walk several price levels (baseline profile only).
* Quantities are lognormal-rounded and clipped to ``1..100`` lots, with roughly 2% block orders
  in ``101..500`` lots (baseline profile only).
* The mid-price follows an integer mean-reverting random walk around ``start_price_ticks``; the
  exact half-spread and step schedule depend on the profile.

Profiles
--------
``baseline``
    Original generator kept byte-for-byte identical for comparability: 70% limit / 30% cancel;
    of the limits 50% are aggressive (cross the opposite touch by 0..2 ticks) and 50% are
    passive quotes 0..3 ticks behind the touch; 2% block orders (qty 101..500), other quantities
    lognormal-rounded and clipped to 1..100; the mid-price takes one +/-1 tick step per event
    with mean reversion ``(target - mid) / 4000`` (clamped to +/-0.45 drift).

``cancel_stress``
    Deliberately builds deep FIFO queues at a few price levels to exercise the documented
    ``O(q_level)`` cancellation cost (``VecDeque::remove`` shift in Rust, linear scan + list
    delete in the Python reference). 50% limit / 50% cancel events; the mid-price is fixed at
    ``start_price_ticks`` so all passive quotes cluster at four price levels (``mid +/- 1`` and
    ``mid +/- 2`` ticks). Of the limit orders 98% are passive within 2 ticks of the touch
    (offset uniform on ``{0, 1}``) and 2% are aggressive orders that cross by zero extra ticks
    (priced at the opposite touch). No block orders; quantities are the same lognormal-rounded
    values clipped to ``1..100``. Cancels target uniformly random ids from the active pool of
    recent limits and every limit adds to a queue while cancels remove at most one resting
    order, so the resting-order count behaves like a reflected random walk that grows with
    trace length while staying concentrated on four price levels instead of dispersing across
    the book; per-level FIFO queues reach hundreds of resting orders at a 1M-event trace.

Generation is sequential and depends only on prior state, so for the same seed and profile the
first ``k`` events of an ``n``-event trace equal the ``k``-event trace for any ``k < n``.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

DEFAULT_START_PRICE_TICKS = 1_000_000
DEFAULT_MAX_RECENT_POOL = 50_000
DEFAULT_PROFILE = "baseline"

#: Baseline profile constants (kept as module-level names for backward compatibility).
CANCEL_FRACTION = 0.30
AGGRESSIVE_FRACTION = 0.50
TOUCH_OFFSETS = 4  # passive quotes sit 0..3 ticks behind the touch
CROSS_OFFSETS = 3  # aggressive orders cross by 0..2 ticks
BLOCK_FRACTION = 0.02
MIN_QTY = 1
MAX_QTY = 100
MAX_BLOCK_QTY = 500

#: Named generator profiles. Each value documents the exact parameter mix used by the generator.
PROFILES: dict[str, dict[str, Any]] = {
    "baseline": {
        "description": (
            "70% limit / 30% cancel; limits: 50% aggressive crossing 0..2 ticks, 50% passive 0..3 ticks "
            "behind touch; 2% block qty 101..500, else lognormal qty 1..100; mid random walk +/-1 tick "
            "per event with mean reversion (target - mid) / 4000"
        ),
        "cancel_fraction": CANCEL_FRACTION,
        "aggressive_fraction": AGGRESSIVE_FRACTION,
        "touch_offsets": TOUCH_OFFSETS,
        "cross_offsets": CROSS_OFFSETS,
        "block_fraction": BLOCK_FRACTION,
        "mid_move_prob": 1.0,
        "min_qty": MIN_QTY,
        "max_qty": MAX_QTY,
        "max_block_qty": MAX_BLOCK_QTY,
    },
    "cancel_stress": {
        "description": (
            "50% limit / 50% cancel; limits: 98% passive within 2 ticks of touch (offsets 0..1), "
            "2% aggressive at the opposite touch (0 extra ticks); no block orders, lognormal qty 1..100; "
            "mid fixed at start_price_ticks so queues concentrate on four price levels (mid +/- 1, mid +/- 2)"
        ),
        "cancel_fraction": 0.50,
        "aggressive_fraction": 0.02,
        "touch_offsets": 2,
        "cross_offsets": 1,
        "block_fraction": 0.0,
        "mid_move_prob": 0.0,
        "min_qty": 1,
        "max_qty": 100,
        "max_block_qty": 500,
    },
}


def generate_order_flow(
    n_events: int,
    seed: int = 42,
    start_price_ticks: int = DEFAULT_START_PRICE_TICKS,
    max_recent_pool: int = DEFAULT_MAX_RECENT_POOL,
    profile: str = DEFAULT_PROFILE,
) -> dict[str, np.ndarray]:
    """Generate ``n_events`` seeded synthetic events as five contiguous ``int64`` arrays.

    Returns a dict with keys ``event_type`` (1 limit / 2 cancel), ``order_id`` (positive, unique
    across limit orders), ``side`` (0 buy / 1 sell / -1 cancel), ``price_ticks`` and ``qty``.
    ``profile`` selects one of the named presets in :data:`PROFILES` (``"baseline"`` is the
    original generator; ``"cancel_stress"`` concentrates passive flow at a few price levels with
    a 50% cancel rate to build deep FIFO queues).
    """
    if profile not in PROFILES:
        known = ", ".join(sorted(PROFILES))
        raise ValueError(f"unknown order-flow profile {profile!r}: expected one of {known}")
    params = PROFILES[profile]
    if n_events < 0:
        raise ValueError(f"n_events must be non-negative (got {n_events})")
    if start_price_ticks <= 200:
        raise ValueError(f"start_price_ticks must exceed 200 (got {start_price_ticks})")
    if max_recent_pool < 1:
        raise ValueError(f"max_recent_pool must be positive (got {max_recent_pool})")

    cancel_fraction = float(params["cancel_fraction"])
    aggressive_fraction = float(params["aggressive_fraction"])
    touch_offsets = int(params["touch_offsets"])
    cross_offsets = int(params["cross_offsets"])
    block_fraction = float(params["block_fraction"])
    mid_move_prob = float(params["mid_move_prob"])
    min_qty = int(params["min_qty"])
    max_qty = int(params["max_qty"])
    max_block_qty = int(params["max_block_qty"])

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
        if mid_move_prob >= 1.0:
            mid += 1 if rng.random() < 0.5 + drift else -1
        else:
            if rng.random() < mid_move_prob:
                mid += 1 if rng.random() < 0.5 + drift else -1

        u = rng.random()
        if u < cancel_fraction and pool_ids:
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
        aggressive = rng.random() < aggressive_fraction
        offset = int(rng.integers(0, touch_offsets))
        if aggressive:
            cross = int(rng.integers(0, cross_offsets))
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

        if rng.random() < block_fraction:
            quantity = int(rng.integers(max_qty + 1, max_block_qty + 1))
        else:
            raw = rng.lognormal(mean=2.3, sigma=0.75)
            quantity = int(round(raw))
            if quantity < min_qty:
                quantity = min_qty
            elif quantity > max_qty:
                quantity = max_qty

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
