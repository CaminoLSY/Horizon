"""Market model primitives: parameters, weight apportionment, seeded inputs and exact welfare.

All prices, private values, costs, cash flows and utilities are integer ticks. Only the final
ratio ``allocative_efficiency = realized_surplus / max_surplus`` and the mean spread /
execution-price summaries are floating point. This module is independent of the Rust core so
it can generate identical inputs for both engines and compute reference welfare in pure Python.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

import numpy as np

KIND_NAMES: tuple[str, ...] = ("zi_c", "zi_u", "smart_value")
KIND_CODES: dict[str, int] = {name: idx for idx, name in enumerate(KIND_NAMES)}
KIND_ZI_C = 0
KIND_ZI_U = 1
KIND_SMART_VALUE = 2
WEIGHT_SUM_TOL = 1e-9
DEFAULT_SEED_STRIDE = 1_000_003


def _as_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer (got {value!r})")
    return int(value)


def _as_seed(value: Any, name: str = "seed") -> int:
    seed = _as_int(value, name)
    if seed < 0 or seed >= 1 << 63:
        raise ValueError(f"{name} must be in [0, 2**63) (got {seed})")
    return seed


@dataclass(frozen=True)
class MarketParams:
    """Validated market configuration (all fields are integer ticks or counts)."""

    n_traders: int
    steps_per_trader: int
    v_min: int
    v_max: int
    c_min: int
    c_max: int
    price_floor: int
    price_cap: int
    value_margin: int
    reference_price: int
    reference_half_width: int

    def __post_init__(self) -> None:
        validate_market_params(self)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> MarketParams:
        if not isinstance(mapping, Mapping):
            raise ValueError("market parameters must be a mapping")
        expected = tuple(field.name for field in fields(cls))
        missing = [name for name in expected if name not in mapping]
        unknown = [str(name) for name in mapping if name not in expected]
        if missing:
            raise ValueError(f"market parameters missing keys: {missing}")
        if unknown:
            raise ValueError(f"market parameters contain unknown keys: {unknown}")
        return cls(**{name: _as_int(mapping[name], f"market.{name}") for name in expected})

    @property
    def anchor_low(self) -> int:
        return self.reference_price - self.reference_half_width

    @property
    def anchor_high(self) -> int:
        return self.reference_price + self.reference_half_width


def validate_market_params(params: MarketParams) -> None:
    """Raise ``ValueError`` if any parameter is out of range or internally inconsistent."""
    names = tuple(field.name for field in fields(MarketParams))
    for name in names:
        value = getattr(params, name)
        if isinstance(value, bool) or not isinstance(value, numbers.Integral):
            raise ValueError(f"market.{name} must be an integer (got {value!r})")
    if params.n_traders < 2 or params.n_traders % 2 != 0:
        raise ValueError(f"n_traders must be a positive even integer >= 2 (got {params.n_traders})")
    if params.steps_per_trader < 1:
        raise ValueError(f"steps_per_trader must be >= 1 (got {params.steps_per_trader})")
    if params.price_floor < 0:
        raise ValueError(f"price_floor must be non-negative (got {params.price_floor})")
    if params.price_cap <= params.price_floor:
        raise ValueError(f"price_cap ({params.price_cap}) must exceed price_floor ({params.price_floor})")
    if params.price_cap > 1_000_000_000:
        raise ValueError(f"price_cap must be <= 1_000_000_000 (got {params.price_cap})")
    if params.v_min > params.v_max:
        raise ValueError(f"v_min ({params.v_min}) must be <= v_max ({params.v_max})")
    if params.c_min > params.c_max:
        raise ValueError(f"c_min ({params.c_min}) must be <= c_max ({params.c_max})")
    if params.v_min < params.price_floor or params.v_max > params.price_cap:
        raise ValueError(
            f"buyer values [{params.v_min}, {params.v_max}] must lie inside "
            f"the price grid [{params.price_floor}, {params.price_cap}]"
        )
    if params.c_min < params.price_floor or params.c_max > params.price_cap:
        raise ValueError(
            f"seller costs [{params.c_min}, {params.c_max}] must lie inside "
            f"the price grid [{params.price_floor}, {params.price_cap}]"
        )
    if params.value_margin < 0:
        raise ValueError(f"value_margin must be non-negative (got {params.value_margin})")
    if params.reference_half_width < 0:
        raise ValueError(f"reference_half_width must be non-negative (got {params.reference_half_width})")
    anchor_low = params.reference_price - params.reference_half_width
    anchor_high = params.reference_price + params.reference_half_width
    if anchor_low < params.price_floor or anchor_high > params.price_cap:
        raise ValueError(
            f"smart-value reference band [{anchor_low}, {anchor_high}] must lie inside "
            f"the price grid [{params.price_floor}, {params.price_cap}]"
        )


def normalize_weights(weights: Mapping[str, Any]) -> tuple[float, float, float]:
    """Validate a ``{kind: weight}`` mapping and return canonical ``(zi_c, zi_u, smart_value)``."""
    if not isinstance(weights, Mapping):
        raise ValueError("weights must be a mapping from trader kind to weight")
    normalized: list[float] = []
    for kind in KIND_NAMES:
        if kind not in weights:
            normalized.append(0.0)
            continue
        value = weights[kind]
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ValueError(f"weight for {kind!r} must be a real number (got {value!r})")
        weight = float(value)
        if not math.isfinite(weight) or weight < 0.0:
            raise ValueError(f"weight for {kind!r} must be finite and non-negative (got {value!r})")
        normalized.append(weight)
    unknown = [str(name) for name in weights if name not in KIND_CODES]
    if unknown:
        raise ValueError(f"unknown trader kind(s) in weights: {unknown}")
    total = sum(normalized)
    if not math.isfinite(total) or abs(total - 1.0) > WEIGHT_SUM_TOL:
        raise ValueError(f"weights must sum to 1 within {WEIGHT_SUM_TOL} (got {total})")
    return normalized[0], normalized[1], normalized[2]


def apportion_counts(weights: Mapping[str, Any], seats: int) -> tuple[int, int, int]:
    """Largest-remainder apportionment of ``weights`` into ``seats`` for ``(zi_c, zi_u, smart_value)``.

    Seats are ``floor(weight * seats)`` plus one seat to the largest fractional remainders;
    exact ties go to the earlier canonical kind (``zi_c`` before ``zi_u`` before ``smart_value``).
    The same quota is applied independently to the buyer and seller sides.
    """
    seat_count = _as_int(seats, "seats")
    if seat_count < 1:
        raise ValueError(f"seats must be >= 1 (got {seat_count})")
    normalized = normalize_weights(weights)
    raw = [weight * seat_count for weight in normalized]
    counts = [math.floor(value) for value in raw]
    remainders = [value - math.floor(value) for value in raw]
    remaining = seat_count - sum(counts)
    order = sorted(range(len(KIND_NAMES)), key=lambda idx: (-remainders[idx], idx))
    for idx in order[:remaining]:
        counts[idx] += 1
    if sum(counts) != seat_count or any(count < 0 for count in counts):
        raise ValueError("internal apportionment error")
    return counts[0], counts[1], counts[2]


@dataclass(frozen=True)
class SessionInputs:
    """All pre-generated inputs of one independent market session."""

    seed: int
    kinds: np.ndarray  # (N,) int8 canonical kind codes
    values: np.ndarray  # (N,) int64 buyer values then seller costs
    orders: np.ndarray  # (S, N) int64 activation permutations, one row per round
    uniforms: np.ndarray  # (S*N, 4) float64; column 0 drives price draws

    @property
    def n_traders(self) -> int:
        return int(self.kinds.shape[0])

    @property
    def steps_per_trader(self) -> int:
        return int(self.orders.shape[0])


@dataclass(frozen=True)
class SessionBatch:
    """Columnar batch of independent sessions consumed by both engines."""

    seeds: np.ndarray  # (R,) int64
    kinds: np.ndarray  # (R, N) int8
    values: np.ndarray  # (R, N) int64
    orders: np.ndarray  # (R, S, N) int64
    uniforms: np.ndarray  # (R, S*N, 4) float64

    @property
    def n_sessions(self) -> int:
        return int(self.kinds.shape[0])

    @property
    def n_traders(self) -> int:
        return int(self.kinds.shape[1])

    @property
    def steps_per_trader(self) -> int:
        return int(self.orders.shape[1])


def _quota_slots(quota: tuple[int, int, int], seats: int) -> np.ndarray:
    blocks = [np.full(count, code, dtype=np.int8) for code, count in enumerate(quota) if count > 0]
    slots = np.concatenate(blocks) if blocks else np.empty(0, dtype=np.int8)
    if slots.shape[0] != seats:
        raise ValueError("quota slots do not match side size")
    return slots


def _generate_session_from_quota(
    seed: int,
    buyer_quota: tuple[int, int, int],
    seller_quota: tuple[int, int, int],
    params: MarketParams,
) -> SessionInputs:
    """Deterministic per-seed generator.

    RNG call order (NumPy ``default_rng(seed)`` / PCG64), fixed as part of the reproducibility
    contract:

    1. ``buyer_values = integers(v_min, v_max + 1, size=B)``
    2. ``seller_costs = integers(c_min, c_max + 1, size=B)``
    3. ``buyer_kinds = permutation(canonical buyer kind slots)``
    4. ``seller_kinds = permutation(canonical seller kind slots)``
    5. for each round ``r = 0..S-1``: ``orders[r] = permutation(N)``
    6. ``uniforms = random((S*N, 4))``
    """
    n = params.n_traders
    half = n // 2
    steps = params.steps_per_trader
    rng = np.random.default_rng(seed)
    buyer_values = np.asarray(rng.integers(params.v_min, params.v_max + 1, size=half, dtype=np.int64))
    seller_costs = np.asarray(rng.integers(params.c_min, params.c_max + 1, size=half, dtype=np.int64))
    buyer_kinds = np.asarray(rng.permutation(_quota_slots(buyer_quota, half)), dtype=np.int8)
    seller_kinds = np.asarray(rng.permutation(_quota_slots(seller_quota, half)), dtype=np.int8)
    orders = np.empty((steps, n), dtype=np.int64)
    for round_idx in range(steps):
        orders[round_idx] = np.asarray(rng.permutation(n), dtype=np.int64)
    uniforms = np.ascontiguousarray(rng.random((steps * n, 4)), dtype=np.float64)
    kinds = np.ascontiguousarray(np.concatenate([buyer_kinds, seller_kinds]), dtype=np.int8)
    values = np.ascontiguousarray(np.concatenate([buyer_values, seller_costs]), dtype=np.int64)
    return SessionInputs(seed=seed, kinds=kinds, values=values, orders=orders, uniforms=uniforms)


def generate_session_inputs(seed: int, weights: Mapping[str, Any], params: MarketParams) -> SessionInputs:
    """Generate one session's valuations, trader types, activation schedule and uniform stream."""
    validate_market_params(params)
    session_seed = _as_seed(seed)
    quota = apportion_counts(weights, params.n_traders // 2)
    return _generate_session_from_quota(session_seed, quota, quota, params)


def generate_batch_inputs(
    seeds: Iterable[int] | np.ndarray,
    weights: Mapping[str, Any],
    params: MarketParams,
) -> SessionBatch:
    """Generate a columnar batch of independent sessions with the same weights and parameters."""
    validate_market_params(params)
    seed_list = [_as_seed(value, "seed") for value in list(seeds)]
    if not seed_list:
        raise ValueError("seeds must be a non-empty sequence")
    quota = apportion_counts(weights, params.n_traders // 2)
    n = params.n_traders
    steps = params.steps_per_trader
    r = len(seed_list)
    kind_array = np.empty((r, n), dtype=np.int8)
    value_array = np.empty((r, n), dtype=np.int64)
    order_array = np.empty((r, steps, n), dtype=np.int64)
    uniform_array = np.empty((r, steps * n, 4), dtype=np.float64)
    for idx, session_seed in enumerate(seed_list):
        session = _generate_session_from_quota(session_seed, quota, quota, params)
        kind_array[idx] = session.kinds
        value_array[idx] = session.values
        order_array[idx] = session.orders
        uniform_array[idx] = session.uniforms
    return SessionBatch(
        seeds=np.asarray(seed_list, dtype=np.int64),
        kinds=kind_array,
        values=value_array,
        orders=order_array,
        uniforms=uniform_array,
    )


def make_mix_seeds(base_seed: int, mix_index: int, replications: int, stride: int = DEFAULT_SEED_STRIDE) -> np.ndarray:
    """Deterministic contiguous seed block for one mix: ``base + mix_index * stride + rep``."""
    base = _as_seed(base_seed, "base_seed")
    index = _as_int(mix_index, "mix_index")
    reps = _as_int(replications, "replications")
    step = _as_int(stride, "stride")
    if index < 0 or reps < 1 or step < 1:
        raise ValueError("mix_index must be >= 0 and replications/stride must be >= 1")
    seeds = base + index * step + np.arange(reps, dtype=np.int64)
    if int(seeds[-1]) >= 1 << 63:
        raise ValueError("derived session seeds exceed the int64 seed range")
    return seeds


@dataclass(frozen=True)
class Welfare:
    """Exact first-best welfare and competitive-equilibrium price interval."""

    k_star: int
    max_surplus: int
    equilibrium_lower: int
    equilibrium_upper: int


def compute_welfare(
    buyer_values: Sequence[int] | np.ndarray,
    seller_costs: Sequence[int] | np.ndarray,
    price_floor: int = 0,
    price_cap: int = 300,
) -> Welfare:
    """Pure-Python exact welfare benchmark for unit-demand private-value traders.

    * Sort buyer values descending ``v_(1) >= ... >= v_(B)`` and seller costs ascending
      ``c_(1) <= ... <= c_(B)``.
    * ``k* = #{ i : v_(i) > c_(i) }`` (strict positive marginal gain; zero-gain ties excluded).
    * ``W* = sum_{i=1..k*} (v_(i) - c_(i))``.
    * Equilibrium price interval:
      - ``k* = 0``: ``[v_(1), c_(1)]`` (no-trade band);
      - ``0 < k* < B``: ``[max(v_(k*+1), c_(k*)), min(v_(k*), c_(k*+1))]``;
      - ``k* = B``: ``[max(price_floor, c_(B)), min(price_cap, v_(B))]``.
    """
    floor = _as_int(price_floor, "price_floor")
    cap = _as_int(price_cap, "price_cap")
    buyers = [_as_int(value, "buyer value") for value in np.asarray(buyer_values).reshape(-1).tolist()]
    sellers = [_as_int(value, "seller cost") for value in np.asarray(seller_costs).reshape(-1).tolist()]
    if not buyers or len(buyers) != len(sellers):
        raise ValueError(
            f"welfare needs equal non-empty sides (got {len(buyers)} buyers, {len(sellers)} sellers)"
        )
    vs = sorted(buyers, reverse=True)
    cs = sorted(sellers)
    n = len(vs)
    k_star = 0
    max_surplus = 0
    while k_star < n and vs[k_star] > cs[k_star]:
        max_surplus += vs[k_star] - cs[k_star]
        k_star += 1
    if k_star == 0:
        low, high = vs[0], cs[0]
    elif k_star == n:
        low, high = max(floor, cs[-1]), min(cap, vs[-1])
    else:
        low = max(vs[k_star], cs[k_star - 1])
        high = min(vs[k_star - 1], cs[k_star])
    if low > high:
        raise ValueError(f"empty competitive-equilibrium interval [{low}, {high}]")
    return Welfare(k_star=k_star, max_surplus=max_surplus, equilibrium_lower=low, equilibrium_upper=high)


def allocative_efficiency(realized_surplus: int, max_surplus: int) -> float:
    """Return ``W / W*``; sessions with no feasible gains (``W* = 0``) map to ``0.0``."""
    if max_surplus < 0:
        raise ValueError("max_surplus must be non-negative")
    if max_surplus == 0:
        return 0.0
    return float(realized_surplus) / float(max_surplus)
