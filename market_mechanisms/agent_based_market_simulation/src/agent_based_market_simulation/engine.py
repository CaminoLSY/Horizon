"""Python engineering layer over the Rust core and the independent Python reference.

The batch and single-session entry points normalise inputs, call the PyO3 extension (which
releases the GIL and parallelises across independent sessions with Rayon), and expose exact
parity/digest helpers used by tests and the benchmark harness.
"""

from __future__ import annotations

import hashlib
import numbers
from collections.abc import Mapping
from typing import Any

import numpy as np

from . import _core
from .reference import (
    ReferencePayload,
    prepare_reference_payload,
    run_reference_batch,
    run_reference_batch_prepared,
    run_reference_inputs,
    run_reference_session,
)
from .surplus import (
    KIND_NAMES,
    MarketParams,
    SessionBatch,
    Welfare,
    allocative_efficiency,
    apportion_counts,
    compute_welfare,
    normalize_weights,
)

DIGEST_FIELDS: tuple[str, ...] = (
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
    "utilities",
)
DETAIL_ONLY_KEYS: tuple[str, ...] = ("cash_deltas", "trades_detail", "order_ledger")


def _check_threads(threads: int) -> int:
    if isinstance(threads, bool) or not isinstance(threads, numbers.Integral):
        raise ValueError(f"threads must be an integer >= 1 (got {threads!r})")
    value = int(threads)
    if value < 1:
        raise ValueError(f"threads must be >= 1 (got {value})")
    return value


def core_info() -> dict[str, str]:
    """Return the compiled extension version and canonical format identifier."""
    return {
        "version": str(_core.__version__),
        "format_version": str(_core.format_version()),
    }


def apportion_counts_core(weights: Mapping[str, float], seats: int) -> tuple[int, int, int]:
    """Apportion weights using the Rust core implementation (for cross-language tests)."""
    normalized = normalize_weights(weights)
    if isinstance(seats, bool) or not isinstance(seats, numbers.Integral) or int(seats) < 1:
        raise ValueError(f"seats must be an integer >= 1 (got {seats!r})")
    counts = _core.apportion_counts([float(x) for x in normalized], int(seats))
    return int(counts[0]), int(counts[1]), int(counts[2])


def compute_welfare_core(
    buyer_values: Any,
    seller_costs: Any,
    price_floor: int = 0,
    price_cap: int = 300,
) -> Welfare:
    """Compute welfare using the Rust core implementation (for cross-language tests)."""
    buyers = np.ascontiguousarray(np.asarray(buyer_values, dtype=np.int64).reshape(-1))
    sellers = np.ascontiguousarray(np.asarray(seller_costs, dtype=np.int64).reshape(-1))
    k_star, max_surplus, low, high = _core.compute_welfare(buyers, sellers, price_floor, price_cap)
    return Welfare(
        k_star=int(k_star),
        max_surplus=int(max_surplus),
        equilibrium_lower=int(low),
        equilibrium_upper=int(high),
    )


def _normalise_session_arrays(
    kinds: Any, values: Any, orders: Any, uniforms: Any, params: MarketParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    kinds_arr = np.asarray(kinds)
    values_arr = np.asarray(values)
    orders_arr = np.asarray(orders)
    uniforms_arr = np.asarray(uniforms)
    n = params.n_traders
    steps = params.steps_per_trader
    if kinds_arr.ndim != 1 or kinds_arr.shape[0] != n:
        raise ValueError(f"kinds must have shape ({n},) (got {kinds_arr.shape})")
    if values_arr.ndim != 1 or values_arr.shape[0] != n:
        raise ValueError(f"values must have shape ({n},) (got {values_arr.shape})")
    if orders_arr.ndim != 2 or orders_arr.shape != (steps, n):
        raise ValueError(f"orders must have shape ({steps}, {n}) (got {orders_arr.shape})")
    if uniforms_arr.ndim != 2 or uniforms_arr.shape != (steps * n, 4):
        raise ValueError(f"uniforms must have shape ({steps * n}, 4) (got {uniforms_arr.shape})")
    return (
        np.ascontiguousarray(kinds_arr, dtype=np.int64).reshape(-1),
        np.ascontiguousarray(values_arr, dtype=np.int64).reshape(-1),
        np.ascontiguousarray(orders_arr, dtype=np.int64).reshape(-1),
        np.ascontiguousarray(uniforms_arr, dtype=np.float64).reshape(-1),
    )


def run_session(
    kinds: Any,
    values: Any,
    orders: Any,
    uniforms: Any,
    params: MarketParams,
    *,
    record_trace: bool = True,
) -> dict[str, Any]:
    """Run one session through the Rust core; returns exact summary + ledger details."""
    kind_flat, value_flat, order_flat, uniform_flat = _normalise_session_arrays(
        kinds, values, orders, uniforms, params
    )
    result = _core.run_session_detail(
        kind_flat,
        value_flat,
        order_flat,
        uniform_flat,
        price_floor=int(params.price_floor),
        price_cap=int(params.price_cap),
        value_margin=int(params.value_margin),
        reference_price=int(params.reference_price),
        reference_half_width=int(params.reference_half_width),
    )
    result = dict(result)
    if not record_trace:
        for key in DETAIL_ONLY_KEYS:
            result.pop(key, None)
    return result


def _normalise_batch(batch: SessionBatch, params: MarketParams) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    kinds = np.ascontiguousarray(batch.kinds, dtype=np.int8)
    values = np.ascontiguousarray(batch.values, dtype=np.int64)
    orders = np.ascontiguousarray(batch.orders, dtype=np.int64)
    uniforms = np.ascontiguousarray(batch.uniforms, dtype=np.float64)
    r, n, steps = batch.n_sessions, batch.n_traders, batch.steps_per_trader
    if n != params.n_traders or steps != params.steps_per_trader:
        raise ValueError(
            f"batch shape (N={n}, S={steps}) does not match parameters "
            f"(N={params.n_traders}, S={params.steps_per_trader})"
        )
    if kinds.shape != (r, n):
        raise ValueError(f"batch kinds must have shape ({r}, {n}) (got {kinds.shape})")
    if values.shape != (r, n):
        raise ValueError(f"batch values must have shape ({r}, {n}) (got {values.shape})")
    if orders.shape != (r, steps, n):
        raise ValueError(f"batch orders must have shape ({r}, {steps}, {n}) (got {orders.shape})")
    if uniforms.shape != (r, steps * n, 4):
        raise ValueError(f"batch uniforms must have shape ({r}, {steps * n}, 4) (got {uniforms.shape})")
    return kinds, values, orders, uniforms


def run_batch_rust(batch: SessionBatch, params: MarketParams, *, threads: int = 1) -> dict[str, np.ndarray]:
    """Run a batch on the Rust/Rayon core. Results are ordered by session index."""
    thread_count = _check_threads(threads)
    if batch.kinds.shape[0] < 1:
        raise ValueError("batch must contain at least one session")
    kinds, values, orders, uniforms = _normalise_batch(batch, params)
    raw = _core.run_batch(
        kinds,
        values,
        orders,
        uniforms,
        v_min=int(params.v_min),
        v_max=int(params.v_max),
        c_min=int(params.c_min),
        c_max=int(params.c_max),
        price_floor=int(params.price_floor),
        price_cap=int(params.price_cap),
        value_margin=int(params.value_margin),
        reference_price=int(params.reference_price),
        reference_half_width=int(params.reference_half_width),
        threads=thread_count,
    )
    result = {key: np.asarray(raw[key]) for key in DIGEST_FIELDS}
    r, n = batch.n_sessions, batch.n_traders
    result["utilities"] = result["utilities"].reshape(r, n).copy()
    return result


def run_batch(
    batch: SessionBatch,
    params: MarketParams,
    *,
    threads: int = 1,
    engine: str = "rust",
) -> dict[str, np.ndarray]:
    """Run a batch with ``engine='rust'`` (default) or ``engine='python'`` (reference)."""
    if engine == "rust":
        return run_batch_rust(batch, params, threads=threads)
    if engine in ("python", "reference"):
        return run_reference_batch(batch, params)
    raise ValueError(f"unknown engine {engine!r}: expected 'rust' or 'python'")


def exact_batch_parity(rust: Mapping[str, np.ndarray], reference: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Compare every batch summary array and the trader-by-trader utility matrix exactly."""
    mismatches: list[str] = []
    for key in DIGEST_FIELDS:
        if key not in rust or key not in reference:
            mismatches.append(f"{key}: missing in {'rust' if key not in rust else 'reference'}")
            continue
        left = np.asarray(rust[key])
        right = np.asarray(reference[key])
        if left.shape != right.shape or left.dtype != right.dtype or not np.array_equal(left, right):
            mismatches.append(
                f"{key}: shapes {left.shape} vs {right.shape}, dtypes {left.dtype} vs {right.dtype}"
            )
    return {
        "exact": not mismatches,
        "fields_checked": len(DIGEST_FIELDS),
        "mismatches": mismatches,
    }


def assert_exact_batch_parity(rust: Mapping[str, np.ndarray], reference: Mapping[str, np.ndarray]) -> None:
    report = exact_batch_parity(rust, reference)
    if not report["exact"]:
        raise AssertionError("Rust/Python batch parity failed: " + "; ".join(report["mismatches"]))


def exact_detail_parity(rust: Mapping[str, Any], reference: Mapping[str, Any]) -> dict[str, Any]:
    """Compare a detailed Rust session result with the Python reference result exactly."""
    mismatches: list[str] = []
    expected_keys = set(DIGEST_FIELDS) | set(DETAIL_ONLY_KEYS)
    if set(rust.keys()) != set(reference.keys()):
        mismatches.append(f"key sets differ: rust={sorted(rust)} reference={sorted(reference)}")
    for key in expected_keys & set(rust.keys()) & set(reference.keys()):
        if rust[key] != reference[key]:
            mismatches.append(f"{key}: {rust[key]!r} != {reference[key]!r}")
    return {"exact": not mismatches, "fields_checked": len(expected_keys), "mismatches": mismatches}


def assert_exact_detail_parity(rust: Mapping[str, Any], reference: Mapping[str, Any]) -> None:
    report = exact_detail_parity(rust, reference)
    if not report["exact"]:
        raise AssertionError("Rust/Python session detail parity failed: " + "; ".join(report["mismatches"]))


def digest_batch_result(result: Mapping[str, Any]) -> str:
    """SHA-256 digest over all exact integer summary fields and the utility matrix.

    The digest is invariant to thread count and identical between Rust and Python whenever
    their integer arrays agree exactly. Shapes and field names are part of the hash input.
    """
    hasher = hashlib.sha256()
    hasher.update(b"horizon-abm-v1\0")
    for key in DIGEST_FIELDS:
        array = np.ascontiguousarray(np.asarray(result[key], dtype="<i8"))
        hasher.update(key.encode("ascii") + b"\0")
        hasher.update(repr(tuple(int(dim) for dim in array.shape)).encode("ascii") + b"\0")
        hasher.update(array.tobytes())
    return hasher.hexdigest()


__all__ = [
    "DETAIL_ONLY_KEYS",
    "DIGEST_FIELDS",
    "KIND_NAMES",
    "ReferencePayload",
    "allocative_efficiency",
    "apportion_counts",
    "apportion_counts_core",
    "assert_exact_batch_parity",
    "assert_exact_detail_parity",
    "compute_welfare",
    "compute_welfare_core",
    "core_info",
    "digest_batch_result",
    "exact_batch_parity",
    "exact_detail_parity",
    "prepare_reference_payload",
    "run_batch",
    "run_batch_rust",
    "run_reference_batch",
    "run_reference_batch_prepared",
    "run_reference_inputs",
    "run_reference_session",
    "run_session",
]
