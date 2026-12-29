"""Python wrapper over the Rust core plus independent audit verification helpers.

``OrderBookEngine`` is the fast Rust-backed matching engine. ``verify_chain`` re-executes the
original input ``events`` through the pure-Python :class:`ReferenceEngine` from scratch and
compares every claimed fill and every intermediate SHA-256 chain value, so the audit path does
not trust the engine that produced the log.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from . import _core
from .reference import (
    COLUMN_NAMES,
    DOMAIN_SEPARATOR,
    EVENT_CANCEL,
    EVENT_LIMIT,
    SIDE_BUY,
    SIDE_CANCEL,
    SIDE_SELL,
    ReferenceEngine,
    initial_chain_bytes,
    initial_chain_hex,
    normalize_events,
    rows_to_columns,
)

__all__ = [
    "COLUMN_NAMES",
    "DOMAIN_SEPARATOR",
    "EVENT_CANCEL",
    "EVENT_LIMIT",
    "OrderBookEngine",
    "SIDE_BUY",
    "SIDE_CANCEL",
    "SIDE_SELL",
    "initial_chain_bytes",
    "initial_chain_hex",
    "to_columns",
    "verify_chain",
]

_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1


def to_columns(events: Any) -> dict[str, np.ndarray]:
    """Convert events into the five contiguous ``numpy.int64`` columns for ``process_batch``.

    Accepts a columnar mapping, a sequence of event dicts, or a sequence of 5-tuples / 6-tuples.
    """
    if isinstance(events, Mapping):
        missing = [name for name in COLUMN_NAMES if name not in events]
        if missing:
            raise ValueError(f"columnar input dict is missing key '{missing[0]}'")
        arrays: dict[str, np.ndarray] = {}
        for name in COLUMN_NAMES:
            raw = np.asarray(events[name])
            if raw.ndim != 1:
                raise ValueError(f"column '{name}' must be one-dimensional (got shape {raw.shape})")
            if not np.issubdtype(raw.dtype, np.integer):
                raise TypeError(f"column '{name}' must have an integer dtype (got {raw.dtype})")
            if raw.size and (int(raw.min()) < _I64_MIN or int(raw.max()) > _I64_MAX):
                raise ValueError(f"column '{name}' has values outside the int64 range")
            arrays[name] = np.ascontiguousarray(raw, dtype=np.int64)
        lengths = {name: int(array.shape[0]) for name, array in arrays.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(
                "column length mismatch: " + ", ".join(f"{name}={length}" for name, length in lengths.items())
            )
        return arrays
    columns = rows_to_columns(normalize_events(events))
    return {name: np.asarray(columns[name], dtype=np.int64) for name in COLUMN_NAMES}


class OrderBookEngine:
    """Price-time priority limit order book backed by the Rust ``_core`` extension.

    Parameters
    ----------
    hash_chain:
        When true (default) every processed event advances the SHA-256 audit chain. When false
        the matching core runs identically but no digest is computed (benchmark / ablation mode).

    Notes
    -----
    ``process_batch(events, collect=True)`` returns ``(records, chain_hashes, final_chain_hex)``.
    With ``collect=False`` the Rust loop still performs all matching and hashing, but skips
    materialising per-event Python objects (``records`` is ``None`` and ``chain_hashes`` is
    empty). A batch is validated before any state changes, so ``ValueError`` leaves the engine
    untouched.
    """

    def __init__(self, hash_chain: bool = True) -> None:
        self._inner = _core.OrderBookEngine(hash_chain=hash_chain)

    @property
    def next_seq(self) -> int:
        return int(self._inner.next_seq)

    @property
    def hash_chain_enabled(self) -> bool:
        return bool(self._inner.hash_chain_enabled)

    @property
    def current_chain_hex(self) -> str:
        return str(self._inner.current_chain_hex)

    def process_event(self, event: Any, seq: int | None = None) -> dict[str, Any]:
        """Process one event (dict, 5-tuple or 6-tuple) and return its full output record."""
        return self._inner.process_event(event, seq=seq)

    def process_batch(self, events: Any, collect: bool = True) -> tuple[list[dict[str, Any]] | None, list[str], str]:
        """Process columnar NumPy arrays or a sequence of events with the GIL released."""
        return self._inner.process_batch(events, collect=collect)

    def snapshot_summary(self) -> dict[str, Any]:
        """O(1) counters, best bid/ask and the running chain hex."""
        return self._inner.snapshot_summary()

    def ledger_entry(self, order_id: int) -> dict[str, int] | None:
        """Per-order accounting entry ``{initial_qty, remaining_resting, filled, cancelled}``."""
        return self._inner.ledger_entry(order_id)

    def check_invariants(self) -> dict[str, Any]:
        """Full O(orders + levels + resting orders) audit; raises ``ValueError`` on violation."""
        return self._inner.check_invariants()


def _is_fill_tuple(value: Any) -> bool:
    return (
        isinstance(value, (tuple, list))
        and len(value) == 5
        and all(isinstance(item, int) and not isinstance(item, bool) for item in value)
    )


def _normalize_fills(fills: Any) -> tuple[bool, Any]:
    """Return ``(is_flat, data)`` for claimed fills.

    Supported claim formats:

    * flat list of ``(seq, maker_order_id, taker_order_id, price_ticks, qty)`` tuples, matching
      the fill order emitted by the engines;
    * per-event nested list ``fills[i] = [(maker, taker, price, qty), ...]`` with one entry per
      input event;
    * the list of per-event output records returned by ``process_batch``.
    """
    if fills is None:
        return False, None
    fill_list = list(fills)
    if not fill_list or all(_is_fill_tuple(entry) for entry in fill_list):
        by_event: dict[int, list[tuple[int, int, int, int]]] = {}
        for entry in fill_list:
            seq, maker, taker, price, qty = entry
            by_event.setdefault(int(seq), []).append((int(maker), int(taker), int(price), int(qty)))
        return True, by_event
    per_event: list[list[tuple[int, int, int, int]]] = []
    for entry in fill_list:
        if isinstance(entry, Mapping) and "fills" in entry:
            entry = entry["fills"]
        try:
            per_event.append([tuple(int(v) for v in fill) for fill in entry])
        except (TypeError, ValueError):
            raise ValueError(
                "claimed fills must be a flat list of 5-tuples, a per-event nested list, or engine records"
            ) from None
    return False, per_event


def verify_chain(
    events: Any,
    chain_hashes: Sequence[str],
    fills: Any = None,
    *,
    final_chain_hex: str | None = None,
) -> int | None:
    """Independently verify a claimed engine log against the original input events.

    The input ``events`` are re-executed from scratch with the pure-Python reference engine and
    hash chain. Every claimed per-event chain digest and (when ``fills`` is given) every claimed
    fill is compared in order. Returns the index of the first mismatch, or ``None`` if the whole
    claimed log matches.

    Mismatch indices for structural tampering: a claimed log shorter than ``events`` mismatches at
    the first missing index, and a claimed log longer than ``events`` (or a trailing forged fill)
    mismatches at index ``len(events)``.
    """
    rows = normalize_events(events)
    n = len(rows)
    claimed_hashes = list(chain_hashes)
    is_flat, claimed_fills = _normalize_fills(fills)

    reference = ReferenceEngine(hash_chain=True)
    records, recomputed_hashes, recomputed_final = reference.process_batch(rows_to_columns(rows), collect=True)
    assert records is not None

    per_event_fills: list[list[tuple[int, int, int, int]]] | None = None
    flat_fills: dict[int, list[tuple[int, int, int, int]]] | None = None
    if claimed_fills is not None:
        if is_flat:
            flat_fills = claimed_fills
        else:
            per_event_fills = claimed_fills

    common = min(n, len(claimed_hashes))
    for i in range(common):
        if recomputed_hashes[i] != claimed_hashes[i]:
            return i
        expected = records[i]["fills"]
        if per_event_fills is not None:
            if i >= len(per_event_fills) or per_event_fills[i] != expected:
                return i
        elif flat_fills is not None:
            if flat_fills.get(i, []) != expected:
                return i

    if len(claimed_hashes) != n:
        return common
    if per_event_fills is not None and len(per_event_fills) != n:
        return min(n, len(per_event_fills))
    if flat_fills is not None:
        extra = [seq for seq in flat_fills if seq < 0 or seq >= n]
        if extra:
            return min(max(extra), n)
    if final_chain_hex is not None and final_chain_hex != recomputed_final:
        return n
    return None
