"""Limit order book (Rust core) with a SHA-256 hash-chained audit log.

Public API:

* :class:`OrderBookEngine` — price-time priority matching in Rust (PyO3), GIL released per batch.
* :class:`ReferenceEngine` — pure-Python reference engine (standard library only) with the same
  matching rules and the same canonical byte-level SHA-256 hash chain.
* :func:`verify_chain` — independent auditor that re-executes input events in Python and reports
  the first mismatching event index (or ``None``).
* :func:`to_columns` — helper that packs events into the five ``numpy.int64`` columns.
"""

from .engine import (
    COLUMN_NAMES,
    DOMAIN_SEPARATOR,
    EVENT_CANCEL,
    EVENT_LIMIT,
    SIDE_BUY,
    SIDE_CANCEL,
    SIDE_SELL,
    OrderBookEngine,
    initial_chain_bytes,
    initial_chain_hex,
    to_columns,
    verify_chain,
)
from .reference import ReferenceEngine, encode_message, normalize_events

__version__ = "0.1.0"

__all__ = [
    "COLUMN_NAMES",
    "DOMAIN_SEPARATOR",
    "EVENT_CANCEL",
    "EVENT_LIMIT",
    "OrderBookEngine",
    "ReferenceEngine",
    "SIDE_BUY",
    "SIDE_CANCEL",
    "SIDE_SELL",
    "__version__",
    "encode_message",
    "initial_chain_bytes",
    "initial_chain_hex",
    "normalize_events",
    "to_columns",
    "verify_chain",
]
