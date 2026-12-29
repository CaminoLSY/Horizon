"""Benchmark harness for the limit order book and its hash-chained audit trail.

Usage::

    python -m limit_order_book_audit.benchmark --config configs/full.yaml --output results

Design
------
* **2x2 matched grid**: Python reference and Rust core, each with the SHA-256 audit chain off
  (``*_nohash``) and on (``*_hashchain``). Speedups are only computed within matched hash-chain
  conditions: ``speedup_matching_only = median_sec(python_nohash) / median_sec(rust_nohash)`` and
  ``speedup_with_hash_chain = median_sec(python_hashchain) / median_sec(rust_hashchain)``.
  Per-engine hash-chain overhead is ``(median_sec(engine, hash=True) / median_sec(engine,
  hash=False) - 1) * 100``. For each synthetic order-flow profile (``baseline``,
  ``cancel_stress``) and trace size ``N`` the input is generated once (generation is never
  timed), then all four modes run on the same pre-generated arrays after warm-up runs, each
  rep with a fresh engine and ``collect=False`` (matching and hashing run in full; per-event
  Python objects are not materialised).
* **Micro-batch tail latency**: for each profile a trace of ``latency_events`` events is sliced
  into fixed ``latency_chunk_events`` slices. Each timed pass uses a fresh engine and processes
  the slices sequentially; every ``process_batch(slice, collect=False)`` call is timed with
  ``time.perf_counter`` so per-slice Python wrapper/validation overhead applies identically to
  all four modes (Rust releases the GIL inside the same wrapper call). Percentiles P50/P95/P99
  are computed over all timed slices (passes x slices) and converted to microseconds per event
  as ``slice_seconds / slice_size * 1e6``.
* **Parity**: for every trace the four modes must agree exactly on trade count, traded/filled
  quantities, cancelled quantity, open orders and book tops; the two hash-chain modes must
  agree byte-for-byte on the final chain head; the two no-hash modes must report an empty chain.

Outputs (atomic writes): ``lob_benchmark_summary.csv``, ``lob_benchmark_trials.csv``,
``lob_tail_latency_summary.csv``, ``lob_tail_latency_trials.csv``, ``manifest.json`` and the
figures ``lob_throughput.png``, ``lob_overhead_and_latency.png``, ``lob_tail_latency.png``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import platform
import shutil
import subprocess
import time
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from . import __version__
from .engine import COLUMN_NAMES, OrderBookEngine
from .io_utils import atomic_write_bytes, atomic_write_text
from .reference import ReferenceEngine
from .synthetic import PROFILES, generate_order_flow

STUDY_DIR_NAME = "limit_order_book_audit"
DEFAULT_PROFILE_NAMES = ("baseline",)
DEFAULT_LATENCY_CHUNK_EVENTS = 2_000

MODES = ("python_nohash", "python_hashchain", "rust_nohash", "rust_hashchain")
MODE_ENGINE = {
    "python_nohash": "python",
    "python_hashchain": "python",
    "rust_nohash": "rust",
    "rust_hashchain": "rust",
}
MODE_HASH_CHAIN = {
    "python_nohash": False,
    "python_hashchain": True,
    "rust_nohash": False,
    "rust_hashchain": True,
}
MODE_LABELS = {
    "python_nohash": "Python, no hash chain",
    "python_hashchain": "Python + SHA-256 chain",
    "rust_nohash": "Rust, no hash chain",
    "rust_hashchain": "Rust + SHA-256 chain",
}
MODE_COLORS = {
    "python_nohash": "#1B365D",
    "python_hashchain": "#3B6EA5",
    "rust_nohash": "#2A7B6F",
    "rust_hashchain": "#C85A32",
}
NAVY = "#1B365D"
TEAL = "#2A7B6F"
TERRA = "#C85A32"
AMBER = "#D49A2A"
SLATE = "#475569"

CODE_PIN_FILES = (
    "Cargo.toml",
    "Cargo.lock",
    "src/lib.rs",
    "src/book.rs",
    "src/hash_chain.rs",
    "src/limit_order_book_audit/__init__.py",
    "src/limit_order_book_audit/reference.py",
    "src/limit_order_book_audit/engine.py",
    "src/limit_order_book_audit/synthetic.py",
    "src/limit_order_book_audit/io_utils.py",
    "src/limit_order_book_audit/benchmark.py",
    "configs/smoke.yaml",
    "configs/full.yaml",
)

MATCHING_SUMMARY_FIELDS = (
    "events_processed",
    "open_orders",
    "best_bid",
    "best_ask",
    "total_limit_qty_submitted",
    "total_open_resting_qty",
    "total_filled_qty",
    "total_traded_qty",
    "total_cancelled_qty",
    "qty_residual",
    "submitted_orders",
    "trade_count",
)


def _positive_int_list(name: str, value: Any) -> list[int]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty list of positive integers")
    result: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise ValueError(f"{name} must be a non-empty list of positive integers")
        result.append(int(item))
    return result


def load_config(path: Path) -> dict[str, Any]:
    """Load and validate a YAML benchmark configuration.

    Required keys: ``seed``, ``n_events``, ``warmups``, ``repetitions``, ``start_price_ticks``,
    ``max_recent_pool``. Optional keys: ``profiles`` (default ``["baseline"]``),
    ``n_events_by_profile`` (per-profile trace-size overrides), ``latency_events`` (0 disables
    the micro-batch tail-latency phase), ``latency_chunk_events`` (default 2000),
    ``latency_passes`` (default 1) and ``latency_warmups`` (default 1).
    """
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"{path.name}: config must be a YAML mapping")
    required = ("seed", "n_events", "warmups", "repetitions", "start_price_ticks", "max_recent_pool")
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"{path.name}: missing config keys {missing}")
    n_events = _positive_int_list("n_events", raw["n_events"])
    warmups = int(raw["warmups"])
    repetitions = int(raw["repetitions"])
    if warmups < 0 or repetitions < 1:
        raise ValueError(f"{path.name}: warmups must be >= 0 and repetitions >= 1")
    start_price_ticks = int(raw["start_price_ticks"])
    max_recent_pool = int(raw["max_recent_pool"])
    if start_price_ticks <= 200:
        raise ValueError(f"{path.name}: start_price_ticks must exceed 200")
    if max_recent_pool < 1:
        raise ValueError(f"{path.name}: max_recent_pool must be positive")

    raw_profiles = raw.get("profiles", list(DEFAULT_PROFILE_NAMES))
    if not isinstance(raw_profiles, list) or not raw_profiles:
        raise ValueError(f"{path.name}: profiles must be a non-empty list")
    profiles: list[str] = []
    for item in raw_profiles:
        if not isinstance(item, str) or item not in PROFILES:
            known = ", ".join(sorted(PROFILES))
            raise ValueError(f"{path.name}: unknown profile {item!r}: expected one of {known}")
        if item in profiles:
            raise ValueError(f"{path.name}: duplicate profile {item!r}")
        profiles.append(item)

    raw_overrides = raw.get("n_events_by_profile") or {}
    if not isinstance(raw_overrides, dict):
        raise ValueError(f"{path.name}: n_events_by_profile must be a mapping")
    overrides: dict[str, list[int]] = {}
    for key, value in raw_overrides.items():
        if key not in profiles:
            raise ValueError(f"{path.name}: n_events_by_profile references unknown profile {key!r}")
        overrides[str(key)] = _positive_int_list(f"n_events_by_profile[{key}]", value)
    n_events_by_profile = {profile: overrides.get(profile, list(n_events)) for profile in profiles}

    latency_events = int(raw.get("latency_events", 0))
    if latency_events < 0:
        raise ValueError(f"{path.name}: latency_events must be non-negative")
    latency_chunk_events = int(raw.get("latency_chunk_events", DEFAULT_LATENCY_CHUNK_EVENTS))
    if latency_chunk_events < 1:
        raise ValueError(f"{path.name}: latency_chunk_events must be positive")
    latency_passes = int(raw.get("latency_passes", 1))
    if latency_passes < 1:
        raise ValueError(f"{path.name}: latency_passes must be >= 1")
    latency_warmups = int(raw.get("latency_warmups", 1))
    if latency_warmups < 0:
        raise ValueError(f"{path.name}: latency_warmups must be >= 0")

    return {
        "seed": int(raw["seed"]),
        "profiles": profiles,
        "n_events": n_events,
        "n_events_by_profile": n_events_by_profile,
        "warmups": warmups,
        "repetitions": repetitions,
        "start_price_ticks": start_price_ticks,
        "max_recent_pool": max_recent_pool,
        "latency_events": latency_events,
        "latency_chunk_events": latency_chunk_events,
        "latency_passes": latency_passes,
        "latency_warmups": latency_warmups,
    }


def configured_cells(cfg: dict[str, Any]) -> list[tuple[str, int]]:
    """Return ``(profile, n_events)`` throughput cells in config order."""
    cells: list[tuple[str, int]] = []
    for profile in cfg["profiles"]:
        for n_events in cfg["n_events_by_profile"][profile]:
            cells.append((profile, int(n_events)))
    return cells


def find_repo_root(start: Path | None = None) -> Path | None:
    """Locate the repository root without relying on absolute paths in committed files."""
    bases: list[Path] = []
    if start is not None:
        bases.append(Path(start).resolve())
    bases.append(Path.cwd().resolve())
    bases.append(Path(__file__).resolve().parent)
    for base in bases:
        for directory in (base, *base.parents):
            if (directory / ".git").exists() and (
                directory / "market_forecasting" / STUDY_DIR_NAME / "Cargo.toml"
            ).is_file():
                return directory
    return None


def build_code_pin(study_dir: Path, repo_root: Path) -> dict[str, str]:
    """SHA-256 of the pinned source, manifest, reference and configuration files (POSIX relpaths)."""
    pin: dict[str, str] = {}
    for rel in CODE_PIN_FILES:
        path = study_dir / rel
        if not path.is_file():
            raise FileNotFoundError(f"cannot pin missing file {rel}")
        pin[path.relative_to(repo_root).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return pin


def _git(repo_root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def _find_tool(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    cargo_bin = Path.home() / ".cargo" / "bin"
    for candidate in (cargo_bin / name, cargo_bin / f"{name}.exe"):
        if candidate.is_file():
            return str(candidate)
    return None


def _tool_version(name: str, args: list[str]) -> str | None:
    executable = _find_tool(name)
    if executable is None:
        return None
    try:
        result = subprocess.run([executable, *args], capture_output=True, text=True, check=False, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    lines = (result.stdout or result.stderr).strip().splitlines()
    return lines[0].strip() if lines else None


def detect_cpu_model() -> str:
    """Best-effort CPU model string using only the standard library."""
    system = platform.system()
    try:
        if system == "Windows":
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if value:
                    return str(value).strip()
        elif system == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        elif system == "Darwin":
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
    except Exception:
        pass
    return (platform.processor() or "unknown").strip() or "unknown"


def cargo_lock_versions(study_dir: Path) -> dict[str, str]:
    """Extract the locked versions of the direct Rust dependencies from ``Cargo.lock``."""
    tracked = {"pyo3", "numpy", "sha2"}
    versions: dict[str, str] = {}
    current: str | None = None
    lock_path = study_dir / "Cargo.lock"
    if not lock_path.is_file():
        return versions
    for raw_line in lock_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line == "[[package]]":
            current = None
        elif line.startswith("name = "):
            current = line.split('"')[1]
        elif line.startswith("version = ") and current in tracked:
            versions[current] = line.split('"')[1]
    return versions


def _portable_label(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.name


def _new_engine(mode: str) -> OrderBookEngine | ReferenceEngine:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    hash_chain = MODE_HASH_CHAIN[mode]
    if MODE_ENGINE[mode] == "python":
        return ReferenceEngine(hash_chain=hash_chain)
    return OrderBookEngine(hash_chain=hash_chain)


def _inputs_for_mode(
    mode: str, columns: dict[str, np.ndarray], ref_columns: dict[str, list[int]]
) -> dict[str, Any]:
    if MODE_ENGINE[mode] == "python":
        return ref_columns
    return columns


def _run_once(mode: str, columns: dict[str, np.ndarray], ref_columns: dict[str, list[int]]) -> tuple[Any, float]:
    engine = _new_engine(mode)
    inputs = _inputs_for_mode(mode, columns, ref_columns)
    start = time.perf_counter()
    engine.process_batch(inputs, collect=False)
    elapsed = time.perf_counter() - start
    return engine, elapsed


def compute_matched_speedups(median_sec: Mapping[str, float]) -> dict[str, float]:
    """Matched-condition speedups and per-engine hash-chain overhead from median wall seconds.

    Speedups compare Rust against the Python reference within the **same hash-chain condition**
    on the same trace, so events cancel and ``median_sec(python) / median_sec(rust)`` equals
    ``throughput(rust) / throughput(python)``:

    * ``speedup_matching_only = median_sec(python_nohash) / median_sec(rust_nohash)``;
    * ``speedup_with_hash_chain = median_sec(python_hashchain) / median_sec(rust_hashchain)``.

    Hash-chain overhead is the relative wall-time increase from enabling the chain for one
    engine, ``(median_sec(engine, hash=True) / median_sec(engine, hash=False) - 1) * 100``,
    which equals ``(throughput(engine, hash=False) / throughput(engine, hash=True) - 1) * 100``.
    """
    missing = [mode for mode in MODES if mode not in median_sec]
    if missing:
        raise ValueError(f"median_sec is missing modes {missing}")
    for mode in MODES:
        value = float(median_sec[mode])
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"median_sec[{mode}] must be positive and finite (got {value!r})")
    py_nohash = float(median_sec["python_nohash"])
    py_hash = float(median_sec["python_hashchain"])
    rust_nohash = float(median_sec["rust_nohash"])
    rust_hash = float(median_sec["rust_hashchain"])
    return {
        "speedup_matching_only": py_nohash / rust_nohash,
        "speedup_with_hash_chain": py_hash / rust_hash,
        "python_hash_overhead_pct": (py_hash / py_nohash - 1.0) * 100.0,
        "rust_hash_overhead_pct": (rust_hash / rust_nohash - 1.0) * 100.0,
        "python_hash_delta_us_factor": py_hash - py_nohash,
        "rust_hash_delta_us_factor": rust_hash - rust_nohash,
    }


def summarize_latency(slice_seconds: Iterable[float], chunk_events: int) -> dict[str, Any]:
    """Summarize micro-batch slice timings into slice and per-event tail percentiles.

    Percentiles P50/P95/P99 use ``numpy.percentile`` with linear interpolation over every
    recorded slice duration. Slice latencies are reported in milliseconds; per-event latencies
    convert each percentile as ``slice_seconds / chunk_events * 1e6`` (microseconds per event).
    """
    if chunk_events <= 0:
        raise ValueError("chunk_events must be positive")
    values = np.asarray(list(slice_seconds), dtype=float)
    if values.size == 0:
        raise ValueError("at least one slice timing is required")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("slice timings must be finite and non-negative")
    p50_s, p95_s, p99_s = (float(value) for value in np.percentile(values, [50.0, 95.0, 99.0]))
    mean_s = float(values.mean())
    max_s = float(values.max())
    to_us = 1e6 / chunk_events

    def per_event(seconds: float) -> float:
        return float(seconds * to_us)

    return {
        "n_slices": int(values.size),
        "slice_size": int(chunk_events),
        "p50_slice_ms": p50_s * 1e3,
        "p95_slice_ms": p95_s * 1e3,
        "p99_slice_ms": p99_s * 1e3,
        "mean_slice_ms": mean_s * 1e3,
        "max_slice_ms": max_s * 1e3,
        "p50_us_per_event": per_event(p50_s),
        "p95_us_per_event": per_event(p95_s),
        "p99_us_per_event": per_event(p99_s),
        "mean_us_per_event": per_event(mean_s),
        "max_us_per_event": per_event(max_s),
    }


def _check_parity(
    engines: Mapping[str, Any],
    context: str,
    parity: dict[str, Any],
    final_chain_map: dict[str, str],
    summary_map: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Assert all four modes agree on matching results and matched chain heads."""
    summaries = {mode: engines[mode].snapshot_summary() for mode in MODES}
    for field in MATCHING_SUMMARY_FIELDS:
        values = {mode: summaries[mode][field] for mode in MODES}
        if len(set(values.values())) != 1:
            parity["matching_fields_match_all_modes"] = False
            raise RuntimeError(f"{context}: summary field {field!r} differs across modes: {values}")
    for mode in ("python_nohash", "rust_nohash"):
        if summaries[mode]["final_chain_hex"] != "" or engines[mode].current_chain_hex != "":
            parity["final_chain_hex_matches_reference"] = False
            raise RuntimeError(f"{context}: no-hash mode {mode} unexpectedly produced a chain value")
        if summaries[mode]["hash_chain_enabled"] is not False:
            raise RuntimeError(f"{context}: mode {mode} did not report hash_chain_enabled=False")
    for mode in ("python_hashchain", "rust_hashchain"):
        if summaries[mode]["hash_chain_enabled"] is not True:
            raise RuntimeError(f"{context}: mode {mode} did not report hash_chain_enabled=True")
    python_hex = str(summaries["python_hashchain"]["final_chain_hex"])
    rust_hex = str(summaries["rust_hashchain"]["final_chain_hex"])
    if len(python_hex) != 64 or rust_hex != python_hex:
        parity["final_chain_hex_matches_reference"] = False
        raise RuntimeError(f"{context}: final chain hash mismatch python={python_hex!r} rust={rust_hex!r}")
    final_chain_map[context] = python_hex
    if summary_map is not None:
        summary_map[context] = {
            "trade_count": summaries["rust_hashchain"]["trade_count"],
            "total_traded_qty": summaries["rust_hashchain"]["total_traded_qty"],
            "total_filled_qty": summaries["rust_hashchain"]["total_filled_qty"],
            "total_cancelled_qty": summaries["rust_hashchain"]["total_cancelled_qty"],
            "open_orders": summaries["rust_hashchain"]["open_orders"],
        }
    return python_hex


def run_latency(
    cfg: dict[str, Any], parity: dict[str, Any], generation_sec: dict[str, float]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the micro-batch tail-latency phase for every configured profile and mode."""
    n_events = int(cfg["latency_events"])
    chunk_events = int(cfg["latency_chunk_events"])
    passes = int(cfg["latency_passes"])
    warmups = int(cfg["latency_warmups"])
    trial_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    if n_events <= 0:
        return pd.DataFrame(summary_rows), pd.DataFrame(trial_rows)

    bounds = [(start, min(start + chunk_events, n_events)) for start in range(0, n_events, chunk_events)]
    for profile in cfg["profiles"]:
        gen_start = time.perf_counter()
        generated = generate_order_flow(
            n_events,
            seed=cfg["seed"],
            start_price_ticks=cfg["start_price_ticks"],
            max_recent_pool=cfg["max_recent_pool"],
            profile=profile,
        )
        generation_sec[f"{profile}:latency_n={n_events}"] = time.perf_counter() - gen_start
        columns = {name: np.ascontiguousarray(generated[name], dtype=np.int64) for name in COLUMN_NAMES}
        ref_columns = {name: columns[name].tolist() for name in COLUMN_NAMES}
        payload_by_engine = {
            "rust": [{name: columns[name][start:stop] for name in COLUMN_NAMES} for start, stop in bounds],
            "python": [{name: ref_columns[name][start:stop] for name in COLUMN_NAMES} for start, stop in bounds],
        }

        last_engines: dict[str, Any] = {}
        for mode in MODES:
            engine_name = MODE_ENGINE[mode]
            payloads = payload_by_engine[engine_name]
            for _ in range(warmups):
                warm_engine = _new_engine(mode)
                for payload in payloads:
                    warm_engine.process_batch(payload, collect=False)
            for pass_index in range(passes):
                engine = _new_engine(mode)
                for slice_index, ((start, stop), payload) in enumerate(zip(bounds, payloads)):
                    slice_size = stop - start
                    slice_start = time.perf_counter()
                    engine.process_batch(payload, collect=False)
                    elapsed = time.perf_counter() - slice_start
                    trial_rows.append(
                        {
                            "profile": profile,
                            "mode": mode,
                            "engine": engine_name,
                            "hash_chain": MODE_HASH_CHAIN[mode],
                            "label": MODE_LABELS[mode],
                            "pass_index": pass_index,
                            "slice_index": slice_index,
                            "event_start": start,
                            "event_stop": stop,
                            "slice_size": slice_size,
                            "slice_sec": elapsed,
                            "slice_ms": elapsed * 1e3,
                            "us_per_event": elapsed / slice_size * 1e6,
                        }
                    )
                last_engines[mode] = engine
        context = f"{profile}:latency_n={n_events}"
        _check_parity(last_engines, context, parity, parity["latency_trace_final_chain_hex"])
        for mode in MODES:
            mode_rows = [row for row in trial_rows if row["profile"] == profile and row["mode"] == mode]
            stats = summarize_latency([float(row["slice_sec"]) for row in mode_rows], chunk_events)
            summary_rows.append(
                {
                    "profile": profile,
                    "mode": mode,
                    "engine": MODE_ENGINE[mode],
                    "hash_chain": MODE_HASH_CHAIN[mode],
                    "label": MODE_LABELS[mode],
                    "latency_events": n_events,
                    "passes": passes,
                    "warmup_passes": warmups,
                    **stats,
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(trial_rows)


def run_benchmark(
    cfg: dict[str, Any], study_dir: Path, output_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Measure all four modes for every configured profile/size, verify parity, and measure
    micro-batch tail latency."""
    del study_dir, output_dir  # kept for API compatibility; all outputs are returned
    seed = cfg["seed"]
    warmups = cfg["warmups"]
    repetitions = cfg["repetitions"]

    trial_rows: list[dict[str, Any]] = []
    parity: dict[str, Any] = {
        "final_chain_hex_matches_reference": True,
        "matching_fields_match_all_modes": True,
        "trace_final_chain_hex": {},
        "trace_summaries": {},
        "latency_trace_final_chain_hex": {},
    }
    generation_sec: dict[str, float] = {}

    for profile, n_events in configured_cells(cfg):
        gen_start = time.perf_counter()
        generated = generate_order_flow(
            n_events,
            seed=seed,
            start_price_ticks=cfg["start_price_ticks"],
            max_recent_pool=cfg["max_recent_pool"],
            profile=profile,
        )
        generation_sec[f"{profile}:n={n_events}"] = time.perf_counter() - gen_start
        columns = {name: np.ascontiguousarray(generated[name], dtype=np.int64) for name in COLUMN_NAMES}
        ref_columns = {name: columns[name].tolist() for name in COLUMN_NAMES}

        last_engines: dict[str, Any] = {}
        for mode in MODES:
            for _ in range(warmups):
                _run_once(mode, columns, ref_columns)
            for rep in range(repetitions):
                engine, elapsed = _run_once(mode, columns, ref_columns)
                summary = engine.snapshot_summary()
                trial_rows.append(
                    {
                        "profile": profile,
                        "n_events": n_events,
                        "mode": mode,
                        "engine": MODE_ENGINE[mode],
                        "hash_chain": MODE_HASH_CHAIN[mode],
                        "label": MODE_LABELS[mode],
                        "rep": rep,
                        "wall_sec": elapsed,
                        "events_per_sec": n_events / elapsed,
                        "fills_per_sec": summary["trade_count"] / elapsed,
                        "trade_count": summary["trade_count"],
                        "total_traded_qty": summary["total_traded_qty"],
                        "total_filled_qty": summary["total_filled_qty"],
                        "open_orders": summary["open_orders"],
                        "final_chain_hex": engine.current_chain_hex,
                    }
                )
            last_engines[mode] = engine
        _check_parity(
            last_engines,
            f"{profile}:n={n_events}",
            parity,
            parity["trace_final_chain_hex"],
            parity["trace_summaries"],
        )

    trials = pd.DataFrame(trial_rows)
    summary_rows: list[dict[str, Any]] = []
    for profile, n_events in configured_cells(cfg):
        block = trials[(trials["profile"] == profile) & (trials["n_events"] == n_events)]
        stats: dict[str, dict[str, float]] = {}
        for mode in MODES:
            mode_trials = block[block["mode"] == mode]
            walls = mode_trials["wall_sec"].to_numpy(dtype=float)
            median_sec = float(np.median(walls))
            q25_sec, q75_sec = (float(value) for value in np.percentile(walls, [25.0, 75.0]))
            stats[mode] = {
                "median_sec": median_sec,
                "q25_sec": q25_sec,
                "q75_sec": q75_sec,
                "iqr_sec": q75_sec - q25_sec,
                "mean_sec": float(np.mean(walls)),
                "std_sec": float(np.std(walls, ddof=1)) if walls.size > 1 else 0.0,
                "events_per_sec": n_events / median_sec,
                "latency_us_per_event": median_sec / n_events * 1e6,
            }
        matched = compute_matched_speedups({mode: stats[mode]["median_sec"] for mode in MODES})
        hash_delta_per_engine = {
            "python": matched["python_hash_delta_us_factor"] / n_events * 1e6,
            "rust": matched["rust_hash_delta_us_factor"] / n_events * 1e6,
        }
        for mode in MODES:
            mode_trials = block[block["mode"] == mode]
            first = mode_trials.iloc[0]
            engine_name = MODE_ENGINE[mode]
            hash_chain = MODE_HASH_CHAIN[mode]
            if engine_name == "python":
                hash_overhead = matched["python_hash_overhead_pct"]
            else:
                hash_overhead = matched["rust_hash_overhead_pct"]
            if mode == "python_nohash":
                matched_speedup: float | None = 1.0
            elif mode == "python_hashchain":
                matched_speedup = 1.0
            elif mode == "rust_nohash":
                matched_speedup = matched["speedup_matching_only"]
            else:
                matched_speedup = matched["speedup_with_hash_chain"]
            summary_rows.append(
                {
                    "profile": profile,
                    "n_events": n_events,
                    "mode": mode,
                    "engine": engine_name,
                    "hash_chain": hash_chain,
                    "label": MODE_LABELS[mode],
                    "repetitions": repetitions,
                    "median_sec": stats[mode]["median_sec"],
                    "q25_sec": stats[mode]["q25_sec"],
                    "q75_sec": stats[mode]["q75_sec"],
                    "iqr_sec": stats[mode]["iqr_sec"],
                    "mean_sec": stats[mode]["mean_sec"],
                    "std_sec": stats[mode]["std_sec"],
                    "events_per_sec": stats[mode]["events_per_sec"],
                    "fills_per_sec": float(first["trade_count"]) / stats[mode]["median_sec"],
                    "latency_us_per_event": stats[mode]["latency_us_per_event"],
                    "matched_speedup_vs_python": matched_speedup,
                    "speedup_matching_only": matched["speedup_matching_only"] if mode == "rust_nohash" else None,
                    "speedup_with_hash_chain": matched["speedup_with_hash_chain"]
                    if mode == "rust_hashchain"
                    else None,
                    "hash_overhead_pct": hash_overhead,
                    "hash_delta_us_per_event": hash_delta_per_engine[engine_name],
                    "trade_count": int(first["trade_count"]),
                    "total_traded_qty": int(first["total_traded_qty"]),
                    "total_filled_qty": int(first["total_filled_qty"]),
                    "open_orders": int(first["open_orders"]),
                    "final_chain_hex": str(first["final_chain_hex"]),
                }
            )
    summary = pd.DataFrame(summary_rows)
    latency_summary, latency_trials = run_latency(cfg, parity, generation_sec)
    summary.attrs["generation_sec"] = generation_sec
    return summary, trials, latency_summary, latency_trials, parity


def _format_rate(value: float) -> str:
    if value >= 1e6:
        return f"{value / 1e6:.2f}M"
    if value >= 1e3:
        return f"{value / 1e3:.1f}K"
    return f"{value:.0f}"


def _format_latency(value: float) -> str:
    if value >= 10.0:
        return f"{value:.1f}"
    if value >= 1.0:
        return f"{value:.2f}"
    return f"{value:.3f}"


def _style_axes(ax: Any) -> None:
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.tick_params(colors="#334155", labelsize=9)
    ax.grid(axis="y", color="#CBD5E1", linewidth=0.7, alpha=0.7)
    ax.set_axisbelow(True)


def _summary_cells(summary: pd.DataFrame) -> list[tuple[str, int]]:
    return [
        (str(profile), int(n_events))
        for profile, n_events in summary[["profile", "n_events"]].drop_duplicates().itertuples(index=False)
    ]


def _cell_label(profile: str, n_events: int) -> str:
    return f"{profile}\nN={n_events:,}"


def _summary_row(summary: pd.DataFrame, profile: str, n_events: int, mode: str) -> pd.Series:
    match = summary[
        (summary["profile"] == profile) & (summary["n_events"] == n_events) & (summary["mode"] == mode)
    ]
    if match.empty:
        raise KeyError(f"missing summary row profile={profile} n_events={n_events} mode={mode}")
    return match.iloc[0]


def plot_throughput(summary: pd.DataFrame, path: Path, repetitions: int) -> None:
    """Grouped bar chart of median throughput (events/s, log scale) with IQR error bars."""
    cells = _summary_cells(summary)
    positions = np.arange(len(cells), dtype=float)
    width = 0.8 / len(MODES)
    fig, ax = plt.subplots(figsize=(max(9.6, 2.2 * len(cells) + 2.0), 5.0), dpi=200)
    fig.patch.set_facecolor("white")
    _style_axes(ax)
    top_values: list[float] = []
    for index_mode, mode in enumerate(MODES):
        medians: list[float] = []
        lower: list[float] = []
        upper: list[float] = []
        for profile, n_events in cells:
            row = _summary_row(summary, profile, n_events, mode)
            medians.append(float(row["events_per_sec"]))
            lower.append(max(float(row["events_per_sec"]) - n_events / float(row["q75_sec"]), 0.0))
            upper.append(max(n_events / float(row["q25_sec"]) - float(row["events_per_sec"]), 0.0))
        offsets = positions + (index_mode - (len(MODES) - 1) / 2.0) * width
        bars = ax.bar(
            offsets,
            medians,
            width,
            label=MODE_LABELS[mode],
            color=MODE_COLORS[mode],
            edgecolor="none",
            yerr=[lower, upper],
            capsize=2,
            error_kw={"ecolor": SLATE, "elinewidth": 0.8},
            zorder=3,
        )
        for bar, median in zip(bars, medians):
            top_values.append(median)
            ax.annotate(
                _format_rate(median),
                xy=(bar.get_x() + bar.get_width() / 2.0, median),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=6.2,
                color="#1E293B",
            )
    ax.set_yscale("log")
    ax.set_ylim(min(top_values) / 5.0, max(top_values) * 12.0)
    ax.set_xticks(positions)
    ax.set_xticklabels([_cell_label(profile, n_events) for profile, n_events in cells], fontsize=8)
    ax.set_xlabel("Order-flow profile and events per trace (N)", fontsize=10, color="#1E293B")
    ax.set_ylabel("Median throughput (events/s, log scale)", fontsize=10, color="#1E293B")
    ax.set_title(
        "Limit order book throughput: 2x2 engine x hash-chain grid", fontsize=12, color=NAVY, loc="left"
    )
    ax.legend(frameon=False, fontsize=8.0, loc="upper left", ncol=2)
    fig.text(
        0.01,
        -0.04,
        f"Bars: median over {repetitions} measured repetitions after warm-up; error bars: interquartile range. "
        "Matched conditions: python_nohash vs rust_nohash and python_hashchain vs rust_hashchain. "
        "Pre-generated synthetic input, fresh engine per repetition, engine processing only.",
        fontsize=7.2,
        color=SLATE,
    )
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    atomic_write_bytes(path, buffer.getvalue())


def plot_overhead_and_latency(summary: pd.DataFrame, path: Path, repetitions: int) -> None:
    """Left: median per-event latency (µs, log scale). Right: per-engine hash-chain overhead (%)."""
    cells = _summary_cells(summary)
    positions = np.arange(len(cells), dtype=float)
    width = 0.8 / len(MODES)
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(max(11.8, 2.6 * len(cells) + 4.0), 4.9), dpi=200, gridspec_kw={"width_ratios": [1.7, 1.0]}
    )
    fig.patch.set_facecolor("white")
    _style_axes(ax_left)
    _style_axes(ax_right)

    latency_values: list[float] = []
    for index_mode, mode in enumerate(MODES):
        medians: list[float] = []
        lower: list[float] = []
        upper: list[float] = []
        for profile, n_events in cells:
            row = _summary_row(summary, profile, n_events, mode)
            median_us = float(row["latency_us_per_event"])
            medians.append(median_us)
            lower.append(max(median_us - float(row["q25_sec"]) / n_events * 1e6, 0.0))
            upper.append(max(float(row["q75_sec"]) / n_events * 1e6 - median_us, 0.0))
        offsets = positions + (index_mode - (len(MODES) - 1) / 2.0) * width
        bars = ax_left.bar(
            offsets,
            medians,
            width,
            label=MODE_LABELS[mode],
            color=MODE_COLORS[mode],
            edgecolor="none",
            yerr=[lower, upper],
            capsize=2,
            error_kw={"ecolor": SLATE, "elinewidth": 0.8},
            zorder=3,
        )
        for bar, median_us in zip(bars, medians):
            latency_values.append(median_us)
            ax_left.annotate(
                _format_latency(median_us),
                xy=(bar.get_x() + bar.get_width() / 2.0, median_us),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                rotation=90,
                fontsize=6.2,
                color="#1E293B",
            )
    ax_left.set_yscale("log")
    ax_left.set_ylim(min(latency_values) / 5.0, max(latency_values) * 12.0)
    ax_left.set_xticks(positions)
    ax_left.set_xticklabels([_cell_label(profile, n_events) for profile, n_events in cells], fontsize=8)
    ax_left.set_xlabel("Order-flow profile and events per trace (N)", fontsize=10, color="#1E293B")
    ax_left.set_ylabel("Median latency (µs per event, log scale)", fontsize=10, color="#1E293B")
    ax_left.set_title("Per-event processing latency", fontsize=12, color=NAVY, loc="left")
    ax_left.legend(frameon=False, fontsize=7.6, loc="upper left", ncol=2)

    py_overheads: list[float] = []
    rust_overheads: list[float] = []
    for profile, n_events in cells:
        py_row = _summary_row(summary, profile, n_events, "python_nohash")
        rust_row = _summary_row(summary, profile, n_events, "rust_nohash")
        py_overheads.append(float(py_row["hash_overhead_pct"]))
        rust_overheads.append(float(rust_row["hash_overhead_pct"]))
    bar_width = 0.36
    bars_py = ax_right.bar(
        positions - bar_width / 2.0,
        py_overheads,
        bar_width,
        label="Python reference",
        color=MODE_COLORS["python_hashchain"],
        edgecolor="none",
        zorder=3,
    )
    bars_rs = ax_right.bar(
        positions + bar_width / 2.0,
        rust_overheads,
        bar_width,
        label="Rust core",
        color=MODE_COLORS["rust_hashchain"],
        edgecolor="none",
        zorder=3,
    )
    ax_right.axhline(0.0, color="#94A3B8", linewidth=0.9)
    span = max(max(py_overheads), max(rust_overheads), 1.0)
    ax_right.set_ylim(0.0, span * 1.45)
    for bars, values in ((bars_py, py_overheads), (bars_rs, rust_overheads)):
        for bar, pct in zip(bars, values):
            ax_right.annotate(
                f"+{pct:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2.0, max(pct, 0.0)),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#1E293B",
            )
    ax_right.set_xticks(positions)
    ax_right.set_xticklabels([_cell_label(profile, n_events) for profile, n_events in cells], fontsize=8)
    ax_right.set_xlabel("Order-flow profile and events per trace (N)", fontsize=10, color="#1E293B")
    ax_right.set_ylabel("Hash-chain wall-time overhead (%)", fontsize=10, color="#1E293B")
    ax_right.set_title("Cost of the SHA-256 audit trail", fontsize=12, color=NAVY, loc="left")
    ax_right.legend(frameon=False, fontsize=7.6, loc="upper left")

    fig.text(
        0.01,
        -0.04,
        f"Median over {repetitions} measured repetitions after warm-up; error bars: interquartile range. "
        "Hash-chain overhead per engine = (median_sec(hash=True) / median_sec(hash=False) - 1) * 100 "
        "on the same trace with a fresh engine per repetition.",
        fontsize=7.2,
        color=SLATE,
    )
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    atomic_write_bytes(path, buffer.getvalue())


def plot_tail_latency(
    latency_summary: pd.DataFrame, path: Path, chunk_events: int, passes: int
) -> None:
    """P50/P95/P99 micro-batch latency (µs per event, log scale) per profile and mode."""
    if latency_summary.empty:
        return
    profiles = [str(value) for value in latency_summary["profile"].drop_duplicates()]
    fig, axes = plt.subplots(1, len(profiles), figsize=(5.6 * len(profiles) + 1.0, 4.9), dpi=200, sharey=True)
    if len(profiles) == 1:
        axes = [axes]
    fig.patch.set_facecolor("white")
    percentile_specs = (
        ("p50_us_per_event", "P50", "#93C5FD"),
        ("p95_us_per_event", "P95", "#3B82F6"),
        ("p99_us_per_event", "P99", "#1E3A8A"),
    )
    positions = np.arange(len(MODES), dtype=float)
    width = 0.26
    top_values: list[float] = []
    for ax, profile in zip(axes, profiles):
        _style_axes(ax)
        block = latency_summary[latency_summary["profile"] == profile]
        for index_pct, (column, label, color) in enumerate(percentile_specs):
            values: list[float] = []
            for mode in MODES:
                row = block[block["mode"] == mode]
                if row.empty:
                    raise KeyError(f"missing latency summary row profile={profile} mode={mode}")
                values.append(float(row.iloc[0][column]))
            top_values.extend(values)
            offsets = positions + (index_pct - 1.0) * width
            bars = ax.bar(offsets, values, width, label=label, color=color, edgecolor="none", zorder=3)
            for bar, value in zip(bars, values):
                ax.annotate(
                    _format_latency(value),
                    xy=(bar.get_x() + bar.get_width() / 2.0, value),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=6.2,
                    color="#1E293B",
                )
        ax.set_yscale("log")
        ax.set_ylim(min(top_values) / 5.0, max(top_values) * 12.0)
        ax.set_xticks(positions)
        ax.set_xticklabels([MODE_LABELS[mode].replace(", ", ",\n") for mode in MODES], fontsize=7.2)
        ax.set_title(f"Tail latency: {profile} profile", fontsize=11, color=NAVY, loc="left")
        ax.set_xlabel("Mode (matched hash-chain conditions)", fontsize=9, color="#1E293B")
        ax.legend(frameon=False, fontsize=7.6, loc="upper left", ncol=3)
    axes[0].set_ylabel("Micro-batch latency (µs per event, log scale)", fontsize=9.5, color="#1E293B")
    n_slices = int(latency_summary["n_slices"].iloc[0])
    fig.text(
        0.01,
        -0.04,
        f"Micro-batch slices of {chunk_events:,} events: slice wall time / slice size, percentiles over "
        f"{passes} timed pass(es) x {n_slices // max(passes, 1)} slices per mode (linear interpolation). "
        "Fresh engine per pass; per-slice Python wrapper call overhead applies equally to all modes.",
        fontsize=7.2,
        color=SLATE,
    )
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    atomic_write_bytes(path, buffer.getvalue())


def build_manifest(
    cfg: dict[str, Any],
    *,
    config_label: str,
    output_label: str,
    study_dir: Path,
    repo_root: Path,
    parity: dict[str, Any],
    generation_sec: dict[str, float],
    elapsed_sec_total: float | None = None,
) -> dict[str, Any]:
    """Assemble the reproducibility manifest (no local absolute paths)."""
    rustc = _tool_version("rustc", ["--version"])
    cargo = _tool_version("cargo", ["--version"])
    command = f"python -m limit_order_book_audit.benchmark --config {config_label} --output {output_label}"
    timed_slices = 0
    outputs: dict[str, Any] = {
        "summary_csv": "lob_benchmark_summary.csv",
        "trials_csv": "lob_benchmark_trials.csv",
        "figures": ["lob_throughput.png", "lob_overhead_and_latency.png"],
    }
    if cfg["latency_events"] > 0:
        slices_per_pass = math.ceil(cfg["latency_events"] / cfg["latency_chunk_events"])
        timed_slices = slices_per_pass * cfg["latency_passes"]
        outputs["latency_summary_csv"] = "lob_tail_latency_summary.csv"
        outputs["latency_trials_csv"] = "lob_tail_latency_trials.csv"
        outputs["figures"].append("lob_tail_latency.png")
    return {
        "study": "limit_order_book_audit",
        "package": "limit-order-book-audit",
        "package_version": __version__,
        "command": command,
        "config_path": config_label,
        "config": cfg,
        "seed": cfg["seed"],
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _git(repo_root, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(repo_root, "status", "--porcelain")),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "cpu_model": detect_cpu_model(),
            "cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
        },
        "python_packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "limit_order_book_audit": __version__,
        },
        "rust": {
            "rustc": rustc,
            "cargo": cargo,
            "crates": cargo_lock_versions(study_dir),
        },
        "timing": {
            "scope": (
                "engine processing only: order-flow generation and NumPy-to-list conversion excluded; "
                "micro-batch latency includes per-slice Python wrapper/validation call overhead identically "
                "for all four modes"
            ),
            "fresh_engine_per_repetition": True,
            "collect": False,
            "warmups": cfg["warmups"],
            "repetitions": cfg["repetitions"],
            "clock": "time.perf_counter",
            "generation_sec": generation_sec,
            "elapsed_sec_total": elapsed_sec_total,
            "modes": list(MODES),
            "mode_meta": {
                mode: {"engine": MODE_ENGINE[mode], "hash_chain": MODE_HASH_CHAIN[mode]} for mode in MODES
            },
            "matched_conditions": {
                "speedup_matching_only": "median_sec(python_nohash) / median_sec(rust_nohash)",
                "speedup_with_hash_chain": "median_sec(python_hashchain) / median_sec(rust_hashchain)",
                "hash_overhead_pct": "(median_sec(engine, hash=True) / median_sec(engine, hash=False) - 1) * 100",
            },
            "profiles": cfg["profiles"],
            "latency": {
                "events": cfg["latency_events"],
                "chunk_events": cfg["latency_chunk_events"],
                "passes": cfg["latency_passes"],
                "warmup_passes": cfg["latency_warmups"],
                "timed_slices_per_mode_per_profile": timed_slices,
                "percentile_method": "numpy.percentile linear interpolation over all timed slices",
                "per_event_definition": "slice_seconds / slice_size * 1e6 microseconds per event",
            },
        },
        "parity": parity,
        "outputs": outputs,
        "code_pin": build_code_pin(study_dir, repo_root),
    }


def _resolve_study_dir(repo_root: Path) -> Path:
    preferred = repo_root / "market_forecasting" / STUDY_DIR_NAME
    if (preferred / "Cargo.toml").is_file():
        return preferred
    return Path.cwd().resolve()


def _print_plan(cfg: dict[str, Any]) -> None:
    cells = configured_cells(cfg)
    throughput_runs = len(cells) * len(MODES) * (cfg["warmups"] + cfg["repetitions"])
    slices = 0
    if cfg["latency_events"] > 0:
        slices_per_pass = math.ceil(cfg["latency_events"] / cfg["latency_chunk_events"])
        slices = slices_per_pass * (cfg["latency_warmups"] + cfg["latency_passes"]) * len(MODES) * len(cfg["profiles"])
    print(
        f"plan: profiles={cfg['profiles']} throughput_cells={len(cells)} "
        f"timed_throughput_runs={len(cells) * len(MODES) * cfg['repetitions']} "
        f"(incl. warm-up: {throughput_runs}); latency_events={cfg['latency_events']} "
        f"chunk={cfg['latency_chunk_events']} passes={cfg['latency_passes']} "
        f"(incl. warm-up slices: {slices}); order-flow generation is untimed.",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark the limit order book engines and audit chain.")
    parser.add_argument("--config", required=True, help="path to a YAML benchmark config")
    parser.add_argument("--output", required=True, help="directory for CSV, JSON and PNG outputs")
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    output_dir = Path(args.output)
    cfg = load_config(config_path)
    repo_root = find_repo_root()
    if repo_root is None:
        raise RuntimeError("could not locate the repository root containing market_forecasting/limit_order_book_audit")
    study_dir = _resolve_study_dir(repo_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    _print_plan(cfg)

    started = time.perf_counter()
    summary, trials, latency_summary, latency_trials, parity = run_benchmark(cfg, study_dir, output_dir)
    elapsed_total = time.perf_counter() - started

    atomic_write_text(
        output_dir / "lob_benchmark_summary.csv", summary.to_csv(index=False, lineterminator="\n")
    )
    atomic_write_text(output_dir / "lob_benchmark_trials.csv", trials.to_csv(index=False, lineterminator="\n"))
    if not latency_summary.empty:
        atomic_write_text(
            output_dir / "lob_tail_latency_summary.csv", latency_summary.to_csv(index=False, lineterminator="\n")
        )
        atomic_write_text(
            output_dir / "lob_tail_latency_trials.csv", latency_trials.to_csv(index=False, lineterminator="\n")
        )

    plot_throughput(summary, output_dir / "lob_throughput.png", cfg["repetitions"])
    plot_overhead_and_latency(summary, output_dir / "lob_overhead_and_latency.png", cfg["repetitions"])
    if not latency_summary.empty:
        plot_tail_latency(
            latency_summary,
            output_dir / "lob_tail_latency.png",
            cfg["latency_chunk_events"],
            cfg["latency_passes"],
        )

    config_label = _portable_label(config_path, Path.cwd())
    output_label = _portable_label(output_dir, Path.cwd())
    manifest = build_manifest(
        cfg,
        config_label=config_label,
        output_label=output_label,
        study_dir=study_dir,
        repo_root=repo_root,
        parity=parity,
        generation_sec=summary.attrs.get("generation_sec", {}),
        elapsed_sec_total=round(elapsed_total, 3),
    )
    atomic_write_text(output_dir / "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    display_columns = [
        "profile",
        "n_events",
        "mode",
        "median_sec",
        "iqr_sec",
        "events_per_sec",
        "fills_per_sec",
        "latency_us_per_event",
        "matched_speedup_vs_python",
        "speedup_matching_only",
        "speedup_with_hash_chain",
        "hash_overhead_pct",
    ]
    display = summary[display_columns].copy()
    print(display.to_string(index=False, float_format=lambda value: f"{value:.6g}"))
    if not latency_summary.empty:
        latency_display = latency_summary[
            [
                "profile",
                "mode",
                "slice_size",
                "n_slices",
                "p50_us_per_event",
                "p95_us_per_event",
                "p99_us_per_event",
            ]
        ].copy()
        print(latency_display.to_string(index=False, float_format=lambda value: f"{value:.6g}"))
    print(f"wrote outputs to {output_label} in {elapsed_total:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
