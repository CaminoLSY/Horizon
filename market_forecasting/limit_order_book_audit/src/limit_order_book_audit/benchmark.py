"""Benchmark harness for the limit order book and its hash-chained audit trail.

Usage::

    python -m limit_order_book_audit.benchmark --config configs/full.yaml --output results

For each trace size ``N`` the synthetic input is generated once (generation is never timed), then
three engines are measured on the same pre-generated arrays after warm-up runs, each measured
repetition using a fresh engine instance:

* ``python_reference`` — pure-Python reference engine on pre-converted Python int lists;
* ``rust_nohash`` — Rust core (PyO3, GIL released, zero-copy NumPy columns) without hashing;
* ``rust_hashchain`` — the same Rust core with the SHA-256 chain enabled.

All three run with ``collect=False``, i.e. the engine performs the full matching and hashing work
but does not materialise per-event Python records. The difference between the two Rust modes
isolates the cost of the cryptographic audit trail. Outputs: ``lob_benchmark_summary.csv``,
``lob_benchmark_trials.csv``, ``manifest.json``, ``lob_throughput.png`` and
``lob_overhead_and_latency.png``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import time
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
from .synthetic import generate_order_flow

STUDY_DIR_NAME = "limit_order_book_audit"
MODES = ("python_reference", "rust_nohash", "rust_hashchain")
MODE_LABELS = {
    "python_reference": "Python reference",
    "rust_nohash": "Rust, no hash chain",
    "rust_hashchain": "Rust + SHA-256 chain",
}
MODE_COLORS = {
    "python_reference": "#1B365D",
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


def load_config(path: Path) -> dict[str, Any]:
    """Load and validate a YAML benchmark configuration."""
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise ValueError(f"{path.name}: config must be a YAML mapping")
    required = ("seed", "n_events", "warmups", "repetitions", "start_price_ticks", "max_recent_pool")
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"{path.name}: missing config keys {missing}")
    n_events = [int(value) for value in raw["n_events"]]
    if not n_events or any(value <= 0 for value in n_events):
        raise ValueError(f"{path.name}: n_events must be a non-empty list of positive integers")
    warmups = int(raw["warmups"])
    repetitions = int(raw["repetitions"])
    if warmups < 0 or repetitions < 1:
        raise ValueError(f"{path.name}: warmups must be >= 0 and repetitions >= 1")
    return {
        "seed": int(raw["seed"]),
        "n_events": n_events,
        "warmups": warmups,
        "repetitions": repetitions,
        "start_price_ticks": int(raw["start_price_ticks"]),
        "max_recent_pool": int(raw["max_recent_pool"]),
    }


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
    if mode == "python_reference":
        return ReferenceEngine(hash_chain=True)
    if mode == "rust_nohash":
        return OrderBookEngine(hash_chain=False)
    if mode == "rust_hashchain":
        return OrderBookEngine(hash_chain=True)
    raise ValueError(f"unknown mode {mode!r}")


def _run_once(mode: str, columns: dict[str, np.ndarray], ref_columns: dict[str, list[int]]) -> tuple[Any, float]:
    engine = _new_engine(mode)
    inputs: Any = ref_columns if mode == "python_reference" else columns
    start = time.perf_counter()
    engine.process_batch(inputs, collect=False)
    elapsed = time.perf_counter() - start
    return engine, elapsed


def run_benchmark(
    cfg: dict[str, Any], study_dir: Path, output_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Measure all modes for every configured trace size and verify cross-engine parity."""
    seed = cfg["seed"]
    warmups = cfg["warmups"]
    repetitions = cfg["repetitions"]
    sizes: list[int] = list(cfg["n_events"])

    trial_rows: list[dict[str, Any]] = []
    parity: dict[str, Any] = {"final_chain_hex_matches_reference": True, "trace_final_chain_hex": {}}
    generation_sec: dict[str, float] = {}

    for n_events in sizes:
        gen_start = time.perf_counter()
        generated = generate_order_flow(
            n_events,
            seed=seed,
            start_price_ticks=cfg["start_price_ticks"],
            max_recent_pool=cfg["max_recent_pool"],
        )
        generation_sec[str(n_events)] = time.perf_counter() - gen_start
        columns = {name: np.ascontiguousarray(generated[name], dtype=np.int64) for name in COLUMN_NAMES}
        ref_columns = {name: columns[name].tolist() for name in COLUMN_NAMES}

        mode_engine: dict[str, Any] = {}
        for mode in MODES:
            for _ in range(warmups):
                _run_once(mode, columns, ref_columns)
            for rep in range(repetitions):
                engine, elapsed = _run_once(mode, columns, ref_columns)
                summary = engine.snapshot_summary()
                final_hex = engine.current_chain_hex
                trial_rows.append(
                    {
                        "n_events": n_events,
                        "mode": mode,
                        "label": MODE_LABELS[mode],
                        "rep": rep,
                        "wall_sec": elapsed,
                        "events_per_sec": n_events / elapsed,
                        "fills_per_sec": summary["trade_count"] / elapsed,
                        "trade_count": summary["trade_count"],
                        "total_traded_qty": summary["total_traded_qty"],
                        "total_filled_qty": summary["total_filled_qty"],
                        "open_orders": summary["open_orders"],
                        "final_chain_hex": final_hex,
                    }
                )
            mode_engine[mode] = engine

        ref_engine = mode_engine["python_reference"]
        hash_engine = mode_engine["rust_hashchain"]
        nohash_engine = mode_engine["rust_nohash"]
        ref_summary = ref_engine.snapshot_summary()
        hash_summary = hash_engine.snapshot_summary()
        nohash_summary = nohash_engine.snapshot_summary()
        reference_hex = ref_engine.current_chain_hex
        if hash_engine.current_chain_hex != reference_hex or ref_summary["final_chain_hex"] != reference_hex:
            parity["final_chain_hex_matches_reference"] = False
            raise RuntimeError(f"final chain hash mismatch between reference and Rust at n_events={n_events}")
        for key in ("trade_count", "total_traded_qty", "total_filled_qty", "total_cancelled_qty", "open_orders"):
            if not (ref_summary[key] == hash_summary[key] == nohash_summary[key]):
                raise RuntimeError(f"summary field {key!r} differs between engines at n_events={n_events}")
        parity["trace_final_chain_hex"][str(n_events)] = reference_hex

    trials = pd.DataFrame(trial_rows)
    summary_rows: list[dict[str, Any]] = []
    for n_events in sizes:
        block = trials[trials["n_events"] == n_events]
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
        hash_overhead_pct = (stats["rust_hashchain"]["median_sec"] / stats["rust_nohash"]["median_sec"] - 1.0) * 100.0
        for mode in MODES:
            mode_trials = block[block["mode"] == mode]
            first = mode_trials.iloc[0]
            summary_rows.append(
                {
                    "n_events": n_events,
                    "mode": mode,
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
                    "speedup_vs_python": stats["python_reference"]["median_sec"] / stats[mode]["median_sec"],
                    "hash_overhead_pct": hash_overhead_pct,
                    "trade_count": int(first["trade_count"]),
                    "total_traded_qty": int(first["total_traded_qty"]),
                    "total_filled_qty": int(first["total_filled_qty"]),
                    "open_orders": int(first["open_orders"]),
                    "final_chain_hex": str(first["final_chain_hex"]),
                }
            )
    summary = pd.DataFrame(summary_rows)
    summary.attrs["generation_sec"] = generation_sec
    return summary, trials, parity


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


def plot_throughput(summary: pd.DataFrame, path: Path, repetitions: int) -> None:
    """Grouped bar chart of median throughput (events/s, log scale) with IQR error bars."""
    sizes = list(dict.fromkeys(int(value) for value in summary["n_events"]))
    positions = np.arange(len(sizes), dtype=float)
    width = 0.26
    fig, ax = plt.subplots(figsize=(8.8, 4.9), dpi=200)
    fig.patch.set_facecolor("white")
    _style_axes(ax)
    top_values: list[float] = []
    for index_mode, mode in enumerate(MODES):
        medians: list[float] = []
        lower: list[float] = []
        upper: list[float] = []
        for n_events in sizes:
            row = summary[(summary["n_events"] == n_events) & (summary["mode"] == mode)].iloc[0]
            medians.append(float(row["events_per_sec"]))
            lower.append(max(float(row["events_per_sec"]) - n_events / float(row["q75_sec"]), 0.0))
            upper.append(max(n_events / float(row["q25_sec"]) - float(row["events_per_sec"]), 0.0))
        offsets = positions + (index_mode - 1) * width
        bars = ax.bar(
            offsets,
            medians,
            width,
            label=MODE_LABELS[mode],
            color=MODE_COLORS[mode],
            edgecolor="none",
            yerr=[lower, upper],
            capsize=3,
            error_kw={"ecolor": SLATE, "elinewidth": 1.0},
            zorder=3,
        )
        for bar, median in zip(bars, medians):
            top_values.append(median)
            ax.annotate(
                _format_rate(median),
                xy=(bar.get_x() + bar.get_width() / 2.0, median),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#1E293B",
            )
    ax.set_yscale("log")
    ax.set_ylim(min(top_values) / 4.0, max(top_values) * 6.0)
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{n_events:,}" for n_events in sizes])
    ax.set_xlabel("Events per trace (N)", fontsize=10, color="#1E293B")
    ax.set_ylabel("Median throughput (events/s, log scale)", fontsize=10, color="#1E293B")
    ax.set_title("Limit order book throughput: Python reference vs Rust core", fontsize=12, color=NAVY, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=1)
    fig.text(
        0.01,
        -0.02,
        f"Bars: median over {repetitions} measured repetitions after warm-up; error bars: interquartile range. "
        "Pre-generated synthetic input, fresh engine per repetition, engine processing only.",
        fontsize=7.5,
        color=SLATE,
    )
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    atomic_write_bytes(path, buffer.getvalue())


def plot_overhead_and_latency(summary: pd.DataFrame, path: Path, repetitions: int) -> None:
    """Left: median per-event latency (µs, log scale). Right: hash-chain overhead (% of rust_nohash)."""
    sizes = list(dict.fromkeys(int(value) for value in summary["n_events"]))
    positions = np.arange(len(sizes), dtype=float)
    width = 0.26
    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(11.6, 4.8), dpi=200, gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    fig.patch.set_facecolor("white")
    _style_axes(ax_left)
    _style_axes(ax_right)

    latency_values: list[float] = []
    for index_mode, mode in enumerate(MODES):
        medians: list[float] = []
        lower: list[float] = []
        upper: list[float] = []
        for n_events in sizes:
            row = summary[(summary["n_events"] == n_events) & (summary["mode"] == mode)].iloc[0]
            median_us = float(row["latency_us_per_event"])
            medians.append(median_us)
            lower.append(max(median_us - float(row["q25_sec"]) / n_events * 1e6, 0.0))
            upper.append(max(float(row["q75_sec"]) / n_events * 1e6 - median_us, 0.0))
        offsets = positions + (index_mode - 1) * width
        bars = ax_left.bar(
            offsets,
            medians,
            width,
            label=MODE_LABELS[mode],
            color=MODE_COLORS[mode],
            edgecolor="none",
            yerr=[lower, upper],
            capsize=3,
            error_kw={"ecolor": SLATE, "elinewidth": 1.0},
            zorder=3,
        )
        for bar, median_us in zip(bars, medians):
            latency_values.append(median_us)
            ax_left.annotate(
                _format_latency(median_us),
                xy=(bar.get_x() + bar.get_width() / 2.0, median_us),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#1E293B",
            )
    ax_left.set_yscale("log")
    ax_left.set_ylim(min(latency_values) / 4.0, max(latency_values) * 8.0)
    ax_left.set_xticks(positions)
    ax_left.set_xticklabels([f"{n_events:,}" for n_events in sizes])
    ax_left.set_xlabel("Events per trace (N)", fontsize=10, color="#1E293B")
    ax_left.set_ylabel("Median latency (µs per event, log scale)", fontsize=10, color="#1E293B")
    ax_left.set_title("Per-event processing latency", fontsize=12, color=NAVY, loc="left")
    ax_left.legend(frameon=False, fontsize=8.0, loc="upper left")

    overheads: list[float] = []
    delta_us: list[float] = []
    for n_events in sizes:
        nohash = summary[(summary["n_events"] == n_events) & (summary["mode"] == "rust_nohash")].iloc[0]
        hashed = summary[(summary["n_events"] == n_events) & (summary["mode"] == "rust_hashchain")].iloc[0]
        overheads.append((float(hashed["median_sec"]) / float(nohash["median_sec"]) - 1.0) * 100.0)
        delta_us.append((float(hashed["median_sec"]) - float(nohash["median_sec"])) / n_events * 1e6)
    bars = ax_right.bar(
        positions,
        overheads,
        width=0.45,
        color=AMBER,
        edgecolor="none",
        zorder=3,
    )
    ax_right.axhline(0.0, color="#94A3B8", linewidth=0.9)
    span = max(max(overheads), 1.0)
    ax_right.set_ylim(0.0, span * 1.45)
    for bar, pct, delta in zip(bars, overheads, delta_us):
        ax_right.annotate(
            f"+{pct:.1f}%\n({delta:+.3f} µs/event)",
            xy=(bar.get_x() + bar.get_width() / 2.0, pct),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.0,
            color="#1E293B",
        )
    ax_right.set_xticks(positions)
    ax_right.set_xticklabels([f"{n_events:,}" for n_events in sizes])
    ax_right.set_xlabel("Events per trace (N)", fontsize=10, color="#1E293B")
    ax_right.set_ylabel("Overhead vs Rust without hashing (%)", fontsize=10, color="#1E293B")
    ax_right.set_title("Cost of the SHA-256 audit trail", fontsize=12, color=NAVY, loc="left")

    fig.text(
        0.01,
        -0.02,
        f"Median over {repetitions} measured repetitions after warm-up; error bars: interquartile range. "
        "SHA-256 overhead = (rust_hashchain - rust_nohash) / rust_nohash; same trace and fresh engine per repetition.",
        fontsize=7.5,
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
) -> dict[str, Any]:
    """Assemble the reproducibility manifest (no local absolute paths)."""
    rustc = _tool_version("rustc", ["--version"])
    cargo = _tool_version("cargo", ["--version"])
    command = f"python -m limit_order_book_audit.benchmark --config {config_label} --output {output_label}"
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
            "scope": "engine processing only: order-flow generation and NumPy-to-list conversion excluded",
            "fresh_engine_per_repetition": True,
            "collect": False,
            "warmups": cfg["warmups"],
            "repetitions": cfg["repetitions"],
            "clock": "time.perf_counter",
            "generation_sec": generation_sec,
            "modes": list(MODES),
        },
        "parity": parity,
        "outputs": {
            "summary_csv": "lob_benchmark_summary.csv",
            "trials_csv": "lob_benchmark_trials.csv",
            "figures": ["lob_throughput.png", "lob_overhead_and_latency.png"],
        },
        "code_pin": build_code_pin(study_dir, repo_root),
    }


def _resolve_study_dir(repo_root: Path) -> Path:
    preferred = repo_root / "market_forecasting" / STUDY_DIR_NAME
    if (preferred / "Cargo.toml").is_file():
        return preferred
    return Path.cwd().resolve()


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

    summary, trials, parity = run_benchmark(cfg, study_dir, output_dir)

    summary_path = output_dir / "lob_benchmark_summary.csv"
    trials_path = output_dir / "lob_benchmark_trials.csv"
    atomic_write_text(summary_path, summary.to_csv(index=False, lineterminator="\n"))
    atomic_write_text(trials_path, trials.to_csv(index=False, lineterminator="\n"))

    plot_throughput(summary, output_dir / "lob_throughput.png", cfg["repetitions"])
    plot_overhead_and_latency(summary, output_dir / "lob_overhead_and_latency.png", cfg["repetitions"])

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
    )
    atomic_write_text(output_dir / "manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    display = summary[
        [
            "n_events",
            "mode",
            "median_sec",
            "iqr_sec",
            "events_per_sec",
            "fills_per_sec",
            "latency_us_per_event",
            "speedup_vs_python",
            "hash_overhead_pct",
        ]
    ].copy()
    print(display.to_string(index=False, float_format=lambda value: f"{value:.6g}"))
    print(f"wrote outputs to {output_label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
