"""Aggregation, figure rendering and output helpers for the ABM market benchmark.

Figures use a white background, a restrained navy/teal/terra/amber palette, non-interactive
``Agg`` rendering and atomic PNG writes. Every summary number is derived from per-session
records or per-trial timings written alongside it.
"""

from __future__ import annotations

import io
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from .surplus import (
    DEFAULT_SEED_STRIDE,
    KIND_NAMES,
    MarketParams,
    allocative_efficiency,
    normalize_weights,
)

NAVY = "#1B365D"
TEAL = "#2A7B6F"
TERRA = "#C85A32"
AMBER = "#D49A2A"
SLATE = "#475569"
LIGHT_GRID = "#DCE3EA"
WHITE = "#FFFFFF"

MIX_SHORT_LABELS: dict[str, str] = {
    "all_zi_c": "ZI-C\nonly",
    "zi_c_value": "ZI-C +\nsmart value",
    "all_value": "Smart value\nonly",
    "all_zi_u": "ZI-U\nonly",
    "zi_u_value": "ZI-U +\nsmart value",
}
MIX_COLORS: dict[str, str] = {
    "all_zi_c": NAVY,
    "zi_c_value": TEAL,
    "all_value": AMBER,
    "all_zi_u": TERRA,
    "zi_u_value": "#6E7F8D",
}
FALLBACK_COLORS = (NAVY, TEAL, AMBER, TERRA, "#6E7F8D")

STUDY_DIR_NAME = "agent_based_market_simulation"
STUDY_RELPATH = f"market_mechanisms/{STUDY_DIR_NAME}"

CODE_PIN_FILES: tuple[str, ...] = (
    "Cargo.toml",
    "Cargo.lock",
    "pyproject.toml",
    "src/lib.rs",
    "src/lob.rs",
    "src/agents.rs",
    "src/sim.rs",
    "src/agent_based_market_simulation/__init__.py",
    "src/agent_based_market_simulation/surplus.py",
    "src/agent_based_market_simulation/reference.py",
    "src/agent_based_market_simulation/engine.py",
    "src/agent_based_market_simulation/analyze.py",
    "src/agent_based_market_simulation/benchmark.py",
    "configs/smoke.yaml",
    "configs/full.yaml",
)

STATISTICS_KEYS = {"replications", "parity_replications", "trace_sessions_per_mix", "threads"}
PERFORMANCE_KEYS = {
    "n_traders",
    "steps_per_trader",
    "weights",
    "replications",
    "warmups",
    "repetitions",
    "threads",
    "seed_offset",
}


def _require_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer (got {value!r})")
    integer = int(value)
    if integer < minimum:
        raise ValueError(f"{name} must be >= {minimum} (got {integer})")
    return integer


def _check_keys(mapping: Any, name: str, required: set[str], optional: set[str] | None = None) -> None:
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{name} must be a mapping")
    allowed = required | (optional or set())
    missing = sorted(required - set(mapping))
    unknown = sorted(set(mapping) - allowed)
    if missing:
        raise ValueError(f"{name} is missing keys: {missing}")
    if unknown:
        raise ValueError(f"{name} has unknown keys: {unknown}")


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Load and strictly validate a benchmark YAML configuration."""
    config_path = Path(path)
    with open(config_path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    _check_keys(
        raw,
        config_path.name,
        {"seed", "market", "mixes", "statistics", "performance"},
        {"study", "mix_seed_stride"},
    )
    if "study" in raw and raw["study"] != STUDY_DIR_NAME:
        raise ValueError(f"{config_path.name}: study must be {STUDY_DIR_NAME!r}")
    seed = _require_int(raw["seed"], "seed", minimum=0)
    if seed >= 1 << 63:
        raise ValueError("seed must fit in int64")
    stride = _require_int(raw.get("mix_seed_stride", DEFAULT_SEED_STRIDE), "mix_seed_stride", minimum=1)
    market = MarketParams.from_mapping(raw["market"])

    raw_mixes = raw["mixes"]
    if not isinstance(raw_mixes, list) or not raw_mixes:
        raise ValueError("mixes must be a non-empty list")
    mixes: list[dict[str, Any]] = []
    names: set[str] = set()
    for idx, item in enumerate(raw_mixes):
        _check_keys(item, f"mixes[{idx}]", {"name", "weights"})
        name = item["name"]
        if not isinstance(name, str) or not name.strip() or name != name.strip():
            raise ValueError(f"mixes[{idx}].name must be a non-empty trimmed string")
        if name in names:
            raise ValueError(f"duplicate mix name {name!r}")
        names.add(name)
        normalized = normalize_weights(item["weights"])
        mixes.append({"name": name, "weights": dict(zip(KIND_NAMES, normalized))})

    stats_raw = raw["statistics"]
    _check_keys(stats_raw, "statistics", {"replications", "parity_replications", "threads"}, {"trace_sessions_per_mix"})
    replications = _require_int(stats_raw["replications"], "statistics.replications", minimum=1)
    parity_replications = _require_int(
        stats_raw["parity_replications"], "statistics.parity_replications", minimum=1
    )
    trace_sessions = _require_int(
        stats_raw.get("trace_sessions_per_mix", 3), "statistics.trace_sessions_per_mix", minimum=0
    )
    stats_threads = _require_int(stats_raw["threads"], "statistics.threads", minimum=1)
    if parity_replications > replications:
        raise ValueError("statistics.parity_replications must be <= statistics.replications")
    if trace_sessions > min(parity_replications, replications):
        raise ValueError("statistics.trace_sessions_per_mix must be <= parity_replications")

    perf_raw = raw["performance"]
    _check_keys(perf_raw, "performance", PERFORMANCE_KEYS)
    perf_n = _require_int(perf_raw["n_traders"], "performance.n_traders", minimum=2)
    perf_steps = _require_int(perf_raw["steps_per_trader"], "performance.steps_per_trader", minimum=1)
    perf_weights_norm = normalize_weights(perf_raw["weights"])
    perf_params = replace(market, n_traders=perf_n, steps_per_trader=perf_steps)
    perf_replications = _require_int(perf_raw["replications"], "performance.replications", minimum=1)
    perf_warmups = _require_int(perf_raw["warmups"], "performance.warmups", minimum=0)
    perf_repetitions = _require_int(perf_raw["repetitions"], "performance.repetitions", minimum=1)
    perf_seed_offset = _require_int(perf_raw["seed_offset"], "performance.seed_offset", minimum=0)
    raw_threads = perf_raw["threads"]
    if not isinstance(raw_threads, list) or not raw_threads:
        raise ValueError("performance.threads must be a non-empty list of positive integers")
    perf_threads: list[int] = []
    for value in raw_threads:
        thread_value = _require_int(value, "performance.threads entry", minimum=1)
        if thread_value in perf_threads:
            raise ValueError(f"duplicate performance.threads entry {thread_value}")
        perf_threads.append(thread_value)
    max_mix_seed = seed + (len(mixes) - 1) * stride + replications
    max_perf_seed = seed + perf_seed_offset + perf_replications
    if max(max_mix_seed, max_perf_seed) >= 1 << 63:
        raise ValueError("derived seeds exceed the int64 range")

    return {
        "study": STUDY_DIR_NAME,
        "seed": seed,
        "mix_seed_stride": stride,
        "market": market,
        "mixes": mixes,
        "statistics": {
            "replications": replications,
            "parity_replications": parity_replications,
            "trace_sessions_per_mix": trace_sessions,
            "threads": stats_threads,
        },
        "performance": {
            "n_traders": perf_n,
            "steps_per_trader": perf_steps,
            "weights": dict(zip(KIND_NAMES, perf_weights_norm)),
            "replications": perf_replications,
            "warmups": perf_warmups,
            "repetitions": perf_repetitions,
            "threads": perf_threads,
            "seed_offset": perf_seed_offset,
            "params": perf_params,
        },
    }


def find_study_dir(start: Path | None = None) -> tuple[Path, Path]:
    """Locate ``(study_dir, repo_root)`` from the working directory or explicit start path."""
    bases: list[Path] = []
    if start is not None:
        bases.append(Path(start).resolve())
    bases.append(Path.cwd().resolve())
    bases.append(Path(__file__).resolve().parent)
    for base in bases:
        for directory in (base, *base.parents):
            candidate = directory / "market_mechanisms" / STUDY_DIR_NAME
            if (directory / ".git").exists() and (candidate / "Cargo.toml").is_file():
                return candidate, directory
            if (
                (directory / "Cargo.toml").is_file()
                and (directory / "pyproject.toml").is_file()
                and (directory / "src" / STUDY_DIR_NAME).is_dir()
            ):
                return directory, directory.parent.parent
    raise FileNotFoundError(
        "cannot locate the study directory; run from the repository root or from "
        f"{STUDY_RELPATH}/"
    )


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> None:
    """Write bytes to a sibling temporary file, fsync, then atomically replace ``path``."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, destination)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def atomic_write_text(path: str | os.PathLike[str], text: str, encoding: str = "utf-8") -> None:
    atomic_write_bytes(path, text.encode(encoding))


def atomic_write_csv(path: str | os.PathLike[str], frame: pd.DataFrame) -> None:
    # 12 significant digits keep both welfare ratios and sub-millisecond timings auditable.
    atomic_write_text(path, frame.to_csv(index=False, float_format="%.12g"))


def summarize_sessions(
    mix_name: str,
    seeds: Sequence[int] | np.ndarray,
    result: Mapping[str, np.ndarray],
    n_traders: int,
) -> pd.DataFrame:
    """Expand columnar batch results into one auditable CSV row per market session."""
    seeds_array = np.asarray(seeds, dtype=np.int64)
    r = int(seeds_array.shape[0])
    rows: list[dict[str, Any]] = []
    for idx in range(r):
        max_surplus = int(result["max_surplus"][idx])
        realized_surplus = int(result["realized_surplus"][idx])
        trades = int(result["trades"][idx])
        sum_exec_price = int(result["sum_exec_price"][idx])
        spread_sum = int(result["spread_sum"][idx])
        spread_count = int(result["spread_count"][idx])
        negative_count = int(result["negative_utility_count"][idx])
        rows.append(
            {
                "mix": mix_name,
                "rep_seed_id": int(seeds_array[idx]),
                "max_surplus": max_surplus,
                "max_surplus_exact": max_surplus,
                "realized_surplus": realized_surplus,
                "allocative_efficiency": allocative_efficiency(realized_surplus, max_surplus),
                "trades": trades,
                "k_star": int(result["k_star"][idx]),
                "mean_exec_price": (float(sum_exec_price) / trades) if trades > 0 else 0.0,
                "sum_exec_price": sum_exec_price,
                "mean_spread": (float(spread_sum) / spread_count) if spread_count > 0 else 0.0,
                "spread_sum": spread_sum,
                "spread_count": spread_count,
                "min_utility": int(result["min_utility"][idx]),
                "negative_utility_count": negative_count,
                "frac_negative_utility": float(negative_count) / float(n_traders),
                "submitted_orders": int(result["submitted_orders"][idx]),
                "cancelled_orders": int(result["cancelled_orders"][idx]),
                "resting_orders": int(result["resting_orders"][idx]),
                "cash_residual": int(result["cash_residual"][idx]),
                "equilibrium_lower": int(result["equilibrium_lower"][idx]),
                "equilibrium_upper": int(result["equilibrium_upper"][idx]),
                "equilibrium_mid": 0.5 * float(result["equilibrium_lower"][idx] + result["equilibrium_upper"][idx]),
            }
        )
    return pd.DataFrame(rows)


def invariant_report(result: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Check session-level exact invariants on a batch result before writing outputs."""
    realized = np.asarray(result["realized_surplus"], dtype=np.int64)
    max_surplus = np.asarray(result["max_surplus"], dtype=np.int64)
    trades = np.asarray(result["trades"], dtype=np.int64)
    submitted = np.asarray(result["submitted_orders"], dtype=np.int64)
    cancelled = np.asarray(result["cancelled_orders"], dtype=np.int64)
    resting = np.asarray(result["resting_orders"], dtype=np.int64)
    cash_residual = np.asarray(result["cash_residual"], dtype=np.int64)
    order_accounting = submitted == 2 * trades + cancelled + resting
    report = {
        "sessions": int(realized.shape[0]),
        "all_realized_surplus_le_max_surplus": bool(np.all(realized <= max_surplus)),
        "all_cash_residual_zero": bool(np.all(cash_residual == 0)),
        "all_order_accounting_exact": bool(np.all(order_accounting)),
        "max_cash_abs_residual": int(np.max(np.abs(cash_residual))) if cash_residual.size else 0,
    }
    if not (
        report["all_realized_surplus_le_max_surplus"]
        and report["all_cash_residual_zero"]
        and report["all_order_accounting_exact"]
    ):
        raise RuntimeError(f"exact market invariants failed: {report}")
    return report


def _mean_se_ci(values: pd.Series) -> tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    n = array.shape[0]
    mean = float(np.mean(array))
    se = float(np.std(array, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    return mean, se, 1.96 * se


def _format_weights(weights: Mapping[str, float]) -> str:
    return ",".join(f"{kind}:{float(weights[kind]):.3f}" for kind in KIND_NAMES)


def aggregate_mix_summary(session_df: pd.DataFrame, mixes: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Compute per-mix means, Monte Carlo standard errors and 95% CI half-widths (z=1.96)."""
    rows: list[dict[str, Any]] = []
    for mix in mixes:
        name = str(mix["name"])
        subset = session_df[session_df["mix"] == name]
        if subset.empty:
            raise ValueError(f"no session rows for mix {name!r}")
        result: dict[str, Any] = {
            "mix": name,
            "weights": _format_weights(mix["weights"]),
            "n_sessions": int(len(subset)),
        }
        for column, prefix in (
            ("allocative_efficiency", "allocative_efficiency"),
            ("realized_surplus", "realized_surplus"),
            ("max_surplus", "max_surplus"),
            ("trades", "trades"),
            ("k_star", "k_star"),
            ("mean_exec_price", "mean_exec_price"),
            ("mean_spread", "mean_spread"),
            ("frac_negative_utility", "frac_negative_utility"),
            ("negative_utility_count", "negative_utility_count"),
            ("min_utility", "min_utility"),
            ("equilibrium_lower", "equilibrium_lower"),
            ("equilibrium_upper", "equilibrium_upper"),
            ("equilibrium_mid", "equilibrium_mid"),
        ):
            mean, se, ci = _mean_se_ci(subset[column])
            result[f"mean_{prefix}"] = mean
            result[f"se_{prefix}"] = se
            if prefix in ("allocative_efficiency", "realized_surplus", "trades", "mean_spread", "frac_negative_utility"):
                result[f"ci95_{prefix}"] = ci
        result["min_allocative_efficiency"] = float(subset["allocative_efficiency"].min())
        result["max_allocative_efficiency"] = float(subset["allocative_efficiency"].max())
        result["max_abs_cash_residual"] = int(subset["cash_residual"].abs().max())
        result["all_surplus_within_bound"] = bool(
            (subset["realized_surplus"].to_numpy() <= subset["max_surplus"].to_numpy()).all()
        )
        rows.append(result)
    return pd.DataFrame(rows)


def summarize_performance(trials_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate timed trials into medians, IQRs, throughput and speedup versus Python."""
    rows: list[dict[str, Any]] = []
    mode_order: list[tuple[str, int]] = []
    for engine, threads in zip(trials_df["engine"], trials_df["threads"]):
        key = (str(engine), int(threads))
        if key not in mode_order:
            mode_order.append(key)
    python_key = ("python_reference", 0)
    python_rows = trials_df[(trials_df["engine"] == "python_reference") & (trials_df["threads"] == 0)]
    python_median = float(np.median(python_rows["elapsed_sec"])) if not python_rows.empty else None
    for engine, threads in mode_order:
        subset = trials_df[(trials_df["engine"] == engine) & (trials_df["threads"] == threads)]
        elapsed = np.asarray(subset["elapsed_sec"], dtype=np.float64)
        sessions = int(subset["sessions"].iloc[0])
        steps_per_session = int(subset["steps_per_session"].iloc[0])
        total_steps = int(subset["total_steps"].iloc[0])
        q1, median, q3 = (float(x) for x in np.percentile(elapsed, [25.0, 50.0, 75.0]))
        if median <= 0.0:
            raise RuntimeError("non-positive median wall time")
        speedup = 1.0 if (engine, threads) == python_key else (
            (python_median / median) if python_median is not None else float("nan")
        )
        rows.append(
            {
                "engine": engine,
                "threads": threads,
                "sessions": sessions,
                "steps_per_session": steps_per_session,
                "total_steps": total_steps,
                "warmups": int(subset["warmups"].iloc[0]),
                "repetitions": int(len(subset)),
                "median_sec": median,
                "q1_sec": q1,
                "q3_sec": q3,
                "iqr_sec": q3 - q1,
                "min_sec": float(np.min(elapsed)),
                "max_sec": float(np.max(elapsed)),
                "sessions_per_sec": float(sessions) / median,
                "steps_per_sec": float(total_steps) / median,
                "speedup_vs_python": speedup,
            }
        )
    return pd.DataFrame(rows)


def _mix_color(mix: str, index: int) -> str:
    return MIX_COLORS.get(mix, FALLBACK_COLORS[index % len(FALLBACK_COLORS)])


def _mix_label(mix: str) -> str:
    return MIX_SHORT_LABELS.get(mix, mix.replace("_", " "))


def _style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(WHITE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SLATE)
    ax.spines["bottom"].set_color(SLATE)
    ax.tick_params(colors=SLATE, labelsize=9.5)
    ax.yaxis.grid(True, color=LIGHT_GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)


def _save_figure(fig: plt.Figure, output_path: str | os.PathLike[str]) -> None:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=170, bbox_inches="tight", facecolor=WHITE)
    plt.close(fig)
    atomic_write_bytes(output_path, buffer.getvalue())


def plot_allocative_efficiency(mix_summary: pd.DataFrame, output_path: str | os.PathLike[str]) -> None:
    """Bar/point plot of mean allocative efficiency with 95% CI error bars and W/W*=1 line."""
    names = list(mix_summary["mix"])
    means = np.asarray(mix_summary["mean_allocative_efficiency"], dtype=np.float64)
    errors = np.asarray(mix_summary["ci95_allocative_efficiency"], dtype=np.float64)
    x = np.arange(len(names))
    colors = [_mix_color(name, idx) for idx, name in enumerate(names)]
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.bar(x, means, width=0.62, color=colors, edgecolor=WHITE, linewidth=0.8, zorder=3, alpha=0.95)
    ax.errorbar(
        x,
        means,
        yerr=errors,
        fmt="o",
        color=NAVY,
        ecolor=NAVY,
        elinewidth=1.4,
        capsize=4,
        markersize=4.5,
        zorder=4,
    )
    ax.axhline(1.0, color=SLATE, linestyle="--", linewidth=1.2, zorder=2)
    ax.text(len(names) - 0.42, 1.0, " first-best  W / W* = 1", va="center", ha="left", fontsize=8.5, color=SLATE)
    top = 1.02
    for xi, mean, err in zip(x, means, errors):
        label_y = min(1.0, mean + err) + 0.012
        ax.text(xi, label_y, f"{mean:.3f}", ha="center", va="bottom", fontsize=9, color=NAVY)
    low_candidates = means - errors
    low = float(np.min(low_candidates))
    lower = max(0.0, np.floor((low - 0.04) * 20.0) / 20.0) if low > -0.02 else float(np.floor((low - 0.04) * 20.0) / 20.0)
    ax.set_ylim(lower, top)
    ax.set_xticks(x)
    ax.set_xticklabels([_mix_label(name) for name in names])
    ax.set_ylabel("Allocative efficiency  (W / W*)", fontsize=10.5, color=NAVY)
    ax.set_title("Allocative efficiency by trader population", fontsize=12.5, color=NAVY, loc="left", pad=12)
    _style_axes(ax)
    _save_figure(fig, output_path)


def plot_distributions_and_losses(
    session_df: pd.DataFrame,
    mix_summary: pd.DataFrame,
    output_path: str | os.PathLike[str],
) -> None:
    """Left: boxplots of session efficiency; right: fraction of traders with negative utility."""
    names = list(mix_summary["mix"])
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9), gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax_left, ax_right = axes
    data = [session_df.loc[session_df["mix"] == name, "allocative_efficiency"].to_numpy() for name in names]
    box = ax_left.boxplot(
        data,
        patch_artist=True,
        widths=0.55,
        medianprops={"color": NAVY, "linewidth": 1.6},
        whiskerprops={"color": SLATE, "linewidth": 1.0},
        capprops={"color": SLATE, "linewidth": 1.0},
        flierprops={"marker": "o", "markersize": 3.0, "markerfacecolor": SLATE, "markeredgecolor": "none", "alpha": 0.55},
    )
    for idx, patch in enumerate(box["boxes"]):
        patch.set_facecolor(_mix_color(names[idx], idx))
        patch.set_edgecolor(NAVY)
        patch.set_alpha(0.82)
    ax_left.axhline(1.0, color=SLATE, linestyle="--", linewidth=1.1)
    low = float(np.min(session_df["allocative_efficiency"])) if len(session_df) else 0.0
    high = 1.01
    if low > 0.0:
        lower = max(0.0, np.floor((low - 0.03) * 20.0) / 20.0)
    else:
        lower = float(np.floor((low - 0.03) * 20.0) / 20.0)
    ax_left.set_ylim(lower, high)
    ax_left.set_xticks(np.arange(1, len(names) + 1))
    ax_left.set_xticklabels([_mix_label(name) for name in names])
    ax_left.set_ylabel("Session allocative efficiency  (W / W*)", fontsize=10.0, color=NAVY)
    ax_left.set_title("Per-session efficiency distribution", fontsize=11.5, color=NAVY, loc="left", pad=10)
    _style_axes(ax_left)

    x = np.arange(len(names))
    frac = np.asarray(mix_summary["mean_frac_negative_utility"], dtype=np.float64)
    err = 1.96 * np.asarray(mix_summary["se_frac_negative_utility"], dtype=np.float64)
    colors = [_mix_color(name, idx) for idx, name in enumerate(names)]
    ax_right.bar(x, frac, width=0.62, color=colors, edgecolor=WHITE, linewidth=0.8, zorder=3, alpha=0.95)
    ax_right.errorbar(x, frac, yerr=err, fmt="none", ecolor=NAVY, elinewidth=1.3, capsize=4, zorder=4)
    for xi, value, error in zip(x, frac, err):
        ax_right.text(xi, value + error + 0.012, f"{value:.3f}", ha="center", va="bottom", fontsize=8.5, color=NAVY)
    ymax = max(0.08, float(np.max(frac + err)) * 1.24)
    ax_right.set_ylim(0.0, ymax)
    ax_right.set_xticks(x)
    ax_right.set_xticklabels([_mix_label(name) for name in names])
    ax_right.set_ylabel("Share of traders with negative utility", fontsize=10.0, color=NAVY)
    ax_right.set_title("Downside risk: loss-making traders", fontsize=11.5, color=NAVY, loc="left", pad=10)
    _style_axes(ax_right)
    fig.tight_layout(w_pad=2.4)
    _save_figure(fig, output_path)


def _perf_label(row: pd.Series) -> str:
    if row["engine"] == "python_reference":
        return "Python\nreference"
    return f"Rust\n{int(row['threads'])}T"


def plot_simulation_throughput(perf_summary: pd.DataFrame, output_path: str | os.PathLike[str]) -> None:
    """Log-scale throughput bars for Python reference and Rust across Rayon thread counts."""
    labels = [_perf_label(row) for _, row in perf_summary.iterrows()]
    median = np.asarray(perf_summary["steps_per_sec"], dtype=np.float64)
    q1 = np.asarray(perf_summary["total_steps"] / perf_summary["q3_sec"], dtype=np.float64)
    q3 = np.asarray(perf_summary["total_steps"] / perf_summary["q1_sec"], dtype=np.float64)
    lower_err = np.maximum(0.0, median - q1)
    upper_err = np.maximum(0.0, q3 - median)
    x = np.arange(len(labels))
    colors = [NAVY] + [TEAL, "#3E9B8B", AMBER, TERRA][: max(0, len(labels) - 1)]
    if len(labels) > 5:
        colors += [SLATE] * (len(labels) - len(colors))
    total_steps = int(perf_summary["total_steps"].iloc[0])
    sessions = int(perf_summary["sessions"].iloc[0])
    steps_per_session = int(perf_summary["steps_per_session"].iloc[0])
    fig, ax = plt.subplots(figsize=(8.8, 4.9))
    ax.bar(x, median, width=0.62, color=colors[: len(labels)], edgecolor=WHITE, linewidth=0.8, zorder=3, alpha=0.95)
    ax.errorbar(
        x,
        median,
        yerr=[lower_err, upper_err],
        fmt="none",
        ecolor=NAVY,
        elinewidth=1.3,
        capsize=4,
        zorder=4,
    )
    ax.set_yscale("log")
    top = float(np.max(q3)) * 3.0
    bottom = max(1.0, float(np.min(q1)) * 0.4)
    ax.set_ylim(bottom, top)
    for xi, med, speedup in zip(x, median, perf_summary["speedup_vs_python"]):
        ax.text(xi, med * 1.10, f"{med / 1e6:.2f}M\n{speedup:.1f}×", ha="center", va="bottom", fontsize=8.5, color=NAVY)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Simulation throughput (steps / second, log scale)", fontsize=10.0, color=NAVY)
    ax.set_title("Matched-workload simulation throughput", fontsize=12.5, color=NAVY, loc="left", pad=28)
    ax.text(
        0.0,
        1.012,
        f"{sessions} sessions × {steps_per_session} steps = {total_steps:,} pre-generated order steps; "
        "bars = median, error bars = IQR; labels = throughput and speedup vs Python",
        transform=ax.transAxes,
        fontsize=8.3,
        color=SLATE,
        ha="left",
        va="bottom",
    )
    _style_axes(ax)
    _save_figure(fig, output_path)
