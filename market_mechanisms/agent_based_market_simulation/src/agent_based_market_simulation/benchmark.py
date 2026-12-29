"""Benchmark CLI for the agent-based double-auction market study.

Usage (from the study directory)::

    python -m agent_based_market_simulation.benchmark --config configs/smoke.yaml --output results_smoke
    python -m agent_based_market_simulation.benchmark --config configs/full.yaml --output results

The harness has three jobs:

1. **Statistical Monte Carlo**: run ``R`` independent seeded sessions for every configured
   trader-population mix on the Rust/Rayon core; write one auditable row per session and
   per-mix means / Monte Carlo standard errors / 95% CI half-widths.
2. **Correctness anchors**: compare the Rust core against the independent pure-Python
   reference on the first ``parity_replications`` sessions of every mix (all summary fields and
   the full per-trader utility matrix) and on detailed trade/ledger traces; abort on any
   mismatch. Also verify exact cash conservation, ``W <= W*`` and per-order accounting.
3. **Matched-workload throughput**: time one Python-reference batch and Rust/Rayon batches at
   each configured thread count on the *same pre-generated* sessions and inputs. Input
   generation is outside the timed region; every engine/thread mode is measured directly on the
   full configured workload (no extrapolation). A final digest check confirms every timed mode
   produced identical exact integer outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import __version__
from .analyze import (
    CODE_PIN_FILES,
    STUDY_DIR_NAME,
    aggregate_mix_summary,
    atomic_write_csv,
    atomic_write_text,
    find_study_dir,
    invariant_report,
    load_config,
    plot_allocative_efficiency,
    plot_distributions_and_losses,
    plot_simulation_throughput,
    summarize_performance,
    summarize_sessions,
)
from .engine import (
    DIGEST_FIELDS,
    assert_exact_batch_parity,
    assert_exact_detail_parity,
    core_info,
    digest_batch_result,
    exact_batch_parity,
    exact_detail_parity,
    prepare_reference_payload,
    run_batch_rust,
    run_reference_batch,
    run_reference_batch_prepared,
    run_reference_session,
    run_session,
)
from .surplus import (
    SessionBatch,
    SessionInputs,
    generate_batch_inputs,
    make_mix_seeds,
)

STUDY_PACKAGE = "agent-based-market-simulation"
OUTPUT_FILES = {
    "session_summary_csv": "session_summary.csv",
    "mix_summary_csv": "mix_summary.csv",
    "performance_summary_csv": "performance_summary.csv",
    "performance_trials_csv": "performance_trials.csv",
    "manifest_json": "manifest.json",
    "figures": [
        "allocative_efficiency_by_mix.png",
        "surplus_and_loss_distributions.png",
        "simulation_throughput.png",
    ],
}


def _slice_batch(batch: SessionBatch, count: int) -> SessionBatch:
    return SessionBatch(
        seeds=batch.seeds[:count].copy(),
        kinds=batch.kinds[:count].copy(),
        values=batch.values[:count].copy(),
        orders=batch.orders[:count].copy(),
        uniforms=batch.uniforms[:count].copy(),
    )


def _slice_result(result: dict[str, np.ndarray], count: int) -> dict[str, np.ndarray]:
    sliced: dict[str, np.ndarray] = {}
    for key, value in result.items():
        sliced[key] = value[:count].copy()
    return sliced


def _session_from_batch(batch: SessionBatch, index: int) -> SessionInputs:
    return SessionInputs(
        seed=int(batch.seeds[index]),
        kinds=batch.kinds[index].copy(),
        values=batch.values[index].copy(),
        orders=batch.orders[index].copy(),
        uniforms=batch.uniforms[index].copy(),
    )


def _git(repo_root: Path, *args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _package_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _find_cargo() -> str | None:
    found = shutil.which("cargo")
    if found:
        return found
    candidate = Path.home() / ".cargo" / "bin" / ("cargo.exe" if os.name == "nt" else "cargo")
    return str(candidate) if candidate.is_file() else None


def _version_line(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    line = completed.stdout.strip().splitlines()
    return line[0] if line else None


def _rust_environment() -> dict[str, Any]:
    cargo = _find_cargo()
    info: dict[str, Any] = {"cargo": None, "rustc": None}
    if cargo is not None:
        info["cargo"] = _version_line([cargo, "--version"])
        rustc = shutil.which("rustc") or str(Path(cargo).with_name("rustc.exe" if os.name == "nt" else "rustc"))
        info["rustc"] = _version_line([rustc, "--version"])
    return info


def _locked_crates(study_dir: Path) -> dict[str, str]:
    lock_path = study_dir / "Cargo.lock"
    if not lock_path.is_file():
        return {}
    text = lock_path.read_text(encoding="utf-8")
    wanted = {"numpy", "pyo3", "rayon", "ndarray", "pyo3-macros"}
    versions: dict[str, str] = {}
    for block in text.split("[[package]]")[1:]:
        name_match = re.search(r'^name = "([^"]+)"', block, flags=re.MULTILINE)
        version_match = re.search(r'^version = "([^"]+)"', block, flags=re.MULTILINE)
        if name_match and version_match and name_match.group(1) in wanted:
            versions[name_match.group(1)] = version_match.group(1)
    return dict(sorted(versions.items()))


def _display_path(path: Path, repo_root: Path, fallback: str) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return fallback


def _config_for_manifest(cfg: dict[str, Any]) -> dict[str, Any]:
    performance = dict(cfg["performance"])
    performance["params"] = asdict(performance["params"])
    return {
        "seed": cfg["seed"],
        "mix_seed_stride": cfg["mix_seed_stride"],
        "market": asdict(cfg["market"]),
        "mixes": cfg["mixes"],
        "statistics": dict(cfg["statistics"]),
        "performance": performance,
    }


def _code_pin(study_dir: Path, repo_root: Path) -> dict[str, str]:
    pin: dict[str, str] = {}
    for rel in CODE_PIN_FILES:
        path = study_dir / rel
        if not path.is_file():
            raise FileNotFoundError(f"cannot pin missing source file {rel}")
        pin[path.resolve().relative_to(repo_root.resolve()).as_posix()] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    return pin


def _environment_manifest(study_dir: Path) -> dict[str, Any]:
    return {
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "python_implementation": platform.python_implementation(),
        },
        "python_packages": {
            "numpy": _package_version("numpy"),
            "pandas": _package_version("pandas"),
            "matplotlib": _package_version("matplotlib"),
            "PyYAML": _package_version("PyYAML"),
            STUDY_PACKAGE: __version__,
        },
        "rust": {
            **_rust_environment(),
            "locked_crates": _locked_crates(study_dir),
        },
    }


def _print_summary(mix_df: pd.DataFrame, perf_df: pd.DataFrame) -> None:
    print("Economic summary:")
    for _, row in mix_df.iterrows():
        print(
            f"  {row['mix']:<12s} eff={row['mean_allocative_efficiency']:.4f}"
            f" ± {row['se_allocative_efficiency']:.4f} (95% CI ±{row['ci95_allocative_efficiency']:.4f})"
            f"  trades={row['mean_trades']:.2f}  neg_frac={row['mean_frac_negative_utility']:.4f}"
            f"  spread={row['mean_mean_spread']:.2f}"
        )
    print("Performance summary:")
    for _, row in perf_df.iterrows():
        label = "python_reference" if row["engine"] == "python_reference" else f"rust_t{int(row['threads'])}"
        print(
            f"  {label:<18s} median={row['median_sec']:.5f}s  IQR={row['iqr_sec']:.5f}s"
            f"  steps/s={row['steps_per_sec']:.0f}  speedup={row['speedup_vs_python']:.2f}x"
        )


def run_benchmark(
    config_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str],
    *,
    progress: bool = True,
) -> dict[str, Any]:
    """Execute the full benchmark pipeline and write CSV/PNG/JSON outputs atomically."""
    config_file = Path(config_path)
    cfg = load_config(config_file)
    seed = int(cfg["seed"])
    stride = int(cfg["mix_seed_stride"])
    params = cfg["market"]
    mixes = cfg["mixes"]
    stats_cfg = cfg["statistics"]
    perf_cfg = cfg["performance"]
    study_dir, repo_root = find_study_dir()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ statistics + parity
    session_frames: list[pd.DataFrame] = []
    invariant_reports: list[dict[str, Any]] = []
    parity_records: list[dict[str, Any]] = []
    batch_digests: dict[str, str] = {}
    sessions_checked = 0
    trace_sessions_checked = 0
    all_batch_exact = True
    all_trace_exact = True

    for mix_index, mix in enumerate(mixes):
        mix_name = str(mix["name"])
        weights = mix["weights"]
        seeds = make_mix_seeds(seed, mix_index, int(stats_cfg["replications"]), stride)
        batch = generate_batch_inputs(seeds, weights, params)
        result = run_batch_rust(batch, params, threads=int(stats_cfg["threads"]))
        invariants = invariant_report(result)
        invariant_reports.append({"mix": mix_name, **invariants})
        digest = digest_batch_result(result)
        batch_digests[mix_name] = digest
        session_frames.append(summarize_sessions(mix_name, seeds, result, params.n_traders))

        # Exact Rust vs independent Python reference parity on the first R_py sessions.
        r_py = min(int(stats_cfg["parity_replications"]), int(stats_cfg["replications"]))
        parity_batch = _slice_batch(batch, r_py)
        python_result = run_reference_batch(parity_batch, params, validate=True)
        rust_parity = _slice_result(result, r_py)
        parity_report = exact_batch_parity(rust_parity, python_result)
        parity_digest_rust = digest_batch_result(rust_parity)
        parity_digest_python = digest_batch_result(python_result)
        if not parity_report["exact"] or parity_digest_rust != parity_digest_python:
            all_batch_exact = False
            detail = "; ".join(parity_report["mismatches"]) or "digest mismatch"
            raise RuntimeError(f"Rust/Python parity failed for mix {mix_name!r}: {detail}")
        assert_exact_batch_parity(rust_parity, python_result)
        sessions_checked += r_py

        trace_count = min(int(stats_cfg["trace_sessions_per_mix"]), r_py)
        for trace_idx in range(trace_count):
            inputs = _session_from_batch(parity_batch, trace_idx)
            rust_detail = run_session(
                inputs.kinds, inputs.values, inputs.orders, inputs.uniforms, params, record_trace=True
            )
            python_detail = run_reference_session(
                inputs.kinds, inputs.values, inputs.orders, inputs.uniforms, params, record_trace=True
            )
            detail_report = exact_detail_parity(rust_detail, python_detail)
            if not detail_report["exact"]:
                all_trace_exact = False
                raise RuntimeError(
                    f"detailed trace parity failed for mix {mix_name!r}, session {trace_idx}: "
                    + "; ".join(detail_report["mismatches"][:3])
                )
            assert_exact_detail_parity(rust_detail, python_detail)
            trace_sessions_checked += 1
        parity_records.append(
            {
                "mix": mix_name,
                "sessions_checked": r_py,
                "all_fields_exact": bool(parity_report["exact"]),
                "fields_checked": int(parity_report["fields_checked"]),
                "digest": parity_digest_rust,
                "trace_sessions_checked": trace_count,
                "trace_all_exact": True,
            }
        )
        if progress:
            print(f"[statistics] {mix_name}: {len(seeds)} sessions complete; parity exact on {r_py}")

    session_df = pd.concat(session_frames, ignore_index=True)
    mix_df = aggregate_mix_summary(session_df, mixes)
    atomic_write_csv(out_dir / OUTPUT_FILES["session_summary_csv"], session_df)
    atomic_write_csv(out_dir / OUTPUT_FILES["mix_summary_csv"], mix_df)

    # -------------------------------------------------------------- matched throughput benchmark
    if progress:
        print("[performance] generating matched workload once outside timed region")
    perf_params = perf_cfg["params"]
    perf_replications = int(perf_cfg["replications"])
    perf_seeds = make_mix_seeds(
        seed + int(perf_cfg["seed_offset"]), 0, perf_replications, stride=1
    )
    perf_batch = generate_batch_inputs(perf_seeds, perf_cfg["weights"], perf_params)
    ref_payload = prepare_reference_payload(perf_batch)  # Python-list inputs prepared once
    steps_per_session = perf_params.n_traders * perf_params.steps_per_trader
    total_steps = perf_replications * steps_per_session
    modes: list[tuple[str, int]] = [("python_reference", 0)]
    modes.extend(("rust", int(threads)) for threads in perf_cfg["threads"])

    def _run_mode(engine: str, threads: int) -> dict[str, np.ndarray]:
        if engine == "python_reference":
            return run_reference_batch_prepared(ref_payload, perf_params, validate=False)
        return run_batch_rust(perf_batch, perf_params, threads=threads)

    trial_rows: list[dict[str, Any]] = []
    perf_results: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    warmups = int(perf_cfg["warmups"])
    repetitions = int(perf_cfg["repetitions"])
    for engine, threads in modes:
        for _ in range(warmups):
            _run_mode(engine, threads)
        for repetition in range(repetitions):
            start = time.perf_counter()
            mode_result = _run_mode(engine, threads)
            elapsed = time.perf_counter() - start
            if elapsed <= 0.0 or not np.isfinite(elapsed):
                raise RuntimeError(f"invalid elapsed time {elapsed} for {engine} threads={threads}")
            trial_rows.append(
                {
                    "engine": engine,
                    "threads": threads,
                    "repetition": repetition,
                    "elapsed_sec": elapsed,
                    "sessions": perf_replications,
                    "steps_per_session": steps_per_session,
                    "total_steps": total_steps,
                    "sessions_per_sec": float(perf_replications) / elapsed,
                    "steps_per_sec": float(total_steps) / elapsed,
                    "warmups": warmups,
                }
            )
        perf_results[(engine, threads)] = mode_result
        if progress:
            label = "python_reference" if engine == "python_reference" else f"rust threads={threads}"
            print(f"[performance] {label}: {repetitions} timed repetitions complete")

    python_key = ("python_reference", 0)
    python_perf = perf_results[python_key]
    perf_invariants = invariant_report(python_perf)
    perf_digest = digest_batch_result(python_perf)
    for engine, threads in modes:
        if (engine, threads) == python_key:
            continue
        candidate = perf_results[(engine, threads)]
        report = exact_batch_parity(candidate, python_perf)
        if not report["exact"] or digest_batch_result(candidate) != perf_digest:
            raise RuntimeError(
                f"performance workload parity failed for {engine} threads={threads}: "
                + "; ".join(report["mismatches"])
            )
        assert_exact_batch_parity(candidate, python_perf)

    trials_df = pd.DataFrame(trial_rows)
    perf_df = summarize_performance(trials_df)
    atomic_write_csv(out_dir / OUTPUT_FILES["performance_trials_csv"], trials_df)
    atomic_write_csv(out_dir / OUTPUT_FILES["performance_summary_csv"], perf_df)

    # ------------------------------------------------------------------------------- figures
    plot_allocative_efficiency(mix_df, out_dir / "allocative_efficiency_by_mix.png")
    plot_distributions_and_losses(session_df, mix_df, out_dir / "surplus_and_loss_distributions.png")
    plot_simulation_throughput(perf_df, out_dir / "simulation_throughput.png")

    # ------------------------------------------------------------------------------- manifest
    config_resolved = config_file.resolve()
    try:
        config_manifest_path = config_resolved.relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        config_manifest_path = config_resolved.name
    try:
        config_arg_display = config_resolved.relative_to(study_dir.resolve()).as_posix()
    except ValueError:
        config_arg_display = config_resolved.name
    try:
        output_arg_display = out_dir.resolve().relative_to(study_dir.resolve()).as_posix()
    except ValueError:
        output_arg_display = out_dir.resolve().name
    command = (
        f"python -m {STUDY_DIR_NAME}.benchmark --config {config_arg_display} "
        f"--output {output_arg_display}"
    )
    git_commit = _git(repo_root, "rev-parse", "HEAD")
    git_status = _git(repo_root, "status", "--porcelain")
    manifest: dict[str, Any] = {
        "study": STUDY_DIR_NAME,
        "package": STUDY_PACKAGE,
        "package_version": __version__,
        "format_version": core_info()["format_version"],
        "command": command,
        "config_path": config_manifest_path,
        "config": _config_for_manifest(cfg),
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": git_commit,
        "git_dirty": bool(git_status) if git_status is not None else None,
        "environment": _environment_manifest(study_dir),
        "invariants": {
            "statistics_sessions": invariant_reports,
            "all_statistics_sessions_passed": True,
            "performance_workload": perf_invariants,
        },
        "parity": {
            "all_batch_fields_exact": all_batch_exact,
            "sessions_checked": sessions_checked,
            "detail_trace_sessions_checked": trace_sessions_checked,
            "detail_trace_all_exact": all_trace_exact,
            "fields_checked": len(DIGEST_FIELDS),
            "per_mix": parity_records,
            "performance_all_exact": True,
            "performance_sessions_checked": perf_replications,
            "performance_digest": perf_digest,
            "statistics_batch_digests": batch_digests,
        },
        "performance_protocol": {
            "scope": (
                "pre-generated matched sessions; timed region is one batch engine call including "
                "matching, per-session ledgers and summary/utility construction, excluding input "
                "generation, CSV/JSON/PNG I/O and parity checks"
            ),
            "python_input": "nested Python lists prepared outside the timed region",
            "rust_input": "contiguous NumPy arrays; classification/validation and NumPy output "
            "conversion included in the call; GIL released",
            "workload": {
                "sessions": perf_replications,
                "n_traders": perf_cfg["n_traders"],
                "steps_per_trader": perf_cfg["steps_per_trader"],
                "steps_per_session": steps_per_session,
                "total_steps": total_steps,
                "weights": perf_cfg["weights"],
                "seed_base": seed + int(perf_cfg["seed_offset"]),
            },
            "warmups": warmups,
            "repetitions": repetitions,
            "clock": "time.perf_counter",
            "metric": "median wall time; IQR = q3 - q1; speedup = median(python) / median(mode)",
        },
        "outputs": OUTPUT_FILES,
        "code_pin": _code_pin(study_dir, repo_root),
    }
    atomic_write_text(out_dir / OUTPUT_FILES["manifest_json"], json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    if progress:
        _print_summary(mix_df, perf_df)
        print(f"Outputs written to {out_dir}")
    return {
        "manifest": manifest,
        "session_summary": session_df,
        "mix_summary": mix_df,
        "performance_trials": trials_df,
        "performance_summary": perf_df,
        "output_dir": out_dir,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="path to a YAML benchmark configuration")
    parser.add_argument("--output", required=True, help="directory for CSV, PNG and manifest outputs")
    parser.add_argument("--quiet", action="store_true", help="suppress progress and summary printing")
    args = parser.parse_args(argv)
    run_benchmark(args.config, args.output, progress=not args.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
