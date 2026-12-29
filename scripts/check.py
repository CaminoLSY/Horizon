#!/usr/bin/env python3
"""Portable local check runner (standard library only).

Runs the same checks as CI without requiring ``just`` or hard-coded paths:

1. ``ruff check .`` (via the current Python interpreter);
2. ``cargo fmt --check``, ``cargo clippy --all-targets -- -D warnings`` and ``cargo test`` in
   the limit order book study (``cargo`` is looked up on ``PATH`` and then in ``~/.cargo/bin``);
3. ``pytest -q <study>`` for every study listed in ``STUDIES``.

Usage::

    python scripts/check.py
    python scripts/check.py --skip-rust
    python scripts/check.py --rust-only
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LOB_STUDY = REPO_ROOT / "market_forecasting" / "limit_order_book_audit"
STUDIES = (
    "sequential_decisions/cost_sensitive_bandit_fraud",
    "market_forecasting/hull_tactical_market_prediction",
    "market_forecasting/limit_order_book_audit",
)


def find_cargo() -> str | None:
    """Return the cargo executable from PATH or the default rustup home bin directory."""
    found = shutil.which("cargo")
    if found:
        return found
    cargo_bin = Path.home() / ".cargo" / "bin"
    for name in ("cargo", "cargo.exe"):
        candidate = cargo_bin / name
        if candidate.is_file():
            return str(candidate)
    return None


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix() or "."
    except ValueError:
        return path.name


def run_step(label: str, command: list[str], cwd: Path = REPO_ROOT, env: dict[str, str] | None = None) -> bool:
    print(f"[check] {label}: {' '.join(command)} (cwd={_display_path(cwd)})", flush=True)
    result = subprocess.run(command, cwd=str(cwd), env=env, check=False)
    if result.returncode != 0:
        print(f"[check] FAILED {label} (exit {result.returncode})", flush=True)
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run lint, Rust checks and study test suites.")
    parser.add_argument("--skip-lint", action="store_true", help="skip ruff")
    parser.add_argument("--skip-rust", action="store_true", help="skip cargo fmt / clippy / test")
    parser.add_argument("--skip-tests", action="store_true", help="skip pytest for the studies")
    parser.add_argument("--rust-only", action="store_true", help="only run the Rust checks")
    args = parser.parse_args(argv)

    run_lint = not args.skip_lint and not args.rust_only
    run_tests = not args.skip_tests and not args.rust_only
    run_rust = not args.skip_rust

    failures: list[str] = []

    if run_lint:
        if not run_step("ruff", [sys.executable, "-m", "ruff", "check", "."]):
            failures.append("ruff")

    if run_rust:
        cargo = find_cargo()
        if cargo is None:
            print("[check] cargo not found on PATH or in ~/.cargo/bin", flush=True)
            failures.append("cargo (missing)")
        else:
            rust_env = os.environ.copy()
            rust_env["PATH"] = str(Path(cargo).parent) + os.pathsep + rust_env.get("PATH", "")
            steps = (
                ("cargo fmt", [cargo, "fmt", "--check"]),
                ("cargo clippy", [cargo, "clippy", "--all-targets", "--", "-D", "warnings"]),
                ("cargo test", [cargo, "test"]),
            )
            for label, command in steps:
                if not run_step(label, command, cwd=LOB_STUDY, env=rust_env):
                    failures.append(label)

    if run_tests:
        for study in STUDIES:
            study_dir = REPO_ROOT / study
            if not (study_dir / "pyproject.toml").is_file():
                print(f"[check] missing study directory {study}", flush=True)
                failures.append(f"pytest:{study}")
                continue
            if not run_step(f"pytest {study.split('/')[-1]}", [sys.executable, "-m", "pytest", "-q", study]):
                failures.append(f"pytest:{study}")

    if failures:
        print("[check] failed steps: " + ", ".join(failures), flush=True)
        return 1
    print("[check] all selected checks passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
