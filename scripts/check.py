"""Local developer gate: Rust fmt/clippy/test + ruff + per-study pytest (stdlib runner)."""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def find_cargo() -> str:
    found = shutil.which("cargo")
    if found:
        return found
    home_cargo = Path.home() / ".cargo" / "bin" / ("cargo.exe" if sys.platform == "win32" else "cargo")
    if home_cargo.is_file():
        return str(home_cargo)
    raise SystemExit("cargo not found on PATH or ~/.cargo/bin")


def run(cmd: list[str], label: str) -> None:
    print(f"[check] {label}", flush=True)
    proc = subprocess.run(cmd, cwd=ROOT, check=False)
    if proc.returncode != 0:
        raise SystemExit(f"[check] FAILED ({proc.returncode}): {label}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=sys.executable, help="Python interpreter for pytest/ruff (default: current)")
    args = parser.parse_args()
    py = args.python

    cargo = find_cargo()
    crates = sorted(
        p for p in ROOT.rglob("Cargo.toml")
        if ".git" not in p.parts and "target" not in p.parts
    )
    for c in crates:
        rel = str(c.relative_to(ROOT))
        run([cargo, "fmt", "--manifest-path", rel, "--check"], f"cargo fmt {rel}")
        run([cargo, "clippy", "--manifest-path", rel, "--all-targets", "--locked", "--", "-D", "warnings"], f"cargo clippy {rel}")
        run([cargo, "test", "--manifest-path", rel, "--locked"], f"cargo test {rel}")

    run([py, "-m", "ruff", "check", "."], "ruff check .")

    projects = sorted(
        p for p in ROOT.rglob("pyproject.toml")
        if ".git" not in p.parts and "target" not in p.parts
        and "[project]" in p.read_text(encoding="utf-8")
    )
    for p in projects:
        rel_dir = str(p.parent.relative_to(ROOT))
        run([py, "-m", "pytest", "-q", rel_dir], f"pytest {rel_dir}")
    print("[check] all checks passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
