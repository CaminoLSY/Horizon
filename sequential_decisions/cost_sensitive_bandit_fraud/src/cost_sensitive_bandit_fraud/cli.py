"""Command-line entry point for the fraud model-selection study."""

from __future__ import annotations

import argparse
import json
import sys

from .config import load_config
from .experiment import run_pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a YAML config (smoke.yaml or full.yaml)")
    parser.add_argument("--output", default=None, help="Directory for tables, figures, and manifest")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    result = run_pipeline(
        config,
        output_dir=args.output,
        config_path=args.config,
        verbose=not args.quiet,
    )
    summary = {
        name: round(float(values["avg_reward"]), 4) for name, values in result["summary"].items() if name != "oracle"
    }
    print(json.dumps({"output_dir": str(result["out_dir"]), "avg_reward": summary}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
