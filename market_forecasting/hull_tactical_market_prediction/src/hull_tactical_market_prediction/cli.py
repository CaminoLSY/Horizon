"""Command-line entry point for the Hull Tactical market-prediction study."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import load_config
from .features import create_features, feature_columns
from .model import evaluate_purged_cv
from .synthetic import make_synthetic_market


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def run(config: dict, output_dir: str | None = None, data_path: str | None = None,
        config_path: str | None = None, verbose: bool = True) -> dict:
    out_dir = Path(output_dir or config["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    if config["data_mode"] == "synthetic":
        raw = make_synthetic_market(**config["synthetic"])
        source_note = "synthetic"
    else:
        path = Path(data_path or config["data_path"])
        if not path.exists():
            raise FileNotFoundError(
                f"Data file not found: {path}. Download the competition train.csv or use configs/smoke.yaml."
            )
        raw = pd.read_csv(path)
        source_note = "csv"
    if "date_id" in raw.columns and config.get("min_date_id", 0):
        raw = raw[raw["date_id"] >= int(config["min_date_id"])].reset_index(drop=True)
    if verbose:
        print(f"Loaded rows: {len(raw)} ({source_note})")

    frame = create_features(raw, config["features"])
    target = config["target"]
    frame = frame.dropna(subset=[target]).reset_index(drop=True)
    features = feature_columns(frame, target, list(config["drop_columns"]))
    if verbose:
        print(f"Feature rows: {len(frame)}, features: {len(features)}")

    folds, final_model = evaluate_purged_cv(
        frame, features, target, config["cv"], config["model"], int(config["seed"])
    )
    folds.to_csv(out_dir / "cv_results.csv", index=False)
    importance = pd.DataFrame({
        "feature": features,
        "gain": final_model.booster_.feature_importance(importance_type="gain"),
    }).sort_values("gain", ascending=False)
    importance.head(40).to_csv(out_dir / "feature_importance.csv", index=False)

    mean_score = float(folds["spearman"].mean())
    std_score = float(folds["spearman"].std(ddof=0))
    summary = {
        "study": "hull_tactical_market_prediction",
        "config": Path(config_path).name if config_path else "default",
        "data_mode": source_note,
        "n_rows": int(len(frame)),
        "n_features": int(len(features)),
        "n_folds": int(len(folds)),
        "cv_spearman_mean": mean_score,
        "cv_spearman_std": std_score,
        "embargo": int(config["cv"]["embargo"]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if config.get("save_figures", True):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(folds["fold"].astype(str), folds["spearman"], color="#4c72b0")
        ax.axhline(mean_score, color="#333333", linestyle="--", linewidth=1, label=f"mean={mean_score:.3f}")
        ax.set_xlabel("Purged CV fold")
        ax.set_ylabel("Spearman correlation")
        ax.set_title("Purged time-series CV: out-of-fold Spearman")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "cv_spearman.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

        top = importance.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(top["feature"], top["gain"], color="#55a868")
        ax.set_xlabel("LightGBM gain")
        ax.set_title("Top feature importances (final fit)")
        fig.tight_layout()
        fig.savefig(out_dir / "feature_importance.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    manifest = {
        "study": "hull_tactical_market_prediction",
        "config": Path(config_path).name if config_path else "default",
        "command": f"python -m hull_tactical_market_prediction.cli --config {config_path or '<default>'}",
        "date_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": _git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": {"numpy": np.__version__, "pandas": pd.__version__},
        "seed": int(config["seed"]),
        "data_mode": source_note,
        "summary": summary,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if verbose:
        print(json.dumps(summary, indent=2))
        print(f"Saved outputs to: {out_dir}")
    return {"summary": summary, "folds": folds, "importance": importance, "out_dir": out_dir}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--data", default=None, help="Optional path overriding experiment.data_path")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    run(config, output_dir=args.output, data_path=args.data, config_path=args.config, verbose=not args.quiet)
    return 0


if __name__ == "__main__":
    sys.exit(main())
