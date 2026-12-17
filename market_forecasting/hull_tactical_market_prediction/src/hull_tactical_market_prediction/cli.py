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


NAVY = "#1B365D"
TEAL = "#2A7B6F"
TERRA = "#C85A32"
INK = "#0F172A"
MUTED = "#64748B"
SPINE = "#475569"
GRID = "#E2E8F0"


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.85,
        "xtick.color": SPINE,
        "ytick.color": SPINE,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    })


def _style_axis(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


def _save_figures(folds: pd.DataFrame, importance: pd.DataFrame, summary: dict, out_dir: Path) -> None:
    _apply_style()
    mean_score = float(summary["cv_spearman_mean"])
    n_folds = len(folds)

    fig, ax = plt.subplots(figsize=(7.4, 3.9), facecolor="#FFFFFF")
    _style_axis(ax, grid_axis="y")
    fold_x = np.arange(n_folds)
    vals = folds["spearman"].to_numpy(dtype=float)
    bar_colors = [NAVY if v >= mean_score else "#4F6D9A" for v in vals]
    ax.bar(fold_x, vals, width=0.52, color=bar_colors, alpha=0.92, zorder=3)
    ax.axhline(mean_score, color=TERRA, linestyle="--", linewidth=1.25, zorder=4)
    ymax = max(float(vals.max()) if len(vals) else 0.05, mean_score, 0.01)
    ymin = min(0.0, float(vals.min()) * 1.15 if len(vals) else 0.0)
    for xi, val in zip(fold_x, vals):
        offset = 0.025 * (ymax - ymin)
        va = "bottom" if val >= 0 else "top"
        y_txt = val + offset if val >= 0 else val - offset
        ax.text(xi, y_txt, f"{val:.4f}", ha="center", va=va, fontsize=8.8, color=INK, fontweight="bold")
    label_x = 2.0 if n_folds >= 3 else max(0.0, n_folds - 0.45)
    ax.text(
        label_x, mean_score + 0.04 * (ymax - ymin),
        f"mean = {mean_score:.3f}", ha="center" if n_folds >= 3 else "right",
        fontsize=8.8, color=TERRA, fontweight="bold",
    )
    ax.set_xticks(fold_x)
    ax.set_xticklabels([f"Fold {int(f)}" for f in folds["fold"]], fontsize=9.5)
    ax.set_ylim(ymin, ymax * 1.18 if ymax > 0 else 0.1)
    ax.set_ylabel("Out-of-fold Spearman correlation", fontsize=9.5, labelpad=6)
    ax.set_title("Purged expanding-window CV: out-of-fold Spearman", loc="left", fontsize=11, fontweight="bold", pad=20)
    ax.text(
        0.0, 1.02,
        f"{n_folds} folds · {int(summary['embargo'])}-row embargo · {int(summary['n_rows']):,} rows · {int(summary['n_features'])} features ({summary['data_mode']})",
        transform=ax.transAxes, ha="left", fontsize=8.8, color=MUTED,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "cv_spearman.png", dpi=240, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.14)
    plt.close(fig)

    top = importance.head(15).iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.8, 4.6), facecolor="#FFFFFF")
    _style_axis(ax, grid_axis="x")
    y_pos = np.arange(len(top))
    max_gain = max(float(top["gain"].max()) if not top.empty else 0.1, 1e-6)
    feat_colors = [NAVY if i == len(top) - 1 else TEAL for i in range(len(top))]
    ax.barh(y_pos, top["gain"], height=0.62, color=feat_colors, alpha=0.90, zorder=3)
    for yi, g in zip(y_pos, top["gain"]):
        ax.text(float(g) + max_gain * 0.015, yi, f"{g:.3f}", va="center", ha="left", fontsize=8.2, color=INK)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top["feature"], fontsize=8.8)
    ax.set_xlim(0.0, max_gain * 1.16)
    ax.set_xlabel("Normalized LightGBM split gain", fontsize=9.5, labelpad=6)
    ax.set_title("Top 15 features by split gain (final fit)", loc="left", fontsize=11, fontweight="bold", pad=10)
    fig.tight_layout()
    fig.savefig(out_dir / "feature_importance.png", dpi=240, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.14)
    plt.close(fig)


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
        _save_figures(folds, importance, summary, out_dir)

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
