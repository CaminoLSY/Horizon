"""End-to-end smoke test: run the CLI with the synthetic config and inspect outputs."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

STUDY_ROOT = Path(__file__).resolve().parents[1]


def test_smoke_cli_produces_all_outputs(tmp_path):
    env = {**os.environ, "MPLBACKEND": "Agg"}
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cost_sensitive_bandit_fraud.cli",
            "--config",
            "configs/smoke.yaml",
            "--output",
            str(tmp_path),
            "--quiet",
        ],
        cwd=STUDY_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout

    for name in (
        "experiment_results.csv",
        "window_details.csv",
        "manifest.json",
        "cumulative_reward.png",
        "selection_distribution.png",
        "model_performance.png",
        "scenario_heatmap.png",
        "context_weights.png",
    ):
        assert (tmp_path / name).is_file(), name

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"] == "smoke.yaml"
    assert manifest["data_mode"] == "synthetic"
    assert manifest["seed"] == 42
    assert manifest["n_windows"] == 4
    for method in ("Linear TS", "Simple TS", "Random", "RoundRobin", "Oracle"):
        assert method in manifest["methods"]

    results = pd.read_csv(tmp_path / "experiment_results.csv")
    assert len(results) == 8
    assert {"method", "total_reward", "avg_reward", "LR_count", "LGB_count", "MLP_count"} <= set(results.columns)
