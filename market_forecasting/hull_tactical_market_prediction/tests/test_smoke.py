"""End-to-end smoke test for the Hull Tactical study CLI."""
import json
import os
import subprocess
import sys
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parents[1]


def test_smoke_cli_produces_all_outputs(tmp_path):
    env = {**os.environ, "MPLBACKEND": "Agg"}
    proc = subprocess.run(
        [
            sys.executable, "-m", "hull_tactical_market_prediction.cli",
            "--config", "configs/smoke.yaml",
            "--output", str(tmp_path),
            "--quiet",
        ],
        cwd=STUDY_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    for name in ("cv_results.csv", "feature_importance.csv", "summary.json", "manifest.json",
                 "cv_spearman.png", "feature_importance.png"):
        assert (tmp_path / name).is_file(), name
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert summary["study"] == "hull_tactical_market_prediction"
    assert summary["n_folds"] == 3
    assert summary["data_mode"] == "synthetic"
    assert summary["n_rows"] == 160
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["config"] == "smoke.yaml"
