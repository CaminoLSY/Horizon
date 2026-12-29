"""Tiny end-to-end benchmark test: outputs, auditable CSV summaries, manifest and figures."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from agent_based_market_simulation.benchmark import OUTPUT_FILES, run_benchmark

STUDY_DIR = Path(__file__).resolve().parents[1]
LOCAL_PATH_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]")
FORBIDDEN_RE = re.compile(
    r"(?:\b(?:CHR|ALM|CRE|FUG)-\d{3}\b|\bPaper[ _]?0\d\b|knowledge\.md|SEEDS\.md|registry\.yaml|meta\.yaml)"
)


def tiny_config() -> dict:
    return {
        "study": "agent_based_market_simulation",
        "seed": 77,
        "mix_seed_stride": 1009,
        "market": {
            "n_traders": 8,
            "steps_per_trader": 2,
            "v_min": 100,
            "v_max": 200,
            "c_min": 50,
            "c_max": 150,
            "price_floor": 0,
            "price_cap": 300,
            "value_margin": 6,
            "reference_price": 125,
            "reference_half_width": 12,
        },
        "mixes": [
            {"name": "all_zi_c", "weights": {"zi_c": 1.0}},
            {"name": "all_zi_u", "weights": {"zi_u": 1.0}},
        ],
        "statistics": {
            "replications": 9,
            "parity_replications": 7,
            "trace_sessions_per_mix": 2,
            "threads": 2,
        },
        "performance": {
            "n_traders": 8,
            "steps_per_trader": 2,
            "weights": {"zi_c": 0.5, "zi_u": 0.25, "smart_value": 0.25},
            "replications": 12,
            "warmups": 1,
            "repetitions": 2,
            "threads": [1, 2],
            "seed_offset": 5000,
        },
    }


def test_end_to_end_tiny_benchmark_auditable_outputs(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(STUDY_DIR)
    config_path = tmp_path / "tiny.yaml"
    config_path.write_text(yaml.safe_dump(tiny_config(), sort_keys=False), encoding="utf-8")
    out_dir = tmp_path / "out"
    result = run_benchmark(config_path, out_dir, progress=False)

    expected_files = {
        OUTPUT_FILES["session_summary_csv"],
        OUTPUT_FILES["mix_summary_csv"],
        OUTPUT_FILES["performance_summary_csv"],
        OUTPUT_FILES["performance_trials_csv"],
        OUTPUT_FILES["manifest_json"],
        *OUTPUT_FILES["figures"],
    }
    present = {path.name for path in out_dir.iterdir()}
    assert expected_files <= present
    assert not [path for path in out_dir.iterdir() if path.name.endswith(".tmp")]

    # Session-level CSV exposes 9 sessions x 2 mixes = 18 auditable rows.
    session_df = pd.read_csv(out_dir / "session_summary.csv")
    mix_df = pd.read_csv(out_dir / "mix_summary.csv")
    assert len(session_df) == 18
    assert session_df["mix"].value_counts().to_dict() == {"all_zi_c": 9, "all_zi_u": 9}
    assert len(mix_df) == 2
    assert session_df["rep_seed_id"].is_unique
    assert (session_df["max_surplus_exact"] == session_df["max_surplus"]).all()
    assert (session_df["realized_surplus"] <= session_df["max_surplus"]).all()
    assert (session_df["cash_residual"] == 0).all()
    assert (
        session_df["submitted_orders"]
        == 2 * session_df["trades"] + session_df["cancelled_orders"] + session_df["resting_orders"]
    ).all()
    assert np.allclose(
        session_df["allocative_efficiency"],
        session_df["realized_surplus"] / session_df["max_surplus"],
        atol=1e-9,
    )
    assert np.allclose(session_df["frac_negative_utility"], session_df["negative_utility_count"] / 8.0, atol=1e-9)

    # Every mix_summary cell must be re-derivable from session_summary.csv.
    for _, row in mix_df.iterrows():
        subset = session_df[session_df["mix"] == row["mix"]]
        assert int(row["n_sessions"]) == len(subset)
        for source, target in (
            ("allocative_efficiency", "allocative_efficiency"),
            ("realized_surplus", "realized_surplus"),
            ("trades", "trades"),
            ("mean_spread", "mean_spread"),
            ("frac_negative_utility", "frac_negative_utility"),
        ):
            mean = subset[source].mean()
            se = subset[source].std(ddof=1) / np.sqrt(len(subset))
            assert np.isclose(row[f"mean_{target}"], mean, atol=1e-7)
            assert np.isclose(row[f"se_{target}"], se, atol=1e-7)
            assert np.isclose(row[f"ci95_{target}"], 1.96 * se, atol=1e-7)
        assert bool(row["all_surplus_within_bound"])

    # Performance outputs: Python reference + Rust at 1 and 2 threads, two trials each.
    perf_df = pd.read_csv(out_dir / "performance_summary.csv")
    trials_df = pd.read_csv(out_dir / "performance_trials.csv")
    assert len(perf_df) == 3
    assert len(trials_df) == 6
    assert set(zip(perf_df["engine"], perf_df["threads"])) == {
        ("python_reference", 0),
        ("rust", 1),
        ("rust", 2),
    }
    assert (perf_df["median_sec"] > 0).all()
    assert (perf_df["total_steps"] == 12 * 8 * 2).all()
    assert np.isclose(perf_df.loc[perf_df["engine"] == "python_reference", "speedup_vs_python"].iloc[0], 1.0)
    assert (perf_df["speedup_vs_python"] > 0).all()
    assert np.allclose(perf_df["sessions_per_sec"] * perf_df["median_sec"], 12.0, rtol=1e-9)

    # Figures are non-empty PNGs.
    for figure in OUTPUT_FILES["figures"]:
        data = (out_dir / figure).read_bytes()
        assert len(data) > 5_000
        assert data[:8] == b"\x89PNG\r\n\x1a\n"

    # Manifest: relative paths only, parity and invariants recorded, hashes present.
    manifest_text = (out_dir / "manifest.json").read_text(encoding="utf-8")
    assert not manifest_text.startswith("\ufeff")
    assert LOCAL_PATH_RE.search(manifest_text) is None
    assert FORBIDDEN_RE.search(manifest_text) is None
    manifest = json.loads(manifest_text)
    assert manifest["study"] == "agent_based_market_simulation"
    assert manifest["seed"] == 77
    assert manifest["config_path"] == "tiny.yaml"
    assert manifest["config"]["statistics"]["replications"] == 9
    assert manifest["parity"]["all_batch_fields_exact"] is True
    assert manifest["parity"]["detail_trace_all_exact"] is True
    assert manifest["parity"]["sessions_checked"] == 14
    assert manifest["parity"]["detail_trace_sessions_checked"] == 4
    assert manifest["parity"]["performance_all_exact"] is True
    assert manifest["parity"]["performance_sessions_checked"] == 12
    assert manifest["invariants"]["all_statistics_sessions_passed"] is True
    assert manifest["outputs"] == OUTPUT_FILES
    assert len(manifest["code_pin"]) >= 12
    for rel, digest in manifest["code_pin"].items():
        assert not LOCAL_PATH_RE.search(rel)
        assert rel.startswith("market_mechanisms/agent_based_market_simulation/")
        assert len(digest) == 64
        assert (STUDY_DIR.parents[1] / rel).is_file()
    assert result["mix_summary"]["mix"].tolist() == ["all_zi_c", "all_zi_u"]
    assert result["manifest"]["parity"]["all_batch_fields_exact"] is True


def test_smoke_config_parses_with_required_protocol_fields() -> None:
    full = yaml.safe_load((STUDY_DIR / "configs" / "full.yaml").read_text(encoding="utf-8"))
    smoke = yaml.safe_load((STUDY_DIR / "configs" / "smoke.yaml").read_text(encoding="utf-8"))
    assert [m["name"] for m in full["mixes"]] == ["all_zi_c", "zi_c_value", "all_value", "all_zi_u", "zi_u_value"]
    assert full["statistics"]["replications"] == 1000
    assert full["market"]["n_traders"] == 40
    assert full["performance"]["threads"] == [1, 4, 8, 16]
    assert full["performance"]["replications"] == 500
    assert smoke["statistics"]["replications"] == 50
    assert smoke["statistics"]["parity_replications"] == 50
    assert smoke["market"]["n_traders"] == 20
    assert smoke["performance"]["replications"] < full["performance"]["replications"]
