"""End-to-end smoke test of the benchmark CLI, outputs and manifest."""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd
import pytest
import yaml
from limit_order_book_audit import benchmark
from limit_order_book_audit.benchmark import MODES


def _repo_root():
    return benchmark.find_repo_root()


def test_load_config_rejects_invalid_configs(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("seed: 1\nn_events: []\nwarmups: 0\nrepetitions: 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing config keys"):
        benchmark.load_config(bad)
    bad.write_text(
        "seed: 1\nn_events: [10]\nwarmups: -1\nrepetitions: 1\nstart_price_ticks: 1000\nmax_recent_pool: 10\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="warmups"):
        benchmark.load_config(bad)
    bad.write_text(
        "seed: 1\nn_events: [10]\nwarmups: 0\nrepetitions: 0\nstart_price_ticks: 1000\nmax_recent_pool: 10\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="repetitions"):
        benchmark.load_config(bad)
    bad.write_text(
        "seed: 1\nn_events: [0]\nwarmups: 0\nrepetitions: 1\nstart_price_ticks: 1000\nmax_recent_pool: 10\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="n_events"):
        benchmark.load_config(bad)
    base = "seed: 1\nprofiles: [baseline]\nn_events: [10]\nwarmups: 0\nrepetitions: 1\nstart_price_ticks: 1000\nmax_recent_pool: 10\n"
    bad.write_text(base.replace("[baseline]", "[missing_profile]"), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown profile"):
        benchmark.load_config(bad)
    bad.write_text(base + "latency_events: -1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="latency_events"):
        benchmark.load_config(bad)
    bad.write_text(base + "latency_events: 100\nlatency_chunk_events: 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="latency_chunk_events"):
        benchmark.load_config(bad)
    bad.write_text(base + "latency_events: 100\nlatency_passes: 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="latency_passes"):
        benchmark.load_config(bad)
    bad.write_text(base + "n_events_by_profile:\n  cancel_stress: [5]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown profile"):
        benchmark.load_config(bad)


def test_committed_configs_enable_both_profiles_and_matched_grid():
    repo_root = _repo_root()
    if repo_root is None:
        pytest.skip("repository checkout not available")
    study_dir = benchmark._resolve_study_dir(repo_root)
    smoke = benchmark.load_config(study_dir / "configs" / "smoke.yaml")
    full = benchmark.load_config(study_dir / "configs" / "full.yaml")
    for cfg in (smoke, full):
        assert cfg["profiles"] == ["baseline", "cancel_stress"]
        assert cfg["latency_events"] > 0
        assert cfg["latency_events"] % cfg["latency_chunk_events"] == 0
        assert set(cfg["n_events_by_profile"]) == {"baseline", "cancel_stress"}
    assert full["n_events"] == [100000, 1000000]
    assert full["latency_events"] == 300000
    assert full["latency_chunk_events"] == 2000
    assert full["latency_passes"] == 2
    assert smoke["latency_events"] == 20000
    assert smoke["latency_chunk_events"] == 2000


def test_code_pin_covers_sources_and_configs():
    repo_root = _repo_root()
    if repo_root is None:
        pytest.skip("repository checkout not available")
    study_dir = benchmark._resolve_study_dir(repo_root)
    pin = benchmark.build_code_pin(study_dir, repo_root)
    expected_suffixes = (
        "src/lib.rs",
        "src/book.rs",
        "src/hash_chain.rs",
        "Cargo.toml",
        "Cargo.lock",
        "src/limit_order_book_audit/reference.py",
        "src/limit_order_book_audit/synthetic.py",
        "src/limit_order_book_audit/benchmark.py",
        "configs/smoke.yaml",
        "configs/full.yaml",
    )
    keys = list(pin)
    for suffix in expected_suffixes:
        assert any(key.endswith(suffix) for key in keys), f"code_pin missing {suffix}"
    for key, digest in pin.items():
        assert not key.startswith("/") and ":" not in key and "\\" not in key
        assert key.startswith("market_forecasting/limit_order_book_audit/")
        assert re.fullmatch(r"[0-9a-f]{64}", digest)


def test_benchmark_cli_end_to_end_with_tiny_config(tmp_path):
    repo_root = _repo_root()
    if repo_root is None:
        pytest.skip("repository checkout not available")
    config_path = tmp_path / "tiny.yaml"
    config = {
        "seed": 5,
        "profiles": ["baseline", "cancel_stress"],
        "n_events": [1500],
        "warmups": 0,
        "repetitions": 1,
        "start_price_ticks": 1000000,
        "max_recent_pool": 500,
        "latency_events": 4000,
        "latency_chunk_events": 2000,
        "latency_passes": 2,
        "latency_warmups": 0,
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output_dir = tmp_path / "out"
    exit_code = benchmark.main(["--config", str(config_path), "--output", str(output_dir)])
    assert exit_code == 0

    summary = pd.read_csv(output_dir / "lob_benchmark_summary.csv")
    trials = pd.read_csv(output_dir / "lob_benchmark_trials.csv")
    latency_summary = pd.read_csv(output_dir / "lob_tail_latency_summary.csv")
    latency_trials = pd.read_csv(output_dir / "lob_tail_latency_trials.csv")
    profiles = ["baseline", "cancel_stress"]

    assert list(summary["profile"]) == [profile for profile in profiles for _ in MODES]
    assert list(summary["mode"]) == list(MODES) * len(profiles)
    assert len(trials) == len(profiles) * len(MODES)
    assert set(trials["mode"]) == set(MODES)
    assert set(trials["profile"]) == set(profiles)
    assert set(summary["engine"]) == {"python", "rust"}
    for mode in MODES:
        mode_rows = summary[summary["mode"] == mode]
        assert set(mode_rows["engine"]) == {benchmark.MODE_ENGINE[mode]}
        hash_values = {str(value).lower() for value in mode_rows["hash_chain"]}
        assert hash_values == {str(benchmark.MODE_HASH_CHAIN[mode]).lower()}
    for column in (
        "median_sec",
        "q25_sec",
        "q75_sec",
        "iqr_sec",
        "events_per_sec",
        "fills_per_sec",
        "latency_us_per_event",
        "matched_speedup_vs_python",
        "speedup_matching_only",
        "speedup_with_hash_chain",
        "hash_overhead_pct",
        "hash_delta_us_per_event",
    ):
        assert column in summary.columns
    assert (summary["median_sec"] > 0).all()
    assert (summary["q25_sec"] <= summary["median_sec"]).all()
    assert (summary["q75_sec"] >= summary["median_sec"]).all()
    assert (summary["iqr_sec"] >= 0).all()
    assert "speedup_vs_python" not in summary.columns

    for profile in profiles:
        block = summary[summary["profile"] == profile].set_index("mode")
        medians = {mode: float(block.loc[mode, "median_sec"]) for mode in MODES}
        expected = benchmark.compute_matched_speedups(medians)
        assert block.loc["python_nohash", "matched_speedup_vs_python"] == pytest.approx(1.0)
        assert block.loc["python_hashchain", "matched_speedup_vs_python"] == pytest.approx(1.0)
        assert block.loc["rust_nohash", "matched_speedup_vs_python"] == pytest.approx(
            expected["speedup_matching_only"]
        )
        assert block.loc["rust_hashchain", "matched_speedup_vs_python"] == pytest.approx(
            expected["speedup_with_hash_chain"]
        )
        assert block.loc["rust_nohash", "speedup_matching_only"] == pytest.approx(
            medians["python_nohash"] / medians["rust_nohash"]
        )
        assert block.loc["rust_hashchain", "speedup_with_hash_chain"] == pytest.approx(
            medians["python_hashchain"] / medians["rust_hashchain"]
        )
        for mode in ("python_nohash", "python_hashchain", "rust_hashchain"):
            assert pd.isna(block.loc[mode, "speedup_matching_only"])
        for mode in ("python_nohash", "python_hashchain", "rust_nohash"):
            assert pd.isna(block.loc[mode, "speedup_with_hash_chain"])
        for mode in ("python_nohash", "python_hashchain"):
            assert block.loc[mode, "hash_overhead_pct"] == pytest.approx(expected["python_hash_overhead_pct"])
        for mode in ("rust_nohash", "rust_hashchain"):
            assert block.loc[mode, "hash_overhead_pct"] == pytest.approx(expected["rust_hash_overhead_pct"])
        chain_hex = {
            mode: ("" if pd.isna(block.loc[mode, "final_chain_hex"]) else str(block.loc[mode, "final_chain_hex"]))
            for mode in MODES
        }
        assert chain_hex["python_nohash"] == "" and chain_hex["rust_nohash"] == ""
        assert len(chain_hex["python_hashchain"]) == 64
        assert chain_hex["rust_hashchain"] == chain_hex["python_hashchain"]
        profile_trials = trials[trials["profile"] == profile]
        assert len(profile_trials) == len(MODES)
        nohash_trials = profile_trials[profile_trials["mode"].isin(["python_nohash", "rust_nohash"])]
        assert nohash_trials["final_chain_hex"].isna().all()
        assert (profile_trials["trade_count"].astype(int) == int(block.loc["rust_nohash", "trade_count"])).all()
        assert int(block.loc["rust_hashchain", "trade_count"]) > 0
    assert int(summary["trade_count"].min()) > 0
    assert summary["final_chain_hex"].dropna().nunique() == len(profiles)

    # Micro-batch tail latency outputs: 4000 events in 2000-event slices, 2 passes per mode.
    assert len(latency_summary) == len(profiles) * len(MODES)
    for column in ("p50_us_per_event", "p95_us_per_event", "p99_us_per_event", "slice_size", "n_slices"):
        assert column in latency_summary.columns
    assert (latency_summary["slice_size"] == 2000).all()
    assert (latency_summary["n_slices"] == 4).all()
    assert (latency_summary["p50_us_per_event"] <= latency_summary["p95_us_per_event"]).all()
    assert (latency_summary["p95_us_per_event"] <= latency_summary["p99_us_per_event"]).all()
    assert (latency_summary["p50_us_per_event"] > 0).all()
    assert np.allclose(
        latency_summary["p50_us_per_event"],
        latency_summary["p50_slice_ms"] * 1e3 / latency_summary["slice_size"],
    )
    assert len(latency_trials) == len(profiles) * len(MODES) * 2 * 2
    assert set(latency_trials["profile"]) == set(profiles)
    assert set(latency_trials["mode"]) == set(MODES)
    assert (latency_trials["slice_size"] == 2000).all()
    assert np.allclose(
        latency_trials["us_per_event"], latency_trials["slice_sec"] / latency_trials["slice_size"] * 1e6
    )
    for profile in profiles:
        for mode in MODES:
            raw = latency_trials[(latency_trials["profile"] == profile) & (latency_trials["mode"] == mode)]
            assert list(raw["pass_index"]) == [0, 0, 1, 1]
            assert list(raw["slice_index"]) == [0, 1, 0, 1]
            expected_latency = benchmark.summarize_latency(raw["slice_sec"].tolist(), 2000)
            row = latency_summary[
                (latency_summary["profile"] == profile) & (latency_summary["mode"] == mode)
            ].iloc[0]
            for key in ("p50_us_per_event", "p95_us_per_event", "p99_us_per_event", "max_slice_ms"):
                assert float(row[key]) == pytest.approx(expected_latency[key])

    for figure in ("lob_throughput.png", "lob_overhead_and_latency.png", "lob_tail_latency.png"):
        data = (output_dir / figure).read_bytes()
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(data) > 5000

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["study"] == "limit_order_book_audit"
    assert manifest["seed"] == 5
    assert manifest["config"]["n_events"] == [1500]
    assert manifest["config"]["profiles"] == profiles
    assert manifest["parity"]["final_chain_hex_matches_reference"] is True
    assert manifest["parity"]["matching_fields_match_all_modes"] is True
    for profile in profiles:
        summary_hex = summary[
            (summary["profile"] == profile) & (summary["mode"] == "rust_hashchain")
        ].iloc[0]["final_chain_hex"]
        key = f"{profile}:n=1500"
        assert manifest["parity"]["trace_final_chain_hex"][key] == summary_hex
        latency_key = f"{profile}:latency_n=4000"
        latency_hex = manifest["parity"]["latency_trace_final_chain_hex"][latency_key]
        assert re.fullmatch(r"[0-9a-f]{64}", latency_hex)
        assert latency_hex != summary_hex  # 4000-event latency trace extends the 1500-event trace
        assert manifest["parity"]["trace_summaries"][key]["trade_count"] == int(
            summary[(summary["profile"] == profile) & (summary["mode"] == "rust_hashchain")].iloc[0][
                "trade_count"
            ]
        )
    assert manifest["platform"]["python_version"]
    assert manifest["platform"]["cpu_model"]
    assert manifest["platform"]["cpu_count"]
    assert manifest["timing"]["collect"] is False
    assert manifest["timing"]["fresh_engine_per_repetition"] is True
    assert manifest["timing"]["modes"] == list(MODES)
    assert manifest["timing"]["latency"]["timed_slices_per_mode_per_profile"] == 4
    assert "matched_conditions" in manifest["timing"]
    assert manifest["rust"]["crates"].get("sha2") and manifest["rust"]["crates"].get("pyo3")
    assert manifest["rust"]["crates"].get("numpy")
    assert manifest["timestamp_utc"].endswith("Z")
    assert manifest["code_pin"], "manifest must include code_pin hashes"
    serialized = json.dumps(manifest)
    assert not re.search(r"[A-Za-z]:[\\/]", serialized), "manifest must not contain local absolute paths"
    assert "/Users/" not in serialized and "/home/" not in serialized
    # No stray temporary files next to the outputs.
    leftovers = [path.name for path in output_dir.iterdir() if path.name.startswith(".") or path.suffix == ".tmp"]
    assert leftovers == []
    assert sorted(path.name for path in output_dir.iterdir()) == [
        "lob_benchmark_summary.csv",
        "lob_benchmark_trials.csv",
        "lob_overhead_and_latency.png",
        "lob_tail_latency.png",
        "lob_tail_latency_summary.csv",
        "lob_tail_latency_trials.csv",
        "lob_throughput.png",
        "manifest.json",
    ]
