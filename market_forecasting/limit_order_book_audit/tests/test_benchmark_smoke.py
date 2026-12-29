"""End-to-end smoke test of the benchmark CLI, outputs and manifest."""

from __future__ import annotations

import json
import re

import pandas as pd
import pytest
import yaml
from limit_order_book_audit import benchmark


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
        "src/limit_order_book_audit/benchmark.py",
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
        "n_events": [1500],
        "warmups": 0,
        "repetitions": 1,
        "start_price_ticks": 1000000,
        "max_recent_pool": 500,
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    output_dir = tmp_path / "out"
    exit_code = benchmark.main(["--config", str(config_path), "--output", str(output_dir)])
    assert exit_code == 0

    summary = pd.read_csv(output_dir / "lob_benchmark_summary.csv")
    trials = pd.read_csv(output_dir / "lob_benchmark_trials.csv")
    assert list(summary["mode"]) == ["python_reference", "rust_nohash", "rust_hashchain"]
    assert len(trials) == 3
    assert set(trials["mode"]) == {"python_reference", "rust_nohash", "rust_hashchain"}
    for column in (
        "median_sec",
        "q25_sec",
        "q75_sec",
        "iqr_sec",
        "events_per_sec",
        "fills_per_sec",
        "latency_us_per_event",
        "speedup_vs_python",
        "hash_overhead_pct",
    ):
        assert column in summary.columns
    assert (summary["median_sec"] > 0).all()
    assert (summary["q25_sec"] <= summary["median_sec"]).all()
    assert (summary["q75_sec"] >= summary["median_sec"]).all()
    assert (summary["iqr_sec"] >= 0).all()
    assert summary.loc[summary["mode"] == "python_reference", "speedup_vs_python"].iloc[0] == pytest.approx(1.0)
    assert summary["final_chain_hex"].nunique() == 1
    assert len(summary["final_chain_hex"].iloc[0]) == 64
    assert int(summary["trade_count"].iloc[0]) > 0
    assert int(trials["trade_count"].iloc[0]) == int(summary["trade_count"].iloc[0])

    for figure in ("lob_throughput.png", "lob_overhead_and_latency.png"):
        data = (output_dir / figure).read_bytes()
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        assert len(data) > 5000

    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["study"] == "limit_order_book_audit"
    assert manifest["seed"] == 5
    assert manifest["config"]["n_events"] == [1500]
    assert manifest["parity"]["final_chain_hex_matches_reference"] is True
    assert manifest["parity"]["trace_final_chain_hex"]["1500"] == summary["final_chain_hex"].iloc[0]
    assert manifest["platform"]["python_version"]
    assert manifest["platform"]["cpu_model"]
    assert manifest["platform"]["cpu_count"]
    assert manifest["timing"]["collect"] is False
    assert manifest["timing"]["fresh_engine_per_repetition"] is True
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
        "lob_throughput.png",
        "manifest.json",
    ]
