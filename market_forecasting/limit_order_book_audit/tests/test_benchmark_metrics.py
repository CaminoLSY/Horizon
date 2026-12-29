"""Unit tests for matched-condition speedups, latency summaries and config parsing."""

from __future__ import annotations

import pytest
from limit_order_book_audit import benchmark


def test_load_config_defaults_to_baseline_profile_without_latency(tmp_path):
    path = tmp_path / "default.yaml"
    path.write_text(
        "seed: 1\nn_events: [100, 200]\nwarmups: 0\nrepetitions: 2\n"
        "start_price_ticks: 1000\nmax_recent_pool: 10\n",
        encoding="utf-8",
    )
    cfg = benchmark.load_config(path)
    assert cfg["profiles"] == ["baseline"]
    assert cfg["n_events"] == [100, 200]
    assert cfg["n_events_by_profile"] == {"baseline": [100, 200]}
    assert cfg["latency_events"] == 0
    assert cfg["latency_chunk_events"] == 2000
    assert cfg["latency_passes"] == 1
    assert cfg["latency_warmups"] == 1
    assert benchmark.configured_cells(cfg) == [("baseline", 100), ("baseline", 200)]


def test_per_profile_n_events_override_preserves_cell_order(tmp_path):
    path = tmp_path / "override.yaml"
    path.write_text(
        "seed: 1\nprofiles: [baseline, cancel_stress]\nn_events: [100, 200]\n"
        "n_events_by_profile:\n  cancel_stress: [50]\n"
        "warmups: 0\nrepetitions: 1\nstart_price_ticks: 1000\nmax_recent_pool: 10\n"
        "latency_events: 20\nlatency_chunk_events: 10\nlatency_passes: 2\n",
        encoding="utf-8",
    )
    cfg = benchmark.load_config(path)
    assert cfg["n_events_by_profile"] == {"baseline": [100, 200], "cancel_stress": [50]}
    assert benchmark.configured_cells(cfg) == [("baseline", 100), ("baseline", 200), ("cancel_stress", 50)]
    assert cfg["latency_passes"] == 2


def test_matched_speedups_only_compare_same_hash_chain_condition():
    # Crafted medians: any cross-condition pairing yields a visibly different ratio.
    medians = {
        "python_nohash": 2.0,
        "python_hashchain": 8.0,
        "rust_nohash": 0.5,
        "rust_hashchain": 1.0,
    }
    metrics = benchmark.compute_matched_speedups(medians)
    n_events = 1000
    throughput = {mode: n_events / seconds for mode, seconds in medians.items()}
    assert metrics["speedup_matching_only"] == pytest.approx(2.0 / 0.5)
    assert metrics["speedup_matching_only"] == pytest.approx(
        throughput["rust_nohash"] / throughput["python_nohash"]
    )
    # Correct matched hashed ratio: python_hashchain / rust_hashchain = 8.0.
    assert metrics["speedup_with_hash_chain"] == pytest.approx(8.0)
    assert metrics["speedup_with_hash_chain"] == pytest.approx(
        throughput["rust_hashchain"] / throughput["python_hashchain"]
    )
    # Regression guard: pairing python_nohash with rust_hashchain would give 2.0, not 8.0.
    mismatched = medians["python_nohash"] / medians["rust_hashchain"]
    assert mismatched != pytest.approx(metrics["speedup_with_hash_chain"])
    assert metrics["python_hash_overhead_pct"] == pytest.approx((8.0 / 2.0 - 1.0) * 100.0)
    assert metrics["rust_hash_overhead_pct"] == pytest.approx((1.0 / 0.5 - 1.0) * 100.0)
    # Overhead also equals the throughput-drop definition on the same engine and trace.
    assert metrics["python_hash_overhead_pct"] == pytest.approx(
        (throughput["python_nohash"] / throughput["python_hashchain"] - 1.0) * 100.0
    )
    assert metrics["rust_hash_overhead_pct"] == pytest.approx(
        (throughput["rust_nohash"] / throughput["rust_hashchain"] - 1.0) * 100.0
    )


def test_matched_speedups_flip_when_hash_condition_changes():
    medians = {
        "python_nohash": 4.0,
        "python_hashchain": 2.0,
        "rust_nohash": 1.0,
        "rust_hashchain": 0.25,
    }
    metrics = benchmark.compute_matched_speedups(medians)
    assert metrics["speedup_matching_only"] == pytest.approx(4.0)
    assert metrics["speedup_with_hash_chain"] == pytest.approx(8.0)
    assert metrics["python_hash_overhead_pct"] == pytest.approx(-50.0)
    assert metrics["rust_hash_overhead_pct"] == pytest.approx(-75.0)
    with pytest.raises(ValueError, match="missing modes"):
        benchmark.compute_matched_speedups({"python_nohash": 1.0, "rust_nohash": 0.5})
    with pytest.raises(ValueError, match="positive"):
        benchmark.compute_matched_speedups({**medians, "rust_nohash": 0.0})


def test_summarize_latency_exact_toy_percentiles():
    # Timings 1 ms .. 101 ms inclusive: linear-interpolated percentiles land on exact values.
    slice_seconds = [0.001 * value for value in range(1, 102)]
    stats = benchmark.summarize_latency(slice_seconds, chunk_events=1000)
    assert stats["n_slices"] == 101
    assert stats["slice_size"] == 1000
    assert stats["p50_slice_ms"] == pytest.approx(51.0)
    assert stats["p95_slice_ms"] == pytest.approx(96.0)
    assert stats["p99_slice_ms"] == pytest.approx(100.0)
    assert stats["mean_slice_ms"] == pytest.approx(51.0)
    assert stats["max_slice_ms"] == pytest.approx(101.0)
    # 51 ms per 1000-event slice = 51 us per event; 100 ms -> 100 us per event.
    assert stats["p50_us_per_event"] == pytest.approx(51.0)
    assert stats["p95_us_per_event"] == pytest.approx(96.0)
    assert stats["p99_us_per_event"] == pytest.approx(100.0)
    assert stats["mean_us_per_event"] == pytest.approx(51.0)
    assert stats["max_us_per_event"] == pytest.approx(101.0)


def test_summarize_latency_interpolates_and_rejects_invalid_inputs():
    # Five timings: P50 is the middle value, P95 interpolates between value 5 and 6? (4 values below)
    stats = benchmark.summarize_latency([1e-3, 2e-3, 3e-3, 4e-3, 5e-3], chunk_events=10)
    assert stats["p50_slice_ms"] == pytest.approx(3.0)
    assert stats["p95_slice_ms"] == pytest.approx(4.8)  # 0.95 * 4 = 3.8 -> 4 + 0.8 * (5 - 4)
    assert stats["p99_slice_ms"] == pytest.approx(4.96)  # 0.99 * 4 = 3.96 -> 4 + 0.96 * (5 - 4)
    assert stats["p50_us_per_event"] == pytest.approx(3.0 * 1e3 / 10)
    assert stats["p95_us_per_event"] == pytest.approx(4.8 * 1e3 / 10)
    assert stats["p99_us_per_event"] == pytest.approx(4.96 * 1e3 / 10)
    with pytest.raises(ValueError, match="chunk_events"):
        benchmark.summarize_latency([0.001], chunk_events=0)
    with pytest.raises(ValueError, match="at least one slice"):
        benchmark.summarize_latency([], chunk_events=10)
    with pytest.raises(ValueError, match="non-negative"):
        benchmark.summarize_latency([0.001, -0.001], chunk_events=10)
