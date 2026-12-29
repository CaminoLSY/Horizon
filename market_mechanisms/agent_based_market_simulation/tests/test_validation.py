"""Input validation and no-panic error handling for the Python API, Rust core and configs."""

from __future__ import annotations

import math

import agent_based_market_simulation as abm
import agent_based_market_simulation._core as core
import numpy as np
import pytest
import yaml
from agent_based_market_simulation import (
    MarketParams,
    apportion_counts,
    apportion_counts_core,
    compute_welfare,
    compute_welfare_core,
    generate_batch_inputs,
    generate_session_inputs,
    make_mix_seeds,
    normalize_weights,
    run_batch,
    run_batch_rust,
    run_reference_batch,
    run_reference_session,
    run_session,
)
from agent_based_market_simulation.analyze import find_study_dir, load_config


def full_params(**overrides: int) -> MarketParams:
    values = {
        "n_traders": 40,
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
    }
    values.update(overrides)
    return MarketParams(**values)


@pytest.mark.parametrize(
    "overrides",
    [
        {"n_traders": 39},
        {"n_traders": 0},
        {"n_traders": -4},
        {"steps_per_trader": 0},
        {"steps_per_trader": -1},
        {"v_min": 201},
        {"c_min": 151},
        {"v_min": -1},
        {"c_max": 301},
        {"price_floor": -1},
        {"price_cap": 0},
        {"reference_price": 1000},
        {"reference_half_width": -1},
        {"reference_half_width": 126},
        {"value_margin": -1},
    ],
)
def test_market_params_reject_invalid_values(overrides: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        full_params(**overrides)


def test_market_params_from_mapping_and_type_checks() -> None:
    mapping = {
        "n_traders": 20,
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
    }
    assert MarketParams.from_mapping(mapping).n_traders == 20
    with pytest.raises(ValueError):
        MarketParams.from_mapping({k: v for k, v in mapping.items() if k != "v_min"})
    with pytest.raises(ValueError):
        MarketParams.from_mapping({**mapping, "extra": 1})
    with pytest.raises(ValueError):
        MarketParams.from_mapping({**mapping, "n_traders": True})
    with pytest.raises(ValueError):
        MarketParams.from_mapping({**mapping, "n_traders": 20.5})


def test_weight_validation_and_apportionment_errors() -> None:
    assert normalize_weights({"zi_c": 1.0}) == (1.0, 0.0, 0.0)
    assert normalize_weights({"zi_c": 0.4, "zi_u": 0.35, "smart_value": 0.25}) == pytest.approx(
        (0.4, 0.35, 0.25)
    )
    bad_weights = [
        {},
        {"zi_c": 0.5},
        {"zi_c": 0.5, "zi_u": 0.6},
        {"zi_c": -0.1, "zi_u": 1.1},
        {"zi_c": math.nan, "zi_u": 1.0},
        {"zi_c": math.inf, "zi_u": 0.0},
        {"zi_c": "1.0"},
        {"zi_c": True, "zi_u": 0.0},
        {"zi_c": 1.0, "rogue": 0.0},
    ]
    for weights in bad_weights:
        with pytest.raises(ValueError):
            normalize_weights(weights)
        with pytest.raises(ValueError):
            apportion_counts(weights, 10)
    with pytest.raises(ValueError):
        apportion_counts({"zi_c": 1.0}, 0)
    with pytest.raises(ValueError):
        apportion_counts({"zi_c": 1.0}, True)
    with pytest.raises(ValueError):
        apportion_counts_core({"zi_c": 0.5, "zi_u": 0.5, "smart_value": 0.5}, 10)
    # Direct core calls never panic and surface ValueError.
    with pytest.raises(ValueError):
        core.apportion_counts([0.5, 0.5, 0.5], 10)
    with pytest.raises(ValueError):
        core.apportion_counts([0.5, 0.5], 10)
    with pytest.raises(ValueError):
        core.apportion_counts([-0.1, 0.6, 0.5], 10)
    with pytest.raises(ValueError):
        core.apportion_counts([float("nan"), 0.5, 0.5], 10)


def test_seed_and_generation_validation() -> None:
    params = full_params(n_traders=20)
    weights = {"zi_c": 1.0}
    for bad_seed in (-1, True, 1.5, 1 << 63):
        with pytest.raises(ValueError):
            generate_session_inputs(bad_seed, weights, params)
    with pytest.raises(ValueError):
        generate_session_inputs(1, {"zi_c": 0.5}, params)
    with pytest.raises(ValueError):
        generate_batch_inputs([], weights, params)
    with pytest.raises(ValueError):
        generate_batch_inputs([1, -2], weights, params)
    for kwargs in ({"replications": 0}, {"mix_index": -1}, {"stride": 0}):
        arguments = {"base_seed": 42, "mix_index": 0, "replications": 5, **kwargs}
        with pytest.raises(ValueError):
            make_mix_seeds(**arguments)


def test_welfare_validation_in_python_and_core() -> None:
    with pytest.raises(ValueError):
        compute_welfare([], [])
    with pytest.raises(ValueError):
        compute_welfare([100, 90], [50])
    with pytest.raises(ValueError):
        compute_welfare_core([100, 90], [50])
    with pytest.raises(ValueError):
        compute_welfare_core([], [])
    with pytest.raises(ValueError):
        core.compute_welfare(np.array([100, 90, 80], dtype=np.int64), np.array([50, 60], dtype=np.int64))
    # Core and Python reject an invalid price grid that makes the all-trade interval empty.
    with pytest.raises(ValueError):
        compute_welfare([100, 90], [10, 20], price_floor=95, price_cap=300)
    with pytest.raises(ValueError):
        compute_welfare_core([100, 90], [10, 20], price_floor=95, price_cap=300)


def test_run_session_rejects_invalid_inputs_with_value_error() -> None:
    params = full_params(n_traders=6, steps_per_trader=2)
    inputs = generate_session_inputs(11, {"zi_c": 0.5, "zi_u": 0.25, "smart_value": 0.25}, params)
    valid = run_session(inputs.kinds, inputs.values, inputs.orders, inputs.uniforms, params)
    assert valid["trades"] >= 0

    bad_kinds = inputs.kinds.copy()
    bad_kinds[1] = 9
    bad_values = inputs.values.copy()
    bad_values[0] = 999
    bad_negative = inputs.values.copy()
    bad_negative[3] = -5
    bad_order = inputs.orders.copy()
    bad_order[0, 1] = bad_order[0, 0]
    bad_order_range = inputs.orders.copy()
    bad_order_range[0, 0] = 99
    bad_uniform_high = inputs.uniforms.copy()
    bad_uniform_high[0, 0] = 1.0
    bad_uniform_nan = inputs.uniforms.copy()
    bad_uniform_nan[1, 2] = math.nan

    cases = [
        (bad_kinds, inputs.values, inputs.orders, inputs.uniforms),
        (inputs.kinds, bad_values, inputs.orders, inputs.uniforms),
        (inputs.kinds, bad_negative, inputs.orders, inputs.uniforms),
        (inputs.kinds, inputs.values, bad_order, inputs.uniforms),
        (inputs.kinds, inputs.values, bad_order_range, inputs.uniforms),
        (inputs.kinds, inputs.values, inputs.orders, bad_uniform_high),
        (inputs.kinds, inputs.values, inputs.orders, bad_uniform_nan),
        (inputs.kinds[:-1], inputs.values, inputs.orders, inputs.uniforms),
        (inputs.kinds, inputs.values, inputs.orders[:, :-1], inputs.uniforms),
        (inputs.kinds, inputs.values, inputs.orders, inputs.uniforms[:-1]),
    ]
    for kinds, values, orders, uniforms in cases:
        with pytest.raises(ValueError):
            run_session(kinds, values, orders, uniforms, params)
        with pytest.raises(ValueError):
            run_reference_session(kinds, values, orders, uniforms, params)


def test_batch_and_thread_validation() -> None:
    params = full_params(n_traders=6)
    batch = generate_batch_inputs([1, 2], {"zi_c": 1.0}, params)
    for threads in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            run_batch_rust(batch, params, threads=threads)
    with pytest.raises(ValueError):
        run_batch(batch, params, engine="julia")
    with pytest.raises(ValueError):
        run_batch_rust(batch, full_params(n_traders=8))
    # Out-of-range values in a batch are rejected by both engines with ValueError.
    bad_batch = type(batch)(
        seeds=batch.seeds.copy(),
        kinds=batch.kinds.copy(),
        values=batch.values.copy(),
        orders=batch.orders.copy(),
        uniforms=batch.uniforms.copy(),
    )
    bad_batch.values[0, 0] = 250  # buyer above configured v_max = 200
    with pytest.raises(ValueError):
        run_batch_rust(bad_batch, params)
    with pytest.raises(ValueError):
        run_reference_batch(bad_batch, params)
    # Wrong uniform bounds in batch rejected by both engines.
    bad_u = type(batch)(
        seeds=batch.seeds.copy(),
        kinds=batch.kinds.copy(),
        values=batch.values.copy(),
        orders=batch.orders.copy(),
        uniforms=batch.uniforms.copy(),
    )
    bad_u.uniforms[1, 0, 0] = 1.0
    with pytest.raises(ValueError):
        run_batch_rust(bad_u, params)
    with pytest.raises(ValueError):
        run_reference_batch(bad_u, params)
    # Direct core call with malformed shapes or non-contiguous arrays returns ValueError.
    with pytest.raises(ValueError):
        core.run_batch(
            batch.kinds.T.copy(),
            batch.values,
            batch.orders,
            batch.uniforms,
            100,
            200,
            50,
            150,
            0,
            300,
            6,
            125,
            12,
            1,
        )
    non_contiguous = np.asfortranarray(batch.values)
    with pytest.raises(ValueError):
        core.run_batch(
            batch.kinds,
            non_contiguous,
            batch.orders,
            batch.uniforms,
            100,
            200,
            50,
            150,
            0,
            300,
            6,
            125,
            12,
            1,
        )


def test_benchmark_config_validation(tmp_path) -> None:
    base = {
        "study": "agent_based_market_simulation",
        "seed": 42,
        "mix_seed_stride": 1_000_003,
        "market": {
            "n_traders": 20,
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
        "mixes": [{"name": "all_zi_c", "weights": {"zi_c": 1.0}}],
        "statistics": {
            "replications": 10,
            "parity_replications": 5,
            "trace_sessions_per_mix": 2,
            "threads": 2,
        },
        "performance": {
            "n_traders": 20,
            "steps_per_trader": 2,
            "weights": {"zi_c": 1.0},
            "replications": 5,
            "warmups": 0,
            "repetitions": 1,
            "threads": [1, 2],
            "seed_offset": 1000,
        },
    }

    def write(name: str, payload: dict) -> str:
        path = tmp_path / name
        path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
        return str(path)

    cfg = load_config(write("ok.yaml", base))
    assert cfg["statistics"]["replications"] == 10
    assert cfg["performance"]["params"].n_traders == 20

    bad_variants = []
    broken = {**base, "market": {**base["market"], "v_min": 250}}
    bad_variants.append(broken)
    broken = {**base, "mixes": [{"name": "all_zi_c", "weights": {"zi_c": 0.5}}]}
    bad_variants.append(broken)
    broken = {**base, "mixes": [{"name": "a", "weights": {"zi_c": 1.0}}] * 2}
    bad_variants.append(broken)
    broken = {**base, "statistics": {**base["statistics"], "parity_replications": 11}}
    bad_variants.append(broken)
    broken = {**base, "statistics": {**base["statistics"], "threads": 0}}
    bad_variants.append(broken)
    broken = {**base, "performance": {**base["performance"], "threads": [1, 1]}}
    bad_variants.append(broken)
    broken = {**base, "performance": {**base["performance"], "repetitions": 0}}
    bad_variants.append(broken)
    broken = {**base, "unknown_top_level": 1}
    bad_variants.append(broken)
    for idx, payload in enumerate(bad_variants):
        with pytest.raises(ValueError):
            load_config(write(f"bad_{idx}.yaml", payload))


def test_find_study_dir_locates_repository() -> None:
    study_dir, repo_root = find_study_dir()
    assert (study_dir / "Cargo.toml").is_file()
    assert (repo_root / ".git").exists()
    assert study_dir.relative_to(repo_root).as_posix() == "market_mechanisms/agent_based_market_simulation"
    assert abm.__version__ == "0.1.0"
