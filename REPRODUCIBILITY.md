# Reproducibility

How to recreate every number and figure in Horizon. Full result tables are in [RESULTS.md](RESULTS.md); each study's `results/` folder holds the committed raw CSV/JSON files, figures, and a `manifest.json` recording the command, seed, package versions, and git commit at run time.

## Environment

- Python >= 3.10. CI runs Python 3.12 on `ubuntu-latest` with `ruff==0.16.4`, `pytest==9.1.1` and `maturin>=1.7,<2`; committed full runs used Python 3.14.6 on Windows 11 (numpy 2.5.1, pandas 3.0.5 for the Hull Tactical run; numpy 2.6.0, pandas 3.1.2, matplotlib 3.11.2 for the limit order book benchmark). All studies run on CPU.
- The limit order book study additionally needs a Rust toolchain (stable; the committed benchmark used `rustc 1.101.0` / `cargo 1.101.0`) and builds a PyO3 extension with maturin. The two pure-Python studies do not need Rust.
- Install all three studies from the repository root; the maturin study is installed non-editably (a wheel build; editable maturin installs require a virtual environment), the other two editable:

```bash
for p in $(find . -name pyproject.toml -not -path './.git/*' | sort); do
  d=$(dirname "$p")
  if grep -q '^\[tool\.maturin\]' "$p"; then
    python -m pip install "$d"
  else
    python -m pip install -e "$d"
  fi
done
```

- CI runs `ruff check .`, then `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` and `cargo test` in the limit order book study, then `pytest -q <study-dir>` separately for each study (13 tests in `cost_sensitive_bandit_fraud`, 6 in `hull_tactical_market_prediction`, 95 in `limit_order_book_audit`). Figures are rendered with the non-interactive `Agg` backend.
- `.github/workflows/cross-platform.yml` runs the limit order book test-suite on `ubuntu-latest`, `windows-latest` and `macos-latest` (Python 3.12, stable Rust) weekly and on `workflow_dispatch`, checking that the SHA-256 chain is byte-identical across platforms. `python scripts/check.py` runs lint, Rust checks and all study tests locally with only the standard library.

## 1. Cost-sensitive bandit fraud

Directory: `sequential_decisions/cost_sensitive_bandit_fraud/`

```bash
cd sequential_decisions/cost_sensitive_bandit_fraud
python -m pip install -e .

# Fast synthetic smoke test (no download)
python -m cost_sensitive_bandit_fraud.cli --config configs/smoke.yaml --output results_smoke

# Full run on IEEE-CIS data (place train_transaction.csv in data/ first)
python -m cost_sensitive_bandit_fraud.cli --config configs/full.yaml --output results
```

- **Data**: [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) (Kaggle). Place `train_transaction.csv` at `data/train_transaction.csv` in this directory. Raw competition data are not redistributed in this repository.
- **Protocol and seeds** (`configs/full.yaml`): 30-day training (7-day validation) + 3-day test rolling windows; configured cap of 60 windows yields 50 complete windows in the released run; `seed: 42`; classifiers logistic regression, LightGBM, MLP; selectors Linear TS, Simple TS, Random, Round Robin, fixed-model baselines, and Oracle.
- **Outputs**: `results/experiment_results.csv`, `window_details.csv`, `manifest.json`, and the figures `cumulative_reward.png`, `model_performance.png`, `scenario_heatmap.png`, `selection_distribution.png`, `context_weights.png`.
- **Notes**: the committed tables and figures are preserved from the full IEEE-CIS run reported in S. Lu and S. Wu, IEEE CCAI 2026; rerunning `full.yaml` regenerates them locally. The manifest records `seed`, `data_mode`, dataset name, window count, and package ranges.

## 2. Hull Tactical market prediction

Directory: `market_forecasting/hull_tactical_market_prediction/`

```bash
cd market_forecasting/hull_tactical_market_prediction
python -m pip install -e .

# Fast synthetic smoke test (no download)
python -m hull_tactical_market_prediction.cli --config configs/smoke.yaml --output results_smoke

# Full run on competition data (place train.csv in data/ first)
python -m hull_tactical_market_prediction.cli --config configs/full.yaml --output results
```

- **Data**: [Hull Tactical Market Prediction](https://www.kaggle.com/competitions/hull-tactical-market-prediction) (Kaggle). Place `train.csv` at `data/train.csv` in this directory. Raw competition data are not redistributed in this repository.
- **Protocol and seeds** (`configs/full.yaml`): public training file rows with `date_id >= 2000` (7,048 rows, 371 features); 4 purged expanding-window folds; 10-row embargo; forward-fill-then-zero imputation; fixed LightGBM hyperparameters (no Optuna); `seed: 42`. Predictions are mapped to a `(0, 2)` allocation via `1 + tanh(...)`.
- **Outputs**: `results/cv_results.csv`, `feature_importance.csv`, `manifest.json`, and the figures `cv_spearman.png`, `feature_importance.png`.
- **Notes**: this is a leakage-free refactor of an earlier Kaggle notebook fork (`fork-of-hull-eda-model`); the original notebook used `TimeSeriesSplit` with backward/median filling. Upstream notebook author/license attribution is noted in the study README. The committed full run is recorded in `results/manifest.json` (`n_rows: 7048`, `n_features: 371`, `n_folds: 4`, `embargo: 10`).

## 3. Limit order book and hash-chained audit trail

Directory: `market_forecasting/limit_order_book_audit/`

```bash
cd market_forecasting/limit_order_book_audit
python -m pip install .
cargo test
cargo clippy --all-targets -- -D warnings
cargo fmt --check

# Fast synthetic smoke benchmark (no download)
python -m limit_order_book_audit.benchmark --config configs/smoke.yaml --output results_smoke

# Full synthetic benchmark (writes results/)
python -m limit_order_book_audit.benchmark --config configs/full.yaml --output results
```

- **Data**: synthetic only, generated deterministically by `src/limit_order_book_audit/synthetic.py` from `seed: 42` (NumPy `default_rng`). No external market data are used.
- **Protocol and seeds** (`configs/full.yaml`): seeded synthetic order flow (`seed = 42`) with two profiles (`baseline`, `cancel_stress`); trace sizes `N ∈ {100_000, 1_000_000}`; 1 warm-up run and 3 measured repetitions per cell and mode; fresh engine per repetition; identical pre-generated input arrays reused; engine processing only (order-flow generation and NumPy-to-list conversion excluded); `collect=False` (per-event Python output objects are not materialised). Complete 2×2 mode grid: `python_nohash` (`ReferenceEngine(hash_chain=False)`), `python_hashchain` (`ReferenceEngine(hash_chain=True)`), `rust_nohash` (Rust core, hash chain disabled), `rust_hashchain` (Rust core, SHA-256 chain enabled); Python modes consume pre-converted Python int lists, Rust modes consume zero-copy `numpy.int64` columns. Only matched hash-chain conditions are compared (`speedup_matching_only`, `speedup_with_hash_chain`, per-engine `hash_overhead_pct`). Micro-batch tail latency: a `300_000`-event trace per profile is sliced into `2_000`-event slices, 1 warm-up pass and 2 timed passes per mode with a fresh engine per pass, reporting P50/P95/P99 slice latency in milliseconds and microseconds per event over 300 timed slices per mode. Canonical encoding version: `horizon-lob-audit-v1`.
- **Outputs** (written atomically via sibling temp file, `fsync`, `os.replace`): `results/lob_benchmark_summary.csv`, `results/lob_benchmark_trials.csv`, `results/lob_tail_latency_summary.csv`, `results/lob_tail_latency_trials.csv`, `results/manifest.json` (CPU model, OS, Python and package versions, `rustc`/`cargo`, locked `pyo3`/`numpy`/`sha2` versions, seed, config, git commit, UTC timestamp, matched-metric definitions, cross-engine parity records and a `code_pin` map of SHA-256 hashes over the Rust sources, `Cargo.lock`, Python modules and config files), and the figures `results/lob_throughput.png`, `results/lob_overhead_and_latency.png`, `results/lob_tail_latency.png`.
- **Verification**: Python tests cover hand-constructed matching cases, integer exactness, cross-language parity of fills/snapshots and every intermediate SHA-256 digest (both profiles), tamper detection via `verify_chain`, per-event quantity conservation and market hygiene on a 10,000-event seeded trace for both engines, input validation, determinism, order-flow profile schema/determinism/queue-concentration properties, matched-speedup and tail-latency summary unit checks, atomic writes and a tiny end-to-end benchmark run covering all four modes and both profiles; Rust `cargo test` covers matching, cancellations, validation errors, per-event conservation on a 10,000-event trace, and hash-chain layout/continuation. `verify_chain` re-executes input events with the pure-Python reference engine; it attests tamper-evidence of a logged trace relative to an anchored head, not the external truth of the input events.

## Data and models

- No datasets or trained model checkpoints are redistributed in this repository.
- The two empirical studies train their models from scratch with the included code; cite the original Kaggle competition pages above if you reuse the data.
- The limit order book study uses only its seeded synthetic order-flow generator.
- The fraud study's published paper is [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11641965).

## 4. Agent-based market simulation

```bash
python -m pip install ./market_mechanisms/agent_based_market_simulation
cd market_mechanisms/agent_based_market_simulation
python -m pytest -q
python -m agent_based_market_simulation.benchmark --config configs/smoke.yaml --output results_smoke
python -m agent_based_market_simulation.benchmark --config configs/full.yaml --output results
```

- Purely seeded synthetic valuations and order flow (`seed = 42`); no external data. Parameters and `code_pin` are recorded in `results/manifest.json`.

## Verification

```bash
ruff check .
python scripts/check.py   # lint + cargo fmt/clippy/test + pytest for every study

# or individually:
(cd sequential_decisions/cost_sensitive_bandit_fraud && pytest -q)
(cd market_forecasting/hull_tactical_market_prediction && pytest -q)
pytest -q market_forecasting/limit_order_book_audit
(cd market_forecasting/limit_order_book_audit && cargo test && cargo clippy --all-targets -- -D warnings && cargo fmt --check)
```

CI runs the same steps on every push (Python 3.12, CPU; Rust stable for the limit order book study). Re-running a full command rewrites the tracked outputs in `results/`; compare `manifest.json` to see the exact run that produced the committed files.
