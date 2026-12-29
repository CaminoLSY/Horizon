# Results

Full numerical tables for the three studies in Horizon. Every value is read from the committed `results/` files; commands, data sources, and environments are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## 1. Cost-sensitive bandit fraud

Protocol: three classifiers (logistic regression, LightGBM, MLP) scored on IEEE-CIS Fraud Detection transactions over rolling windows (30-day training with 7-day validation and 3-day test; configured cap 60, 50 complete windows in the released run), seed 42. Context flags are high risk / high volume / cost sensitive; reward is negative per-transaction cost including error costs, measured runtimes, interpretability, and scenario multipliers. Paper: S. Lu and S. Wu, IEEE CCAI 2026. Config: `sequential_decisions/cost_sensitive_bandit_fraud/configs/full.yaml`.

### Average reward and model picks (50 complete rolling windows)

| Method | Avg reward | Total reward | LR / LGB / MLP picks |
|---|---:|---:|---|
| Linear TS | -0.820 | -40.991 | 26 / 17 / 7 |
| Simple TS | -0.854 | -42.709 | 34 / 10 / 6 |
| Random | -0.980 | -49.015 | 13 / 17 / 20 |
| Round Robin | -0.992 | -49.594 | 17 / 17 / 16 |
| Always-LR | -0.757 | -37.841 | 50 / 0 / 0 |
| Always-LGB | -1.278 | -63.903 | 0 / 50 / 0 |
| Always-MLP | -0.949 | -47.431 | 0 / 0 / 50 |
| Oracle | -0.722 | -36.122 | 33 / 15 / 2 |

Linear TS cuts average cost by about 16% relative to Random and Round Robin; in this single-seed run Always-LR has a lower average cost than Linear TS (-0.757 vs. -0.820), which we report explicitly. Per-window rewards, costs, context flags, and selections are in `window_details.csv`.

Raw files: `sequential_decisions/cost_sensitive_bandit_fraud/results/experiment_results.csv`, `window_details.csv`, `manifest.json`; figures: `cumulative_reward.png`, `model_performance.png`, `scenario_heatmap.png`, `selection_distribution.png`, `context_weights.png`.

## 2. Hull Tactical market prediction

Protocol: LightGBM on lagged features, rolling statistics, EMAs, and pairwise ratios/differences over selected anonymized columns (`date_id >= 2000`). 4 purged expanding-window folds with a 10-row embargo, forward-fill-then-zero imputation, 371 features, 7,048 rows of the public training file, seed 42; predictions mapped to a `(0, 2)` allocation via `1 + tanh(...)`. Competition placement: Silver Medal, 163 / 3,677 teams. Config: `market_forecasting/hull_tactical_market_prediction/configs/full.yaml`.

### Purged cross-validation folds

| Fold | Train rows | Validation rows | Train last → val first | Embargo | Spearman |
|---:|---:|---:|---|---:|---:|
| 0 | 200 | 1,712 | 199 → 210 | 10 | 0.0075 |
| 1 | 1,912 | 1,712 | 1911 → 1922 | 10 | 0.0232 |
| 2 | 3,624 | 1,712 | 3623 → 3634 | 10 | 0.0021 |
| 3 | 5,336 | 1,702 | 5335 → 5346 | 10 | 0.0553 |

Mean out-of-fold Spearman: **0.022 ± 0.021** (SD across folds). This is an internal CV score, not the competition server score.

### Top 15 features by LightGBM gain

| Rank | Feature | Gain |
|---:|---|---:|
| 1 | `M4` | 0.0850 |
| 2 | `E19` | 0.0532 |
| 3 | `P7_roll_mean_2` | 0.0456 |
| 4 | `P13_roll_std_2` | 0.0400 |
| 5 | `V13_lag_20` | 0.0387 |
| 6 | `S5_roll_std_2` | 0.0381 |
| 7 | `E19_lag_2` | 0.0378 |
| 8 | `E19_roll_mean_2` | 0.0362 |
| 9 | `P4_lag_2` | 0.0360 |
| 10 | `M4_lag_1` | 0.0343 |
| 11 | `P4_lag_15` | 0.0332 |
| 12 | `P5_roll_std_2` | 0.0326 |
| 13 | `P3_lag_7` | 0.0315 |
| 14 | `P7_lag_7` | 0.0315 |
| 15 | `S2_roll_std_2` | 0.0308 |

Raw files: `market_forecasting/hull_tactical_market_prediction/results/cv_results.csv`, `feature_importance.csv`, `manifest.json`; figures: `cv_spearman.png`, `feature_importance.png`.

## 3. Limit order book and hash-chained audit trail

Protocol: integer-tick price-time priority limit order book in Rust (PyO3 extension; single-threaded deterministic core, GIL released during batch processing) compared with a pure-Python reference engine on seeded synthetic order flow (`seed = 42`) in a complete 2×2 factorial design: Python vs. Rust, each without (`*_nohash`) and with (`*_hashchain`) the per-event SHA-256 hash chain. Timing covers engine processing only: order-flow generation and NumPy-to-list conversion are excluded, each repetition uses a fresh engine and pre-generated input arrays, and per-event Python output objects are not materialised (`collect=False`). Two order-flow profiles run at `N ∈ {100_000, 1_000_000}` with 1 warm-up and 3 measured repetitions: `baseline` (original 70% limit / 30% cancel generator) and `cancel_stress` (50% limit / 50% cancel, 98% passive limits clustered on four price levels around a fixed mid-price, 2% crossing at the touch, no block orders) to exercise the documented `O(q_level)` cancellation shift. A micro-batch tail-latency phase slices a `300_000`-event trace per profile into `2_000`-event slices, runs 1 warm-up pass plus 2 timed passes per mode with a fresh engine per pass, and reports P50/P95/P99 slice latency in milliseconds and microseconds per event over all 300 timed slices per mode (including per-slice Python wrapper/validation overhead identically for all four modes). Config: `market_forecasting/limit_order_book_audit/configs/full.yaml`.

- **Matched metrics only**: `speedup_matching_only = median_sec(python_nohash) / median_sec(rust_nohash)` (pure matching, no hashing on either side); `speedup_with_hash_chain = median_sec(python_hashchain) / median_sec(rust_hashchain)` (full SHA-256 chain on both sides); `hash_overhead_pct` per engine = `(median_sec(engine, hash=True) / median_sec(engine, hash=False) - 1) * 100`. Cross-condition ratios (for example unhashed Rust against hashed Python) are not reported as speedups.
- **Correctness anchor**: for every trace the benchmark asserts that all four modes agree on `trade_count`, `total_traded_qty`, `total_filled_qty`, `total_cancelled_qty`, `open_orders`, book tops and quantity residual, and that the Rust `sha2` chain and Python `hashlib` reference chain end on the same byte-identical head (`parity.final_chain_hex_matches_reference`, with per-trace heads keyed by `<profile>:n=<N>` and `<profile>:latency_n=<N>` in `manifest.json`); independent `verify_chain` re-execution detects edited fills, reordered events and truncated or appended logs.
- **Raw files** (plain repository-relative paths, regenerated by the full benchmark into the study's `results/` directory): `market_forecasting/limit_order_book_audit/results/lob_benchmark_summary.csv`, `lob_benchmark_trials.csv`, `lob_tail_latency_summary.csv`, `lob_tail_latency_trials.csv`, `manifest.json`; figures `lob_throughput.png`, `lob_overhead_and_latency.png`, `lob_tail_latency.png`. See [study README](market_forecasting/limit_order_book_audit/README.md) for protocol, generated tables and analysis.

## Notes

- IEEE-CIS and Hull Tactical raw datasets are not included in this repository; see [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for official sources and placement paths.
- The fraud tables and figures are preserved from the full IEEE-CIS run reported in the IEEE CCAI 2026 paper; rerunning `full.yaml` regenerates them locally.
- The Hull Tactical pipeline is a leakage-free refactor of an earlier Kaggle notebook fork; the original notebook used `TimeSeriesSplit` with backward/median filling.
- The limit order book study uses seeded synthetic order flow only (not calibrated to any real venue); its numbers are batch throughput, per-engine hash-chain overhead and fixed-size micro-batch slice tail latency (including identical per-slice Python wrapper overhead across modes), not exchange colocation or per-order gateway latency.
