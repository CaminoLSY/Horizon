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

Protocol: complete 2×2 comparison (Python / Rust × without / with SHA-256 hash chain) on `baseline` and `cancel_stress` synthetic order flow (`seed = 42`). Hardware: AMD Ryzen 9 5950X. Matched speedups compare equal hash-chain conditions only.

| Profile | N | Python (no hash) ev/s | Python (chain) ev/s | Rust (no hash) ev/s | Rust (chain) ev/s | No-hash speedup | With-chain speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 100,000 | 584,715 | 288,553 | 4,532,414 | 2,770,075 | 7.75× | 9.60× |
| baseline | 1,000,000 | 329,603 | 192,362 | 3,574,524 | 2,335,623 | 10.84× | 12.14× |
| cancel_stress | 100,000 | 518,232 | 293,777 | 6,172,344 | 3,463,839 | 11.91× | 11.79× |
| cancel_stress | 1,000,000 | 277,318 | 188,532 | 3,901,909 | 2,567,560 | 14.07× | 13.62× |

### Tail latency (2,000-event micro-batch slices; per-event µs percentiles)

| Profile | Mode | P50 µs/event | P95 µs/event | P99 µs/event |
|---|---|---:|---:|---:|
| baseline | python_nohash | 1.763 | 2.274 | 3.179 |
| baseline | python_hashchain | 3.773 | 4.642 | 5.446 |
| baseline | rust_nohash | 0.197 | 0.244 | 2.182 |
| baseline | rust_hashchain | 0.332 | 0.403 | 2.293 |
| cancel_stress | python_nohash | 2.852 | 4.198 | 4.524 |
| cancel_stress | python_hashchain | 4.482 | 5.981 | 6.584 |
| cancel_stress | rust_nohash | 0.174 | 0.219 | 1.994 |
| cancel_stress | rust_hashchain | 0.302 | 0.356 | 2.062 |

Raw files: `market_forecasting/limit_order_book_audit/results/`. [Study README](market_forecasting/limit_order_book_audit/README.md).

## 4. Agent-based market simulation

Protocol: continuous double auction (`N = 40`, `S = 2` activations per trader), private buyer values `U_int[100,200]`, seller costs `U_int[50,150]`, five population mixes, 1,000 seeded sessions per mix (`seed = 42`). Throughput on `320,000` pre-generated order steps per workload (5 timed repetitions).

| Mix | Allocative efficiency `W/W*` (95% CI) | Negative-utility share | Mean spread (ticks) |
|---|---:|---:|---:|
| `all_zi_c` | 0.9410 ± 0.0021 | 0.0000 | 29.63 |
| `zi_c_value` | 0.9512 ± 0.0024 | 0.0000 | 35.58 |
| `all_value` | 0.9633 ± 0.0025 | 0.0000 | 3.68 |
| `all_zi_u` | 0.7991 ± 0.0053 | 0.3300 | 90.25 |
| `zi_u_value` | 0.8660 ± 0.0040 | 0.1548 | 78.29 |

| Mode | Median (s) [IQR] | Throughput (steps/s) | Speedup vs. Python |
|---|---:|---:|---:|
| `python_reference` | 0.2659 [0.0036] | 1,203,679 | 1.00× |
| `rust` | 0.0157 [0.0002] | 20,370,229 | 16.92× |
| `rust` | 0.0045 [0.0002] | 70,562,293 | 58.62× |
| `rust` | 0.0027 [0.0002] | 117,143,170 | 97.32× |
| `rust` | 0.0024 [0.0003] | 132,647,987 | 110.20× |

Raw files: `market_mechanisms/agent_based_market_simulation/results/`. [Study README](market_mechanisms/agent_based_market_simulation/README.md).

## Notes

- IEEE-CIS and Hull Tactical raw datasets are not included in this repository; see [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for official sources and placement paths.
- The fraud tables and figures are preserved from the full IEEE-CIS run reported in the IEEE CCAI 2026 paper; rerunning `full.yaml` regenerates them locally.
- The Hull Tactical pipeline is a leakage-free refactor of an earlier Kaggle notebook fork; the original notebook used `TimeSeriesSplit` with backward/median filling.
- The limit order book study uses seeded synthetic order flow only (not calibrated to any real venue); its numbers are batch throughput, per-engine hash-chain overhead and fixed-size micro-batch slice tail latency (including identical per-slice Python wrapper overhead across modes), not exchange colocation or per-order gateway latency.
