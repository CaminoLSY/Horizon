<p align="center">
  <img src="assets/horizon-wordmark.svg" width="640" alt="Horizon · Econ/Fin">
</p>

<p align="center"><strong>Fraud bandits, market prediction, and a Rust limit order book with a hash-chained audit trail.</strong></p>

<p align="center">
  <a href="https://github.com/CaminoLSY/Horizon-Econ-Fin/actions/workflows/ci.yml"><img src="https://github.com/CaminoLSY/Horizon-Econ-Fin/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2A7B6F?style=flat-square" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-1B365D?style=flat-square" alt="Python 3.10+">
  <a href="https://github.com/CaminoLSY/Horizon-Econ-Fin/releases"><img src="https://img.shields.io/github/v/release/CaminoLSY/Horizon-Econ-Fin?style=flat-square" alt="Release"></a>
  <a href="https://ieeexplore.ieee.org/abstract/document/11641965"><img src="https://img.shields.io/badge/IEEE%20Xplore-Paper-1B365D?style=flat-square" alt="IEEE CCAI 2026 paper"></a>
</p>

<p align="center">
  <a href="#studies">Studies</a> · <a href="#results">Results</a> · <a href="RESULTS.md">All results</a> · <a href="REPRODUCIBILITY.md">Reproduce</a>
</p>

![Horizon · Econ/Fin study map](assets/horizon-overview.svg)

## Studies

| Study | Setting | Result |
|---|---|---|
| [cost_sensitive_bandit_fraud](sequential_decisions/cost_sensitive_bandit_fraud/) | IEEE-CIS, 50 rolling windows ([IEEE CCAI 2026](https://ieeexplore.ieee.org/abstract/document/11641965)) | Linear TS `-0.820` vs. Random `-0.980` reward (Always-LR `-0.757`, single seed) |
| [hull_tactical_market_prediction](market_forecasting/hull_tactical_market_prediction/) | Kaggle Silver (`163/3,677`), 4 purged folds | OOF Spearman `0.022 ± 0.021` (`371` features, 10-row embargo) |
| [limit_order_book_audit](market_forecasting/limit_order_book_audit/) | Integer-tick price-time limit order book, seeded synthetic order flow | Matched speedup: no-hash `7.75–14.07×`, SHA-256 chain `9.60–13.62×` (baseline & cancel-stress) |
| [agent_based_market_simulation](market_mechanisms/agent_based_market_simulation/) | Integer double auction, `N = 40`, `S = 2`, five trader mixes | Allocative efficiency ZI-C `0.941` vs. ZI-U `0.799`; smart value `0.963`; ZI-U loss share `0.330` |

## Results

### Cost-sensitive bandit fraud

![Online cost-sensitive model selection](sequential_decisions/cost_sensitive_bandit_fraud/results/cumulative_reward.png)
*Cumulative reward and regret vs. Oracle over 50 rolling windows (`seed = 42`).*

![Model performance](sequential_decisions/cost_sensitive_bandit_fraud/results/model_performance.png)
*Mean reward by method and classifier.*

![Scenario heatmap](sequential_decisions/cost_sensitive_bandit_fraud/results/scenario_heatmap.png)
*Mean reward by scenario (bold = row best).*

![Selection distribution](sequential_decisions/cost_sensitive_bandit_fraud/results/selection_distribution.png)
*Model selections by selector and window.*

### Hull Tactical market prediction

![Purged CV Spearman](market_forecasting/hull_tactical_market_prediction/results/cv_spearman.png)
*Purged CV Spearman across 4 folds (`7,048` rows, `371` features, 10-row embargo).*

![Feature importance](market_forecasting/hull_tactical_market_prediction/results/feature_importance.png)
*Top 15 LightGBM features by split gain.*

### Limit order book and audit trail

![Horizon LOB architecture](assets/horizon-lob-architecture.svg)
*Rust price-time matching core and the independent Python auditor that re-executes the same trace and checks every SHA-256 chain digest.*

AMD Ryzen 9 5950X (`seed = 42`, 3 timed repetitions after 1 warm-up): complete 2×2 comparison under identical audit conditions.

- `baseline`: no-hash speedup `7.75×–10.84×`; with-chain speedup `9.60×–12.14×` (hash-chain time overhead: Python `+71.3%–+102.6%`, Rust `+53.0%–+63.6%`).
- `cancel_stress`: no-hash speedup `11.91×–14.07×`; with-chain speedup `11.79×–13.62×` (hash-chain time overhead: Python `+47.1%–+76.4%`, Rust `+52.0%–+78.2%`).

| Profile | N | Python (no hash) ev/s | Python (chain) ev/s | Rust (no hash) ev/s | Rust (chain) ev/s | No-hash speedup | With-chain speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 100,000 | 584,715 | 288,553 | 4,532,414 | 2,770,075 | 7.75× | 9.60× |
| baseline | 1,000,000 | 329,603 | 192,362 | 3,574,524 | 2,335,623 | 10.84× | 12.14× |
| cancel_stress | 100,000 | 518,232 | 293,777 | 6,172,344 | 3,463,839 | 11.91× | 11.79× |
| cancel_stress | 1,000,000 | 277,318 | 188,532 | 3,901,909 | 2,567,560 | 14.07× | 13.62× |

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

![lob_overhead_and_latency.png](market_forecasting/limit_order_book_audit/results/lob_overhead_and_latency.png)

![lob_tail_latency.png](market_forecasting/limit_order_book_audit/results/lob_tail_latency.png)

### Agent-based market simulation

![Horizon ABM architecture](assets/horizon-abm-architecture.svg)
*Heterogeneous zero-intelligence and smart-value traders in a continuous double auction; Rust/Rayon engine and independent Python reference with exact integer parity.*

Allocative efficiency (`W / W*`, 1,000 seeded sessions per mix, mean ± 95% CI half-width) and quiet-machine matched throughput (320,000 pre-generated steps per workload):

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

![ABM allocative_efficiency_by_mix.png](market_mechanisms/agent_based_market_simulation/results/allocative_efficiency_by_mix.png)

![ABM simulation_throughput.png](market_mechanisms/agent_based_market_simulation/results/simulation_throughput.png)

All tables: [RESULTS.md](RESULTS.md).

## Data

- [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) → `sequential_decisions/cost_sensitive_bandit_fraud/data/train_transaction.csv`
- [Hull Tactical Market Prediction](https://www.kaggle.com/competitions/hull-tactical-market-prediction) → `market_forecasting/hull_tactical_market_prediction/data/train.csv`
- Limit order book study: seeded synthetic order flow only (`market_forecasting/limit_order_book_audit/src/limit_order_book_audit/synthetic.py`); no external market data.
- Competition data are not redistributed; models are trained from scratch from the synthetic generators or local copies of the competition files.

## Quick start

Synthetic smoke run (no download); full runs in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

```bash
python -m pip install -e sequential_decisions/cost_sensitive_bandit_fraud
cd sequential_decisions/cost_sensitive_bandit_fraud
python -m cost_sensitive_bandit_fraud.cli --config configs/smoke.yaml --output results_smoke
```

Limit order book smoke benchmark (synthetic, from the repository root; builds the Rust extension with maturin):

```bash
python -m pip install ./market_forecasting/limit_order_book_audit
cd market_forecasting/limit_order_book_audit
python -m limit_order_book_audit.benchmark --config configs/smoke.yaml --output results_smoke
```

MIT License ([LICENSE](LICENSE)).

## 中文

- IEEE-CIS 反欺诈 bandit（50 个滚动窗口，IEEE CCAI 2026）：线性 TS 平均奖励 `-0.820`（Random `-0.980`；单 seed 下 Always-LR 为 `-0.757`）；Hull Tactical（Kaggle 银牌 `163/3,677`）4 折 Purged+embargo OOF Spearman `0.022 ± 0.021`。
- 限价订单簿与哈希链审计（2×2 同审计条件对照）：无哈希条件下 Rust 快 `7.75–14.07×`，双方均开启 SHA-256 哈希链时快 `9.60–13.62×`；哈希链自身带来约 `47–79%` 时间开销；附微批次 P50/P95/P99 尾延迟与 `cancel_stress` 撤单负载。
- 多智能体市场模拟（`N = 40` 整数双人报价）：预算约束 ZI-C 配置效率 `0.941` 且零负效用交易者，无约束 ZI-U 为 `0.799`（约 `33%` 交易者出现亏损）；混入价值交易者后配置效率单调升至 `0.963`；Rust 并行仿真吞吐约为 Python 参考的 `16.9–110.2×`。全表见 [RESULTS.md](RESULTS.md)。
