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
| [limit_order_book_audit](market_forecasting/limit_order_book_audit/) | Integer-tick price-time limit order book, seeded synthetic order flow | Rust LOB `17.1–17.4×` Python (`11.5–12.0×` with SHA-256 chain); Python/Rust chains byte-identical |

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

AMD Ryzen 9 5950X (`seed = 42`, 7 trials per cell, synthetic order flow): Rust matching is **17.1–17.4×** faster than the Python reference, and **11.5–12.0×** faster with per-event SHA-256 chaining enabled (hash-chain time overhead `42.1–51.8%` vs. unhashed Rust). Final chain heads match the independent Python `hashlib` reference byte for byte. Full per-trial data and details: [study README](market_forecasting/limit_order_book_audit/README.md).

![LOB throughput](market_forecasting/limit_order_book_audit/results/lob_throughput.png)
*Throughput across modes and trace sizes (`N ∈ {100,000, 1,000,000}`; median with IQR).*

| Events `N` | Mode | Median (s) [IQR] | Throughput (events/s) | Latency (µs/event) | Speedup vs. Python | Hash overhead |
|---:|---|---:|---:|---:|---:|---:|
| 100,000 | Python reference (+ SHA-256) | 0.5436 [0.0547] | 183,958 | 5.436 | 1.00× | — |
| 100,000 | Rust (no hash chain) | 0.0312 [0.0027] | 3,209,356 | 0.312 | 17.45× | — |
| 100,000 | Rust (+ SHA-256 chain) | 0.0473 [0.0027] | 2,114,089 | 0.473 | 11.49× | 51.8% |
| 1,000,000 | Python reference (+ SHA-256) | 6.4948 [0.1702] | 153,970 | 6.495 | 1.00× | — |
| 1,000,000 | Rust (no hash chain) | 0.3799 [0.0362] | 2,632,532 | 0.380 | 17.10× | — |
| 1,000,000 | Rust (+ SHA-256 chain) | 0.5398 [0.0240] | 1,852,547 | 0.540 | 12.03× | 42.1% |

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

IEEE-CIS 50 个滚动窗口（IEEE CCAI 2026）：线性 TS 平均奖励 -0.820（Random -0.980；单 seed 下 Always-LR 为 -0.757）；Hull Tactical（Kaggle 银牌 163/3,677）4 折 Purged+embargo 验证 OOF Spearman 0.022 ± 0.021。

新增限价订单簿与哈希链审计研究：Rust 实现整数 tick 价格-时间优先撮合（PyO3 扩展），逐事件构造规范二进制消息并做 SHA-256 哈希链；纯 Python 参考引擎独立重放同一输入并校验全部成交与中间摘要，`verify_chain` 返回首个不一致下标。基准为合成订单流，仅衡量引擎处理本身；Ryzen 9 5950X 实测无哈希 Rust 快 17.1–17.4×、带 SHA-256 哈希链仍快 11.5–12.0×（链开销 42.1–51.8%），与 Python 参考链哈希逐字节一致。数据与结果见 [研究 README](market_forecasting/limit_order_book_audit/)。全表见 [RESULTS.md](RESULTS.md)。
