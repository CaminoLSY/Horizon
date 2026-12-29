<p align="center">
  <img src="assets/horizon-finance-wordmark.svg" width="640" alt="Horizon-Finance · Finance">
</p>

<p align="center"><strong>Empirical quantitative finance, purged time-series validation, and sequential decision-making.</strong></p>

<p align="center">
  <a href="https://github.com/CaminoLSY/Horizon-Finance/actions/workflows/ci.yml"><img src="https://github.com/CaminoLSY/Horizon-Finance/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2A7B6F?style=flat-square" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-1B365D?style=flat-square" alt="Python 3.10+">
  <a href="https://github.com/CaminoLSY/Horizon-Finance/releases"><img src="https://img.shields.io/github/v/release/CaminoLSY/Horizon-Finance?style=flat-square" alt="Release"></a>
  <a href="https://ieeexplore.ieee.org/abstract/document/11641965"><img src="https://img.shields.io/badge/IEEE%20Xplore-Paper-1B365D?style=flat-square" alt="IEEE CCAI 2026 paper"></a>
</p>

<p align="center">
  <a href="#studies">Studies</a> · <a href="#results">Results</a> · <a href="RESULTS.md">All result tables</a> · <a href="REPRODUCIBILITY.md">Reproducibility</a>
</p>

## Overview

![Horizon-Finance study map](assets/horizon-finance-overview.svg)

Horizon-Finance contains two self-contained studies in quantitative finance and sequential decision-making. Each study ships code, configs, tests, raw result CSVs, figures, and a runtime manifest; external datasets are linked but not redistributed.

## Studies

| Study | Setting | Headline |
|---|---|---|
| [cost_sensitive_bandit_fraud](sequential_decisions/cost_sensitive_bandit_fraud/) | 50 rolling IEEE-CIS windows ([IEEE CCAI 2026](https://ieeexplore.ieee.org/abstract/document/11641965)) | Linear Thompson Sampling averages `-0.820` reward vs. `-0.980` for Random (~16% lower cost) |
| [hull_tactical_market_prediction](market_forecasting/hull_tactical_market_prediction/) | Kaggle Hull Tactical (Silver, 163/3,677), 4 purged folds | Clean modular LightGBM pipeline (`371` features, `10`-row embargo); OOF Spearman `0.022 +/- 0.021` |

## Results

### Cost-sensitive bandit fraud

![Online cost-sensitive model selection](sequential_decisions/cost_sensitive_bandit_fraud/results/cumulative_reward.png)
*Cumulative reward and regret relative to the per-window Oracle across 50 rolling IEEE-CIS windows (`seed = 42`). Linear TS averages `-0.820` reward vs. `-0.980` for Random; in this single-seed run Always-LR is lower at `-0.757`.*

![Model performance](sequential_decisions/cost_sensitive_bandit_fraud/results/model_performance.png)
*Average reward across all methods and candidate classifiers.*

![Scenario heatmap](sequential_decisions/cost_sensitive_bandit_fraud/results/scenario_heatmap.png)
*Mean per-window reward by scenario for each method (bold = row best).*

![Selection distribution](sequential_decisions/cost_sensitive_bandit_fraud/results/selection_distribution.png)
*Selection counts by selector and the Linear TS selection trajectory across windows.*

### Hull Tactical market prediction

![Purged CV Spearman](market_forecasting/hull_tactical_market_prediction/results/cv_spearman.png)
*Out-of-fold Spearman correlation across four purged expanding-window folds with a 10-row embargo (`371` features, `7,048` rows; mean `0.022 ± 0.021`).*

![Feature importance](market_forecasting/hull_tactical_market_prediction/results/feature_importance.png)
*Top 15 features by normalized LightGBM split gain in the final fit.*

Full tables (all methods, fold details, top features) are in [RESULTS.md](RESULTS.md).

## Data and models

- **IEEE-CIS Fraud Detection** (Kaggle): <https://www.kaggle.com/c/ieee-fraud-detection>. Place `train_transaction.csv` at `sequential_decisions/cost_sensitive_bandit_fraud/data/train_transaction.csv`. Raw competition data are not redistributed.
- **Hull Tactical Market Prediction** (Kaggle): <https://www.kaggle.com/competitions/hull-tactical-market-prediction>. Place `train.csv` at `market_forecasting/hull_tactical_market_prediction/data/train.csv`. Raw competition data are not redistributed.
- **Models**: both studies train their classifiers from scratch with the included code; no pretrained checkpoints are redistributed.

## Reproducibility

Each study has a fast synthetic smoke config (no download) and a full config that reads the Kaggle files above; see [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for environment, seeds, commands, expected outputs, and data placement.

```bash
python -m pip install -e sequential_decisions/cost_sensitive_bandit_fraud
cd sequential_decisions/cost_sensitive_bandit_fraud
python -m cost_sensitive_bandit_fraud.cli --config configs/smoke.yaml --output results_smoke
```

## License

MIT, see [LICENSE](LICENSE).

## 中文

定量金融、Purged 时序验证与序贯决策实验：IEEE-CIS 50 个滚动窗口上线性 Thompson Sampling 平均奖励 -0.820（Random -0.980；该单 seed 运行中 Always-LR 为 -0.757）；Hull Tactical 竞赛方案采用 4 折 Purged+embargo 时序验证，OOF Spearman 0.022 ± 0.021。完整数值表见 [RESULTS.md](RESULTS.md)，复现说明见 [REPRODUCIBILITY.md](REPRODUCIBILITY.md)。
