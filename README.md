# Horizon

Empirical quantitative finance, purged time-series validation, and sequential decision-making.

| Study | Setting | Key Finding |
|---|---|---|
| [cost_sensitive_bandit_fraud](sequential_decisions/cost_sensitive_bandit_fraud/) | 50 rolling IEEE-CIS windows (IEEE CCAI 2026) | Linear Thompson Sampling averages `-0.820` reward vs. `-0.980` for Random (~16% lower cost) |
| [hull_tactical_market_prediction](market_forecasting/hull_tactical_market_prediction/) | Kaggle Hull Tactical (Silver, 163/3,677), 4 purged folds | Clean modular LightGBM pipeline (`371` features, `10`-row embargo); OOF Spearman `0.022 +/- 0.021` |

![Online cost-sensitive model selection](sequential_decisions/cost_sensitive_bandit_fraud/results/cumulative_reward.png)
*Figure: Cumulative reward and regret relative to the per-window Oracle across 50 rolling IEEE-CIS windows.*

MIT License.
## 中文

定量金融、Purged 时序验证与序贯决策实验：IEEE-CIS 50 个滚动窗口上线性 Thompson Sampling 平均奖励 -0.820（Random -0.980）；Hull Tactical 竞赛方案采用 4 折 Purged+embargo 时序验证，OOF Spearman 0.022 +/- 0.021。
