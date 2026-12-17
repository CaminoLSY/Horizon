# Horizon

Empirical quantitative finance, purged time-series validation, and sequential decision-making.

| Study | Setting | Key Finding |
|---|---|---|
| [cost_sensitive_bandit_fraud](sequential_decisions/cost_sensitive_bandit_fraud/) | 50 rolling IEEE-CIS windows (IEEE CCAI 2026) | Linear Thompson Sampling averages `-0.820` reward vs. `-0.980` for Random (~16% lower cost) |
| [hull_tactical_market_prediction](market_forecasting/hull_tactical_market_prediction/) | Kaggle Hull Tactical (Silver, 163/3,677), 4 purged folds | Clean modular LightGBM pipeline (`371` features, `10`-row embargo); OOF Spearman `0.022 +/- 0.021` |

![Online cost-sensitive model selection](sequential_decisions/cost_sensitive_bandit_fraud/results/cumulative_reward.png)
*Figure: Cumulative reward and regret relative to the per-window Oracle across 50 rolling IEEE-CIS windows.*

MIT License.
