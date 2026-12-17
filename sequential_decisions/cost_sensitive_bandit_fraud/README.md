# Cost-sensitive bandit fraud

Code for "Scenario-aware model selection for fraud detection via cost-sensitive contextual bandits" (IEEE CCAI 2026).

Fraud streams change over time, so I compare online selection of three classifiers (logistic regression, LightGBM, MLP) over rolling windows on IEEE-CIS data (50 complete windows from a configured cap of 60). Context flags are high risk / high volume / cost sensitive. Reward is negative per-transaction cost including error costs, measured runtimes, interpretability, and scenario multipliers. Selectors: Linear Thompson Sampling and Simple Thompson Sampling, against Random, Round Robin, fixed-model baselines and an oracle.

| method | avg reward | LR / LGB / MLP picks |
|---|---:|---|
| Linear TS | -0.820 | 26 / 17 / 7 |
| Simple TS | -0.854 | 34 / 10 / 6 |
| Random | -0.980 | 13 / 17 / 20 |
| Round Robin | -0.992 | 17 / 17 / 16 |
| Always-LR | -0.757 | 50 / 0 / 0 |
| Always-LGB | -1.278 | 0 / 50 / 0 |
| Always-MLP | -0.949 | 0 / 0 / 50 |
| Oracle | -0.722 | 33 / 15 / 2 |

Linear TS cuts average cost by about 16% relative to Random and Round Robin. In this single-seed run Always-LR has a lower average cost than Linear TS.

![cumulative reward](results/cumulative_reward.png)
*Figure: Cumulative reward and regret relative to the per-window Oracle across 50 rolling IEEE-CIS windows.*

## Run

```bash
pip install -e .
python -m cost_sensitive_bandit_fraud.cli --config configs/smoke.yaml --output results_smoke
```

Smoke uses synthetic transactions. For full data put Kaggle IEEE-CIS `train_transaction.csv` at `data/train_transaction.csv` and run `--config configs/full.yaml --output results`. More tables in `results/`.

Paper: S. Lu and S. Wu, IEEE CCAI 2026 ([IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11641965)). Code MIT.

## 中文摘要

IEEE CCAI 2026 论文复现：在 IEEE-CIS 数据的 60 窗口配置（实际 50 个完整滚动窗口）中，用线性 Thompson Sampling 在逻辑回归、LightGBM 与 MLP 间按业务场景选择模型；平均奖励 -0.820，优于 Random 的 -0.980，但该单 seed 运行中 Always-LR 的 -0.757 更低。
