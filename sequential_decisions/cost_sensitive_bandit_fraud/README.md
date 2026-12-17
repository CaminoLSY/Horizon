# Cost-Sensitive Bandit Fraud

Scenario-aware model selection for fraud detection via cost-sensitive contextual bandits.

## Question

Fraud workloads shift in volume, attack mix, and cost sensitivity. Can an online contextual bandit choose among candidate models per scenario and lower composite cost versus fixed and random selection?

## Method

- **Arms**: logistic regression (LR), LightGBM, one-hidden-layer MLP.
- **Context**: `[is_high_risk, is_high_volume, is_cost_sensitive, intercept]`.
- **Reward**: negative per-transaction cost (FN/FP costs, measured train/inference time, interpretability, scenario multipliers).
- **Selectors**: Linear TS, Simple TS; baselines Random, Round Robin, Always-LR/LGB/MLP, Oracle.
- **Protocol**: 60 rolling windows on IEEE-CIS Fraud Detection (30-day train / 7-day validation / 3-day test). Data is not redistributed; place `train_transaction.csv` at `data/train_transaction.csv`.

## Results

| Method | Avg reward | LR / LGB / MLP picks |
|---|---:|---|
| Linear TS | −0.820 | 26 / 17 / 7 |
| Simple TS | −0.854 | 34 / 10 / 6 |
| Random | −0.980 | 13 / 17 / 20 |
| Round Robin | −0.992 | 17 / 17 / 16 |
| Always-LR | −0.757 | 50 / 0 / 0 |
| Always-LGB | −1.278 | 0 / 50 / 0 |
| Always-MLP | −0.949 | 0 / 0 / 50 |
| Oracle | −0.722 | 33 / 15 / 2 |

Linear TS lowers average cost by ~16% versus Random and Round Robin; the fixed Always-LR baseline attains a lower average cost in this single-seed run.

![Cumulative reward](results/cumulative_reward.png)

Tables: [`results/experiment_results.csv`](results/experiment_results.csv) · [`results/window_details.csv`](results/window_details.csv) · [`results/manifest.json`](results/manifest.json)

## Reproduce

```bash
cd sequential_decisions/cost_sensitive_bandit_fraud
python -m pip install -e .
python -m cost_sensitive_bandit_fraud.cli --config configs/smoke.yaml --output results_smoke
```

Smoke uses synthetic data (seconds on CPU; `pytest -q` runs it). Full run: put Kaggle IEEE-CIS `train_transaction.csv` at `data/train_transaction.csv` and run `--config configs/full.yaml --output results`.

## Limitations & Citation

Single dataset, protocol, and seed; rewards depend on the cost model and hardware-dependent timings; smoke numbers verify the pipeline only. IEEE-CIS data is subject to Kaggle's terms.

Lu, S. & Wu, S. *Scenario-Aware Model Selection for Fraud Detection via Cost-Sensitive Contextual Bandits.* IEEE CCAI, 2026. [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11641965)
