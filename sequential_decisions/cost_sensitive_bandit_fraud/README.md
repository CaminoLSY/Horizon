# Cost-Sensitive Bandit Fraud

Scenario-aware model selection for fraud detection via cost-sensitive contextual bandits.

## Research Question

Fraud workloads shift in volume, attack mix, and cost sensitivity, so no single classifier is best everywhere. Can an online contextual bandit select among candidate models per scenario and lower composite cost versus fixed and random selection?

## Setup & Method

- **Arms**: logistic regression (LR), LightGBM, and a one-hidden-layer MLP.
- **Context**: `[is_high_risk, is_high_volume, is_cost_sensitive, intercept]` from the training window.
- **Reward**: negative per-transaction cost (false-negative/false-positive costs, measured training and inference time, interpretability, scenario multipliers).
- **Selectors**: Linear TS and Simple TS; baselines Random, Round Robin, Always-LR/LGB/MLP, Oracle.
- **Protocol**: 60 rolling windows on IEEE-CIS Fraud Detection (30-day train with 7-day validation, 3-day test). Data is not redistributed; place `train_transaction.csv` at `data/train_transaction.csv`.

## Key Results

60-window rolling evaluation on IEEE-CIS (lower cost = higher reward):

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

Linear TS lowers average cost by about 16% versus Random and Round Robin and adapts its model mix across scenarios; in this single-seed run the fixed Always-LR baseline attains a lower average cost.

![Cumulative reward](results/cumulative_reward.png)

Tables and provenance: [`results/experiment_results.csv`](results/experiment_results.csv) · [`results/window_details.csv`](results/window_details.csv) · [`results/manifest.json`](results/manifest.json). More figures in [`results/`](results/).

## Reproduce

```bash
cd sequential_decisions/cost_sensitive_bandit_fraud
python -m pip install -e .
python -m cost_sensitive_bandit_fraud.cli --config configs/smoke.yaml --output results_smoke
```

`smoke.yaml` uses a synthetic stream (a few seconds on CPU; `pytest -q` runs it end to end). For full results, place the Kaggle IEEE-CIS `train_transaction.csv` at `data/train_transaction.csv` and run `--config configs/full.yaml --output results`.

## Limitations & Citation

- Single dataset, single protocol, one random seed per selector; rewards depend on the cost model (`c_fn=100`, `c_fp=1`, time weights, scenario multipliers) and hardware-dependent timings.
- Smoke numbers verify the pipeline only. IEEE-CIS data is subject to Kaggle's terms.

```bibtex
@inproceedings{lu2026scenario,
  author    = {Lu, Shiyuan and Wu, S.},
  title     = {Scenario-Aware Model Selection for Fraud Detection via Cost-Sensitive Contextual Bandits},
  booktitle = {IEEE China Conference on Artificial Intelligence (CCAI)},
  year      = {2026},
  url       = {https://ieeexplore.ieee.org/abstract/document/11641965}
}
```
