# Cost-Sensitive Bandit Fraud

Scenario-aware model selection for fraud detection via cost-sensitive contextual bandits.

## Research Question

Fraud-detection systems face non-stationary workloads: transaction volume,
attack mix, and cost sensitivity shift over time, so no single classifier is
best in every window. Can an online contextual bandit select among candidate
models per business scenario (risk level, traffic volume, cost sensitivity)
to reduce composite cost compared with fixed and random selection?

## Setup & Method

Each rolling window trains three candidate classifiers on 30 days of
IEEE-CIS Fraud Detection transactions and evaluates them on the next 3 days,
repeating for up to 60 windows (7 of the training days are used for
threshold selection).

- **Arms**: logistic regression (LR), LightGBM, and a one-hidden-layer MLP.
- **Context**: `[is_high_risk, is_high_volume, is_cost_sensitive, intercept]`,
  derived from the training window's fraud rate, row count, and median amount.
- **Reward**: negative per-transaction cost combining false-negative and
  false-positive costs, measured training/inference time, interpretability,
  and scenario-dependent cost multipliers.
- **Selectors**: Linear Thompson Sampling (Bayesian linear regression with
  adaptive noise) and Simple Thompson Sampling (Normal–Gamma), compared with
  Random, Round Robin, three fixed-model baselines (Always-LR, Always-LGB,
  Always-MLP), and an Oracle that picks the best model per window in hindsight.

**Data**: the full experiment uses the [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection)
dataset (Kaggle). Download `train_transaction.csv` and place it at
`data/train_transaction.csv` inside this study directory. The raw data is not
redistributed. The smoke configuration instead generates a deterministic
synthetic transaction stream and requires no download.

## Key Results

Full 60-window rolling evaluation on IEEE-CIS (lower cost = higher reward):

| Method | Total reward | Avg reward | LR picks | LGB picks | MLP picks |
|---|---:|---:|---:|---:|---:|
| Linear TS | −40.99 | −0.820 | 26 | 17 | 7 |
| Simple TS | −42.71 | −0.854 | 34 | 10 | 6 |
| Random | −49.02 | −0.980 | 13 | 17 | 20 |
| Round Robin | −49.59 | −0.992 | 17 | 17 | 16 |
| Always-LR | −37.84 | −0.757 | 50 | 0 | 0 |
| Always-LGB | −63.90 | −1.278 | 0 | 50 | 0 |
| Always-MLP | −47.43 | −0.949 | 0 | 0 | 50 |
| Oracle | −36.12 | −0.722 | 33 | 15 | 2 |

Linear TS lowers average cost by about 16% relative to Random and Round Robin
and adapts its model mix across scenarios. In this single-seed evaluation the
fixed Always-LR baseline attains a lower average cost than Linear TS, so the
results should not be read as an unconditional advantage of adaptivity.

![Cumulative reward](results/cumulative_reward.png)

Additional figures: [selection distribution](results/selection_distribution.png) ·
[model performance](results/model_performance.png) · [scenario heatmap](results/scenario_heatmap.png) ·
[context weights](results/context_weights.png). Tables: [`results/experiment_results.csv`](results/experiment_results.csv),
[`results/window_details.csv`](results/window_details.csv), provenance in [`results/manifest.json`](results/manifest.json).

## Reproduce

Requires Python 3.10+.

```bash
cd sequential_decisions/cost_sensitive_bandit_fraud
python -m pip install -e .
python -m cost_sensitive_bandit_fraud.cli --config configs/smoke.yaml --output results_smoke
```

The smoke run uses the synthetic stream and completes in a few seconds on CPU
(`pytest -q` also runs it end to end). For the full experiment, place the
IEEE-CIS `train_transaction.csv` at `data/train_transaction.csv` and run:

```bash
python -m cost_sensitive_bandit_fraud.cli --config configs/full.yaml --output results
```

The full run trains three models in each of 60 windows and takes substantially
longer; timing in the reward depends on the machine.

## Limitations & Citation

- Results come from one dataset, one rolling-window protocol, and a single
  random seed per selector; per-window rewards depend on the chosen cost model
  (`c_fn=100`, `c_fp=1`, time weights, and scenario multipliers).
- Model training and inference times enter the reward and are hardware
  dependent; the archived full results were produced on the authors' local
  machine and are preserved as recorded.
- The synthetic smoke config verifies the pipeline only; its numbers are not
  scientific evidence about fraud-detection performance.
- The IEEE-CIS dataset is subject to Kaggle's competition terms.

```bibtex
@inproceedings{lu2026scenario,
  author    = {Lu, Shiyuan and Wu, S.},
  title     = {Scenario-Aware Model Selection for Fraud Detection via Cost-Sensitive Contextual Bandits},
  booktitle = {IEEE China Conference on Artificial Intelligence (CCAI)},
  year      = {2026},
  url       = {https://ieeexplore.ieee.org/abstract/document/11641965}
}
```

Code: MIT License. Citation metadata: [`CITATION.cff`](../../CITATION.cff).
