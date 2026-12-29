# Reproducibility

How to recreate every number and figure in Horizon-Finance. Full result tables are in [RESULTS.md](RESULTS.md); each study's `results/` folder holds the committed raw CSV/JSON files, figures, and a `manifest.json` recording the command, seed, package versions, and git commit at run time.

## Environment

- Python >= 3.10. CI runs Python 3.12 on `ubuntu-latest` with `ruff==0.16.4` and `pytest==9.1.1`; committed full runs used Python 3.14.6 on Windows 11 (numpy 2.5.1, pandas 3.0.5 for the Hull Tactical run). Both studies run on CPU.
- Install both studies from the repository root:

```bash
for p in $(find . -name pyproject.toml -not -path './.git/*' | sort); do
  python -m pip install -e "$(dirname "$p")"
done
```

- CI runs `ruff check .` and `pytest -q <study-dir>` separately for each study (13 tests in `cost_sensitive_bandit_fraud`, 6 in `hull_tactical_market_prediction`). Figures are rendered with the non-interactive `Agg` backend.

## 1. Cost-sensitive bandit fraud

Directory: `sequential_decisions/cost_sensitive_bandit_fraud/`

```bash
cd sequential_decisions/cost_sensitive_bandit_fraud
python -m pip install -e .

# Fast synthetic smoke test (no download)
python -m cost_sensitive_bandit_fraud.cli --config configs/smoke.yaml --output results_smoke

# Full run on IEEE-CIS data (place train_transaction.csv in data/ first)
python -m cost_sensitive_bandit_fraud.cli --config configs/full.yaml --output results
```

- **Data**: [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) (Kaggle). Place `train_transaction.csv` at `data/train_transaction.csv` in this directory. Raw competition data are not redistributed in this repository.
- **Protocol and seeds** (`configs/full.yaml`): 30-day training (7-day validation) + 3-day test rolling windows; configured cap of 60 windows yields 50 complete windows in the released run; `seed: 42`; classifiers logistic regression, LightGBM, MLP; selectors Linear TS, Simple TS, Random, Round Robin, fixed-model baselines, and Oracle.
- **Outputs**: `results/experiment_results.csv`, `window_details.csv`, `manifest.json`, and the figures `cumulative_reward.png`, `model_performance.png`, `scenario_heatmap.png`, `selection_distribution.png`, `context_weights.png`.
- **Notes**: the committed tables and figures are preserved from the full IEEE-CIS run reported in S. Lu and S. Wu, IEEE CCAI 2026; rerunning `full.yaml` regenerates them locally. The manifest records `seed`, `data_mode`, dataset name, window count, and package ranges.

## 2. Hull Tactical market prediction

Directory: `market_forecasting/hull_tactical_market_prediction/`

```bash
cd market_forecasting/hull_tactical_market_prediction
python -m pip install -e .

# Fast synthetic smoke test (no download)
python -m hull_tactical_market_prediction.cli --config configs/smoke.yaml --output results_smoke

# Full run on competition data (place train.csv in data/ first)
python -m hull_tactical_market_prediction.cli --config configs/full.yaml --output results
```

- **Data**: [Hull Tactical Market Prediction](https://www.kaggle.com/competitions/hull-tactical-market-prediction) (Kaggle). Place `train.csv` at `data/train.csv` in this directory. Raw competition data are not redistributed in this repository.
- **Protocol and seeds** (`configs/full.yaml`): public training file rows with `date_id >= 2000` (7,048 rows, 371 features); 4 purged expanding-window folds; 10-row embargo; forward-fill-then-zero imputation; fixed LightGBM hyperparameters (no Optuna); `seed: 42`. Predictions are mapped to a `(0, 2)` allocation via `1 + tanh(...)`.
- **Outputs**: `results/cv_results.csv`, `feature_importance.csv`, `manifest.json`, and the figures `cv_spearman.png`, `feature_importance.png`.
- **Notes**: this is a leakage-free refactor of an earlier Kaggle notebook fork (`fork-of-hull-eda-model`); the original notebook used `TimeSeriesSplit` with backward/median filling. Upstream notebook author/license attribution is noted in the study README. The committed full run is recorded in `results/manifest.json` (`n_rows: 7048`, `n_features: 371`, `n_folds: 4`, `embargo: 10`).

## Data and models

- No datasets or trained model checkpoints are redistributed in this repository.
- Both studies train their models from scratch with the included code; cite the original Kaggle competition pages above if you reuse the data.
- The fraud study's published paper is [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11641965).

## Verification

```bash
ruff check .
(cd sequential_decisions/cost_sensitive_bandit_fraud && pytest -q)
(cd market_forecasting/hull_tactical_market_prediction && pytest -q)
```

CI runs the same steps on every push (Python 3.12, CPU). Re-running a full command rewrites the tracked outputs in `results/`; compare `manifest.json` to see the exact run that produced the committed files.
