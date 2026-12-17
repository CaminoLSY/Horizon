# Hull Tactical market prediction

Refactor of my Kaggle notebook for the Hull Tactical - Market Prediction competition (Silver Medal, 163/3677 teams). LightGBM on lagged features with a purged time-series split. The original notebook was a fork named `fork-of-hull-eda-model` (`...-a6a2a7`); upstream author/license to be confirmed on Kaggle. Competition data is not included.

Features are lags, rolling stats, EMAs, and pairwise ratios/differences over selected anonymized columns, using rows with `date_id >= 2000`. The original notebook used `TimeSeriesSplit` with backward/median filling; this version uses a purged expanding-window split with a 10-row embargo and forward-fill-then-zero imputation to avoid look-ahead. Predictions are mapped to a (0, 2) allocation via `1 + tanh(...)`.

Results from 4 purged folds on the public training file (7,048 rows, 371 features, `configs/full.yaml`):

| fold | validation rows | embargo | spearman |
|---:|---:|---:|---:|
| 0 | 1,712 | 10 | 0.0075 |
| 1 | 1,712 | 10 | 0.0232 |
| 2 | 1,712 | 10 | 0.0021 |
| 3 | 1,702 | 10 | 0.0553 |

Mean out-of-fold Spearman 0.022 (std 0.021). Weak signal; this is an internal CV, not the competition server.

![cv spearman](results/cv_spearman.png)

More: `results/cv_results.csv`, `results/feature_importance.csv`.

## Run

```bash
pip install -e .
python -m hull_tactical_market_prediction.cli --config configs/smoke.yaml --output results_smoke
```

Smoke uses synthetic data. For the real run, put Kaggle `train.csv` at `data/train.csv` and use `--config configs/full.yaml --output results`. Hyperparameters are fixed (no Optuna).
