# Hull Tactical Market Prediction

Causal feature engineering, purged time-series validation, and LightGBM for the Kaggle Hull Tactical – Market Prediction competition.

## Question

Can a lagged-feature LightGBM pipeline rank forward excess returns out of sample once temporally adjacent rows are purged from validation, and how large is the honest out-of-fold signal?

## Method

- **Features**: lags, rolling mean/std, EMAs, and pairwise ratios/differences over anonymized feature groups (`date_id >= 2000`).
- **Validation**: expanding-window purged CV with an embargo gap (4 folds, embargo 10) — new in this refactor; the upstream notebook used `TimeSeriesSplit`.
- **Model**: `LGBMRegressor` with fixed parameters in `configs/full.yaml`; out-of-fold Spearman correlation.
- **Signal**: clipped predicted excess return mapped by `1 + tanh(...)` to an allocation in `(0, 2)`.
- **Imputation**: forward fill then zero; backward fill and global-median fill were removed as look-ahead.
- **Competition result**: Silver Medal, 163 / 3,677 teams (top 4.5%).
- **Attribution**: refactor of the local Kaggle notebook fork `fork-of-hull-eda-model` (`...-a6a2a7`) from [Hull Tactical – Market Prediction](https://www.kaggle.com/competitions/hull-tactical-market-prediction); upstream author and license must be confirmed on Kaggle. Data is not redistributed.

## Results

Purged CV on a local copy of the public training table (`date_id >= 2000`, 7,048 rows, 371 features):

| Fold | Val rows | Purge gap | Spearman |
|---:|---:|---:|---:|
| 0 | 1,712 | 10 | 0.0075 |
| 1 | 1,712 | 10 | 0.0232 |
| 2 | 1,712 | 10 | 0.0021 |
| 3 | 1,702 | 10 | 0.0553 |

Mean out-of-fold Spearman = **0.022** (std 0.021): weak and positive, not strong alpha.

![Purged CV Spearman](results/cv_spearman.png)

[`results/cv_results.csv`](results/cv_results.csv) · [`results/feature_importance.csv`](results/feature_importance.csv) · [`results/manifest.json`](results/manifest.json)

## Reproduce

```bash
cd market_forecasting/hull_tactical_market_prediction
python -m pip install -e .
python -m hull_tactical_market_prediction.cli --config configs/smoke.yaml --output results_smoke
```

Smoke runs on a deterministic synthetic panel in seconds. Full run: put the Kaggle `train.csv` at `data/train.csv` and run `--config configs/full.yaml --output results` (~30 s on CPU).

## Limitations & Citation

Internal purged-CV protocol, not the live competition server; CV Spearman is low and varies by fold; upstream Optuna tuning is not part of the deterministic pipeline; competition data and the upstream notebook are not redistributed.

Lu, S. *Hull Tactical Market Prediction: Causal Features and Purged Time-Series Validation.* 2026.
