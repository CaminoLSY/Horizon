# Hull Tactical Market Prediction

Causal feature engineering, purged time-series validation, and LightGBM for the
Kaggle *Hull Tactical – Market Prediction* competition.

## Research Question

The competition asks for a daily allocation in `[0, 2]` derived from anonymized
market features to predict forward excess returns. The practical research
question is whether a lagged-feature LightGBM pipeline can rank future excess
returns out of sample once temporally adjacent rows are purged from validation,
and how large the honest out-of-fold signal is.

## Setup & Method

- **Features** (`src/hull_tactical_market_prediction/features.py`): lags,
  rolling mean/std, EMAs, and pairwise ratios/differences for selected feature
  groups (D/E/G/M/P/S/V-style anonymized inputs). Rows from `date_id >= 2000`
  are used for the full run.
- **Validation** (`validation.py`): expanding-window purged time-series CV
  with an embargo gap between training and validation blocks. This replaces
  the upstream notebook's `TimeSeriesSplit`, which has no purge gap.
- **Model** (`model.py`): `LGBMRegressor` with fixed hyperparameters from
  `configs/full.yaml`; the shipped pipeline trains on standardized features and
  reports out-of-fold Spearman correlation plus a final feature-importance fit.
- **Signal mapping** (`validation.return_to_allocation`): predicted excess
  return is clipped to `±bound`, scaled, and passed through `1 + tanh(...)` to
  produce an allocation in `(0, 2)`.
- **Causal imputation**: missing values are forward-filled only, then filled
  with zero; the upstream notebook's backward fill and global-median fill were
  removed because they leak future information into earlier rows.
- **Competition result** (from the original submission): Silver Medal,
  163 / 3,677 teams (top 4.5%).

**Attribution**: This study is a refactor of a local Kaggle notebook fork named
`fork-of-hull-eda-model` (variant `fork-of-hull-eda-model-a6a2a7`) from the
[Hull Tactical – Market Prediction](https://www.kaggle.com/competitions/hull-tactical-market-prediction)
competition. The saved notebook does not embed the upstream author name, URL,
or license; those must be confirmed on the Kaggle notebook page before
redistribution. This refactor rewrites the feature pipeline into modules and
adds the purged CV, CLI, tests, and provenance files.

## Key Results

Purged time-series CV (4 folds, embargo = 10 rows, `date_id >= 2000`,
7,048 rows, 371 features), using a local copy of the public training data:

| Fold | Train rows | Val rows | Purge gap | Out-of-fold Spearman |
|---:|---:|---:|---:|---:|
| 0 | 200 | 1,712 | 10 | 0.0075 |
| 1 | 1,912 | 1,712 | 10 | 0.0232 |
| 2 | 3,624 | 1,712 | 10 | 0.0021 |
| 3 | 5,336 | 1,702 | 10 | 0.0553 |

Mean out-of-fold Spearman = **0.022** (std 0.021). The ranking signal is weak
and positive in this cleaned protocol; it should not be read as strong alpha.

![Purged CV Spearman](results/cv_spearman.png)

Tables and artifacts: [`results/cv_results.csv`](results/cv_results.csv) ·
[`results/feature_importance.csv`](results/feature_importance.csv) ·
[`results/summary.json`](results/summary.json) · [`results/manifest.json`](results/manifest.json) ·
[feature importance figure](results/feature_importance.png).

## Reproduce

Requires Python 3.10+.

```bash
cd market_forecasting/hull_tactical_market_prediction
python -m pip install -e .
python -m hull_tactical_market_prediction.cli --config configs/smoke.yaml --output results_smoke
```

The smoke command runs on a deterministic synthetic panel in a few seconds.
For the full run, place the competition `train.csv` at `data/train.csv`
(downloaded from Kaggle; not redistributed here) and run:

```bash
python -m hull_tactical_market_prediction.cli --config configs/full.yaml --output results
```

The archived full results came from a local copy of the public `train.csv`
(9,048 rows); the full pipeline takes about half a minute on CPU.

## Limitations & Citation

- The study evaluates an internal purged-CV protocol, not the competition's
  live scoring server; CV Spearman is low and varies across folds.
- Feature engineering follows the upstream notebook's choices (selected
  lag/rolling/EMA/interaction features); no claim is made that these are the
  best representation or that the weak CV signal generalizes to other markets.
- The full run uses a local copy of the public training table; competition
  data and the upstream notebook are not redistributed in this repository.
- Hyperparameter tuning (Optuna in the upstream notebook) is not part of the
  deterministic pipeline; `full.yaml` fixes a small reasonable LightGBM setting.

```bibtex
@misc{lu2026hulltactical,
  author       = {Lu, Shiyuan},
  title        = {Hull Tactical Market Prediction: Causal Features and Purged Time-Series Validation},
  year         = {2026},
  howpublished = {\url{https://github.com/CaminoLSY/Horizon}}
}
```

Code: MIT License. Citation metadata: [`CITATION.cff`](../../CITATION.cff).
