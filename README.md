![Weekly realised volatility of the US equity market, 1990–2026](./figures/rv_timeseries.png)

# vol-forecast

Forecast next week's realised volatility of the US stock market from daily factor returns and the VIX. The repository contains a reproducible data pipeline, a leakage-safe feature set, and a pinned, checksummed copy of every input file.

## Problem

Each sample is one calendar week *t* (Monday–Friday, indexed by Friday). Using only information available at the close of week *t*, predict

```
y(t) = log RV(t+1),    RV(t+1) = sqrt( 252/n · Σ r_d² )
```

where the sum runs over the *n* trading days of week *t+1* and `r_d = (Mkt-RF) + RF` is the daily market return. Weeks with fewer than three trading days are dropped, and rolling windows never bridge a dropped week.

The processed dataset has 1,893 weekly observations from 1990-03-23 to 2026-09-25.

## Features

All features use data up to week *t* only.

| Feature | Definition |
|---|---|
| `lrv_1w`, `lrv_4w`, `lrv_12w` | log RV of the current week; mean of log RV over the last 4 and 12 weeks |
| `lvix` | log of the VIX close on the last trading day of the week |
| `vrp` | variance risk premium, (VIX/100)² − RV² |
| `ret_1w`, `ret_4w` | compounded market return over the last 1 and 4 weeks |
| `neg_ret_1w` | min(`ret_1w`, 0), the leverage effect |
| `max_abs_ret` | largest absolute daily market return in the week |
| `lrv_smb`, `lrv_hml`, `lrv_rmw`, `lrv_cma`, `lrv_mom` | log RV of the size, value, profitability, investment and momentum factors |
| `term_spread`, `credit_spread` | optional macro features: T10Y3M and BAA10Y at week end |

`assert_no_leakage` in `src/features.py` checks that the target equals next week's `lrv_1w` and is not copied into any feature column.

## Validation protocol

- Time-ordered split with no shuffling: training and validation on 1990–2018 with walk-forward `TimeSeriesSplit`, test on 2019 onward (shaded in the figure above).
- Any scaler, polynomial, spline or PCA step belongs inside an sklearn `Pipeline` and is fitted on training folds only.
- Baselines: random walk (`ŷ = log RV(t)`), HAR-OLS on `lrv_1w`/`lrv_4w`/`lrv_12w`, and the training mean.
- Walk-forward CV with `TimeSeriesSplit(n_splits=5, gap=1)` (`gap=4` for a 4-week target); the main metric is MSE on log RV.

## Models and feature spaces

Each approach is trained on the untransformed features plus three feature transformations, each with at least 6 regularisation values. The pipelines (`src/transforms.py`) and the grid (`src/evaluate.py`) are interfaces only for now; the models live in the notebooks.

| Space | Ridge (λ = 1e-3 … 100) | KNN (k = 1, 5, 15, 40, 80, 160) |
|---|---|---|
| Z0 | 14 standardised features | 14 standardised features |
| Z1 | quadratic polynomial (119 dims) | PCA, 90% variance |
| Z2 | cubic polynomial (679 dims) | K-means distances (8 clusters) |
| Z3 | PCA → quadratic polynomial | core 5 features → quadratic → PCA |

The neural networks (`notebooks/neural_network.ipynb`) use an L2 penalty λ ∈ {0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1}, no early stopping and 3 seeds per configuration (64 models). The notebook first shows that the earlier 8-week, 10k-weight MLP overfit, which is why the inputs are the current week (MLP) or a short window (CNN):

| Space | MLP (16 hidden units) | CNN (8 channels, kernel 3 weeks) |
|---|---|---|
| Z0 | current week, 16 features, 1 hidden layer | last 4 weeks, 1 conv + 1 dense layer |
| Z1 | 2 hidden layers | 2 conv layers |
| Z2 | PCA inputs (90% variance) | PCA inputs (90% variance) |
| Z3 | 4-week lag window | 8-week window |

Every transform sits inside the `Pipeline`, so it is fitted on training folds only. The test set is evaluated once, after model selection.

## Installation

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/StevenLi-phoenix/vol-forecast.git
cd vol-forecast
uv venv .venv
uv pip install -p .venv/bin/python -r requirements.txt
```

## Usage

```bash
# download raw data and rebuild data/processed/weekly.csv and data/MANIFEST.json
PYTHONPATH=. .venv/bin/python scripts/build_dataset.py

# regenerate the figure at the top of this file
PYTHONPATH=. .venv/bin/python scripts/plot_rv.py

# run the tests
.venv/bin/python -m pytest
```

```python
import pandas as pd
from src.features import CORE_FEATURES, OPTIONAL_FEATURES, TARGET

weekly = pd.read_csv("data/processed/weekly.csv", index_col=0, parse_dates=True)
X, y = weekly[CORE_FEATURES + OPTIONAL_FEATURES], weekly[TARGET]
```

`data/processed/weekly.csv` is committed, so you can start modelling without downloading anything.

## Data

| Series | Source |
|---|---|
| Fama/French 5 factors (2x3), daily; Momentum factor, daily | [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/), CRSP 202609 release |
| `VIXCLS`, `T10Y3M`, `BAA10Y` | [FRED](https://fred.stlouisfed.org/), downloaded 2026-11-01 |

The upstream sources are updated or revised over time, so each release of the inputs is pinned. `data/MANIFEST.json` records the sha256 and size of every file.

| Host | Dataset | Version |
|---|---|---|
| Hugging Face | [`Steven10429/vol-forecast-data`](https://huggingface.co/datasets/Steven10429/vol-forecast-data) | tag `v2026.09` |
| Kaggle | [`lishuyu/vol-forecast-data`](https://www.kaggle.com/datasets/lishuyu/vol-forecast-data) | version 2 |

```bash
hf download Steven10429/vol-forecast-data --repo-type dataset --revision v2026.09 --local-dir data/pinned
```

Check the downloaded files against `data/MANIFEST.json` with `shasum -a 256`. Upstream data belong to their providers; check their terms before redistributing.

## Repository layout

```
data/
  raw/           downloaded inputs (git-ignored; pinned on Hugging Face and Kaggle)
  processed/     weekly.csv
  MANIFEST.json  checksums and metadata of the pinned data version
src/
  data.py        download, parse, merge
  features.py    weekly aggregation, features, target, leakage check
  transforms.py  feature-space pipelines (interface only)
  evaluate.py    cross-validation and metrics (interface only)
scripts/         build_dataset.py, plot_rv.py
notebooks/       final_project.ipynb (executed submission, sections A–F; merges EDA, linear_trees and neural_network,
                 runs the one-time 2019+ test evaluation)
                 neural_network.ipynb (overfitting diagnosis of the earlier 8-week MLP, then MLP/CNN × 4 spaces
                 × 8 L2 values; writes results/nn_cv_results.csv and figures/nn_*.png)
report/          report.tex (XeLaTeX skeleton)
slides/          outline.md
tests/           pytest suite
figures/         generated figures
```

## Contributing

Open a pull request against `main`. Run `pytest` before pushing, and add a test with any change to `src/data.py` or `src/features.py`.
