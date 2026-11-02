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
- Walk-forward CV is `TimeSeriesSplit(n_splits=5, gap=1)` (`gap=4` for a 4-week target); the main metric is MSE on log RV, with R² measured against the training-mean forecast.

## Models and feature spaces

3 models × 4 feature spaces × 6 regularisation values = 72 models (`src/transforms.py`, `src/evaluate.py`).

| Space | Ridge (λ = 1e-3 … 100) | KNN (k = 1, 5, 15, 40, 80, 160) | MLP (α = 1e-5 … 1) |
|---|---|---|---|
| Z0 | 14 standardised features | 14 standardised features | 1 hidden layer (64) |
| Z1 | quadratic polynomial (119 dims) | PCA, 90% variance | 2 hidden layers |
| Z2 | cubic polynomial (679 dims) | K-means distances (8 clusters) | 3 hidden layers |
| Z3 | PCA → quadratic polynomial | core 5 features → quadratic → PCA | quadratic input + 2 hidden layers |

MLP results are averaged over 3 seeds with early stopping. Every transform sits inside the `Pipeline`, so it is fitted on training folds only. `final_test` scores the 2019+ test period and is meant to be called once, after model selection.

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

# 72-model walk-forward grid + baselines -> report/grid_results.csv, report/baseline_results.csv
PYTHONPATH=. .venv/bin/python scripts/run_grid.py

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
  transforms.py  Z0–Z3 pipelines for Ridge, KNN and MLP
  evaluate.py    walk-forward CV, metrics, baselines, 72-model grid, final test
scripts/         build_dataset.py, plot_rv.py, run_grid.py
notebooks/       final_project.ipynb (sections A–F skeleton; calls src/)
report/          report.tex (XeLaTeX skeleton), grid_results.csv, baseline_results.csv
slides/          outline.md
tests/           pytest suite
figures/         generated figures
```

## Contributing

Open a pull request against `main`. Run `pytest` before pushing, and add a test with any change to `src/data.py` or `src/features.py`.
