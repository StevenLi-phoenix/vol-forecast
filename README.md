# vol-forecast

Predict next week's log realised volatility of the US stock market from daily data since 1990 (regression task, CS-UY 4563 final project). Question: can a linear model with the right feature transforms match KNN and an MLP, under strict time-series validation?

- **Target**: `target_lrv_next` = log annualised RV of week *t+1*, RV = √(252/n · Σ r²), daily r = Mkt-RF + RF.
- **Samples**: 1,893 weeks (W-FRI), 1990-03-23 to 2026-09-25; weeks with fewer than 3 trading days are dropped and rolling windows never bridge the gap.
- **Features**: 14 core (HAR-style lagged log RV, VIX, variance risk premium, returns, leverage effect, SMB/HML/RMW/CMA/Mom volatility) + 2 optional (term and credit spread). Every feature uses data up to week *t* only.
- **Plan**: 3 models (Ridge, KNN, MLP) × 4 feature spaces (raw + 3 transforms) × 6 regularisation values = 72 models; train/val 1990–2018 with walk-forward CV, test 2019+ evaluated once. Full spec: the [PRD](https://claude.ai/artifact/N2guznjvSsCtGntZyK4fFq).

## Status

| Part | State |
|---|---|
| Data download, parsing, weekly aggregation, features, leakage assertion (`src/data.py`, `src/features.py`) | done, 12 tests |
| Pinned dataset on Hugging Face and Kaggle | done, `v2026.09` |
| Z0–Z3 pipelines (`src/transforms.py`), CV grid (`src/evaluate.py`) | stubs, `NotImplementedError` |
| Notebook, report, slides | not started |

## Quick start

```bash
uv venv .venv && uv pip install -p .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest                                  # unit tests
PYTHONPATH=. .venv/bin/python scripts/build_dataset.py      # download raw -> data/processed/weekly.csv + data/MANIFEST.json
```

`data/processed/weekly.csv` is committed, so the modeling work can start without downloading anything.

## Pinned data

Raw downloads move (Ken French republishes monthly, FRED revises), so the exact files behind every result are pinned and checksummed in `data/MANIFEST.json`.

| Host | Dataset | Pin |
|---|---|---|
| Hugging Face | [`Steven10429/vol-forecast-data`](https://huggingface.co/datasets/Steven10429/vol-forecast-data) | tag `v2026.09` |
| Kaggle | [`lishuyu/vol-forecast-data`](https://www.kaggle.com/datasets/lishuyu/vol-forecast-data) | version 1 |

Both are **private** for now; switch them to public before submitting the data link to Gradescope. Sources: Ken French Data Library (CRSP 202609 release, so the sample ends 2026-09-30) and FRED (`VIXCLS`, `T10Y3M`, `BAA10Y`, downloaded 2026-11-01).

```bash
hf download Steven10429/vol-forecast-data --repo-type dataset --revision v2026.09 --local-dir data/pinned
shasum -a 256 data/pinned/weekly.csv   # compare with data/MANIFEST.json
```

To cut a new version: rerun `scripts/build_dataset.py`, upload to HF, tag it (`hf repos tag create ... v<YYYY.MM>`), and create a new Kaggle version.

## Layout

```
data/raw/        downloads (git-ignored; pinned on HF/Kaggle)
data/processed/  weekly.csv
data/MANIFEST.json
src/             data.py, features.py, transforms.py, evaluate.py
scripts/         build_dataset.py
tests/           pytest
notebooks/       final_project.ipynb (submission notebook, executed)
report/ slides/ figures/
```

## Collaborators

[@xl5718](https://github.com/xl5718) (write access; personal repos have no admin role).
