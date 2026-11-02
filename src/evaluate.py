"""Walk-forward CV, metrics, baselines and the 72-row results table."""
import logging
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline

from src.features import CORE_FEATURES, TARGET
from src.transforms import REG_GRIDS, SPACES, make_pipeline

log = logging.getLogger(__name__)

TEST_START = pd.Timestamp("2019-01-01")
N_SPLITS = 5
HAR_FEATURES = ["lrv_1w", "lrv_4w", "lrv_12w"]


def mse(y_true, y_pred) -> float:
    return float(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def r2_vs_train_mean(y_true, y_pred, y_train) -> float:
    """1 - SSE(model) / SSE(training-mean forecast): 0 means no better than the training mean."""
    y_true = np.asarray(y_true)
    sse = ((y_true - np.asarray(y_pred)) ** 2).sum()
    sse_ref = ((y_true - np.mean(y_train)) ** 2).sum()
    return float(1 - sse / sse_ref)


def split_train_test(weekly: pd.DataFrame, test_start: pd.Timestamp = TEST_START) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split: train/validation before test_start, test from test_start on."""
    return weekly[weekly.index < test_start], weekly[weekly.index >= test_start]


def make_splitter(gap: int = 1, n_splits: int = N_SPLITS) -> TimeSeriesSplit:
    """Walk-forward splitter; gap = 1 for the 1-week target (4 for a 4-week target)."""
    return TimeSeriesSplit(n_splits=n_splits, gap=gap)


class _RandomWalk:
    """Predicts next week's log RV with this week's log RV."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.asarray(X["lrv_1w"])

    def get_params(self, deep=True):
        return {}


def _baseline_estimators() -> dict:
    har = Pipeline([
        ("cols", ColumnTransformer([("c", "passthrough", HAR_FEATURES)], remainder="drop")),
        ("ols", LinearRegression()),
    ])
    return {"random_walk": _RandomWalk(), "har_ols": har, "train_mean": DummyRegressor(strategy="mean")}


def _fold_scores(est, X: pd.DataFrame, y: pd.Series, splitter: TimeSeriesSplit) -> dict:
    rows = []
    for tr, va in splitter.split(X):
        m = clone(est) if hasattr(est, "get_params") and est.get_params() else est
        m.fit(X.iloc[tr], y.iloc[tr])
        p_tr, p_va = m.predict(X.iloc[tr]), m.predict(X.iloc[va])
        rows.append({
            "train_mse": mse(y.iloc[tr], p_tr),
            "val_mse": mse(y.iloc[va], p_va),
            "train_r2": r2_vs_train_mean(y.iloc[tr], p_tr, y.iloc[tr]),
            "val_r2": r2_vs_train_mean(y.iloc[va], p_va, y.iloc[tr]),
            "val_mae": mae(y.iloc[va], p_va),
        })
    df = pd.DataFrame(rows)
    out = df.mean().to_dict()
    out["train_mse_std"], out["val_mse_std"] = df["train_mse"].std(), df["val_mse"].std()
    return out


def cv_scores(model: str, space: str, reg: float, train: pd.DataFrame, features: Sequence[str] = CORE_FEATURES,
              gap: int = 1) -> dict:
    """Walk-forward CV means (and std of MSE) of one pipeline on the training period."""
    return _fold_scores(make_pipeline(model, space, reg), train[list(features)], train[TARGET], make_splitter(gap))


def baseline_scores(train: pd.DataFrame, features: Sequence[str] = CORE_FEATURES, gap: int = 1) -> pd.DataFrame:
    """Random-walk, HAR-OLS and training-mean baselines under the same CV as the grid."""
    rows = []
    for name, est in _baseline_estimators().items():
        rows.append({"model": name, **_fold_scores(est, train[list(features)], train[TARGET], make_splitter(gap))})
    return pd.DataFrame(rows)


def _one(model, space, reg, train, features, gap) -> dict:
    s = cv_scores(model, space, reg, train, features, gap)
    log.info("%s %s reg=%g val_mse=%.4f train_mse=%.4f", model, space, reg, s["val_mse"], s["train_mse"])
    return {"model": model, "space": space, "reg": reg, **s}


def run_grid(weekly: pd.DataFrame, grids: Mapping[str, Sequence] = REG_GRIDS, spaces: Sequence[str] = SPACES,
             features: Sequence[str] = CORE_FEATURES, gap: int = 1, n_jobs: int = -1) -> pd.DataFrame:
    """Fit 3 models x 4 spaces x 6 regularisation values; return train/val MSE and R2 per row.

    Only the training period (before TEST_START) is used.
    """
    train, _ = split_train_test(weekly)
    jobs = [(m, z, r) for m, regs in grids.items() for z in spaces for r in regs]
    log.info("grid: %d models on %d training weeks", len(jobs), len(train))
    rows = Parallel(n_jobs=n_jobs)(delayed(_one)(m, z, r, train, features, gap) for m, z, r in jobs)
    return pd.DataFrame(rows)


def final_test(weekly: pd.DataFrame, model: str, space: str, reg: float,
               features: Sequence[str] = CORE_FEATURES) -> dict:
    """Fit on all training weeks and score once on the test period. Call after model selection only."""
    train, test = split_train_test(weekly)
    pipe = make_pipeline(model, space, reg).fit(train[list(features)], train[TARGET])
    pred = pipe.predict(test[list(features)])
    out = {
        "model": model, "space": space, "reg": reg, "n_train": len(train), "n_test": len(test),
        "test_mse": mse(test[TARGET], pred), "test_mae": mae(test[TARGET], pred),
        "test_r2": r2_vs_train_mean(test[TARGET], pred, train[TARGET]),
    }
    log.info("TEST %s", out)
    return out
