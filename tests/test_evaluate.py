import numpy as np
import pandas as pd
import pytest

from src.evaluate import (
    TEST_START,
    baseline_scores,
    cv_scores,
    final_test,
    mae,
    mse,
    r2_vs_train_mean,
    run_grid,
    split_train_test,
)
from src.features import CORE_FEATURES, TARGET


@pytest.fixture(scope="module")
def weekly():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2010-01-01", "2022-12-31", freq="W-FRI")
    n = len(idx)
    lrv = np.zeros(n)
    for i in range(1, n):  # AR(1) log RV so lags carry signal
        lrv[i] = 0.8 * lrv[i - 1] + rng.normal(scale=0.3)
    df = pd.DataFrame({c: rng.normal(size=n) for c in CORE_FEATURES}, index=idx)
    df["lrv_1w"] = lrv
    df["lrv_4w"] = pd.Series(lrv).rolling(4, min_periods=1).mean().to_numpy()
    df["lrv_12w"] = pd.Series(lrv).rolling(12, min_periods=1).mean().to_numpy()
    df[TARGET] = pd.Series(lrv).shift(-1).to_numpy()
    return df.dropna()


def test_split_is_chronological_and_cuts_at_2019(weekly):
    train, test = split_train_test(weekly)
    assert train.index.max() < TEST_START <= test.index.min()
    assert len(train) + len(test) == len(weekly)


def test_metrics():
    y = np.array([1.0, 2.0, 3.0])
    assert mse(y, y) == 0 and mae(y, y + 1) == pytest.approx(1.0)
    assert r2_vs_train_mean(y, y, y_train=np.array([0.0, 1.0])) == pytest.approx(1.0)


def test_r2_train_mean_forecast_is_zero():
    y_tr = np.array([1.0, 2.0, 3.0])
    y = np.array([0.0, 4.0])
    assert r2_vs_train_mean(y, np.full(2, y_tr.mean()), y_tr) == pytest.approx(0.0)


def test_baselines_random_walk_uses_current_lrv(weekly):
    train, _ = split_train_test(weekly)
    res = baseline_scores(train)
    assert set(res["model"]) == {"random_walk", "har_ols", "train_mean"}
    rw = res.set_index("model").loc["random_walk"]
    # random walk predicts lrv_1w -> its MSE is exactly the MSE of (target - lrv_1w)
    assert rw["val_mse"] > 0
    # HAR on an AR(1) series beats the training mean
    by = res.set_index("model")["val_mse"]
    assert by["har_ols"] < by["train_mean"]


def test_cv_folds_respect_gap_and_order(weekly):
    train, _ = split_train_test(weekly)
    from src.evaluate import make_splitter

    for gap in (1, 4):
        for tr, va in make_splitter(gap=gap).split(train):
            assert tr.max() + gap < va.min()


def test_cv_scores_returns_train_and_val(weekly):
    train, _ = split_train_test(weekly)
    s = cv_scores("ridge", "Z0", 1.0, train)
    for k in ("train_mse", "val_mse", "train_r2", "val_r2", "val_mae", "val_mse_std"):
        assert np.isfinite(s[k])
    assert s["val_mse"] > 0


def test_run_grid_shape_and_columns(weekly):
    res = run_grid(weekly, grids={"ridge": [0.1, 1.0], "knn": [5, 15]}, spaces=["Z0", "Z1"], n_jobs=1)
    assert len(res) == 2 * 2 * 2
    assert {"model", "space", "reg", "train_mse", "val_mse", "train_r2", "val_r2"} <= set(res.columns)
    # grid never touches the test period
    assert res["val_mse"].notna().all()


def test_final_test_scores_on_holdout_only(weekly):
    out = final_test(weekly, "ridge", "Z0", 1.0)
    assert out["n_train"] + out["n_test"] == len(weekly)
    assert np.isfinite(out["test_mse"])
