import numpy as np
import pandas as pd
import pytest

from src.features import (
    CORE_FEATURES,
    OPTIONAL_FEATURES,
    TARGET,
    assert_no_leakage,
    build_weekly,
)


def make_daily(n_weeks=30, seed=0, start="2000-01-03"):
    """Synthetic daily panel: Mon-Fri business days, all factor columns + VIX."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n_weeks * 5)
    df = pd.DataFrame(
        {c: rng.normal(0, 0.01, len(idx)) for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]},
        index=idx,
    )
    df["RF"] = 0.0001
    df["VIXCLS"] = 15 + rng.random(len(idx)) * 10
    df["T10Y3M"] = 1.0
    df["BAA10Y"] = 2.0
    return df


def test_weekly_index_is_friday_and_rv_matches_formula():
    daily = make_daily()
    full0 = build_weekly(daily, with_optional=False, dropna=False)
    assert (full0.index.day_of_week == 4).all()
    first = daily.loc["2000-01-03":"2000-01-07"]
    r = first["Mkt-RF"] + first["RF"]
    rv = np.sqrt(252 / 5 * (r**2).sum())
    full = build_weekly(daily, with_optional=False, dropna=False)
    assert full.loc["2000-01-07", "lrv_1w"] == pytest.approx(np.log(rv))


def test_target_is_next_week_lrv_and_no_leak():
    wk = build_weekly(make_daily(), with_optional=False)
    assert_no_leakage(wk)
    full = build_weekly(make_daily(), with_optional=False, dropna=False)
    assert full[TARGET].iloc[:-1].tolist() == pytest.approx(full["lrv_1w"].iloc[1:].tolist())


def test_core_feature_count_and_columns():
    wk = build_weekly(make_daily(), with_optional=False)
    assert len(CORE_FEATURES) == 14
    assert all(c in wk.columns for c in CORE_FEATURES)
    assert not any(c in wk.columns for c in OPTIONAL_FEATURES)


def test_optional_features_added():
    wk = build_weekly(make_daily(), with_optional=True)
    assert all(c in wk.columns for c in OPTIONAL_FEATURES)


def test_short_week_dropped_and_gap_not_bridged():
    daily = make_daily(n_weeks=30)
    # leave only 2 trading days in week 2000-02-07..02-11 -> week dropped
    drop = daily.loc["2000-02-09":"2000-02-11"].index
    daily = daily.drop(drop)
    full = build_weekly(daily, with_optional=False, dropna=False)
    assert pd.Timestamp("2000-02-11") in full.index
    assert np.isnan(full.loc["2000-02-11", "lrv_1w"])
    wk = build_weekly(daily, with_optional=False)
    assert pd.Timestamp("2000-02-11") not in wk.index
    # target of the week before the gap is NaN -> dropped; no sample uses the gap week
    assert pd.Timestamp("2000-02-04") not in wk.index


def test_vix_is_last_value_of_week_and_vrp_units():
    daily = make_daily()
    full = build_weekly(daily, with_optional=False, dropna=False)
    v = daily.loc["2000-01-03":"2000-01-07", "VIXCLS"].iloc[-1]
    assert full.loc["2000-01-07", "lvix"] == pytest.approx(np.log(v))
    rv = np.exp(full.loc["2000-01-07", "lrv_1w"])
    assert full.loc["2000-01-07", "vrp"] == pytest.approx((v / 100) ** 2 - rv**2)


def test_returns_and_leverage_features():
    daily = make_daily()
    full = build_weekly(daily, with_optional=False, dropna=False)
    w = daily.loc["2000-01-03":"2000-01-07"]
    r = w["Mkt-RF"] + w["RF"]
    assert full.loc["2000-01-07", "ret_1w"] == pytest.approx((1 + r).prod() - 1)
    assert full.loc["2000-01-07", "neg_ret_1w"] == pytest.approx(min((1 + r).prod() - 1, 0))
    assert full.loc["2000-01-07", "max_abs_ret"] == pytest.approx(r.abs().max())


def test_assert_no_leakage_catches_target_in_features():
    wk = build_weekly(make_daily(), with_optional=False)
    bad = wk.copy()
    bad["lrv_1w"] = bad[TARGET]  # feature now equals the target
    with pytest.raises(AssertionError):
        assert_no_leakage(bad)
