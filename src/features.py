"""Weekly aggregation, feature and target construction, leakage checks."""
import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

TARGET = "target_lrv_next"
CORE_FEATURES = [
    "lrv_1w", "lrv_4w", "lrv_12w", "lvix", "vrp", "ret_1w", "ret_4w", "neg_ret_1w", "max_abs_ret",
    "lrv_smb", "lrv_hml", "lrv_rmw", "lrv_cma", "lrv_mom",
]
OPTIONAL_FEATURES = ["term_spread", "credit_spread"]
MIN_TRADING_DAYS = 3
FACTOR_RV = {"lrv_smb": "SMB", "lrv_hml": "HML", "lrv_rmw": "RMW", "lrv_cma": "CMA", "lrv_mom": "Mom"}


def _log_rv(daily_ret: pd.Series, min_days: int = MIN_TRADING_DAYS) -> pd.Series:
    """Weekly log annualised realised volatility; weeks with < min_days observations -> NaN."""
    g = daily_ret.groupby(pd.Grouper(freq="W-FRI"))
    n = g.count()
    ss = g.apply(lambda s: (s**2).sum())
    rv = np.sqrt(252.0 / n.where(n >= min_days) * ss)
    return np.log(rv)


def build_weekly(daily: pd.DataFrame, with_optional: bool = True, dropna: bool = True) -> pd.DataFrame:
    """Daily panel -> one row per W-FRI week with features known at week t and target = log RV of week t+1.

    Weeks with fewer than MIN_TRADING_DAYS trading days are NaN and stay NaN (rolling windows and the
    target are computed on the full weekly calendar, so a gap is never bridged). dropna=False keeps the
    full calendar for inspection; dropna=True returns only complete rows.
    """
    r = daily["Mkt-RF"] + daily["RF"]
    g = r.groupby(pd.Grouper(freq="W-FRI"))
    n_days = g.count()
    valid = n_days >= MIN_TRADING_DAYS

    out = pd.DataFrame(index=n_days.index)
    out["lrv_1w"] = _log_rv(r)
    out["lrv_4w"] = out["lrv_1w"].rolling(4).mean()
    out["lrv_12w"] = out["lrv_1w"].rolling(12).mean()

    vix_last = daily["VIXCLS"].groupby(pd.Grouper(freq="W-FRI")).last().where(valid)
    out["lvix"] = np.log(vix_last)
    out["vrp"] = (vix_last / 100.0) ** 2 - np.exp(out["lrv_1w"]) ** 2

    out["ret_1w"] = g.apply(lambda s: (1 + s).prod() - 1).where(valid)
    out["ret_4w"] = (1 + out["ret_1w"]).rolling(4).apply(np.prod, raw=True) - 1
    out["neg_ret_1w"] = out["ret_1w"].clip(upper=0)
    out["max_abs_ret"] = g.apply(lambda s: s.abs().max()).where(valid)

    for col, fac in FACTOR_RV.items():
        out[col] = _log_rv(daily[fac])

    if with_optional:
        for col, src in (("term_spread", "T10Y3M"), ("credit_spread", "BAA10Y")):
            out[col] = daily[src].groupby(pd.Grouper(freq="W-FRI")).last().where(valid)

    out[TARGET] = out["lrv_1w"].shift(-1)

    if dropna:
        before = len(out)
        out = out.replace([np.inf, -np.inf], np.nan).dropna()
        log.info("weekly panel: %d rows kept of %d calendar weeks (%s .. %s)", len(out), before, out.index[0].date(), out.index[-1].date())
    return out


def assert_no_leakage(weekly: pd.DataFrame) -> None:
    """Target must be next week's lrv_1w and must not appear (or be copied) in any feature column."""
    feats = [c for c in weekly.columns if c != TARGET]
    assert TARGET not in feats
    for c in feats:
        assert not weekly[c].equals(weekly[TARGET]), f"feature {c} is identical to the target"
    # contiguous weeks: target[t] == lrv_1w[t+1] wherever week t+1 is also in the frame
    nxt = weekly["lrv_1w"].shift(-1)
    contiguous = weekly.index.to_series().diff().shift(-1) == pd.Timedelta(days=7)
    both = contiguous & nxt.notna()
    assert np.allclose(weekly.loc[both, TARGET], nxt[both]), "target is not next week's lrv_1w"
