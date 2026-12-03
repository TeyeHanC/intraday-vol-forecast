"""Returns, realized volatility, regression target and top-decile label.

Definitions (project description, Section 2):
    r_t       = log(P_t / P_{t-1})                    one-minute log return
    RV_{t,H}  = sqrt( sum_{j=1..H} r_{t+j}^2 )        future realized volatility
    y_{t,H}   = log(RV_{t,H} + eps)                   regression target

All of these are computed inside a single trading day, so a window never crosses
the close or the overnight gap (data-preparation step 7). A window that contains
a missing trade minute is NaN, because gaps are not forward-filled (decision D8).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def _day_key(index: pd.DatetimeIndex) -> np.ndarray:
    return index.normalize().asi8


def log_returns(price: pd.Series) -> pd.Series:
    """One-minute log return within each day. The first bar of a day is NaN
    (no overnight return), and a return is NaN if either price is missing."""
    day = pd.Series(_day_key(price.index), index=price.index)
    prev = price.groupby(day).shift(1)
    r = np.log(price / prev)
    return r.replace([np.inf, -np.inf], np.nan)


def future_rv(r: pd.Series, horizon: int) -> pd.Series:
    """RV_{t,H}: root of the sum of squared returns over t+1 .. t+H.

    NaN when any of those H returns is missing or the window would run past the
    last bar of the day.
    """
    day = pd.Series(_day_key(r.index), index=r.index)
    sq = r**2
    window_sum = sq.groupby(day).transform(
        lambda s: s.rolling(horizon, min_periods=horizon).sum()
    )
    fwd = window_sum.groupby(day).shift(-horizon)
    return np.sqrt(fwd.clip(lower=0.0))


def log_rv(rv: pd.Series, eps: float = config.EPS) -> pd.Series:
    """Regression target y = log(RV + eps)."""
    return np.log(rv + eps)


def top_decile_threshold(rv_train: pd.Series, q: float = config.HIGH_VOL_QUANTILE) -> float:
    """Threshold for the high-volatility class, from TRAINING data only (decision D1)."""
    return float(rv_train.dropna().quantile(q))


def high_vol_label(rv: pd.Series, threshold: float) -> pd.Series:
    """1.0 if RV is at or above the threshold, 0.0 below, NaN where RV is NaN."""
    out = (rv >= threshold).astype(float)
    out[rv.isna()] = np.nan
    return out


def fill_price_within_day(price: pd.Series) -> pd.Series:
    """Carry the last trade price forward inside each day (decision D8).

    A minute with no trade bar means no trade happened, so the last price still
    stands and the one-minute return is 0. Uses past prices only. The fill never
    crosses a day boundary, so the first bars of a day before the first trade stay NaN.
    """
    day = pd.Series(_day_key(price.index), index=price.index)
    return price.groupby(day).ffill()


def gap_in_window(missing: pd.Series, horizon: int) -> pd.Series:
    """1.0 if any bar among t .. t+H has no trade (the window that determines RV_{t,H}), 0.0 if none, NaN where the
    window runs past the day. Used for the strict-window sensitivity: rows with 0.0 have the same target with or
    without carrying prices forward."""
    day = pd.Series(_day_key(missing.index), index=missing.index)
    n = missing.astype(float).groupby(day).transform(lambda s: s.rolling(horizon + 1, min_periods=horizon + 1).sum())
    fwd = n.groupby(day).shift(-horizon)
    return (fwd > 0).astype(float).where(fwd.notna())


def past_return_count(r: pd.Series, horizon: int) -> pd.Series:
    """Number of finite one-minute returns among the last H bars of the same day (bars t-H+1 .. t). Equals H when the
    historical-volatility baseline really sees a full H-minute window; smaller at the open or for a late first trade.
    An audit field, never a predictor (review R22)."""
    day = pd.Series(_day_key(r.index), index=r.index)
    ok = r.notna().astype(float)
    return ok.groupby(day).transform(lambda s: s.rolling(horizon, min_periods=1).sum())


def build_targets(
    grid: pd.DataFrame,
    horizons=config.HORIZONS,
    price_col: str = "t_close",
    eps: float = config.EPS,
    fill_gaps: bool = config.FILL_GAPS,
) -> pd.DataFrame:
    """Targets for one asset on the RTH minute grid.

    Columns: ret_1 (r_t, a feature input too), then for each H: rv_H and y_H.
    The top-decile label is NOT built here because its threshold must be fit on
    the training part of each fold.

    ``fill_gaps=True`` (default) forward-fills missing trade minutes within the day.
    ``fill_gaps=False`` leaves gaps, which makes every window touching a gap NaN;
    on sparse assets such as TGP and USX that removes almost all samples
    (docs/QUESTIONS.md D8), so use it only as a sensitivity check.
    """
    price = grid[price_col]
    missing = price.isna()
    if fill_gaps:
        price = fill_price_within_day(price)
    if "in_session" in grid:
        price = price.where(grid["in_session"])     # no price after a file's last observed bar (review R7)
    r = log_returns(price)
    out = pd.DataFrame({"ret_1": r}, index=grid.index)
    for h in horizons:
        rv = future_rv(r, h)
        out[f"rv_{h}"] = rv
        out[f"y_{h}"] = log_rv(rv, eps)
        out[f"gap_{h}"] = gap_in_window(missing, h)
        out[f"nret_{h}"] = past_return_count(r, h)
    return out
