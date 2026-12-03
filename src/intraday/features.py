"""Predictors for one asset on its RTH minute grid (project description, Section 4).

Timing convention: bar ``t`` is labelled by the start of the minute and its values are known at
the end of that minute. A predictor at ``t`` uses bars ``<= t`` only; the target uses bars
``t+1 .. t+H``. Every window is computed inside one trading day (no overnight carry) and uses the
bars available so far, so at the open a window is shorter than its nominal length. The calendar
group carries ``mso`` (minutes since open) so a model can tell.

Each trading day on the grid has exactly 390 one-minute bars, so a feature is computed on a
``(days, 390)`` array. This makes rolling windows exact and fast.

Groups (docs/FEATURE_MATRIX.md section B):
    price_vol  P1  returns, past realized volatility, ranges, distance from highs/lows, vol ratios
    activity   P2  volume/value/ticks, rolling sums and means, acceleration, time-of-day volume, gap flags (P7)
    quote      P3  spread, midpoint returns, bid/ask imbalance, quote activity, quote age
    calendar   P4  minutes since open, day of week, time-of-day terms
Cross-asset features (P5) live in ``cross_asset.py`` because they need all assets at once.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config, targets

N_BARS = 390  # 09:30 .. 15:59

@dataclass(frozen=True)
class WindowConfig:
    """Rolling-window sizes (minutes) used by the predictor groups. The project description asks to experiment with them.
    1, 5, 15 and 30 are always present for returns and past RV (required by the description, the baseline and the
    cross-asset predictors); the configurations differ in the extra and the larger windows."""
    ret: tuple = (1, 5, 15, 30)
    vol: tuple = (1, 5, 15, 30, 60)
    rng: tuple = (5, 15, 30, 60)
    act_sum: tuple = (5, 15, 30, 60)
    act_ma: tuple = (5, 30)
    quote: tuple = (5, 15, 30)


WINDOW_CONFIGS = {
    "base": WindowConfig(),
    "short": WindowConfig(vol=(1, 5, 15, 30), rng=(5, 15), act_sum=(5, 15), act_ma=(5,), quote=(5, 15)),
    "long": WindowConfig(vol=(1, 5, 15, 30, 60, 120), rng=(5, 15, 30, 60, 120), act_sum=(5, 15, 30, 60, 120),
                         act_ma=(5, 30, 60), quote=(5, 15, 30, 60)),
}
BASE = WINDOW_CONFIGS["base"]
TOD_BUCKET = 5          # minutes per time-of-day bucket for the volume baseline


# ---------------------------------------------------------------------------
# array helpers on (days, 390)

def _to_2d(values) -> np.ndarray:
    a = np.asarray(values, dtype=float)
    if a.size % N_BARS:
        raise ValueError(f"grid length {a.size} is not a multiple of {N_BARS}; expected full RTH days")
    return a.reshape(-1, N_BARS)


def _shift(x: np.ndarray, k: int) -> np.ndarray:
    """Value k bars earlier in the same day; NaN where it falls before the open."""
    if k <= 0:
        return x.copy()
    out = np.full_like(x, np.nan)
    out[:, k:] = x[:, :-k]
    return out


def _cum(x: np.ndarray, w: int):
    v = np.where(np.isnan(x), 0.0, x)
    c = (~np.isnan(x)).astype(float)
    cs, cc = np.cumsum(v, axis=1), np.cumsum(c, axis=1)
    pad = np.zeros((x.shape[0], w))
    cs_lag = np.concatenate([pad, cs], axis=1)[:, : x.shape[1]]
    cc_lag = np.concatenate([pad, cc], axis=1)[:, : x.shape[1]]
    return cs - cs_lag, cc - cc_lag


def _roll_sum(x: np.ndarray, w: int) -> np.ndarray:
    """Sum over the last w bars of the day (bars so far at the open); NaN if none observed."""
    s, c = _cum(x, w)
    return np.where(c > 0, s, np.nan)


def _roll_mean(x: np.ndarray, w: int) -> np.ndarray:
    s, c = _cum(x, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, s / c, np.nan)


def _roll_std(x: np.ndarray, w: int) -> np.ndarray:
    m = _roll_mean(x, w)
    m2 = _roll_mean(x * x, w)
    return np.sqrt(np.clip(m2 - m * m, 0.0, None))


def _roll_ext(x: np.ndarray, w: int, how: str) -> np.ndarray:
    r = pd.DataFrame(x.T).rolling(w, min_periods=1)
    return (r.max() if how == "max" else r.min()).to_numpy().T


def _ffill(x: np.ndarray) -> np.ndarray:
    return pd.DataFrame(x.T).ffill().to_numpy().T


def _since_last(observed: np.ndarray) -> np.ndarray:
    """Bars since the last True in ``observed`` within the day (0 where True now);
    NaN before the first True of the day."""
    out = np.full(observed.shape, np.nan)
    for d in range(observed.shape[0]):
        last = None
        row = observed[d]
        for t in range(observed.shape[1]):
            if row[t]:
                last = t
            if last is not None:
                out[d, t] = t - last
    return out


def _frame(cols: dict[str, np.ndarray], index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({k: v.ravel().astype("float32") for k, v in cols.items()}, index=index)


def _log_rv(r2: np.ndarray, w: int, eps: float) -> np.ndarray:
    """log of past realized volatility: sqrt(w * mean(r^2)) over the last w returns (all of them
    once the window is full, the available ones at the open), so it is on the same scale as RV_{t,H}."""
    ms = _roll_mean(r2, w)
    return np.log(np.sqrt(w * ms) + eps)


# ---------------------------------------------------------------------------
# P1: price and volatility

def price_vol(grid: pd.DataFrame, eps: float = config.EPS, win: WindowConfig = BASE) -> pd.DataFrame:
    price = targets.fill_price_within_day(grid["t_close"])
    in_session = grid["in_session"].to_numpy(dtype=bool) if "in_session" in grid else np.ones(len(grid), dtype=bool)
    price = price.where(in_session)                       # no carried price after a file's last observed bar (review R21)
    p = _to_2d(price)
    r = _to_2d(targets.log_returns(price))
    r2 = r * r
    high = _to_2d(grid["t_high"]) if "t_high" in grid else p
    low = _to_2d(grid["t_low"]) if "t_low" in grid else p
    high = np.where(np.isnan(high), p, high)     # no trade in the minute: the range is the last price
    low = np.where(np.isnan(low), p, low)

    cols: dict[str, np.ndarray] = {}
    for w in win.ret:
        cols[f"ret_{w}"] = r if w == 1 else _roll_sum(r, w)
    lrv = {}
    for w in win.vol:
        lrv[w] = np.log(np.abs(r) + eps) if w == 1 else _log_rv(r2, w, eps)
        cols[f"lrv_{w}"] = lrv[w]
    for w in win.rng:
        hi, lo = _roll_ext(high, w, "max"), _roll_ext(low, w, "min")
        cols[f"range_{w}"] = (hi - lo) / p
        cols[f"dist_high_{w}"] = np.log(p / hi)       # <= 0
        cols[f"dist_low_{w}"] = np.log(p / lo)        # >= 0
    cols["lvr_5_30"] = lrv[5] - lrv[30]               # log of the ratio of short to long volatility
    if 60 in lrv:
        cols["lvr_15_60"] = lrv[15] - lrv[60]
    out_of_session = _to_2d((~in_session).astype(float)).astype(bool)
    for k in cols:                                          # a trailing window can stay finite after the feed ended; mask it explicitly
        cols[k] = np.where(out_of_session, np.nan, cols[k])
    return _frame(cols, grid.index)


# ---------------------------------------------------------------------------
# P2: trading activity, plus the gap flags (P7)

def activity(grid: pd.DataFrame, win: WindowConfig = BASE) -> pd.DataFrame:
    vol = _to_2d(grid["t_volume"].fillna(0.0))
    val = _to_2d(grid["t_value"].fillna(0.0))
    tck = _to_2d(grid["t_ticks"].fillna(0.0))
    present = ~_to_2d(grid["trade_missing"].astype(float)).astype(bool) if "trade_missing" in grid else ~np.isnan(_to_2d(grid["t_close"]))

    cols: dict[str, np.ndarray] = {}
    for name, x in (("lvol", vol), ("lval", val), ("ltick", tck)):
        cols[f"{name}_1"] = np.log1p(x)
        for w in win.act_sum:
            cols[f"{name}_sum_{w}"] = np.log1p(_roll_sum(x, w))
        for w in win.act_ma:
            cols[f"{name}_ma_{w}"] = np.log1p(_roll_mean(x, w))
    ma = {w: _roll_mean(vol, w) for w in (5, 15, 30, 60)}
    cols["vol_accel_5_30"] = np.log((ma[5] + 1.0) / (ma[30] + 1.0))
    cols["vol_accel_15_60"] = np.log((ma[15] + 1.0) / (ma[60] + 1.0))
    cols["trade_missing"] = (~present).astype(float)
    cols["mins_since_trade"] = _since_last(present)
    return _frame(cols, grid.index)


# ---------------------------------------------------------------------------
# P3: quotes and liquidity

def quote(grid: pd.DataFrame, eps: float = config.EPS, win: WindowConfig = BASE) -> pd.DataFrame:
    bid, ask = _to_2d(grid["b_close"]), _to_2d(grid["a_close"])
    ok = (bid > 0) & (ask > 0) & (ask >= bid)       # crossed or missing quotes are treated as no update
    observed = ok
    bid = _ffill(np.where(ok, bid, np.nan))
    ask = _ffill(np.where(ok, ask, np.nan))
    mid = (bid + ask) / 2.0
    spread = (ask - bid) / mid * 1e4                # relative spread in basis points

    cols: dict[str, np.ndarray] = {"spread_bp": spread}
    for w in win.quote:
        cols[f"spr_ma_{w}"] = _roll_mean(spread, w)
        cols[f"spr_sd_{w}"] = _roll_std(spread, w)
        cols[f"spr_max_{w}"] = _roll_ext(spread, w, "max")
    for k in (1, 5, 15):
        cols[f"spr_chg_{k}"] = spread - _shift(spread, k)
        cols[f"mret_{k}"] = np.log(mid / _shift(mid, k))
    mr = np.log(mid / _shift(mid, 1))
    for w in win.quote:
        cols[f"lmrv_{w}"] = _log_rv(mr * mr, w, eps)

    bv, av = _to_2d(grid["b_volume"].fillna(0.0)), _to_2d(grid["a_volume"].fillna(0.0))
    bt, at = _to_2d(grid["b_ticks"].fillna(0.0)), _to_2d(grid["a_ticks"].fillna(0.0))

    def imb(b, a):
        tot = b + a
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(tot > 0, (b - a) / tot, 0.0)

    cols["qimb_1"] = imb(bv, av)
    for w in win.quote:
        cols[f"qimb_{w}"] = imb(_roll_sum(bv, w), _roll_sum(av, w))
        cols[f"qtimb_{w}"] = imb(_roll_sum(bt, w), _roll_sum(at, w))
        cols[f"lq_ticks_{w}"] = np.log1p(_roll_sum(bt + at, w))
    cols["q_age"] = _since_last(observed)
    return _frame(cols, grid.index)


# ---------------------------------------------------------------------------
# P4: calendar

def calendar(index: pd.DatetimeIndex) -> pd.DataFrame:
    local = index.tz_convert(config.TIMEZONE) if index.tz is not None else index
    mso = (local.hour * 60 + local.minute - 570).to_numpy(dtype=float)     # 0 at 09:30
    frac = mso / N_BARS
    cols = {
        "mso": mso,
        "lmso": np.log1p(mso),
        "lmtc": np.log1p(N_BARS - 1 - mso),                              # minutes to the close
    }
    for k in (1, 2, 3):
        cols[f"tod_sin{k}"] = np.sin(2 * np.pi * k * frac)
        cols[f"tod_cos{k}"] = np.cos(2 * np.pi * k * frac)
    dow = np.asarray(local.day_of_week)
    for d in range(5):
        cols[f"dow_{d}"] = (dow == d).astype(float)
    return pd.DataFrame({k: np.asarray(v, dtype="float32") for k, v in cols.items()}, index=index)


# ---------------------------------------------------------------------------
# assembly and groups

GROUP_PATTERNS = {
    "price_vol": r"^(ret_|lrv_|range_|dist_|lvr_)",
    "activity": r"^(lvol|lval|ltick|vol_accel|trade_missing|mins_since_trade)",
    "quote": r"^(spread_bp|spr_|mret_|lmrv_|qimb|qtimb|lq_ticks|q_age)",
    "calendar": r"^(mso|lmso|lmtc|tod_|dow_)",
    "cross": r"^x",
}


def feature_groups(columns) -> dict[str, list[str]]:
    """Assign each column to exactly one predictor group."""
    out: dict[str, list[str]] = {g: [] for g in GROUP_PATTERNS}
    for c in columns:
        hits = [g for g, pat in GROUP_PATTERNS.items() if re.match(pat, c)]
        if len(hits) != 1:
            raise ValueError(f"column {c!r} matches groups {hits}")
        out[hits[0]].append(c)
    return out


def build_asset_features(grid: pd.DataFrame, win: WindowConfig = BASE) -> pd.DataFrame:
    """Own-asset predictors (groups price_vol, activity, quote, calendar) with the window sizes of ``win``."""
    return pd.concat([price_vol(grid, win=win), activity(grid, win=win), quote(grid, win=win), calendar(grid.index)], axis=1)
