import numpy as np
import pandas as pd

from intraday import targets


def _day(date, n=390, start="09:30"):
    return pd.date_range(f"{date} {start}", periods=n, freq="1min", tz="America/New_York")


def _price(index, rets):
    """Build a price series whose one-minute log returns are `rets` (rets[0] unused)."""
    p = 100.0 * np.exp(np.cumsum(rets))
    return pd.Series(p, index=index)


def test_log_return_first_bar_of_each_day_is_nan():
    idx = _day("2021-01-04", 5).append(_day("2021-01-05", 5))
    price = pd.Series(np.arange(100.0, 110.0), index=idx)
    r = targets.log_returns(price)
    assert np.isnan(r.iloc[0]) and np.isnan(r.iloc[5])      # no overnight return
    assert np.isclose(r.iloc[1], np.log(101 / 100))
    assert not np.isnan(r.iloc[6])


def test_future_rv_matches_definition():
    idx = _day("2021-01-04", 20)
    rets = np.r_[0.0, np.full(19, 0.001)]
    r = targets.log_returns(_price(idx, rets))
    rv5 = targets.future_rv(r, 5)
    # r_{t+1..t+5} are all 0.001, so RV = sqrt(5) * 0.001
    assert np.isclose(rv5.iloc[2], np.sqrt(5) * 0.001)
    # the last 5 bars cannot have a full future window
    assert rv5.iloc[-5:].isna().all()
    assert rv5.iloc[:-5].notna().all()


def test_future_rv_uses_exactly_the_next_h_returns():
    idx = _day("2021-01-04", 12)
    rets = np.zeros(12)
    rets[5] = 0.01                       # one big return at minute 5
    r = targets.log_returns(_price(idx, rets))
    rv3 = targets.future_rv(r, 3)
    # window of t=2 is returns at 3,4,5 -> includes the big one
    assert np.isclose(rv3.iloc[2], 0.01)
    # window of t=1 is returns at 2,3,4 -> does not
    assert np.isclose(rv3.iloc[1], 0.0)
    # window of t=5 is returns at 6,7,8 -> does not (r_5 is already in the past)
    assert np.isclose(rv3.iloc[5], 0.0)


def test_windows_never_cross_the_close():
    idx = _day("2021-01-04", 10).append(_day("2021-01-05", 10))
    price = pd.Series(100 + np.arange(20.0), index=idx)
    rv = targets.future_rv(targets.log_returns(price), 4)
    day1_tail = rv.iloc[6:10]            # last 4 bars of day 1 have no full window
    assert day1_tail.isna().all()
    assert pd.notna(rv.iloc[5])          # t = bar 5 of day 1 uses returns up to bar 9
    assert pd.notna(rv.iloc[11])         # day 2 is unaffected by day 1


def test_missing_minute_makes_window_nan_not_filled():
    idx = _day("2021-01-04", 12)
    price = pd.Series(100 + np.arange(12.0), index=idx)
    price.iloc[6] = np.nan               # missing trade minute
    rv = targets.future_rv(targets.log_returns(price), 3)
    # returns at 6 and 7 are NaN, so windows touching them are NaN
    assert rv.iloc[3:7].isna().all()
    assert pd.notna(rv.iloc[2])          # window of returns 3..5 is complete
    assert pd.notna(rv.iloc[7])          # window of returns 8..10 is complete


def test_build_targets_fill_gaps_option():
    idx = _day("2021-01-04", 30)
    price = pd.Series(100 + np.sin(np.arange(30)), index=idx)
    price.iloc[10] = np.nan                     # a minute with no trade
    grid = pd.DataFrame({"t_close": price})
    filled = targets.build_targets(grid, horizons=(5,), fill_gaps=True)
    dropped = targets.build_targets(grid, horizons=(5,), fill_gaps=False)
    # the return into the gap minute is 0 when filled (no trade -> price unchanged)
    assert filled["ret_1"].iloc[10] == 0.0
    # windows touching the gap are NaN without filling, valid with filling
    assert dropped["y_5"].iloc[5:10].isna().all()
    assert filled["y_5"].iloc[5:10].notna().all()
    assert filled["y_5"].notna().sum() > dropped["y_5"].notna().sum()


def test_fill_does_not_cross_days_or_use_the_future():
    idx = _day("2021-01-04", 4).append(_day("2021-01-05", 4))
    price = pd.Series([100.0, np.nan, np.nan, 103.0, np.nan, 105.0, np.nan, 107.0], index=idx)
    filled = targets.fill_price_within_day(price)
    assert filled.iloc[1] == 100.0 and filled.iloc[2] == 100.0   # carried from the past
    assert np.isnan(filled.iloc[4])                              # day 2 starts with no price: no carry over
    assert filled.iloc[6] == 105.0


def test_target_is_log_rv_plus_eps():
    rv = pd.Series([0.0, 0.01])
    y = targets.log_rv(rv, eps=1e-8)
    assert np.isfinite(y.iloc[0])
    assert np.isclose(y.iloc[1], np.log(0.01 + 1e-8))


def test_high_vol_threshold_uses_only_training_values():
    train = pd.Series(np.arange(1.0, 101.0))
    thr = targets.top_decile_threshold(train, 0.9)
    assert np.isclose(thr, np.quantile(np.arange(1.0, 101.0), 0.9))
    lab = targets.high_vol_label(pd.Series([thr - 1, thr, thr + 1, np.nan]), thr)
    assert list(lab.iloc[:3]) == [0.0, 1.0, 1.0]
    assert np.isnan(lab.iloc[3])


def test_build_targets_columns():
    idx = _day("2021-01-04", 60)
    price = pd.Series(100 + np.sin(np.arange(60)), index=idx)
    grid = pd.DataFrame({"t_close": price})
    out = targets.build_targets(grid, horizons=(5, 15))
    assert list(out.columns) == ["ret_1", "rv_5", "y_5", "gap_5", "nret_5", "rv_15", "y_15", "gap_15", "nret_15"]
    # The target at t uses returns t+1..t+15, so bar 0 is valid (its own return is not used)
    # and only the last 15 bars have no full window.
    assert out["y_15"].notna().sum() == 60 - 15
    assert out["y_15"].iloc[-15:].isna().all()


def test_no_label_reaches_into_minutes_outside_the_session():
    idx = _day("2021-01-04", 30)
    price = pd.Series(100 + np.sin(np.arange(30)), index=idx)
    price.iloc[25:] = np.nan                       # file ends after bar 24
    grid = pd.DataFrame({"t_close": price, "in_session": [True] * 25 + [False] * 5})
    filled = targets.build_targets(grid, horizons=(5,))
    assert filled["y_5"].iloc[:20].notna().all()
    assert filled["y_5"].iloc[20:].isna().all()    # windows 21..25 and beyond reach past the last bar
    no_flag = targets.build_targets(grid.drop(columns="in_session"), horizons=(5,))
    assert no_flag["y_5"].iloc[20:25].notna().all()    # without the flag, carry-forward would invent zero returns


def test_gap_flag_marks_target_windows_that_contain_a_no_trade_minute():
    idx = _day("2021-01-04", 30)
    price = pd.Series(100 + np.sin(np.arange(30)), index=idx)
    price.iloc[10] = np.nan
    out = targets.build_targets(pd.DataFrame({"t_close": price}), horizons=(5,))
    g = out["gap_5"]
    assert g.iloc[5:11].eq(1.0).all()          # windows t..t+5 that include bar 10 are bars 5..10
    assert g.iloc[:5].eq(0.0).all() and g.iloc[11:25].eq(0.0).all()
    assert g.iloc[25:].isna().all()            # windows running past the day have no flag
    clean = out[(g == 0.0)]
    strict = targets.build_targets(pd.DataFrame({"t_close": price}), horizons=(5,), fill_gaps=False)
    both = clean.index.intersection(strict["y_5"].dropna().index)
    np.testing.assert_allclose(clean.loc[both, "y_5"], strict.loc[both, "y_5"])   # no gap in the window: carry or not, same target


def test_return_count_audit_field_counts_real_returns_not_clock_minutes():
    """Review R22: after a late first trade the baseline window holds fewer than H returns even though t >= H minutes."""
    idx = _day("2021-01-04", 40)
    price = pd.Series(np.where(np.arange(40) >= 20, 100 + np.arange(40) * 0.01, np.nan), index=idx)      # first trade at bar 20
    out = targets.build_targets(pd.DataFrame({"t_close": price}), horizons=(5,))
    n = out["nret_5"]
    assert n.iloc[:21].eq(0).all()                       # r_20 needs the previous price, so the first return is at bar 21
    assert n.iloc[21] == 1 and n.iloc[24] == 4 and n.iloc[25] == 5 and n.iloc[35] == 5
