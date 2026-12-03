import numpy as np
import pandas as pd
import pytest

from intraday import config, features, targets

N = features.N_BARS


def make_grid(n_days=8, seed=0, p_missing=0.05):
    """Synthetic RTH grid with the columns produced by io.to_rth_grid."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2021-03-01", periods=n_days)
    idx = pd.DatetimeIndex(
        [t for d in days for t in pd.date_range(f"{d:%Y-%m-%d} 09:30", periods=N, freq="1min", tz=config.TIMEZONE)]
    )
    n = len(idx)
    ret = rng.normal(0, 0.0008, n)
    close = 100 * np.exp(np.cumsum(ret))
    g = pd.DataFrame(index=idx)
    g["t_close"] = close
    g["t_open"] = close * (1 + rng.normal(0, 1e-4, n))
    g["t_high"] = np.maximum(g["t_open"], close) * (1 + np.abs(rng.normal(0, 2e-4, n)))
    g["t_low"] = np.minimum(g["t_open"], close) * (1 - np.abs(rng.normal(0, 2e-4, n)))
    g["t_volume"] = rng.integers(100, 5000, n).astype(float)
    g["t_value"] = g["t_volume"] * close
    g["t_ticks"] = rng.integers(5, 80, n).astype(float)
    spread = np.abs(rng.normal(0.02, 0.005, n)) + 0.01
    for pre, sign in (("b_", -1), ("a_", 1)):
        g[pre + "close"] = close + sign * spread / 2
        g[pre + "volume"] = rng.integers(10, 900, n).astype(float)
        g[pre + "ticks"] = rng.integers(1, 40, n).astype(float)
    miss = rng.random(n) < p_missing
    g["trade_missing"] = miss
    for c in ("t_close", "t_open", "t_high", "t_low", "t_volume", "t_value", "t_ticks"):
        g.loc[miss, c] = np.nan
    return g


GROUP_FUNCS = {
    "price_vol": features.price_vol,
    "activity": features.activity,
    "quote": features.quote,
    "calendar": lambda g: features.calendar(g.index),
}


def test_build_has_no_infinities_and_every_column_has_one_group():
    g = make_grid()
    f = features.build_asset_features(g)
    assert len(f) == len(g) and f.index.equals(g.index)
    assert not np.isinf(f.to_numpy(dtype=float)).any()
    groups = features.feature_groups(f.columns)
    assert sum(len(v) for v in groups.values()) == f.shape[1]
    assert all(groups[k] for k in ("price_vol", "activity", "quote", "calendar"))


def test_calendar_values():
    g = make_grid(2)
    c = features.calendar(g.index)
    assert c["mso"].iloc[0] == 0 and c["mso"].iloc[N - 1] == N - 1
    assert c["lmtc"].iloc[N - 1] == 0
    assert c[[f"dow_{d}" for d in range(5)]].sum(axis=1).eq(1).all()
    assert c.loc[g.index[0], "dow_0"] == 1.0      # 2021-03-01 is a Monday


def test_returns_and_past_rv_match_definition():
    g = make_grid(3)
    f = features.price_vol(g)
    price = targets.fill_price_within_day(g["t_close"])
    r = targets.log_returns(price)
    t = N + 100                                                       # inside day 2, window full
    assert np.isclose(f["ret_1"].iloc[t], r.iloc[t], atol=1e-6)
    assert np.isclose(f["ret_5"].iloc[t], r.iloc[t - 4 : t + 1].sum(), atol=1e-6)
    expected_rv = np.sqrt((r.iloc[t - 29 : t + 1] ** 2).sum())
    assert np.isclose(f["lrv_30"].iloc[t], np.log(expected_rv + config.EPS), atol=1e-4)
    hi = g["t_high"].fillna(price).iloc[t - 14 : t + 1].max()
    lo = g["t_low"].fillna(price).iloc[t - 14 : t + 1].min()
    assert np.isclose(f["range_15"].iloc[t], (hi - lo) / price.iloc[t], atol=1e-6)
    assert (f["dist_high_15"].dropna() <= 1e-6).all() and (f["dist_low_15"].dropna() >= -1e-6).all()


def test_window_is_partial_at_the_open_and_never_crosses_days():
    g = make_grid(3)
    f = features.price_vol(g)
    assert np.isnan(f["ret_5"].iloc[0])                    # first bar has no return
    assert np.isclose(f["ret_5"].iloc[3], f["ret_1"].iloc[1:4].sum(), atol=1e-6)   # 3 returns so far
    # first bar of day 2 does not look at day 1
    assert np.isnan(f["ret_5"].iloc[N]) and np.isnan(f["ret_1"].iloc[N])


def test_activity_values_and_flags():
    g = make_grid(3, p_missing=0.0)
    g.loc[g.index[200], ["t_volume", "t_value", "t_ticks", "t_close", "t_open", "t_high", "t_low"]] = np.nan
    g.loc[g.index[200], "trade_missing"] = True
    f = features.activity(g)
    t = 150
    assert np.isclose(f["lvol_sum_5"].iloc[t], np.log1p(g["t_volume"].iloc[t - 4 : t + 1].sum()), atol=1e-4)
    assert f["trade_missing"].iloc[200] == 1.0 and f["trade_missing"].iloc[199] == 0.0
    assert f["mins_since_trade"].iloc[200] == 1.0 and f["mins_since_trade"].iloc[201] == 0.0
    assert f["lvol_1"].iloc[200] == 0.0                     # no trade -> zero volume -> log1p(0)


def test_quote_values():
    g = make_grid(3)
    f = features.quote(g)
    t = 200
    mid = (g["a_close"].iloc[t] + g["b_close"].iloc[t]) / 2
    assert np.isclose(f["spread_bp"].iloc[t], (g["a_close"].iloc[t] - g["b_close"].iloc[t]) / mid * 1e4, rtol=1e-4)
    b, a = g["b_volume"].iloc[t], g["a_volume"].iloc[t]
    assert np.isclose(f["qimb_1"].iloc[t], (b - a) / (b + a), atol=1e-5)
    assert (f["qimb_5"].abs() <= 1 + 1e-6).all()
    assert f["q_age"].iloc[t] == 0


def test_crossed_quotes_are_not_used():
    g = make_grid(2, p_missing=0.0)
    g.loc[g.index[100], "b_close"] = g["a_close"].iloc[100] + 1.0       # bid above ask
    f = features.quote(g)
    assert f["q_age"].iloc[100] == 1.0                                   # treated as no update
    assert np.isclose(f["spread_bp"].iloc[100], f["spread_bp"].iloc[99])  # last good spread carried


@pytest.mark.parametrize("name", list(GROUP_FUNCS))
def test_features_at_t_do_not_depend_on_later_bars(name):
    """Leakage check: change every bar after k; rows up to k must not move."""
    g = make_grid(8, seed=3)
    k = 3 * N + 211
    base = GROUP_FUNCS[name](g)
    h = g.copy()
    num = h.select_dtypes("number").columns
    rng = np.random.default_rng(5)
    h.iloc[k + 1 :, [h.columns.get_loc(c) for c in num]] *= rng.uniform(1.4, 3.0, size=(len(h) - k - 1, len(num)))
    h.iloc[k + 1 :, h.columns.get_loc("trade_missing")] = ~h["trade_missing"].iloc[k + 1 :].to_numpy()
    after = GROUP_FUNCS[name](h)
    np.testing.assert_allclose(
        base.iloc[: k + 1].to_numpy(dtype=float), after.iloc[: k + 1].to_numpy(dtype=float), rtol=1e-5, atol=1e-6, equal_nan=True
    )
    if name != "calendar":
        assert not np.allclose(base.iloc[k + 1 :].to_numpy(dtype=float), after.iloc[k + 1 :].to_numpy(dtype=float), equal_nan=True)


@pytest.mark.parametrize("name", list(features.WINDOW_CONFIGS))
def test_every_window_configuration_keeps_the_columns_other_code_relies_on(name):
    f = features.build_asset_features(make_grid(3), win=features.WINDOW_CONFIGS[name])
    for c in ("ret_1", "ret_5", "lrv_5", "lrv_15", "lrv_30", "lvol_ma_5", "mso", "trade_missing"):
        assert c in f.columns, (name, c)
    assert not np.isinf(f.to_numpy(dtype=float)).any()
    features.feature_groups(f.columns)                                     # every column belongs to one group


def test_window_configurations_differ_in_the_expected_way():
    cols = {n: set(features.build_asset_features(make_grid(3), win=w).columns) for n, w in features.WINDOW_CONFIGS.items()}
    assert cols["short"] < cols["base"] < cols["long"]
    assert "lrv_120" in cols["long"] and "lrv_120" not in cols["base"] and "lvr_15_60" not in cols["short"]


@pytest.mark.parametrize("name", ["short", "long"])
def test_other_window_configurations_are_causal_too(name):
    g = make_grid(8, seed=4)
    k = 3 * N + 100
    w = features.WINDOW_CONFIGS[name]
    base = features.build_asset_features(g, win=w)
    h = g.copy()
    num = [h.columns.get_loc(c) for c in h.select_dtypes("number").columns]
    h.iloc[k + 1 :, num] *= np.random.default_rng(1).uniform(1.4, 3.0, size=(len(h) - k - 1, len(num)))
    after = features.build_asset_features(h, win=w)
    np.testing.assert_allclose(base.iloc[: k + 1].to_numpy(dtype=float), after.iloc[: k + 1].to_numpy(dtype=float), rtol=1e-5, atol=1e-6, equal_nan=True)


def test_out_of_session_rows_carry_no_price_derived_predictors():
    """Review R21: after the feed ended nothing built from prices may stay finite, trailing windows included."""
    g = make_grid(4, seed=2, p_missing=0.0)
    g["in_session"] = True
    k = 3 * N + 200
    g.iloc[k + 1:, g.columns.get_loc("in_session")] = False
    f = features.price_vol(g)
    out = np.arange(len(g)) > k
    assert f.loc[out].isna().all().all()
    assert f.loc[~out].notna().any().any()


def test_peer_features_do_not_describe_a_feed_that_has_ended():
    from intraday import cross_asset
    grids = {a: make_grid(4, seed=i, p_missing=0.0) for i, a in enumerate("AB")}
    for g in grids.values():
        g["in_session"] = True
    k = 3 * N + 200
    grids["B"].iloc[k + 1:, grids["B"].columns.get_loc("in_session")] = False
    own = {a: features.price_vol(g) for a, g in grids.items()}
    x = cross_asset.cross_asset_features(own)
    # A's peer is B: after B's feed ended A has no peer value; before that it does
    assert x["A"].iloc[k + 1:].isna().all().all()
    assert x["A"].iloc[k - 5 : k].notna().all().all()
