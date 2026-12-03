import numpy as np
import pandas as pd

from intraday import config, evaluation as ev


def frame(n=2000, seed=0, noise=0.3):
    rng = np.random.default_rng(seed)
    rv = np.exp(rng.normal(-5.5, 0.6, n))
    y = np.log(rv + config.EPS)
    idx = pd.date_range("2021-03-01 09:30", periods=n, freq="1min", tz=config.TIMEZONE)
    return pd.DataFrame(
        {"asset": rng.choice(["A", "B"], n), "y": y, "pred": y + rng.normal(0, noise, n), "base": y + rng.normal(0, 0.9, n),
         "rv": rv, "mso": np.arange(n) % 390}, index=idx,
    )


def test_perfect_forecast():
    d = frame()
    d["pred"] = d["y"]
    m = ev.regression_metrics(d)
    assert m["rmse"] < 1e-12 and m["mae"] < 1e-12 and np.isclose(m["r2_oos"], 1.0)
    assert m["qlike"] < 1e-9 and np.isclose(m["spearman"], 1.0)


def test_baseline_has_zero_oos_r2_and_a_better_model_is_positive():
    d = frame()
    same = d.assign(pred=d["base"])
    assert np.isclose(ev.regression_metrics(same)["r2_oos"], 0.0)
    assert ev.regression_metrics(d)["r2_oos"] > 0.5
    assert ev.regression_metrics(d)["rmse"] < ev.regression_metrics(d)["base_rmse"]


def test_qlike_penalizes_under_prediction_more_than_over_prediction():
    rv = np.full(100, 0.01)
    lo = ev.qlike(rv, np.log(rv * 0.5 + config.EPS))     # forecast RV half of the truth
    hi = ev.qlike(rv, np.log(rv * 2.0 + config.EPS))     # forecast RV twice the truth
    assert lo > hi > 0
    assert np.isclose(ev.qlike(rv, np.log(rv + config.EPS)), 0.0, atol=1e-9)


def test_qlike_handles_zero_realized_volatility():
    assert np.isfinite(ev.qlike(np.array([0.0, 0.01]), np.log(np.array([0.005, 0.01]) + config.EPS)))


def test_recall_at_flag_rate_for_a_perfect_ranker():
    y = np.r_[np.ones(10), np.zeros(90)]
    rec, prec = ev.recall_at_flag_rate(y, y.copy(), 0.10)
    assert rec == 1.0 and prec == 1.0
    rec, _ = ev.recall_at_flag_rate(y, np.random.default_rng(0).random(100), 0.10)
    assert rec < 0.7


def test_classification_metrics_and_calibration():
    rng = np.random.default_rng(1)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(float)              # a perfectly calibrated forecaster
    d = pd.DataFrame({"y": y, "pred": p})
    m = ev.classification_metrics(d)
    assert m["ece"] < 0.03 and m["pr_auc"] > y.mean()
    bad = ev.classification_metrics(d.assign(pred=np.clip(p * 0.3, 0, 1)))
    assert bad["ece"] > 0.2                                # same ranking, badly calibrated
    assert np.isclose(bad["pr_auc"], m["pr_auc"])
    base = ev.classification_metrics(d, probability=False)
    assert np.isnan(base["ece"]) and np.isclose(base["pr_auc"], m["pr_auc"])


def test_single_class_returns_nan_not_an_error():
    d = pd.DataFrame({"y": np.zeros(10), "pred": np.linspace(0, 1, 10)})
    assert np.isnan(ev.classification_metrics(d)["pr_auc"])


def test_tod_bucket_labels():
    s = pd.Series([0, 29, 30, 389])
    assert list(ev.tod_bucket(s)) == ["09:30", "09:30", "10:00", "15:30"]


def test_slices_add_up_to_the_whole():
    d = ev.add_slices(frame())
    whole = ev.regression_metrics(d)
    by_asset = ev.slice_metrics(d, "asset")
    assert by_asset["n"].sum() == whole["n"]
    mse = (by_asset["rmse"] ** 2 * by_asset["n"]).sum() / by_asset["n"].sum()
    assert np.isclose(np.sqrt(mse), whole["rmse"])
    assert set(ev.slice_metrics(d, "tod").index) <= set(ev.tod_bucket(pd.Series(range(0, 390, 30))))


def test_market_regime_cut_points_use_training_time_only():
    idx = pd.date_range("2021-03-01 09:30", periods=600, freq="1min", tz=config.TIMEZONE)
    rng = np.random.default_rng(2)
    long = pd.DataFrame({"lrv_30": rng.normal(size=600)}, index=idx)
    cut = idx[400]
    r1 = ev.market_regime(long, cut)
    long2 = long.copy()
    long2.iloc[400:] += 50.0                               # a calm-or-wild future must not move the cut points
    r2 = ev.market_regime(long2, cut)
    assert (r1.iloc[:400] == r2.iloc[:400]).all()
    assert (r2.iloc[400:] == 2).all()
    assert set(r1.unique()) == {0, 1, 2}
