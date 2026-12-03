import numpy as np
import pandas as pd
import pytest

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


def test_single_class_keeps_the_metrics_that_are_defined():
    """Review R11: ranking metrics are undefined with one class, Brier and precision are not."""
    d = pd.DataFrame({"y": np.ones(2), "pred": [0.2, 0.4]})
    m = ev.classification_metrics(d)
    assert np.isnan(m["pr_auc"]) and np.isnan(m["roc_auc"])
    assert np.isclose(m["brier"], ((0.8) ** 2 + (0.6) ** 2) / 2)
    assert m["recall_at_flag"] == 0.5 and m["precision_at_flag"] == 1.0      # a 10% budget of 2 rows flags 1 row
    assert ev.classification_metrics(pd.DataFrame({"y": [], "pred": []}))["n"] == 0


def test_tied_scores_share_a_calibration_bin_whatever_the_row_order():
    grouped = pd.DataFrame({"y": [1.0] * 10 + [0.0] * 10, "pred": 0.5})
    alternating = pd.DataFrame({"y": [1.0, 0.0] * 10, "pred": 0.5})
    assert np.isclose(ev.classification_metrics(grouped)["ece"], ev.classification_metrics(alternating)["ece"])
    assert np.isclose(ev.classification_metrics(grouped)["ece"], 0.0)       # 0.5 predicted, 0.5 observed


def test_qlike_clips_a_negative_implied_forecast_before_squaring():
    rv = np.array([0.001])
    assert np.isfinite(ev.qlike(rv, np.array([np.log(1e-12)])))               # exp(pred) - eps < 0 is clipped to 0


def test_nonfinite_rows_are_dropped_and_counted_not_propagated():
    d = frame(200)
    d.iloc[3, d.columns.get_loc("pred")] = np.nan
    m = ev.regression_metrics(d)
    assert m["n"] == 199 and m["n_dropped"] == 1 and np.isfinite(m["rmse"]) and np.isfinite(m["r2_oos"])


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


def test_market_regime_cut_points_use_eligible_training_rows_only():
    idx = pd.date_range("2021-03-01 09:30", periods=600, freq="1min", tz=config.TIMEZONE)
    rng = np.random.default_rng(2)
    long = pd.DataFrame({"lrv_30": rng.normal(-5, 0.5, size=600)}, index=idx)
    train = np.arange(600) < 400
    r1 = ev.market_regime(long, train)
    long2 = long.copy()
    long2.iloc[400:] += 3.0                                # a wilder future must not move the cut points
    r2 = ev.market_regime(long2, train)
    assert (r1.iloc[:400] == r2.iloc[:400]).all()
    assert (r2.iloc[400:] == 2).all()
    assert set(r1.dropna().unique()) == {0, 1, 2}


def test_rows_outside_the_training_mask_do_not_set_the_cut_points():
    """Review R5: a row before the cutoff but not eligible for training must not influence the terciles."""
    idx = pd.date_range("2021-03-01 09:30", periods=3, freq="1min", tz=config.TIMEZONE)
    long = pd.DataFrame({"lrv_30": np.log(np.array([0.0001, 0.01, 0.1]) + config.EPS)}, index=idx)
    with_ineligible = ev.market_regime(long, np.array([True, True, True]))
    only_eligible = ev.market_regime(long, np.array([False, True, True]))
    assert with_ineligible.iloc[1] != only_eligible.iloc[1]                  # the eligibility mask matters
    assert only_eligible.iloc[0] == 0                                        # below the eligible cut points


def test_a_missing_market_value_has_a_missing_regime_not_regime_two():
    idx = pd.date_range("2021-03-01 09:30", periods=4, freq="1min", tz=config.TIMEZONE)
    long = pd.DataFrame({"lrv_30": [np.log(0.001), np.log(0.01), np.log(0.02), np.nan]}, index=idx)
    r = ev.market_regime(long, np.array([True, True, True, False]))
    assert np.isnan(r.iloc[3])


def _pair(n=40, seed=0):
    a = frame(n, seed)
    b = a.copy()
    b["pred"] = b["pred"] + 0.1
    return a, b


def test_common_predictions_requires_identical_finite_rows_for_every_model():
    """Review R16: a nonfinite prediction of ONE model must remove the row from ALL models."""
    a, b = _pair()
    b.iloc[3, b.columns.get_loc("pred")] = np.nan
    ca, cb = ev.common_predictions([a, b])
    assert len(ca) == len(cb) == len(a) - 1
    assert ev.regression_metrics(ca)["n"] == ev.regression_metrics(cb)["n"]


def test_common_predictions_rejects_frames_whose_references_differ_on_the_same_keys():
    """Review R23: matching keys do not prove matching targets."""
    a, b = _pair()
    b["y"] = b["y"] + 5.0
    with pytest.raises(ValueError, match="reference column 'y'"):
        ev.common_predictions([a, b])
    c, d = _pair()
    d["gap"] = 1.0
    c["gap"] = 0.0
    with pytest.raises(ValueError, match="gap"):
        ev.common_predictions([c, d])


def test_common_predictions_duplicate_keys_and_empty_intersection():
    a, b = _pair()
    with pytest.raises(ValueError, match="duplicate"):
        ev.common_predictions([pd.concat([a, a.iloc[:1]]), b])
    x = a.iloc[:10]
    y = a.iloc[20:30]
    cx, cy = ev.common_predictions([x, y])
    assert len(cx) == len(cy) == 0


def test_the_order_of_rows_does_not_change_tied_score_metrics():
    """Review R23: with tied scores the 10% budget picks rows by order; one canonical order makes it reproducible."""
    idx = pd.date_range("2021-03-01 09:30", periods=10, freq="1min", tz=config.TIMEZONE)
    a = pd.DataFrame({"asset": "A", "y": [1.0] + [0.0] * 9, "pred": 0.5, "base": 0.0, "rv": 0.01, "mso": 0.0}, index=idx)
    b = a.copy()
    shuffled = a.iloc[np.random.default_rng(3).permutation(10)]
    m1 = ev.classification_metrics(ev.common_predictions([a, b])[0])
    m2 = ev.classification_metrics(ev.common_predictions([shuffled, b])[0])
    assert m1["recall_at_flag"] == m2["recall_at_flag"] and m1["precision_at_flag"] == m2["precision_at_flag"]


def _prod(n=30, seed=0):
    d = frame(n, seed)
    d["gap"] = 0.0
    d["nret"] = 15.0
    return d


def test_discrete_audit_fields_must_be_exactly_equal():
    """Review R28: counts 15 and 14.999999 were accepted and a later `== 15` filter then picked different rows."""
    a, b = _prod(), _prod()
    b.iloc[3, b.columns.get_loc("nret")] = 14.999999
    with pytest.raises(ValueError, match="'nret' differs"):
        ev.common_predictions([a, b])
    c = _prod()
    c["mso"] = c["mso"].astype(float)
    c.iloc[2, c.columns.get_loc("mso")] += 1e-9
    with pytest.raises(ValueError, match="'mso' differs"):
        ev.common_predictions([_prod(), c])


def test_a_reference_column_missing_from_one_frame_is_an_error_and_required_columns_are_enforced():
    a, b = _prod(), _prod()
    with pytest.raises(ValueError, match="present in some compared frames"):
        ev.common_predictions([a, b.drop(columns=["nret"])])
    with pytest.raises(ValueError, match="required column"):
        ev.common_predictions([frame(), frame()], require=ev.PRODUCTION_COLUMNS)
    ca, cb = ev.common_predictions([a, b], require=ev.PRODUCTION_COLUMNS)
    assert len(ca) == len(cb) == len(a)


def test_continuous_references_have_no_absolute_slack_near_zero():
    """Review R28: realized volatilities near the floor differed by 1e-6 and passed, giving QLIKE 0 against 0.66 for identical forecasts."""
    a, b = _prod(), _prod()
    a["rv"] = 1e-6
    b["rv"] = 2e-6
    with pytest.raises(ValueError, match="'rv' differs"):
        ev.common_predictions([a, b])
    a["rv"] = 1e-6
    b["rv"] = 1e-6 * (1 + 1e-9)                                     # float noise is fine
    ca, cb = ev.common_predictions([a, b])
    assert len(ca) == len(cb)
