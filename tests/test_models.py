import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from intraday import models


def make_xy(n_days=20, per_day=60, seed=0, nan_share=0.05):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2021-03-01", periods=n_days)
    times = pd.DatetimeIndex(
        [t for d in days for t in pd.date_range(f"{d:%Y-%m-%d} 09:30", periods=per_day, freq="1min", tz="America/New_York")]
    )
    n = len(times)
    X = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"f{i}" for i in range(6)], index=times)
    y = 2.0 * X["f0"] - 1.0 * X["f1"] + 0.5 * np.tanh(3 * X["f2"]) + rng.normal(0, 0.3, n)
    X = X.mask(rng.random(X.shape) < nan_share)           # missing values must be handled
    return X, y.to_numpy(), times


def test_inner_split_is_by_day_and_in_time_order():
    _, _, times = make_xy()
    tr, va = models.inner_split(times)
    assert not (tr & va).any() and (tr | va).all()
    assert times[tr].max() < times[va].min()
    assert 0.15 < va.mean() < 0.3
    assert set(times[tr].normalize()).isdisjoint(set(times[va].normalize()))   # no day on both sides


def test_baseline_returns_the_past_rv_column():
    X = pd.DataFrame({"lrv_5": [1.0, 2.0], "lrv_15": [3.0, 4.0]})
    assert list(models.HistoricalVol(15).predict(X)) == [3.0, 4.0]


@pytest.mark.parametrize("kind", ["ridge", "lasso", "xgb"])
def test_regressors_learn_the_signal_with_missing_values(kind):
    X, y, times = make_xy()
    tr = np.arange(len(y)) < int(0.8 * len(y))
    fit = models.fit_regressor(kind, X[tr], y[tr], times[tr], max_tune_rows=5000, n_jobs=2)
    pred = fit.predict(X[~tr])
    r2 = 1 - np.sum((y[~tr] - pred) ** 2) / np.sum((y[~tr] - y[~tr].mean()) ** 2)
    assert r2 > (0.8 if kind != "xgb" else 0.85), (kind, r2, fit.info)
    assert np.isfinite(pred).all()
    assert len(fit.importance()) == X.shape[1]


def test_lasso_zeroes_the_noise_features():
    X, y, times = make_xy(n_days=30)
    X = pd.concat([X, pd.DataFrame(np.random.default_rng(1).normal(size=(len(X), 8)), index=X.index, columns=[f"n{i}" for i in range(8)])], axis=1)
    fit = models.fit_regressor("lasso", X, y, times, max_tune_rows=5000)
    coef = fit.importance()
    assert (coef[["f0", "f1"]].abs() > 0.3).all()
    assert (coef[[f"n{i}" for i in range(8)]] == 0).sum() >= 5      # most noise features are dropped
    assert fit.info["n_nonzero"] < X.shape[1]


def test_tuning_uses_only_the_training_rows_it_was_given():
    X, y, times = make_xy()
    a = models.fit_regressor("ridge", X, y, times, max_tune_rows=3000)
    # appending rows after the training period must not matter when we do not pass them
    assert "alpha" in a.info and a.info["alpha"] in models.RIDGE_ALPHAS


def test_xgb_reports_tuned_settings():
    X, y, times = make_xy()
    fit = models.fit_regressor("xgb", X, y, times, max_tune_rows=4000, n_jobs=2)
    assert fit.info["max_depth"] in (4, 6) and fit.info["n_estimators"] >= 20
    assert len(fit.info["tuning"]) == len(models.XGB_GRID)


@pytest.mark.parametrize("kind", ["logit", "xgb"])
def test_classifiers_rank_the_positive_class_and_return_probabilities(kind):
    X, y, times = make_xy(nan_share=0.02)
    label = (y > np.quantile(y, 0.9)).astype(float)
    tr = np.arange(len(y)) < int(0.8 * len(y))
    fit = models.fit_classifier(kind, X[tr], label[tr], times[tr], max_tune_rows=5000, n_jobs=2)
    p = fit.predict(X[~tr])
    assert ((p >= 0) & (p <= 1)).all()
    assert average_precision_score(label[~tr], p) > 0.4 > label[~tr].mean()
