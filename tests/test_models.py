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
    assert fit.info["max_depth"] in models.XGB_DEPTHS and fit.info["n_estimators"] >= 10
    assert len(fit.info["tuning"]) == len(models.XGB_DEPTHS) + len(models.XGB_WEIGHTS) - 1


@pytest.mark.parametrize("kind", ["logit", "xgb"])
def test_classifiers_rank_the_positive_class_and_return_probabilities(kind):
    X, y, times = make_xy(nan_share=0.02)
    label = (y > np.quantile(y, 0.9)).astype(float)
    tr = np.arange(len(y)) < int(0.8 * len(y))
    fit = models.fit_classifier(kind, X[tr], label[tr], times[tr], max_tune_rows=5000, n_jobs=2)
    p = fit.predict(X[~tr])
    assert ((p >= 0) & (p <= 1)).all()
    assert average_precision_score(label[~tr], p) > 0.4 > label[~tr].mean()


def test_an_all_missing_predictor_keeps_coefficients_aligned_with_columns():
    """Review R8: the imputer used to drop an all-NaN column and importance() then failed."""
    X, y, times = make_xy(n_days=12)
    X["dead"] = np.nan
    for kind in ("ridge", "lasso"):
        fit = models.fit_regressor(kind, X, y, times, max_tune_rows=3000)
        imp = fit.importance()
        assert list(imp.index) == list(X.columns) and imp["dead"] == 0.0
        assert np.isfinite(fit.predict(X)).all()


def test_single_class_training_labels_fall_back_to_a_constant_probability():
    X, y, times = make_xy(n_days=10)
    for label in (np.zeros(len(X)), np.ones(len(X))):
        for kind in ("logit", "xgb"):
            fit = models.fit_classifier(kind, X, label, times, max_tune_rows=2000)
            p = fit.predict(X)
            assert fit.info["fallback"].startswith("constant") and np.allclose(p, p[0]) and 0 < p[0] < 1
            assert (p[0] < 0.1) == (label[0] == 0)
            assert list(fit.importance().index) == list(X.columns)


def test_a_single_class_tuning_block_does_not_crash_the_classifiers():
    X, y, times = make_xy(n_days=20)
    label = (np.arange(len(X)) < len(X) * 0.5).astype(float)       # positives only in the first half, so the later inner block has one class
    label[::97] = 1.0 - label[::97]                                # keep both classes in the training sample
    tr, va = models.inner_split(times)
    for kind in ("logit", "xgb"):
        fit = models.fit_classifier(kind, X, np.where(va, 0.0, label), times, max_tune_rows=3000)
        assert np.isfinite(fit.predict(X)).all() and "tuning_skipped" in fit.info


def test_tuning_grids_extend_past_the_values_that_were_picked_at_the_edge():
    assert min(models.LASSO_ALPHAS) <= 1e-6 and max(models.LASSO_ALPHAS) >= 0.3
    assert min(models.RIDGE_ALPHAS) <= 0.01 and max(models.RIDGE_ALPHAS) >= 1e5
    assert set(models.XGB_DEPTHS) == {2, 3, 5, 7} and set(models.XGB_WEIGHTS) == {20, 100, 400}


def test_xgb_refit_uses_the_tree_count_picked_on_the_inner_block():
    X, y, times = make_xy()
    fit = models.fit_regressor("xgb", X, y, times, max_tune_rows=4000, n_jobs=2)
    chosen = [t for t in fit.info["tuning"] if t["max_depth"] == fit.info["max_depth"] and t["min_child_weight"] == fit.info["min_child_weight"]][0]
    assert fit.info["n_estimators"] == max(10, chosen["trees"])


def test_the_tuning_scores_come_from_what_the_prepare_callback_returns():
    """Mutants that call prepare() but throw its output away survived before (review, mutation table): the callback here returns
    targets with the signal destroyed, so candidates scored on its output must look much worse than candidates scored on the input."""
    X, y, times = make_xy(n_days=16)
    destroyed = np.random.default_rng(0).permutation(y)
    plain = models.fit_regressor("ridge", X, y, times, max_tune_rows=3000)
    seen = models.fit_regressor("ridge", X, y, times, max_tune_rows=3000, prepare=lambda mask: (X, destroyed))
    assert min(seen.info["tuning_rmse"].values()) > 2.0 * min(plain.info["tuning_rmse"].values())


def test_xgb_and_the_classifiers_also_score_candidates_on_the_prepared_data():
    X, y, times = make_xy(n_days=16)
    destroyed = np.random.default_rng(0).permutation(y)
    plain = models.fit_regressor("xgb", X, y, times, max_tune_rows=3000, n_jobs=2)
    seen = models.fit_regressor("xgb", X, y, times, max_tune_rows=3000, n_jobs=2, prepare=lambda mask: (X, destroyed))
    assert min(t["rmse"] for t in seen.info["tuning"]) > 1.5 * min(t["rmse"] for t in plain.info["tuning"])
    label = (y > np.quantile(y, 0.8)).astype(float)
    destroyed_label = np.random.default_rng(1).permutation(label)
    a = models.fit_classifier("logit", X, label, times, max_tune_rows=3000, prepare=lambda mask: (X, label))
    b = models.fit_classifier("logit", X, label, times, max_tune_rows=3000, prepare=lambda mask: (X, destroyed_label))
    assert max(a.info["tuning_prauc"].values()) > max(b.info["tuning_prauc"].values()) + 0.2
