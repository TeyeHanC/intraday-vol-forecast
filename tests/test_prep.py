import numpy as np
import pandas as pd
import pytest

from intraday import config, dataset, models, pipelines, prep
from tests.test_features import make_grid

ASSETS = ["A", "B", "C"]
H = 15


@pytest.fixture(scope="module")
def long():
    own = {a: dataset.build_own_from_grid(make_grid(14, seed=i, p_missing=0.03)) for i, a in enumerate(ASSETS)}
    return dataset.stack(dataset.attach_cross(own))


@pytest.fixture(scope="module")
def cols(long):
    return dataset.ablation_columns(long, "ALL")


def _fit_mask(long, n_days=8):
    days = np.sort(long.index.normalize().unique())
    return np.asarray(long.index.normalize() < days[n_days])


def test_nothing_outside_the_fit_rows_changes_what_is_fitted(long, cols):
    """Review R1: the inner-validation block must not influence normalization, thresholds or the baseline."""
    fit = _fit_mask(long)
    a = prep.FoldPrep(cols, H, "clf", True, long["asset"].cat.categories).fit(long, fit)
    wrecked = long.copy()
    rest = ~fit
    for c in ("lvol_ma_5", "lrv_5", "lvol_sum_15", "spread_bp", "rv_15", "y_15"):
        wrecked.loc[rest, c] = wrecked.loc[rest, c] * 7.0 + 3.0
    b = prep.FoldPrep(cols, H, "clf", True, long["asset"].cat.categories).fit(wrecked, fit)
    pd.testing.assert_series_equal(a.tod_, b.tod_)
    pd.testing.assert_frame_equal(a.norm_.mean_, b.norm_.mean_)
    pd.testing.assert_frame_equal(a.norm_.std_, b.norm_.std_)
    pd.testing.assert_series_equal(a.thr_, b.thr_)
    # and the transformed fit rows are identical
    pd.testing.assert_frame_equal(a.transform(long[fit]), b.transform(wrecked[fit]))
    np.testing.assert_array_equal(a.target(long[fit]).to_numpy(), b.target(wrecked[fit]).to_numpy())


def test_the_time_of_day_baseline_is_frozen_on_the_fit_rows(long, cols):
    """Review R2: changing a validation day must not move the baseline used for a later validation day."""
    fit = _fit_mask(long)
    days = np.sort(long.index.normalize().unique())
    first_val_day = long.index.normalize() == days[8]
    later_day = long.index.normalize() == days[10]
    p = prep.FoldPrep(cols, H, "reg", False, long["asset"].cat.categories).fit(long, fit)
    before = p.transform(long[later_day])["lvol_tod"]
    changed = long.copy()
    changed.loc[first_val_day, "lvol_ma_5"] = changed.loc[first_val_day, "lvol_ma_5"] * 1000.0
    after = prep.FoldPrep(cols, H, "reg", False, long["asset"].cat.categories).fit(changed, fit).transform(changed[later_day])["lvol_tod"]
    pd.testing.assert_series_equal(before, after)


def test_baseline_is_nan_for_an_asset_without_fit_rows_and_never_invented(long, cols):
    fit = _fit_mask(long) & (long["asset"] != "C").to_numpy()
    p = prep.FoldPrep(cols, H, "reg", False, long["asset"].cat.categories).fit(long, fit)
    x = p.transform(long)
    assert x.loc[(long["asset"] == "C").to_numpy(), "lvol_tod"].isna().all()
    assert x.loc[(long["asset"] == "A").to_numpy(), "lvol_tod"].notna().any()


def test_ids_and_normalization_only_in_the_pooled_ids_variant(long, cols):
    fit = _fit_mask(long)
    plain = prep.FoldPrep(cols, H, "reg", False, long["asset"].cat.categories).fit(long, fit).transform(long[:10])
    ids = prep.FoldPrep(cols, H, "reg", True, long["asset"].cat.categories).fit(long, fit).transform(long[:10])
    assert not any(c.startswith("id_") for c in plain.columns)
    assert [c for c in ids.columns if c.startswith("id_")] == [f"id_{a}" for a in ASSETS]
    assert "lvol_tod" in plain.columns and plain.shape[0] == 10


def test_models_tune_on_a_preparation_fitted_on_the_inner_fit_days_only():
    """models.fit_regressor must call prepare(inner_fit_mask) and score candidates on what it returns."""
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2021-03-01", periods=20)
    times = pd.DatetimeIndex([t for d in days for t in pd.date_range(f"{d:%Y-%m-%d} 09:30", periods=50, freq="1min", tz=config.TIMEZONE)])
    X = pd.DataFrame(rng.normal(size=(len(times), 3)), columns=list("abc"), index=times)
    y = X["a"].to_numpy() + rng.normal(0, 0.2, len(X))
    seen = []

    def prepare(mask):
        seen.append(mask.copy())
        return X, y

    models.fit_regressor("ridge", X, y, times, prepare=prepare, max_tune_rows=2000)
    expected_fit, _ = models.inner_split(times)
    assert len(seen) == 1 and np.array_equal(seen[0], expected_fit)


def test_a_gap_shorter_than_the_horizon_is_refused(long):
    fold = pipelines.validation.make_folds(2021)[0]
    with pytest.raises(ValueError, match="shorter than the horizon"):
        pipelines._masks(long, fold, 30, 15)


def test_a_training_rows_baseline_never_uses_later_bars(long, cols):
    """Review R15: change only LATER fit days; an earlier training row's time-of-day predictor must not move."""
    fit = _fit_mask(long, n_days=10)
    days = np.sort(long.index.normalize().unique())
    p = prep.FoldPrep(cols, H, "reg", False, long["asset"].cat.categories)
    a = p.fit(long, fit).transform(long[fit], fit_rows=np.ones(fit.sum(), bool))["lvol_tod"]
    changed = long.copy()
    later = np.asarray(long.index.normalize() >= days[7]) & fit
    changed.loc[later, "lvol_ma_5"] = changed.loc[later, "lvol_ma_5"] + 50.0
    b = prep.FoldPrep(cols, H, "reg", False, long["asset"].cat.categories).fit(changed, fit).transform(changed[fit], fit_rows=np.ones(fit.sum(), bool))["lvol_tod"]
    early = np.asarray(long[fit].index.normalize() < days[7])
    # the predictor is lvol_ma_5 minus the baseline; the baselines of days before day 7 must be identical
    base_a = long.loc[fit, "lvol_ma_5"].to_numpy() - a.to_numpy()
    base_b = changed.loc[fit, "lvol_ma_5"].to_numpy() - b.to_numpy()
    np.testing.assert_allclose(base_a[early], base_b[early], equal_nan=True)
    assert not np.allclose(base_a[~early], base_b[~early], equal_nan=True)         # later days do see the change


def test_historical_baseline_warms_up_with_missing_values_then_uses_only_earlier_days(long, cols):
    fit = np.ones(len(long), bool)
    h = prep.FoldPrep._historical_tod(long)
    first_day = np.asarray(long.index.normalize() == long.index.normalize().min())
    assert np.isnan(h[first_day]).all()                                              # no earlier day
    assert np.isfinite(h[~first_day]).any()


def test_scoring_rows_get_the_frozen_baseline_and_fit_rows_the_historical_one(long, cols):
    fit = _fit_mask(long)
    p = prep.FoldPrep(cols, H, "reg", False, long["asset"].cat.categories).fit(long, fit)
    mixed = p.transform(long, fit_rows=fit)
    frozen = p.transform(long)
    np.testing.assert_allclose(mixed.loc[~fit, "lvol_tod"].to_numpy(), frozen.loc[~fit, "lvol_tod"].to_numpy(), equal_nan=True)   # scored rows: frozen
    assert not np.allclose(mixed.loc[fit, "lvol_tod"].to_numpy(), frozen.loc[fit, "lvol_tod"].to_numpy(), equal_nan=True)         # fit rows: historical


def test_the_normalizer_is_fit_on_the_form_the_model_is_trained_on(long, cols):
    fit = _fit_mask(long)
    p = prep.FoldPrep(cols, H, "reg", True, long["asset"].cat.categories).fit(long, fit)
    x = p.transform(long[fit], fit_rows=np.ones(fit.sum(), bool))
    for a in ASSETS:
        m = x.loc[(long.loc[fit, "asset"] == a).to_numpy(), "lvol_tod"].mean()
        assert abs(m) < 0.05                                   # centred on the historical predictor of that asset
