import numpy as np
import pandas as pd
import pytest

from intraday import config, dataset, pipelines, validation
from tests.test_features import make_grid

TZ = config.TIMEZONE
FOLD = validation.Fold(
    "t", pd.Timestamp("2021-03-01", tz=TZ), pd.Timestamp("2021-03-11", tz=TZ),
    pd.Timestamp("2021-03-11", tz=TZ), pd.Timestamp("2021-03-20", tz=TZ),
)
FAST = dict(max_tune_rows=4000, n_jobs=2)
ASSETS = ["A", "B", "C"]


@pytest.fixture(scope="module")
def own():
    return {a: dataset.build_own_from_grid(make_grid(14, seed=i, p_missing=0.03)) for i, a in enumerate(ASSETS)}


@pytest.fixture(scope="module")
def long(own):
    return dataset.stack(dataset.attach_cross(own))


def test_val_rows_are_after_training_and_cover_every_asset(long):
    for pipe in pipelines.PIPELINES:
        pred, infos = pipelines.run_fold(long, FOLD, 15, "ridge", pipe, **FAST)
        assert set(pred["asset"]) == set(ASSETS)
        assert pred.index.min() >= FOLD.val_start
        assert pred["pred"].notna().all() and np.isfinite(pred["pred"]).all()
        assert len(infos) == (3 if pipe == "per_asset" else 1)


def test_baseline_needs_no_fit_and_matches_the_past_rv_column(long):
    pred, _ = pipelines.run_fold(long, FOLD, 15, "baseline", "pooled")
    assert np.allclose(pred["pred"], pred["base"])


def test_predictions_do_not_depend_on_validation_targets(long):
    """Changing the targets of validation rows must not change any prediction."""
    base, _ = pipelines.run_fold(long, FOLD, 15, "ridge", "pooled_ids", **FAST)
    edited = long.copy()
    va = (edited.index >= FOLD.val_start)
    edited.loc[va, "y_15"] += 5.0
    edited.loc[va, "rv_15"] *= 3.0
    after, _ = pipelines.run_fold(edited, FOLD, 15, "ridge", "pooled_ids", **FAST)
    np.testing.assert_allclose(base["pred"].to_numpy(), after["pred"].to_numpy(), rtol=1e-9)


def test_normalizer_uses_training_rows_only(long):
    cols = pipelines.normalizer_columns(dataset.ablation_columns(long, "ALL"))
    tr = long.index < FOLD.val_start
    norm = pipelines.AssetNormalizer(cols).fit(long.loc[tr, cols], long.loc[tr, "asset"])
    shifted = long.copy()
    shifted.loc[~tr, cols] = shifted.loc[~tr, cols] + 100.0
    norm2 = pipelines.AssetNormalizer(cols).fit(shifted.loc[tr, cols], shifted.loc[tr, "asset"])
    pd.testing.assert_frame_equal(norm.mean_, norm2.mean_)
    z = norm.transform(long.loc[tr, cols], long.loc[tr, "asset"])
    for a in ASSETS:                                           # training rows come out centred per asset
        m = z.loc[(long.loc[tr, "asset"] == a).to_numpy(), "lrv_15"].mean()
        assert abs(m) < 0.05


def test_asset_without_training_rows_falls_back_to_pooled_statistics(long):
    cols = ["lrv_15"]
    tr = (long.index < FOLD.val_start) & (long["asset"] != "C").to_numpy()
    norm = pipelines.AssetNormalizer(cols).fit(long.loc[tr, cols], long.loc[tr, "asset"])
    z = norm.transform(long.loc[long["asset"] == "C", cols], long.loc[long["asset"] == "C", "asset"])
    assert z["lrv_15"].notna().any()


def test_per_asset_skips_an_asset_without_enough_training_data(own, monkeypatch):
    monkeypatch.setattr(pipelines, "MIN_TRAIN_ROWS", 1000)
    short = dict(own)
    short["C"] = own["C"].iloc[5 * 390:]                       # C starts late: no training rows before val
    long2 = dataset.stack(dataset.attach_cross(short))
    fold = validation.Fold("late", pd.Timestamp("2021-03-01", tz=TZ), pd.Timestamp("2021-03-08", tz=TZ),
                           pd.Timestamp("2021-03-08", tz=TZ), pd.Timestamp("2021-03-20", tz=TZ))
    pred, infos = pipelines.run_fold(long2, fold, 15, "ridge", "per_asset", **FAST)
    assert {i["asset"] for i in infos} == {"A", "B"}           # C has no training rows: skipped, no crash
    assert set(pred["asset"]) == {"A", "B"}


def test_classification_threshold_comes_from_training_rows(long):
    base, _ = pipelines.run_fold(long, FOLD, 15, "logit", "pooled", task="clf", **FAST)
    assert set(base["y"].unique()) <= {0.0, 1.0} and ((base["pred"] >= 0) & (base["pred"] <= 1)).all()
    edited = long.copy()
    va = edited.index >= FOLD.val_start
    edited.loc[va, "rv_15"] *= 0.5                              # validation realized vol changes, training does not
    after, _ = pipelines.run_fold(edited, FOLD, 15, "logit", "pooled", task="clf", **FAST)
    np.testing.assert_allclose(base["pred"].to_numpy(), after["pred"].to_numpy(), rtol=1e-9)   # same model, same inputs
    assert base["y"].mean() != after["y"].mean()                # labels moved because the same threshold met new values


def test_loao_never_uses_the_held_out_asset_in_training(own):
    pred, info = pipelines.run_loao(own, FOLD, 15, "ridge", "B", **FAST)
    assert set(pred["asset"]) == {"B"} and info["asset"] == "B"
    # wreck B's training-period data: nothing about B's validation predictions may change
    wrecked = {a: f.copy() for a, f in own.items()}
    tr = wrecked["B"].index < FOLD.val_start
    wrecked["B"].loc[tr, :] = wrecked["B"].loc[tr, :] * 3.0
    pred2, _ = pipelines.run_loao(wrecked, FOLD, 15, "ridge", "B", **FAST)
    np.testing.assert_allclose(pred["pred"].to_numpy(), pred2["pred"].to_numpy(), rtol=1e-6)


def test_per_asset_lasso_records_which_features_it_kept(long):
    pred, infos = pipelines.run_fold(long, FOLD, 15, "lasso", "per_asset", **FAST)
    assert len(infos) == 3
    for i in infos:
        assert isinstance(i["selected_features"], list) and len(i["selected_features"]) == i["n_nonzero"]
