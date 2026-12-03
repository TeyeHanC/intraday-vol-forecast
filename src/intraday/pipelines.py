"""Training pipelines: how the data of the 17 assets is used to fit models (project description, Section 5).

    per_asset    one model per asset, trained on that asset's rows only
    pooled       one model on the rows of all assets, no asset information
    pooled_ids   one model on all assets with asset indicators and per-asset normalized predictors
    run_loao     leave-one-asset-out: pooled model trained on 16 assets, tested on the 17th

Everything that is fit uses training rows of the fold only: models, per-asset normalization statistics
and the top-decile thresholds. Validation rows are used for prediction only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, dataset, features, models, targets, validation

PIPELINES = ("per_asset", "pooled", "pooled_ids")
NORMALIZE_GROUPS = ("price_vol", "activity", "quote", "cross")
NOT_NORMALIZED = ("trade_missing",)
MIN_TRAIN_ROWS = 2000            # an asset with fewer training rows in a fold is skipped by per_asset


# ---------------------------------------------------------------------------
# helpers

def _masks(long: pd.DataFrame, fold, horizon: int, gap: int):
    tr, va = validation.split_masks(long.index, fold, gap)
    ok = dataset.valid_rows(long, horizon).to_numpy()
    return tr & ok, va & ok


def normalizer_columns(columns) -> list[str]:
    groups = features.feature_groups(columns)
    cols = [c for g in NORMALIZE_GROUPS for c in groups[g]]
    return [c for c in cols if c not in NOT_NORMALIZED]


class AssetNormalizer:
    """z-score per asset with statistics from the training rows. An asset without training rows
    (for example COIN before April) falls back to the pooled training statistics."""

    def __init__(self, columns):
        self.columns = list(columns)

    def fit(self, X: pd.DataFrame, assets: pd.Series):
        a = assets.astype(str).to_numpy()
        vals = X[self.columns].astype("float64")
        self.mean_ = vals.groupby(a).mean()
        self.std_ = vals.groupby(a).std(ddof=0).replace(0.0, np.nan)
        self.mean_all_ = vals.mean()
        self.std_all_ = vals.std(ddof=0).replace(0.0, np.nan)
        return self

    def transform(self, X: pd.DataFrame, assets: pd.Series) -> pd.DataFrame:
        a = assets.astype(str)
        mu = self.mean_.reindex(a).to_numpy()
        sd = self.std_.reindex(a).to_numpy()
        mu = np.where(np.isnan(mu), self.mean_all_.to_numpy(), mu)
        sd = np.where(np.isnan(sd), self.std_all_.fillna(1.0).to_numpy(), sd)
        out = X.copy()
        out[self.columns] = ((X[self.columns].to_numpy(dtype="float64") - mu) / sd).astype("float32")
        return out


def _add_ids(X: pd.DataFrame, assets: pd.Series, categories) -> pd.DataFrame:
    ids = pd.get_dummies(pd.Categorical(assets.astype(str), categories=list(categories)), dtype="float32")
    ids.columns = [f"id_{c}" for c in ids.columns]
    ids.index = X.index
    return pd.concat([X, ids], axis=1)


def _prediction_frame(long: pd.DataFrame, va: np.ndarray, horizon: int, pred: np.ndarray, task: str) -> pd.DataFrame:
    v = long.loc[va]
    out = pd.DataFrame(
        {"asset": v["asset"].astype(str).to_numpy(), "pred": pred, "base": v[f"lrv_{horizon}"].to_numpy(), "mso": v["mso"].to_numpy()},
        index=v.index,
    )
    out["y"] = v[f"y_{horizon}"].to_numpy()
    out["rv"] = v[f"rv_{horizon}"].to_numpy()
    return out


def _fit(task: str, kind: str, X, y, times, **kw):
    if task == "reg":
        return models.fit_regressor(kind, X, y, times, **kw)
    return models.fit_classifier(kind, X, y, times, **kw)


def _labels(long: pd.DataFrame, tr: np.ndarray, horizon: int) -> pd.Series:
    """Top-decile label with a threshold per asset from the training rows only (decision D1)."""
    rv = long[f"rv_{horizon}"]
    thr = rv[tr].groupby(long["asset"][tr].astype(str)).quantile(config.HIGH_VOL_QUANTILE)
    t = long["asset"].astype(str).map(thr)
    lab = (rv >= t).astype(float)
    lab[rv.isna() | t.isna()] = np.nan
    return lab


# ---------------------------------------------------------------------------
# the three pipelines

def run_fold(
    long: pd.DataFrame,
    fold,
    horizon: int,
    kind: str,
    pipeline: str,
    *,
    task: str = "reg",
    feature_set: str = "ALL",
    gap: int = config.GAP_MINUTES,
    **fit_kw,
) -> tuple[pd.DataFrame, list[dict]]:
    """Fit on the training rows of ``fold`` and predict its validation rows.

    Returns (predictions, fit infos). ``task`` is 'reg' (target y_H) or 'clf' (top-decile label; ``pred`` is a
    probability). ``kind='baseline'`` needs no fit and returns the historical-volatility forecast.
    Predictions are returned for the rows that are valid for horizon H (same rows for every model).
    """
    cols = dataset.ablation_columns(long, feature_set)
    tr, va = _masks(long, fold, horizon, gap)
    if not va.any():
        return pd.DataFrame(), []
    target = long[f"y_{horizon}"] if task == "reg" else _labels(long, tr, horizon)
    infos: list[dict] = []

    if kind == "baseline":
        pred = models.HistoricalVol(horizon).predict(long.loc[va])
        out = _prediction_frame(long, va, horizon, pred, task)
        if task == "clf":
            out["y"] = target[va].to_numpy()
            out = out[out["y"].notna()]
        return out, [{"kind": "baseline"}]

    assets = long["asset"].astype(str)
    X = long[cols]
    times = long.index

    def finish(pred):
        out = _prediction_frame(long, va, horizon, pred, task)
        if task == "clf":
            out["y"] = target[va].to_numpy()
            out = out[out["y"].notna()]          # an asset with no training rows has no threshold
        return out, infos

    if pipeline == "pooled":
        fit = _fit(task, kind, X[tr], target[tr].to_numpy(), times[tr], **fit_kw)
        infos.append({"asset": "ALL", **fit.info, "importance": fit.importance().to_dict()})
        return finish(fit.predict(X[va]))

    if pipeline == "pooled_ids":
        norm = AssetNormalizer(normalizer_columns(cols)).fit(X[tr], assets[tr])
        Xn = _add_ids(norm.transform(X[tr | va], assets[tr | va]), assets[tr | va], long["asset"].cat.categories)
        tr_in, va_in = tr[tr | va], va[tr | va]
        fit = _fit(task, kind, Xn[tr_in], target[tr].to_numpy(), times[tr], **fit_kw)
        infos.append({"asset": "ALL", **fit.info, "importance": fit.importance().to_dict()})
        pred = fit.predict(Xn[va_in])
        return finish(pred)

    if pipeline == "per_asset":
        pred = np.full(int(va.sum()), np.nan)
        va_assets = assets[va].to_numpy()
        for a in long["asset"].cat.categories:
            a_tr = tr & (assets.to_numpy() == a)
            a_va_local = va_assets == a
            if a_tr.sum() < MIN_TRAIN_ROWS or not a_va_local.any():
                continue
            fit = _fit(task, kind, X[a_tr], target[a_tr].to_numpy(), times[a_tr], **fit_kw)
            infos.append({"asset": a, **fit.info})
            a_va = va & (assets.to_numpy() == a)
            pred[a_va_local] = fit.predict(X[a_va])
        out, _ = finish(pred)
        return out.dropna(subset=["pred"]), infos

    raise ValueError(f"unknown pipeline {pipeline!r}")


def run_loao(
    own: dict[str, pd.DataFrame],
    fold,
    horizon: int,
    kind: str,
    held_out: str,
    *,
    feature_set: str = "ALL",
    gap: int = config.GAP_MINUTES,
    **fit_kw,
) -> tuple[pd.DataFrame, dict]:
    """Leave-one-asset-out: a pooled model fit on all assets but ``held_out`` (cross-asset predictors
    recomputed without it, so it influences nobody's features) predicts ``held_out``'s validation rows."""
    full = dataset.attach_cross(own, exclude={held_out})
    long = dataset.stack(full)
    cols = dataset.ablation_columns(long, feature_set)
    tr, va = _masks(long, fold, horizon, gap)
    is_h = (long["asset"].astype(str) == held_out).to_numpy()
    tr_fit, va_h = tr & ~is_h, va & is_h
    if not va_h.any() or tr_fit.sum() < MIN_TRAIN_ROWS:
        return pd.DataFrame(), {}
    fit = _fit("reg", kind, long.loc[tr_fit, cols], long.loc[tr_fit, f"y_{horizon}"].to_numpy(), long.index[tr_fit], **fit_kw)
    pred = fit.predict(long.loc[va_h, cols])
    return _prediction_frame(long, va_h, horizon, pred, "reg"), {"asset": held_out, **fit.info}
