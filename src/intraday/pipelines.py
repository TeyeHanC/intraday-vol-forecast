"""Training pipelines: how the data of the 17 assets is used to fit models (project description, Section 5).

    per_asset    one model per asset, trained on that asset's rows only
    pooled       one model on the rows of all assets, no asset information
    pooled_ids   one model on all assets with asset indicators and per-asset normalized predictors
    run_loao     leave-one-asset-out: pooled model trained on 16 assets, tested on the 17th

Everything that is fit uses training rows of the fold only: models, the time-of-day volume baseline, per-asset
normalization statistics and the top-decile thresholds (``prep.FoldPrep``). The same preparation is refit on the
inner-fit days during tuning (the ``prepare`` callback of ``models.fit_*``). Validation rows are used for prediction only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, dataset, models, validation
from .prep import AssetNormalizer, FoldPrep, normalizer_columns  # noqa: F401  (re-exported)

PIPELINES = ("per_asset", "pooled", "pooled_ids")
MIN_TRAIN_ROWS = 2000            # an asset with fewer training rows in a fold is skipped by per_asset


# ---------------------------------------------------------------------------
# helpers

def _masks(long: pd.DataFrame, fold, horizon: int, gap: int):
    if gap < horizon:
        raise ValueError(f"gap {gap} minutes is shorter than the horizon {horizon}: training targets would overlap validation")
    tr, va = validation.split_masks(long.index, fold, gap)
    ok = dataset.valid_rows(long, horizon).to_numpy()
    return tr & ok, va & ok


def _prediction_frame(long: pd.DataFrame, va: np.ndarray, horizon: int, pred: np.ndarray) -> pd.DataFrame:
    v = long.loc[va]
    out = pd.DataFrame(
        {"asset": v["asset"].astype(str).to_numpy(), "pred": pred, "base": v[f"lrv_{horizon}"].to_numpy(), "mso": v["mso"].to_numpy()},
        index=v.index,
    )
    out["y"] = v[f"y_{horizon}"].to_numpy()
    out["rv"] = v[f"rv_{horizon}"].to_numpy()
    out["gap"] = v[f"gap_{horizon}"].to_numpy()          # 1 if the target window contains a no-trade minute
    out["nret"] = v[f"nret_{horizon}"].to_numpy()        # real number of returns in the baseline window (audit field)
    return out


def _fit(task: str, kind: str, X, y, times, **kw):
    if task == "reg":
        return models.fit_regressor(kind, X, y, times, **kw)
    return models.fit_classifier(kind, X, y, times, **kw)


def _fit_predict(Ftr: pd.DataFrame, Fva: pd.DataFrame, cols, horizon, task, kind, normalize, categories, **fit_kw):
    """Prepare on all rows of ``Ftr``, tune with preparation refit on the inner-fit days, fit, predict ``Fva``."""
    def make(mask):
        return FoldPrep(cols, horizon, task, normalize, categories).fit(Ftr, mask)

    all_rows = np.ones(len(Ftr), dtype=bool)
    prep = make(all_rows)
    X, y = prep.transform(Ftr, fit_rows=all_rows), prep.target(Ftr).to_numpy()      # training rows: historical baseline

    def prepare(fit_mask):
        p = make(fit_mask)                                    # inner-fit days build the baseline and the statistics,
        return p.transform(Ftr, fit_rows=fit_mask), p.target(Ftr).to_numpy()   # inner-validation rows get the frozen one

    fit = _fit(task, kind, X, y, Ftr.index, prepare=prepare, **fit_kw)
    return fit.predict(prep.transform(Fva)), fit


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
    categories = long["asset"].cat.categories
    Ftr, Fva = long[tr], long[va]
    label_prep = FoldPrep(cols, horizon, task, False, categories).fit(Ftr, np.ones(len(Ftr), dtype=bool))
    val_target = label_prep.target(Fva).to_numpy()

    def finish(pred, infos):
        out = _prediction_frame(long, va, horizon, pred)
        if task == "clf":
            out["y"] = val_target
            out = out[out["y"].notna()]              # an asset with no training rows has no threshold
        return out, infos

    if kind == "baseline":
        return finish(models.HistoricalVol(horizon).predict(Fva), [{"kind": "baseline"}])

    if pipeline in ("pooled", "pooled_ids"):
        pred, fit = _fit_predict(Ftr, Fva, cols, horizon, task, kind, pipeline == "pooled_ids", categories, **fit_kw)
        return finish(pred, [{"asset": "ALL", **fit.info, "importance": fit.importance().to_dict()}])

    if pipeline == "per_asset":
        pred = np.full(len(Fva), np.nan)
        infos: list[dict] = []
        a_tr, a_va = Ftr["asset"].astype(str).to_numpy(), Fva["asset"].astype(str).to_numpy()
        for a in categories:
            m_tr, m_va = a_tr == a, a_va == a
            if m_tr.sum() < MIN_TRAIN_ROWS or not m_va.any():
                continue
            p, fit = _fit_predict(Ftr[m_tr], Fva[m_va], cols, horizon, task, kind, False, categories, **fit_kw)
            pred[m_va] = p
            info = {"asset": a, **fit.info}
            if kind == "lasso":
                info["selected_features"] = fit.importance().loc[lambda coef: coef != 0].index.tolist()    # names, not only the count
            infos.append(info)
        out, infos = finish(pred, infos)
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
    recomputed without it, so it influences nobody's features) predicts ``held_out``'s validation rows.
    The held-out asset has no fit rows, so its time-of-day baseline is missing (imputed by the model)."""
    full = dataset.attach_cross(own, exclude={held_out})
    long = dataset.stack(full)
    cols = dataset.ablation_columns(long, feature_set)
    tr, va = _masks(long, fold, horizon, gap)
    is_h = (long["asset"].astype(str) == held_out).to_numpy()
    tr_fit, va_h = tr & ~is_h, va & is_h
    if not va_h.any() or tr_fit.sum() < MIN_TRAIN_ROWS:
        return pd.DataFrame(), {}
    pred, fit = _fit_predict(long[tr_fit], long[va_h], cols, horizon, "reg", kind, False, long["asset"].cat.categories, **fit_kw)
    return _prediction_frame(long, va_h, horizon, pred), {"asset": held_out, **fit.info}
