"""Everything that is fitted from data before a model sees it, fitted on the FIT rows only.

Three things depend on the data: the time-of-day volume baseline, the per-asset normalization and the
top-decile thresholds. ``FoldPrep.fit(frame, fit_mask)`` learns them from the rows where ``fit_mask`` is true and
``transform`` applies them to any rows. The same class is used for the outer fold (fit on the training rows) and,
through the ``prepare`` callback of ``models.fit_*``, inside the inner tuning split (fit on the inner-fit days only),
so the days that score a candidate never influence the candidate's preprocessing (review R1).

The time-of-day volume baseline has two forms (review R2, R15, decision D19). Rows that are in the fit set get, as their
baseline, the mean over strictly EARLIER fit days of the same asset and time bucket, so a training row's predictor never
depends on later bars. Rows that are scored (validation, or the inner-validation block) get the baseline frozen on all fit
days. Both are built from fit rows only, and the normalizer is fit on the historical form that the model is trained on.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, features

FOLD_FITTED = ["lvol_tod"]            # predictors that exist only after fitting (not in the cached data set)
TOD_MIN_ROWS = 5 * features.TOD_BUCKET   # at least about five days of a bucket before its baseline is used


def normalizer_columns(columns) -> list[str]:
    groups = features.feature_groups(columns)
    cols = [c for g in ("price_vol", "activity", "quote", "cross") for c in groups[g]]
    return [c for c in cols if c != "trade_missing"]


class AssetNormalizer:
    """z-score per asset with statistics from the fit rows. An asset without fit rows (for example COIN before
    April) falls back to the pooled fit statistics."""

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


class FoldPrep:
    """Fit on ``fit_mask`` rows of ``frame``; transform any rows of a frame with the same columns.

    ``frame`` must have ``asset``, ``mso``, ``lvol_ma_5``, the predictor ``columns`` and, for classification,
    ``rv_<horizon>``. ``normalize`` adds per-asset z-scores and asset indicators (pipeline pooled_ids)."""

    def __init__(self, columns, horizon: int, task: str = "reg", normalize: bool = False, categories=()):
        self.columns = list(columns)
        self.model_columns = self.columns + [c for c in FOLD_FITTED if c not in self.columns]
        self.horizon, self.task, self.normalize, self.categories = horizon, task, normalize, list(categories)

    # -- helpers
    def _frozen_tod(self, frame: pd.DataFrame) -> np.ndarray:
        """Baseline frozen on all fit rows (used for rows that are scored)."""
        idx = pd.MultiIndex.from_arrays([frame["asset"].astype(str).to_numpy(), (frame["mso"].to_numpy() // features.TOD_BUCKET).astype(int)])
        return np.array(self.tod_.reindex(idx).to_numpy(), dtype="float64")     # a writable copy

    @staticmethod
    def _historical_tod(rows: pd.DataFrame) -> np.ndarray:
        """For each row, the mean of lvol_ma_5 over strictly earlier days of the same asset and time bucket among rows
        (NaN until about five days of a bucket exist). Uses no bar later than the row's own day."""
        a = rows["asset"].astype(str).to_numpy()
        b = (rows["mso"].to_numpy() // features.TOD_BUCKET).astype(int)
        day = rows.index.normalize()
        d = pd.DataFrame({"a": a, "b": b, "day": day, "y": rows["lvol_ma_5"].to_numpy(dtype="float64")})
        g = d.groupby(["a", "b", "day"])["y"].agg(["sum", "count"]).sort_index()
        prior = g.groupby(level=[0, 1]).cumsum() - g                     # sums and counts of earlier days only
        base = (prior["sum"] / prior["count"].where(prior["count"] > 0)).where(prior["count"] >= TOD_MIN_ROWS)
        return base.reindex(pd.MultiIndex.from_arrays([a, b, day])).to_numpy()

    def _base(self, frame: pd.DataFrame, tod: np.ndarray) -> pd.DataFrame:
        X = frame[self.columns].copy()
        X["lvol_tod"] = (frame["lvol_ma_5"].to_numpy(dtype="float64") - tod).astype("float32")
        return X

    # -- fit / transform
    def fit(self, frame: pd.DataFrame, fit_mask) -> "FoldPrep":
        m = np.asarray(fit_mask, dtype=bool)
        fit = frame[m]
        a = fit["asset"].astype(str).to_numpy()
        bucket = (fit["mso"].to_numpy() // features.TOD_BUCKET).astype(int)
        g = fit["lvol_ma_5"].groupby([a, bucket]).agg(["mean", "count"])
        self.tod_ = g["mean"].where(g["count"] >= TOD_MIN_ROWS)
        self.tod_.index = self.tod_.index.set_names(["asset", "bucket"])
        if self.normalize:
            X0 = self._base(fit, self._historical_tod(fit))          # the form the model is trained on
            self.norm_ = AssetNormalizer(normalizer_columns(list(X0.columns))).fit(X0, fit["asset"])
        if self.task == "clf":
            rv = fit[f"rv_{self.horizon}"]
            self.thr_ = rv.groupby(a).quantile(config.HIGH_VOL_QUANTILE)       # per asset, fit rows only (D1)
        return self

    def transform(self, frame: pd.DataFrame, fit_rows=None) -> pd.DataFrame:
        """Predictors for frame. Rows flagged in fit_rows (a boolean mask over frame) are fit rows and get the
        historical baseline; all other rows get the frozen one. With fit_rows=None every row is scored (frozen)."""
        tod = self._frozen_tod(frame)
        if fit_rows is not None:
            fr = np.asarray(fit_rows, dtype=bool)
            tod[fr] = self._historical_tod(frame[fr])
        X = self._base(frame, tod)
        if self.normalize:
            X = self.norm_.transform(X, frame["asset"])
            ids = pd.get_dummies(pd.Categorical(frame["asset"].astype(str), categories=self.categories), dtype="float32")
            ids.columns = [f"id_{c}" for c in ids.columns]
            ids.index = X.index
            X = pd.concat([X, ids], axis=1)
        return X

    def target(self, frame: pd.DataFrame) -> pd.Series:
        """Regression target y_H, or the 0/1 top-decile label (NaN where the asset has no fit rows)."""
        if self.task == "reg":
            return frame[f"y_{self.horizon}"]
        rv = frame[f"rv_{self.horizon}"]
        thr = frame["asset"].astype(str).map(self.thr_)
        lab = (rv >= thr).astype(float)
        lab[rv.isna() | thr.isna()] = np.nan
        return lab
