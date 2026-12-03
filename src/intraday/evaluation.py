"""Evaluation metrics and slicing (project description, Section 7).

Predictions are frames with columns ``asset``, ``y`` (target), ``pred``, ``base`` (historical-volatility
forecast), ``rv`` (realized volatility), ``mso`` (minutes since open) and a time index.

Regression (target y = log(RV + eps)):
    mae, rmse            on log volatility
    r2_oos               1 - SSE(model) / SSE(baseline), out of sample, relative to the historical-volatility baseline
    qlike                on the variance scale (D15): with realized variance v = RV^2 and forecast h = (exp(pred) - eps)^2,
                         QLIKE = mean( v/h - log(v/h) - 1 ). It is 0 for a perfect forecast and larger when h is too small
                         than when it is too large by the same factor.
    spearman             rank correlation between predicted log volatility and realized log volatility
Classification (label = RV in the top decile of the asset's training distribution):
    pr_auc               average precision
    recall_at_flag_rate  share of true high-volatility rows found when the top ``rate`` of rows by score are flagged
    calibration          reliability table in score quantile bins, expected calibration error and Brier score
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from . import config

VAR_FLOOR = 1e-12     # floor on variances inside QLIKE (a variance of 1e-12 is RV = 1e-6)


# ---------------------------------------------------------------------------
# comparing models: one shared definition of "the same rows" (review R16, R23)

REFERENCE_COLUMNS = ("y", "rv", "base", "mso", "gap", "nret")   # must be identical across models on shared rows
FINITE_COLUMNS = ("pred", "base", "y", "rv")


def _keys(f: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays([f.index, f["asset"].astype(str)])


DISCRETE_COLUMNS = ("mso", "gap", "nret")        # integer-valued audit fields: must be exactly equal
PRODUCTION_COLUMNS = ("asset", "pred", "base", "y", "rv", "mso", "gap", "nret")   # what every saved run carries


def common_predictions(frames: list[pd.DataFrame], rtol: float = 1e-6, require: tuple = ()) -> list[pd.DataFrame]:
    """Cut prediction frames to the (time, asset) rows that EVERY frame predicted with finite values in every frame, in one
    canonical order, and verify that the reference columns are the same in all frames on those rows.

    Checks (each raises ValueError): a duplicate key; a column in ``require`` missing from any frame; a reference column present
    in some frames but not in others; discrete audit fields (``mso``, ``gap``, ``nret``) that are not exactly equal (an inexact
    count would make a later ``== H`` filter pick different rows in different frames); continuous references (``y``, ``rv``,
    ``base``) that differ by more than ``rtol`` relative to their value (no absolute slack, so values near zero must match too).
    Returns frames with zero rows when nothing is shared. Pass ``require=PRODUCTION_COLUMNS`` for saved runs (review R16, R23, R28)."""
    for c in require:
        for f in frames:
            if c != "asset" and c not in f:
                raise ValueError(f"required column {c!r} is missing from a prediction frame")
    keys = [_keys(f) for f in frames]
    for k in keys:
        if not k.is_unique:
            raise ValueError("duplicate (time, asset) key in a prediction frame")
    for c in REFERENCE_COLUMNS:
        have = [c in f for f in frames]
        if any(have) and not all(have):
            raise ValueError(f"reference column {c!r} is present in some compared frames and missing in others")
    inter = keys[0]
    for k in keys[1:]:
        inter = inter.intersection(k)
    good = None
    for f, k in zip(frames, keys):
        cols = [c for c in FINITE_COLUMNS if c in f]
        fin = pd.Series(np.isfinite(f[cols].to_numpy(dtype=float)).all(axis=1), index=k)
        fin = fin[fin.index.isin(inter)]
        good = fin if good is None else (good & fin.reindex(good.index))
    good_keys = good.index[good.to_numpy()]
    out = []
    for f, k in zip(frames, keys):
        g = f[k.isin(good_keys)]
        out.append(g.iloc[_keys(g).argsort()])                  # canonical order: time, then asset
    for c in REFERENCE_COLUMNS:
        if c not in out[0]:
            continue
        ref = out[0][c].to_numpy(dtype=float)
        for other in out[1:]:
            val = other[c].to_numpy(dtype=float)
            same = np.array_equal(ref, val, equal_nan=True) if c in DISCRETE_COLUMNS else np.allclose(ref, val, rtol=rtol, atol=0.0, equal_nan=True)
            if not same:
                raise ValueError(f"reference column {c!r} differs between the compared prediction frames")
    return out


# ---------------------------------------------------------------------------
# regression

def qlike(rv: np.ndarray, log_pred: np.ndarray, eps: float = config.EPS) -> float:
    """Mean QLIKE of the variance forecast implied by a log-RV forecast (D15)."""
    v = np.maximum(np.asarray(rv, dtype="float64") ** 2, VAR_FLOOR)
    forecast_rv = np.maximum(np.exp(np.asarray(log_pred, dtype="float64")) - eps, 0.0)   # clip before squaring
    h = np.maximum(forecast_rv ** 2, VAR_FLOOR)
    r = v / h
    return float(np.mean(r - np.log(r) - 1.0))


def regression_metrics(df: pd.DataFrame) -> dict:
    """Metrics for one set of predictions; the baseline's own errors are included for reference."""
    cols = ["y", "pred", "base", "rv"]
    finite = np.isfinite(df[cols].to_numpy(dtype=float)).all(axis=1)       # one policy: nonfinite rows are dropped and counted
    n_dropped = int((~finite).sum())
    df = df[finite]
    if len(df) == 0:
        return {"n": 0, "n_dropped": n_dropped, **{k: np.nan for k in ("mae", "rmse", "r2_oos", "qlike", "spearman", "base_mae", "base_rmse", "base_qlike")}}
    y, p, b = df["y"].to_numpy(), df["pred"].to_numpy(), df["base"].to_numpy()
    sse_m, sse_b = np.sum((y - p) ** 2), np.sum((y - b) ** 2)
    rho = spearmanr(p, y).statistic if len(df) > 2 and np.std(p) > 0 else np.nan
    return {
        "n": int(len(df)),
        "n_dropped": n_dropped,
        "mae": float(np.mean(np.abs(y - p))),
        "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "r2_oos": float(1.0 - sse_m / sse_b) if sse_b > 0 else np.nan,
        "qlike": qlike(df["rv"].to_numpy(), p),
        "spearman": float(rho),
        "base_mae": float(np.mean(np.abs(y - b))),
        "base_rmse": float(np.sqrt(np.mean((y - b) ** 2))),
        "base_qlike": qlike(df["rv"].to_numpy(), b),
    }


# ---------------------------------------------------------------------------
# classification

def recall_at_flag_rate(y: np.ndarray, score: np.ndarray, rate: float = 0.10) -> tuple[float, float]:
    """(recall, precision) when the ``rate`` share of rows with the highest score is flagged."""
    n_flag = max(1, int(round(rate * len(y))))
    order = np.argsort(-np.asarray(score), kind="stable")[:n_flag]
    tp = float(np.sum(np.asarray(y)[order]))
    pos = float(np.sum(y))
    return (tp / pos if pos > 0 else np.nan), tp / n_flag


def calibration_table(y: np.ndarray, prob: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Reliability table: rows are quantile bins of the predicted probability."""
    d = pd.DataFrame({"y": np.asarray(y, dtype=float), "p": np.asarray(prob, dtype=float)})
    if d["p"].nunique() == 1:
        d["bin"] = 0                                    # identical scores cannot be split by row order
    else:
        d["bin"] = pd.qcut(d["p"], bins, labels=False, duplicates="drop")
    t = d.groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean")).reset_index()
    return t


def classification_metrics(df: pd.DataFrame, probability: bool = True, flag_rate: float = 0.10) -> dict:
    """PR-AUC, recall among high-volatility rows, calibration summary. ``probability=False`` for a score
    that is not a probability (the baseline): calibration is then not reported. With a single class the
    ranking metrics (PR-AUC, ROC-AUC) are undefined and reported as missing; recall, precision, ECE and Brier stay defined."""
    nan_keys = ("pr_auc", "roc_auc", "recall_at_flag", "precision_at_flag", "ece", "brier")
    df = df[np.isfinite(df[["y", "pred"]].to_numpy(dtype=float)).all(axis=1)]
    if len(df) == 0:
        return {"n": 0, "pos_rate": np.nan, **{k: np.nan for k in nan_keys}}
    y, s = df["y"].to_numpy(), df["pred"].to_numpy()
    out = {"n": int(len(df)), "pos_rate": float(np.mean(y))}
    rec, prec = recall_at_flag_rate(y, s, flag_rate)
    both = len(np.unique(y)) == 2
    out.update(
        pr_auc=float(average_precision_score(y, s)) if both else np.nan,
        roc_auc=float(roc_auc_score(y, s)) if both else np.nan,
        recall_at_flag=rec, precision_at_flag=prec,
    )
    if probability:
        cal = calibration_table(y, s)
        out["ece"] = float(np.sum(cal["n"] / cal["n"].sum() * np.abs(cal["mean_pred"] - cal["observed"])))
        out["brier"] = float(np.mean((s - y) ** 2))
    else:
        out["ece"] = out["brier"] = np.nan
    return out


# ---------------------------------------------------------------------------
# slicing

def tod_bucket(mso: pd.Series, minutes: int = 30) -> pd.Series:
    """Clock-time label of the start of the bucket: mso 0 is 09:30."""
    start = 570 + (np.asarray(mso, dtype=int) // minutes) * minutes
    return pd.Series([f"{m // 60:02d}:{m % 60:02d}" for m in start], index=mso.index)


def market_regime(
    long: pd.DataFrame, train, column: str = "lrv_30", q: tuple[float, float] = (1 / 3, 2 / 3), eps: float = config.EPS
) -> pd.Series:
    """Market-volatility regime 0 (calm), 1, 2 (turbulent) for every timestamp (decision D6).

    The market level is the mean over the assets present at that minute of their past realized volatility
    (exp of ``column`` minus eps, so a mean of RV, not of log RV). The tercile cut points come from the timestamps of
    the ELIGIBLE TRAINING rows only (``train`` is a boolean mask over ``long``). A minute with no market value has a missing regime."""
    rv = (np.exp(long[column].astype(float)) - eps).clip(lower=0.0)
    mkt = rv.groupby(level=0).mean()
    mkt_train = rv[np.asarray(train, dtype=bool)].groupby(level=0).mean()
    lo, hi = mkt_train.quantile(list(q)).to_numpy()
    regime = pd.Series(np.where(mkt < lo, 0, np.where(mkt < hi, 1, 2)), index=mkt.index, name="regime", dtype="float64")
    return regime.where(mkt.notna() & np.isfinite(lo) & np.isfinite(hi))


def add_slices(preds: pd.DataFrame, regime: pd.Series | None = None) -> pd.DataFrame:
    out = preds.copy()
    out["tod"] = tod_bucket(out["mso"]).to_numpy()
    if regime is not None:
        out["regime"] = regime.reindex(out.index).to_numpy()
    return out


def slice_metrics(preds: pd.DataFrame, by: str, task: str = "reg", **kw) -> pd.DataFrame:
    """Metrics for each value of the column ``by`` (asset, tod, regime, ...)."""
    f = regression_metrics if task == "reg" else lambda d: classification_metrics(d, **kw)
    rows = {k: f(g) for k, g in preds.groupby(by, observed=True, dropna=False)}
    return pd.DataFrame(rows).T.rename_axis(by)
