"""Models: historical-volatility baseline, Ridge/Lasso, XGBoost, and classifiers for the top-decile task.

Every hyperparameter is chosen on the TRAINING rows only. The training period is split in time: the
earliest 80% of trading days fit candidate settings and the latest 20% score them (windows never cross a
day boundary, so the gap requirement is met). The chosen setting is then refit on all training rows.
Rows are never shuffled between the inner parts. To keep tuning fast, candidate settings are fit on at most
``max_tune_rows`` rows drawn at random from the inner-training days (drawing rows inside the training period
is not a train/test split).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import xgboost as xgb

RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
LASSO_ALPHAS = (1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
LOGIT_CS = (0.01, 0.1, 1.0)

XGB_FIXED = dict(
    tree_method="hist", learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
    reg_lambda=1.0, reg_alpha=0.0, max_bin=128,
)
XGB_GRID = (
    dict(max_depth=4, min_child_weight=20),
    dict(max_depth=6, min_child_weight=20),
    dict(max_depth=6, min_child_weight=100),
)
XGB_MAX_TREES = 600
XGB_EARLY_STOP = 30


# ---------------------------------------------------------------------------
# inner time split

def inner_split(times: pd.DatetimeIndex, frac_val: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Masks (inner-train, inner-validation): the latest ``frac_val`` of trading days validate."""
    day = pd.DatetimeIndex(times).normalize()
    days = np.sort(day.unique())
    if len(days) < 2:
        raise ValueError("need at least two trading days to split the training period")
    k = min(max(int(round(len(days) * (1 - frac_val))), 1), len(days) - 1)
    val = np.asarray(day >= days[k])
    return ~val, val


def _subsample(mask: np.ndarray, max_rows: int, rng: np.random.Generator) -> np.ndarray:
    idx = np.flatnonzero(mask)
    if len(idx) > max_rows:
        idx = rng.choice(idx, size=max_rows, replace=False)
    return np.sort(idx)


def _rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# ---------------------------------------------------------------------------
# baseline

class HistoricalVol:
    """Predicts log(future RV) by log(realized volatility over the preceding H minutes)."""

    def __init__(self, horizon: int):
        self.col = f"lrv_{horizon}"
        self.info = {"kind": "baseline"}

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.col].to_numpy(dtype="float64")


# ---------------------------------------------------------------------------
# fitted wrapper

@dataclass
class Fitted:
    kind: str
    model: object
    columns: list[str]
    info: dict = field(default_factory=dict)
    proba: bool = False

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.columns]
        if self.proba:
            return self.model.predict_proba(X)[:, 1]
        return np.asarray(self.model.predict(X), dtype="float64")

    def importance(self) -> pd.Series:
        """Coefficients (linear models) or gain (trees), indexed by predictor."""
        m = self.model
        if self.kind in ("ridge", "lasso"):
            est = m[-1]
            return pd.Series(np.asarray(est.coef_).ravel(), index=self.columns)
        if self.kind == "logit":
            return pd.Series(m[-1].coef_.ravel(), index=self.columns)
        gain = m.get_booster().get_score(importance_type="gain")
        return pd.Series({c: gain.get(c, 0.0) for c in self.columns})


# ---------------------------------------------------------------------------
# regressors

def _linear(kind: str, alpha: float):
    est = Ridge(alpha=alpha) if kind == "ridge" else Lasso(alpha=alpha, max_iter=2000, tol=1e-4)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)


def fit_regressor(
    kind: str,
    X: pd.DataFrame,
    y: np.ndarray,
    times: pd.DatetimeIndex,
    *,
    tune: bool = True,
    params: dict | None = None,
    max_tune_rows: int = 150_000,
    seed: int = 0,
    n_jobs: int = 8,
    prepare=None,
) -> Fitted:
    """Fit ``kind`` in {'ridge','lasso','xgb'} on training rows. ``times`` are the row timestamps
    (needed for the inner time split). ``params`` overrides the tuned choice (alpha, or XGBoost settings).

    ``prepare(fit_mask) -> (X, y)`` re-does the data-dependent preprocessing (normalization, time-of-day baseline,
    labels) from the rows where ``fit_mask`` is true. When given, tuning uses it with the inner-fit days only, so the
    inner validation days never influence the preprocessing of the candidates they score. The final refit uses the
    ``X`` and ``y`` passed in, which were prepared on all training rows."""
    cols = list(X.columns)
    y = np.asarray(y, dtype="float64")
    rng = np.random.default_rng(seed)
    info: dict = {"kind": kind, "n_train": int(len(y))}

    if kind in ("ridge", "lasso"):
        grid = RIDGE_ALPHAS if kind == "ridge" else LASSO_ALPHAS
        if params and "alpha" in params:
            best = params["alpha"]
        elif tune:
            tr, va = inner_split(times)
            Xi, yi = prepare(tr) if prepare is not None else (X, y)
            ok = np.isfinite(yi)
            itr = _subsample(tr & ok, max_tune_rows, rng)
            Xv, yv = Xi[va & ok], yi[va & ok]
            scores = {}
            for a in grid:
                m = _linear(kind, a).fit(Xi.iloc[itr], yi[itr])
                scores[a] = _rmse(yv, m.predict(Xv))
            best = min(scores, key=scores.get)
            info["tuning_rmse"] = scores
        else:
            best = grid[len(grid) // 2]
        model = _linear(kind, best).fit(X, y)
        info["alpha"] = best
        if kind == "lasso":
            info["n_nonzero"] = int((model[-1].coef_ != 0).sum())
        return Fitted(kind, model, cols, info)

    if kind == "xgb":
        fixed = {**XGB_FIXED, "n_jobs": n_jobs, "random_state": seed}
        if params:
            fixed.update({k: v for k, v in params.items() if k not in ("n_estimators",)})
        if tune and not (params and "max_depth" in params):
            tr, va = inner_split(times)
            Xi, yi = prepare(tr) if prepare is not None else (X, y)
            ok = np.isfinite(yi)
            itr = _subsample(tr & ok, max_tune_rows, rng)
            ev = _subsample(va & ok, max_tune_rows, rng)
            best, best_score, best_trees, trials = None, np.inf, None, []
            for cfg in XGB_GRID:
                m = xgb.XGBRegressor(
                    **{**fixed, **cfg}, n_estimators=XGB_MAX_TREES, early_stopping_rounds=XGB_EARLY_STOP, eval_metric="rmse"
                )
                m.fit(Xi.iloc[itr], yi[itr], eval_set=[(Xi.iloc[ev], yi[ev])], verbose=False)
                score = float(m.best_score)
                trials.append({**cfg, "rmse": score, "trees": int(m.best_iteration) + 1})
                if score < best_score:
                    best, best_score, best_trees = cfg, score, int(m.best_iteration) + 1
            info["tuning"] = trials
            fixed.update(best)
            n_trees = max(20, int(best_trees * 1.15))        # a little more data than the tuning fit
        else:
            n_trees = int((params or {}).get("n_estimators", 200))
            if "max_depth" not in fixed:
                fixed.update(XGB_GRID[1])
        model = xgb.XGBRegressor(**fixed, n_estimators=n_trees)
        model.fit(X, y, verbose=False)
        info.update({k: fixed[k] for k in ("max_depth", "min_child_weight", "learning_rate")}, n_estimators=n_trees)
        return Fitted(kind, model, cols, info)

    raise ValueError(f"unknown regressor {kind!r}")


# ---------------------------------------------------------------------------
# classifiers (top-decile task)

def fit_classifier(
    kind: str,
    X: pd.DataFrame,
    y: np.ndarray,
    times: pd.DatetimeIndex,
    *,
    tune: bool = True,
    max_tune_rows: int = 150_000,
    seed: int = 0,
    n_jobs: int = 8,
    prepare=None,
) -> Fitted:
    """Fit ``kind`` in {'logit','xgb'} for a 0/1 label; ``predict`` returns P(label = 1). ``prepare`` as in
    ``fit_regressor`` (labels and normalization re-derived from the inner-fit days)."""
    cols = list(X.columns)
    y = np.asarray(y, dtype="float64")
    rng = np.random.default_rng(seed)
    info: dict = {"kind": kind, "n_train": int(len(y)), "pos_rate": float(np.mean(y))}

    def logit(c):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=c, max_iter=300))

    if kind == "logit":
        best = 0.1
        if tune:
            tr, va = inner_split(times)
            Xi, yi = prepare(tr) if prepare is not None else (X, y)
            ok = np.isfinite(yi)
            itr = _subsample(tr & ok, max_tune_rows, rng)
            scores = {}
            for c in LOGIT_CS:
                m = logit(c).fit(Xi.iloc[itr], yi[itr])
                scores[c] = float(average_precision_score(yi[va & ok], m.predict_proba(Xi[va & ok])[:, 1]))
            best = max(scores, key=scores.get)
            info["tuning_prauc"] = scores
        model = logit(best).fit(X, y)
        info["C"] = best
        return Fitted("logit", model, cols, info, proba=True)

    if kind == "xgb":
        fixed = {**XGB_FIXED, "n_jobs": n_jobs, "random_state": seed, **XGB_GRID[0]}
        n_trees = 200
        if tune:
            tr, va = inner_split(times)
            Xi, yi = prepare(tr) if prepare is not None else (X, y)
            ok = np.isfinite(yi)
            itr = _subsample(tr & ok, max_tune_rows, rng)
            ev = _subsample(va & ok, max_tune_rows, rng)
            m = xgb.XGBClassifier(**fixed, n_estimators=XGB_MAX_TREES, early_stopping_rounds=XGB_EARLY_STOP, eval_metric="logloss")
            m.fit(Xi.iloc[itr], yi[itr], eval_set=[(Xi.iloc[ev], yi[ev])], verbose=False)
            n_trees = max(20, int((int(m.best_iteration) + 1) * 1.15))
        model = xgb.XGBClassifier(**fixed, n_estimators=n_trees)
        model.fit(X, y, verbose=False)
        info["n_estimators"] = n_trees
        return Fitted("xgb", model, cols, info, proba=True)

    raise ValueError(f"unknown classifier {kind!r}")
