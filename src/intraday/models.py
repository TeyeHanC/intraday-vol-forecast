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

RIDGE_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
LASSO_ALPHAS = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1)
LOGIT_CS = (0.01, 0.1, 1.0)

XGB_FIXED = dict(
    tree_method="hist", learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
    reg_lambda=1.0, reg_alpha=0.0, max_bin=128,
)
# Coordinate search: depth first (at the base weight), then the minimum child weight (at the best depth). Depth 2 is included
# because the first run picked the shallowest depth on offer, which is an edge (review R13).
XGB_DEPTHS = (2, 3, 5, 7)
XGB_WEIGHTS = (20, 100, 400)
XGB_BASE_WEIGHT = 100
XGB_MAX_TREES = 800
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
        if self.kind == "constant":
            return m.importance(self.columns)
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
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), est)


def fit_regressor(
    kind: str,
    X: pd.DataFrame,
    y: np.ndarray,
    times: pd.DatetimeIndex,
    *,
    tune: bool = True,
    params: dict | None = None,
    max_tune_rows: int = 100_000,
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
            trials: list[dict] = []

            def trial(cfg):
                m = xgb.XGBRegressor(
                    **{**fixed, **cfg}, n_estimators=XGB_MAX_TREES, early_stopping_rounds=XGB_EARLY_STOP, eval_metric="rmse"
                )
                m.fit(Xi.iloc[itr], yi[itr], eval_set=[(Xi.iloc[ev], yi[ev])], verbose=False)
                trials.append({**cfg, "rmse": float(m.best_score), "trees": int(m.best_iteration) + 1})

            for d in XGB_DEPTHS:                                              # step 1: depth
                trial(dict(max_depth=d, min_child_weight=XGB_BASE_WEIGHT))
            best_d = min(trials, key=lambda t: t["rmse"])["max_depth"]
            for w in XGB_WEIGHTS:                                             # step 2: minimum child weight at that depth
                if w != XGB_BASE_WEIGHT:
                    trial(dict(max_depth=best_d, min_child_weight=w))
            top = min(trials, key=lambda t: t["rmse"])
            best, best_trees = dict(max_depth=top["max_depth"], min_child_weight=top["min_child_weight"]), top["trees"]
            info["tuning"] = trials
            fixed.update(best)
            n_trees = max(1, best_trees)                     # the count picked on the inner block, no floor (review R13)
        else:
            n_trees = int((params or {}).get("n_estimators", 200))
            if "max_depth" not in fixed:
                fixed.update(dict(max_depth=3, min_child_weight=XGB_BASE_WEIGHT))
        model = xgb.XGBRegressor(**fixed, n_estimators=n_trees)
        model.fit(X, y, verbose=False)
        info.update({k: fixed[k] for k in ("max_depth", "min_child_weight", "learning_rate")}, n_estimators=n_trees)
        return Fitted(kind, model, cols, info)

    raise ValueError(f"unknown regressor {kind!r}")


# ---------------------------------------------------------------------------
# classifiers (top-decile task)

class ConstantProbability:
    """Fallback when the training labels contain one class only: predicts the (smoothed) training rate."""

    def __init__(self, y):
        y = np.asarray(y, dtype=float)
        self.p_ = float((y.sum() + 0.5) / (len(y) + 1.0))

    def predict_proba(self, X):
        return np.column_stack([np.full(len(X), 1.0 - self.p_), np.full(len(X), self.p_)])

    def importance(self, columns):
        return pd.Series(0.0, index=columns)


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
    if len(np.unique(y[np.isfinite(y)])) < 2:                       # one class only: no model can be fit
        info["fallback"] = "constant probability (single class in the training labels)"
        return Fitted("constant", ConstantProbability(y[np.isfinite(y)]), cols, info, proba=True)

    def logit(c):
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), LogisticRegression(C=c, max_iter=300))

    if kind == "logit":
        best = 0.1
        if tune:
            tr, va = inner_split(times)
            Xi, yi = prepare(tr) if prepare is not None else (X, y)
            ok = np.isfinite(yi)
            itr = _subsample(tr & ok, max_tune_rows, rng)
            scores = {}
            if len(np.unique(yi[itr])) < 2 or len(np.unique(yi[va & ok])) < 2:
                info["tuning_skipped"] = "a tuning block has a single class; default C used"
            else:
                for c in LOGIT_CS:
                    m = logit(c).fit(Xi.iloc[itr], yi[itr])
                    scores[c] = float(average_precision_score(yi[va & ok], m.predict_proba(Xi[va & ok])[:, 1]))
                best = max(scores, key=scores.get)
                info["tuning_prauc"] = scores
        model = logit(best).fit(X, y)
        info["C"] = best
        return Fitted("logit", model, cols, info, proba=True)

    if kind == "xgb":
        fixed = {**XGB_FIXED, "n_jobs": n_jobs, "random_state": seed, "max_depth": 3, "min_child_weight": 20}
        n_trees = 200
        if tune:
            tr, va = inner_split(times)
            Xi, yi = prepare(tr) if prepare is not None else (X, y)
            ok = np.isfinite(yi)
            itr = _subsample(tr & ok, max_tune_rows, rng)
            ev = _subsample(va & ok, max_tune_rows, rng)
            if len(np.unique(yi[itr])) < 2 or len(np.unique(yi[ev])) < 2:
                info["tuning_skipped"] = "a tuning block has a single class; 200 trees used"
                itr = ev = None
        if tune and itr is not None:
            m = xgb.XGBClassifier(**fixed, n_estimators=XGB_MAX_TREES, early_stopping_rounds=XGB_EARLY_STOP, eval_metric="logloss")
            m.fit(Xi.iloc[itr], yi[itr], eval_set=[(Xi.iloc[ev], yi[ev])], verbose=False)
            n_trees = max(1, int(m.best_iteration) + 1)
        model = xgb.XGBClassifier(**fixed, n_estimators=n_trees)
        model.fit(X, y, verbose=False)
        info["n_estimators"] = n_trees
        return Fitted("xgb", model, cols, info, proba=True)

    raise ValueError(f"unknown classifier {kind!r}")
