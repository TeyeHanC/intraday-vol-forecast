"""Sensitivity sweeps for RQ7 (effect of regularization, XGBoost hyperparameters).

    python scripts/run_sweeps.py

Pooled model with asset indicators, horizon 15, trained on January-May and scored on June (validation fold 4).
Nothing here selects a model; the tables show how validation RMSE moves with each setting.
Writes reports/results/sweeps_linear.csv and sweeps_xgb.csv.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import xgboost as xgb

from intraday import config, dataset, models, pipelines, runs, validation

H = 15
FOLD = validation.make_folds(config.DATA_YEAR)[3]
XGB_BASE = dict(max_depth=6, min_child_weight=100, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, reg_alpha=0.0)
XGB_VARY = {
    "learning_rate": (0.03, 0.1, 0.3),
    "max_depth": (3, 6, 9),
    "min_child_weight": (1, 20, 100, 500),
    "subsample": (0.5, 0.8, 1.0),
    "colsample_bytree": (0.5, 0.8, 1.0),
    "reg_lambda": (0.0, 1.0, 10.0, 100.0),
    "reg_alpha": (0.0, 1.0, 10.0),
}
TREES = 400
CHECK = (25, 50, 100, 200, 400)


def prepare():
    own = dataset.load_own()
    long = dataset.stack(dataset.attach_cross(own))
    cols = dataset.ablation_columns(long, "ALL")
    tr, va = pipelines._masks(long, FOLD, H, config.GAP_MINUTES)
    assets = long["asset"].astype(str)
    norm = pipelines.AssetNormalizer(pipelines.normalizer_columns(cols)).fit(long.loc[tr, cols], assets[tr])
    both = tr | va
    Xn = pipelines._add_ids(norm.transform(long.loc[both, cols], assets[both]), assets[both], long["asset"].cat.categories)
    tr_in, va_in = tr[both], va[both]
    y = long.loc[both, f"y_{H}"].to_numpy()
    return Xn[tr_in], y[tr_in], Xn[va_in], y[va_in]


def rmse(a, b) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def linear_sweep(Xtr, ytr, Xva, yva) -> pd.DataFrame:
    rows = []
    for kind, grid in (("ridge", models.RIDGE_ALPHAS), ("lasso", models.LASSO_ALPHAS)):
        for a in grid:
            t = time.time()
            m = models._linear(kind, a).fit(Xtr, ytr)
            row = {"model": kind, "alpha": a, "train_rmse": rmse(ytr, m.predict(Xtr)), "val_rmse": rmse(yva, m.predict(Xva)),
                   "nonzero": int((m[-1].coef_ != 0).sum()), "n_features": Xtr.shape[1], "seconds": round(time.time() - t, 1)}
            rows.append(row)
            print(row, flush=True)
    return pd.DataFrame(rows)


def xgb_sweep(Xtr, ytr, Xva, yva) -> pd.DataFrame:
    rows, seen = [], set()
    for param, values in XGB_VARY.items():
        for v in values:
            cfg = {**XGB_BASE, param: v}
            key = tuple(sorted(cfg.items()))
            if key in seen:                       # the base configuration appears in every group; fit it once
                continue
            seen.add(key)
            t = time.time()
            m = xgb.XGBRegressor(**cfg, n_estimators=TREES, tree_method="hist", max_bin=128, n_jobs=8, random_state=0)
            m.fit(Xtr, ytr, verbose=False)
            sec = round(time.time() - t, 1)
            for k in CHECK:
                rows.append({"param": param, "value": v, "is_base": cfg == XGB_BASE, "n_trees": k,
                             "val_rmse": rmse(yva, m.predict(Xva, iteration_range=(0, k))), "fit_seconds": sec})
            print(param, v, f"{sec}s", f"rmse@{TREES}={rows[-1]['val_rmse']:.4f}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    Xtr, ytr, Xva, yva = prepare()
    print(f"train {len(ytr)} rows, validation {len(yva)} rows, {Xtr.shape[1]} predictors", flush=True)
    runs.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    linear_sweep(Xtr, ytr, Xva, yva).to_csv(runs.RESULTS_DIR / "sweeps_linear.csv", index=False)
    xgb_sweep(Xtr, ytr, Xva, yva).to_csv(runs.RESULTS_DIR / "sweeps_xgb.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
