"""Sensitivity sweeps for RQ7 (effect of regularization, XGBoost hyperparameters).

    python scripts/run_sweeps.py

Pooled model with asset indicators, horizon 15, trained on January-May and scored on June (validation fold 4).
Nothing here selects a model; the tables show how validation RMSE moves with each setting. The XGBoost sweep changes one setting
at a time around the fixed base configuration XGB_BASE below (not around the tuned defaults of models.py), with a fixed tree count.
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

from intraday import config, dataset, models, pipelines, prep, runs, validation, version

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


def prepare(long=None, fold=FOLD, horizon: int = H):
    """Training and validation data of the sweep: the same preparation as the pooled_ids pipeline (time-of-day baseline,
    per-asset normalization and asset indicators fitted on the fold's training rows), built with ``prep.FoldPrep``."""
    if long is None:
        long = dataset.stack(dataset.attach_cross(dataset.load_own()))
    cols = dataset.ablation_columns(long, "ALL")
    tr, va = pipelines._masks(long, fold, horizon, config.GAP_MINUTES)
    Ftr, Fva = long[tr], long[va]
    all_rows = np.ones(len(Ftr), dtype=bool)
    p = prep.FoldPrep(cols, horizon, "reg", True, long["asset"].cat.categories).fit(Ftr, all_rows)
    return p.transform(Ftr, fit_rows=all_rows), p.target(Ftr).to_numpy(), p.transform(Fva), p.target(Fva).to_numpy()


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
    stamp = runs.RESULTS_DIR / "sweeps_VERSION.txt"
    stamp.unlink(missing_ok=True)                                   # no stamp while the sweep files are being replaced
    lin, xg = linear_sweep(Xtr, ytr, Xva, yva), xgb_sweep(Xtr, ytr, Xva, yva)
    for df, name in ((lin, "sweeps_linear.csv"), (xg, "sweeps_xgb.csv")):
        df.to_csv(runs.RESULTS_DIR / (name + ".tmp"), index=False)
    for name in ("sweeps_linear.csv", "sweeps_xgb.csv"):             # both files are replaced together, the stamp comes last
        (runs.RESULTS_DIR / (name + ".tmp")).replace(runs.RESULTS_DIR / name)
    stamp.write_text(f"sweep_version {version.sweep_version()}\n")
    print("done")


if __name__ == "__main__":
    main()
