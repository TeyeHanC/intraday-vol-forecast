"""Run the validation experiments (walk-forward folds 1-4) and save every run to reports/results/.

    python scripts/run_experiments.py                       # everything, all horizons
    python scripts/run_experiments.py --exp e1 --horizons 15 --folds fold4 --models ridge xgb
    python scripts/run_experiments.py --force               # recompute runs that already exist

Experiments (docs/FEATURE_MATRIX.md section C):
    e1    models x pipelines (baseline, Ridge, Lasso, XGBoost) x (per_asset, pooled, pooled_ids), all predictors
    e2    feature-set ablation T, TQ (ALL comes from e1) with Lasso and XGBoost on pooled_ids
    e5    top-decile classification: rule from past RV, logistic regression, XGBoost on pooled_ids
    e6    window-size experiment: Lasso and XGBoost on pooled_ids with the short and long rolling-window sets (base is e1), horizon 15
    loao  leave-one-asset-out with Lasso and XGBoost, horizon 15, last validation fold

This script only touches the validation folds. The untouched final test is in scripts/run_final.py.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from intraday import config, dataset, pipelines, runs, validation

FOLDS = {f.name: f for f in validation.make_folds(config.DATA_YEAR)}


def make_specs(exps, horizons, folds, models=None) -> list[runs.RunSpec]:
    S = runs.RunSpec
    out: list[runs.RunSpec] = []
    for fold in folds:
        for h in horizons:
            if "e1" in exps:
                out.append(S("e1", "reg", "baseline", "none", "ALL", h, fold))
                for model in ("ridge", "lasso", "xgb"):
                    for pipe in pipelines.PIPELINES:
                        out.append(S("e1", "reg", model, pipe, "ALL", h, fold))
            if "e2" in exps:
                for fs in ("T", "TQ"):
                    for model in ("lasso", "xgb"):
                        out.append(S("e2", "reg", model, "pooled_ids", fs, h, fold))
            if "e5" in exps:
                out.append(S("e5", "clf", "baseline", "none", "ALL", h, fold))
                for model in ("logit", "xgb"):
                    out.append(S("e5", "clf", model, "pooled_ids", "ALL", h, fold))
            if "e6" in exps and h == 15:
                for fs in ("W_short", "W_long"):
                    for model in ("lasso", "xgb"):
                        out.append(S("e6", "reg", model, "pooled_ids", fs, h, fold))
            if "loao" in exps and h == 15 and fold == "fold4":
                for model in ("lasso", "xgb"):
                    out.append(S("loao", "reg", model, "loao", "ALL", h, fold))
    if models:
        out = [s for s in out if s.model in models]
    return out


def window_of(spec: runs.RunSpec) -> str:
    return spec.feature_set[2:] if spec.feature_set.startswith("W_") else "base"


def execute(spec: runs.RunSpec, longs: dict, own: dict) -> tuple[pd.DataFrame, list[dict]]:
    """``longs`` maps a window-configuration name to its stacked data set (loaded on demand by main)."""
    fold = FOLDS[spec.fold]
    long = longs[window_of(spec)]
    if spec.pipeline == "loao":
        parts, infos = [], []
        for asset in config.ASSETS:
            p, info = pipelines.run_loao(own, fold, spec.horizon, spec.model, asset, feature_set=spec.feature_set)
            if len(p):
                parts.append(p)
                infos.append(info)
        return pd.concat(parts), infos
    pipe = "pooled" if spec.pipeline == "none" else spec.pipeline
    return pipelines.run_fold(long, fold, spec.horizon, spec.model, pipe, task=spec.task, feature_set=spec.feature_set)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=["e1", "e2", "e5", "e6", "loao"])
    ap.add_argument("--horizons", nargs="+", type=int, default=list(config.HORIZONS))
    ap.add_argument("--folds", nargs="+", default=list(FOLDS))
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    specs = make_specs(a.exp, a.horizons, a.folds, a.models)
    todo = [s for s in specs if a.force or not runs.exists(s)]
    print(f"{len(specs)} runs requested, {len(specs) - len(todo)} already done, {len(todo)} to run", flush=True)
    if not todo:
        return
    own = dataset.load_own()

    class Longs(dict):                                   # data sets per window configuration, built when first needed
        def __missing__(self, window):
            frames = own if window == "base" else dataset.load_own(window=window)
            self[window] = dataset.stack(dataset.attach_cross(frames))
            return self[window]

    longs = Longs()
    t_all = time.time()
    for i, spec in enumerate(todo, 1):
        t = time.time()
        preds, infos = execute(spec, longs, own)
        runs.save(spec, preds, infos, time.time() - t)
        el = time.time() - t_all
        print(f"[{i}/{len(todo)}] {spec.name}  {time.time() - t:.0f}s  rows={len(preds)}  elapsed {el / 60:.1f} min, eta {el / i * (len(todo) - i) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
