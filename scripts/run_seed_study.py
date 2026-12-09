"""Isolated development refits to measure seed sensitivity (never the July test).

Defaults: XGBoost / pooled_ids / ALL, H=15, seeds 0 and 1, four outer folds.
A new output directory is required; interrupted or completed studies are never
silently overwritten. This is a refit of the tuning procedure, not a claim that
changing only the final estimator seed leaves selected hyperparameters fixed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from intraday import config, dataset, evaluation, runs, validation, version
import pandas as pd

pipelines = None  # Loaded only for execution; --dry-run does not require the XGBoost runtime.


def _pipelines():
    global pipelines
    if pipelines is None:
        from intraday import pipelines as implementation
        pipelines = implementation
    return pipelines


FOLDS = {f.name: f for f in validation.make_folds(config.DATA_YEAR)}
SCOPE = ("Intersection across seeds of finite pooled predictions, restricted to assets "
         "with at least MIN_TRAIN_ROWS eligible training rows in each fold. This matches "
         "the E1 per-asset eligibility rule, but does not assert equality to archived "
         "model-specific finite-row intersections. Metrics are recomputed, not copied.")


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")


def identity():
    files = sorted((ROOT / "src" / "intraday").glob("*.py")) + [Path(__file__).resolve()]
    code = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    return {"code_sha256": code, "raw_fingerprint": version.raw_fingerprint(),
            "libraries": version.library_versions(), "run_version": version.run_version(),
            "python": sys.version, "platform": platform.platform(), "machine": platform.machine()}


def output_path(value):
    path = Path(value).expanduser().resolve()
    canonical = (ROOT / "reports" / "results").resolve()
    if path == canonical or canonical in path.parents or path in canonical.parents:
        raise ValueError("seed-study output must be outside canonical reports/results")
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing study: {path}")
    return path


def score_eligible(long, fold, horizon):
    pipelines = _pipelines()
    train, _ = pipelines._masks(long, fold, horizon, config.GAP_MINUTES)
    counts = long.loc[train, "asset"].astype(str).value_counts()
    return set(counts[counts >= pipelines.MIN_TRAIN_ROWS].index)


def run_study(output, seeds, folds, horizon=15):
    output = output_path(output)
    if not seeds or len(set(seeds)) != len(seeds) or any(s < 0 or s >= 2**32 for s in seeds):
        raise ValueError("seeds must be unique unsigned 32-bit integers")
    if not folds or len(set(folds)) != len(folds) or set(folds) - FOLDS.keys():
        raise ValueError("choose unique development folds fold1 through fold4")
    if horizon not in config.HORIZONS:
        raise ValueError("unsupported horizon")
    for name in folds:
        if FOLDS[name].val_end > pd.Timestamp(config.DEVELOPMENT_END, tz=config.TIMEZONE):
            raise ValueError("seed study cannot score the final month")
    pipelines = _pipelines()
    provenance = identity()
    manifest = {"identity": provenance, "seeds": seeds, "folds": folds, "horizon": horizon,
                "stage": "dev", "model": "xgb", "pipeline": "pooled_ids", "feature_set": "ALL",
                "scoring_scope": SCOPE, "min_train_rows": pipelines.MIN_TRAIN_ROWS,
                "seed_changes": "tuning subsample, candidate fits, and final fit", "status": "started"}
    output.mkdir(parents=True, exist_ok=False)
    _json(output / "manifest.json", manifest)
    # Bypass shared feature caches; no writes to canonical predictions or caches.
    long = dataset.stack(dataset.attach_cross(dataset.load_own(stage="dev", cache=False)))
    if len(long) and long.index.max() >= pd.Timestamp(config.DEVELOPMENT_END, tz=config.TIMEZONE):
        raise ValueError("development loader returned final-month rows")
    metrics, combined = [], {seed: [] for seed in seeds}
    for name in folds:
        fold = FOLDS[name]
        eligible = score_eligible(long, fold, horizon)
        outputs, fit_infos, seconds = [], [], []
        for seed in seeds:
            start = time.monotonic()
            frame, info = pipelines.run_fold(long, fold, horizon, "xgb", "pooled_ids",
                                             task="reg", feature_set="ALL", seed=seed)
            outputs.append(frame[frame["asset"].astype(str).isin(eligible)])
            fit_infos.append(info)
            seconds.append(time.monotonic() - start)
        aligned = evaluation.common_predictions(outputs, require=evaluation.PRODUCTION_COLUMNS)
        if not len(aligned[0]):
            raise ValueError(f"no common scoring rows in {name}")
        for seed, frame, info, elapsed in zip(seeds, aligned, fit_infos, seconds):
            spec = runs.RunSpec("seed_study", "reg", "xgb", "pooled_ids", "ALL", horizon, name)
            seed_identity = hashlib.sha256(json.dumps({**manifest, "seed": seed}, sort_keys=True).encode()).hexdigest()
            seed_root = output / f"seed_{seed}"
            runs.save(spec, frame, info, elapsed, root=seed_root, run_version=seed_identity)
            # Score the saved precision, exactly as the standard table builder does.
            saved = runs.load_preds(spec, root=seed_root)
            combined[seed].append(saved)
            metrics.append({"seed": seed, "fold": name, "H": horizon, **evaluation.regression_metrics(saved)})
            print(f"seed={seed} {name} n={len(saved)} elapsed={elapsed:.1f}s", flush=True)
    for seed, frames in combined.items():
        metrics.append({"seed": seed, "fold": "all", "H": horizon,
                        **evaluation.regression_metrics(pd.concat(frames))})
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    _json(output / "COMPLETE.json", {"status": "complete", "runs": len(seeds) * len(folds),
                                    "metrics_sha256": hashlib.sha256((output / "metrics.csv").read_bytes()).hexdigest()})
    return output


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    ap.add_argument("--folds", nargs="+", choices=list(FOLDS), default=list(FOLDS))
    ap.add_argument("--horizon", type=int, choices=config.HORIZONS, default=15)
    ap.add_argument("--output", type=Path, default=ROOT / "reports" / "seed_studies" / "seed0-1-h15")
    ap.add_argument("--dry-run", action="store_true", help="print plan without loading raw data or creating output")
    args = ap.parse_args(argv)
    if args.dry_run:
        print(json.dumps({"stage": "dev", "seeds": args.seeds, "folds": args.folds,
                          "horizon": args.horizon, "output": str(args.output),
                          "model": "xgb", "pipeline": "pooled_ids", "scoring_scope": SCOPE}, indent=2))
        return 0
    run_study(args.output, args.seeds, args.folds, args.horizon)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
