"""The final test: train on January-June, score July. RUN IT ONCE, after every modelling choice is frozen.

    python scripts/run_final.py --confirm-frozen

The project description requires the July test set to stay untouched until all modelling decisions are made
(feature set, models, hyperparameter grids, pipeline per horizon, decisions D* in docs/QUESTIONS.md). The script therefore:
  * refuses to run without --confirm-frozen;
  * reads the chosen model and pipeline per horizon from reports/final_choice.json (written by the team after
    reading the validation results, not by this script), for example
        {"5": {"model": "xgb", "pipeline": "pooled_ids", "clf": {"model": "xgb", "pipeline": "pooled_ids"}}, "15": {...}, "30": {...}}
    The optional "clf" entry scores the top-decile classifier too; every score is also sliced by asset, time of day and regime.
  * refuses to run a second time unless --allow-rerun is given, and records every run in
    reports/results/final/RUN_LOG.json with the time and the git commit, so a second look at the test set is visible.
The historical-volatility baseline is always scored too. Models are fit and tuned on the January-June rows only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__file__).resolve().parents[1]
CHOICE = ROOT / "reports" / "final_choice.json"
OUT = ROOT / "reports" / "results" / "final"
LOG = OUT / "RUN_LOG.json"
STARTED = OUT / "STARTED.json"


def check_guard(confirm_frozen: bool, allow_rerun: bool, choice_path: Path = CHOICE, log_path: Path = LOG, started_path: Path | None = None) -> dict:
    """Return the chosen settings, or exit with a message if the run is not allowed."""
    if not confirm_frozen:
        raise SystemExit("Refusing to run: pass --confirm-frozen once every modelling choice is final (the July test set may be used once).")
    if not choice_path.exists():
        raise SystemExit(f"Refusing to run: {choice_path} not found. Write the chosen model and pipeline per horizon first.")
    choice = json.loads(choice_path.read_text())
    missing = [str(h) for h in (5, 15, 30) if str(h) not in choice]
    if missing:
        raise SystemExit(f"Refusing to run: {choice_path} has no entry for horizon(s) {', '.join(missing)}.")
    started = started_path if started_path is not None else log_path.with_name("STARTED.json")
    if (log_path.exists() or started.exists()) and not allow_rerun:
        raise SystemExit(f"Refusing to run: the final test was already started or run (see {started} and {log_path}). Pass --allow-rerun only if the team accepts a second look.")
    return choice


def reserve_attempt(started_path: Path, choice: dict, allow_rerun: bool = False) -> None:
    """Create the STARTED marker BEFORE any July data is read, by exclusive creation: a crash after this point still
    leaves the marker, so an interrupted attempt cannot be silently repeated (review R12). With --allow-rerun an old
    marker is renamed, never deleted, so the history of looks at the test set stays visible."""
    started_path.parent.mkdir(parents=True, exist_ok=True)
    if started_path.exists():
        if not allow_rerun:
            raise SystemExit(f"Refusing to run: {started_path} already exists.")
        started_path.rename(started_path.with_name(f"STARTED.{dt.datetime.now():%Y%m%dT%H%M%S}.json"))
    with open(started_path, "x") as f:
        f.write(json.dumps({"time": dt.datetime.now().isoformat(timespec="seconds"), "choice": choice}, indent=2))


def score_horizon(long, fold, h: int, c: dict, gap: int | None = None):
    """Score one horizon on ``fold``: the chosen regression model and the historical-volatility baseline on common rows,
    sliced by asset, time of day and regime (cut points from the fold's eligible training rows), and, if the choice
    has a ``clf`` entry, the top-decile classifier in the same way (review R9).

    Returns (metric rows, slice tables {name: DataFrame}, prediction frames {name: DataFrame}, fit infos)."""
    import pandas as pd

    from intraday import config, dataset, evaluation as ev, pipelines, validation

    gap = config.GAP_MINUTES if gap is None else gap
    train, _ = validation.split_masks(long.index, fold, gap)
    regime = ev.market_regime(long, train & dataset.valid_rows(long, h).to_numpy())
    rows, slices, frames, infos_all = [], {}, {}, {}

    def common_rows(a, b):
        ka, kb = pd.MultiIndex.from_arrays([a.index, a["asset"]]), pd.MultiIndex.from_arrays([b.index, b["asset"]])
        return a[ka.isin(kb)], b[kb.isin(ka)]

    fs = c.get("feature_set", "ALL")
    base, _ = pipelines.run_fold(long, fold, h, "baseline", "pooled", gap=gap)
    pred, infos = pipelines.run_fold(long, fold, h, c["model"], c["pipeline"], feature_set=fs, gap=gap)
    pred_c, base_c = common_rows(pred, base)
    name = f"{c['model']} {c['pipeline']}"
    for label, f in (("baseline", base_c), (name, pred_c)):
        rows.append({"H": h, "task": "reg", "model": label, **ev.regression_metrics(f)})
        sliced = ev.add_slices(f, regime)
        for by in ("asset", "tod", "regime"):
            slices[(by, "reg", label)] = ev.slice_metrics(sliced, by).assign(H=h, task="reg", model=label).reset_index()
    frames.update({f"reg_baseline_H{h}": base, f"reg_{c['model']}_{c['pipeline']}_H{h}": pred})
    infos_all[f"reg_H{h}"] = infos

    if "clf" in c:
        k = c["clf"]
        cb, _ = pipelines.run_fold(long, fold, h, "baseline", "pooled", task="clf", gap=gap)
        cp, cinfo = pipelines.run_fold(long, fold, h, k["model"], k["pipeline"], task="clf", feature_set=fs, gap=gap)
        cp_c, cb_c = common_rows(cp, cb)
        for label, f, is_prob in (("baseline", cb_c, False), (f"{k['model']} {k['pipeline']}", cp_c, True)):
            rows.append({"H": h, "task": "clf", "model": label, **ev.classification_metrics(f, probability=is_prob)})
            sliced = ev.add_slices(f, regime)
            for by in ("asset", "tod", "regime"):
                slices[(by, "clf", label)] = ev.slice_metrics(sliced, by, task="clf", probability=is_prob).assign(H=h, task="clf", model=label).reset_index()
        frames.update({f"clf_baseline_H{h}": cb, f"clf_{k['model']}_{k['pipeline']}_H{h}": cp})
        infos_all[f"clf_H{h}"] = cinfo
    return rows, slices, frames, infos_all


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-frozen", action="store_true")
    ap.add_argument("--allow-rerun", action="store_true")
    a = ap.parse_args(argv)
    choice = check_guard(a.confirm_frozen, a.allow_rerun)
    reserve_attempt(STARTED, choice, a.allow_rerun)

    import pandas as pd

    from intraday import config, dataset, validation

    fold = validation.final_fold(config.DATA_YEAR)
    own = dataset.load_own(stage="final")                    # the only place July is loaded
    long = dataset.stack(dataset.attach_cross(own))
    OUT.mkdir(parents=True, exist_ok=True)
    rows, all_slices = [], {}
    for h in config.HORIZONS:
        r, sl, frames, infos = score_horizon(long, fold, h, choice[str(h)])
        rows += r
        for key, df in sl.items():
            all_slices.setdefault(key[0] + "_" + key[1], []).append(df)
        for name, f in frames.items():
            f.to_parquet(OUT / f"final_{name}.parquet")
        for name, i in infos.items():
            (OUT / f"final_fits_{name}.json").write_text(json.dumps(i, default=float))
    pd.DataFrame(rows).to_csv(OUT / "final_metrics.csv", index=False)
    for name, parts in all_slices.items():
        pd.concat(parts).to_csv(OUT / f"final_slices_{name}.csv", index=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    runs_so_far = json.loads(LOG.read_text()) if LOG.exists() else []
    runs_so_far.append({"time": dt.datetime.now().isoformat(timespec="seconds"), "commit": commit, "choice": choice})
    LOG.write_text(json.dumps(runs_so_far, indent=2))
    print(pd.DataFrame(rows).round(4).to_string())


if __name__ == "__main__":
    main()
