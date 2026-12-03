"""The final test: train on January-June, score July. RUN IT ONCE, after every modelling choice is frozen.

    python scripts/run_final.py --confirm-frozen

The project description requires the July test set to stay untouched until all modelling decisions are made
(feature set, models, hyperparameter grids, pipeline per horizon, decisions D* in docs/QUESTIONS.md). The script therefore:
  * refuses to run without --confirm-frozen;
  * reads the chosen model and pipeline per horizon from reports/final_choice.json (written by the team after
    reading the validation results, not by this script), for example
        {"5": {"model": "xgb", "pipeline": "pooled_ids"}, "15": {...}, "30": {...}}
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


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-frozen", action="store_true")
    ap.add_argument("--allow-rerun", action="store_true")
    a = ap.parse_args(argv)
    choice = check_guard(a.confirm_frozen, a.allow_rerun)
    reserve_attempt(STARTED, choice, a.allow_rerun)

    import pandas as pd

    from intraday import config, dataset, evaluation as ev, pipelines, validation

    fold = validation.final_fold(config.DATA_YEAR)
    own = dataset.load_own(stage="final")                    # the only place July is loaded
    long = dataset.stack(dataset.attach_cross(own))
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for h in config.HORIZONS:
        c = choice[str(h)]
        base, _ = pipelines.run_fold(long, fold, h, "baseline", "pooled")
        pred, infos = pipelines.run_fold(long, fold, h, c["model"], c["pipeline"], feature_set=c.get("feature_set", "ALL"))
        for name, f in (("baseline", base), (f"{c['model']}_{c['pipeline']}", pred)):
            f.to_parquet(OUT / f"final_{name}_H{h}.parquet")
        common = pd.MultiIndex.from_arrays([pred.index, pred["asset"]])
        bkey = pd.MultiIndex.from_arrays([base.index, base["asset"]])
        pred_c, base_c = pred[common.isin(bkey)], base[bkey.isin(common)]
        for name, f in (("baseline", base_c), (f"{c['model']} {c['pipeline']}", pred_c)):
            rows.append({"H": h, "model": name, **ev.regression_metrics(f)})
        (OUT / f"final_fits_H{h}.json").write_text(json.dumps(infos, default=float))
    pd.DataFrame(rows).to_csv(OUT / "final_metrics.csv", index=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    runs_so_far = json.loads(LOG.read_text()) if LOG.exists() else []
    runs_so_far.append({"time": dt.datetime.now().isoformat(timespec="seconds"), "commit": commit, "choice": choice})
    LOG.write_text(json.dumps(runs_so_far, indent=2))
    print(pd.DataFrame(rows).round(4).to_string())


if __name__ == "__main__":
    main()
