"""The final test: train on January-June, score July. RUN IT ONCE, after every modelling choice is frozen.

    python scripts/run_final.py --confirm-frozen

The project description requires the July test set to stay untouched until all modelling decisions are made
(feature set, models, hyperparameter grids, pipeline per horizon, decisions D* in docs/QUESTIONS.md). The script therefore:
  * refuses to run without --confirm-frozen;
  * reads the chosen model and pipeline per horizon from reports/final_choice.json (written by the team after
    reading the validation results, not by this script), for example
        {"5": {"model": "xgb", "pipeline": "pooled_ids", "feature_set": "ALL", "clf": {"model": "logit", "pipeline": "pooled_ids"}}, "15": {...}, "30": {...}}
    The optional "clf" entry scores the top-decile classifier too; every score is also sliced by asset, time of day and regime.
  * keeps an append-only ledger: every attempt creates its own exclusive file reports/results/final/attempts/<id>.json BEFORE July is
    read and writes its outputs to reports/results/final/<id>/ (a COMPLETE.json there marks a finished attempt). Nothing is renamed or
    overwritten. The guard refuses whenever any attempt file exists, finished or not, unless --allow-rerun is given.
  * accepts only the fields shown above (unknown fields are errors); the rolling-window variant of a choice is written through feature_set
    ("W_short" or "W_long"), and a classifier entry uses the same feature set as its regression entry.
The historical-volatility baseline is always scored too. Models are fit and tuned on the January-June rows only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT = Path(__file__).resolve().parents[1]
CHOICE = ROOT / "reports" / "final_choice.json"
OUT = ROOT / "reports" / "results" / "final"
ATTEMPTS = OUT / "attempts"


REG_MODELS = ("ridge", "lasso", "xgb")
CLF_MODELS = ("logit", "xgb")
PIPELINES = ("per_asset", "pooled", "pooled_ids")
FEATURE_SETS = ("ALL", "T", "TQ", "W_short", "W_long")


def validate_frozen_choices(choice: dict) -> dict:
    """Refuse an incomplete or invalid frozen choice BEFORE the one-look marker is created or any July data is read (review R20)."""
    problems = []
    if not isinstance(choice, dict):
        raise SystemExit("Refusing to run: the frozen choice must be a JSON object keyed by horizon.")
    if set(choice) - {"5", "15", "30"}:
        problems.append(f"unknown top-level fields: {sorted(set(choice) - {'5', '15', '30'})}")
    for h in ("5", "15", "30"):
        c = choice.get(h)
        if not isinstance(c, dict):
            problems.append(f"horizon {h}: missing")
            continue
        if set(c) - {"model", "pipeline", "feature_set", "clf"}:
            problems.append(f"horizon {h}: unknown fields {sorted(set(c) - {'model', 'pipeline', 'feature_set', 'clf'})} (the window is part of feature_set)")
        if c.get("model") not in REG_MODELS:
            problems.append(f"horizon {h}: model must be one of {REG_MODELS}, got {c.get('model')!r}")
        if c.get("pipeline") not in PIPELINES:
            problems.append(f"horizon {h}: pipeline must be one of {PIPELINES}, got {c.get('pipeline')!r}")
        if c.get("feature_set", "ALL") not in FEATURE_SETS:
            problems.append(f"horizon {h}: feature_set must be one of {FEATURE_SETS}, got {c.get('feature_set')!r}")
        if "clf" in c:
            k = c["clf"]
            if not isinstance(k, dict) or k.get("model") not in CLF_MODELS or k.get("pipeline") not in PIPELINES:
                problems.append(f"horizon {h}: clf needs a model in {CLF_MODELS} and a pipeline in {PIPELINES}")
            elif set(k) - {"model", "pipeline"}:
                problems.append(f"horizon {h}: unknown clf fields {sorted(set(k) - {'model', 'pipeline'})} (it uses the feature set of its regression entry)")
    if problems:
        raise SystemExit("Refusing to run: the frozen choice is not valid:\n  " + "\n  ".join(problems))
    return choice


def window_of(c: dict) -> str:
    """The rolling-window configuration a frozen choice was made with (feature sets W_short and W_long come from E6)."""
    fs = c.get("feature_set", "ALL")
    return fs[2:] if fs.startswith("W_") else "base"


def attempt_files(attempts_dir: Path) -> list[Path]:
    return sorted(Path(attempts_dir).glob("*.json")) if Path(attempts_dir).exists() else []


def check_guard(confirm_frozen: bool, allow_rerun: bool, choice_path: Path = CHOICE, attempts_dir: Path = ATTEMPTS) -> dict:
    """Return the chosen settings, or exit with a message if the run is not allowed. Nothing is reserved or read here."""
    if not confirm_frozen:
        raise SystemExit("Refusing to run: pass --confirm-frozen once every modelling choice is final (the July test set may be used once).")
    if not choice_path.exists():
        raise SystemExit(f"Refusing to run: {choice_path} not found. Write the chosen model and pipeline per horizon first.")
    choice = json.loads(choice_path.read_text())
    if isinstance(choice, dict):
        missing = [str(h) for h in (5, 15, 30) if str(h) not in choice]
        if missing:
            raise SystemExit(f"Refusing to run: {choice_path} has no entry for horizon(s) {', '.join(missing)}.")
    validate_frozen_choices(choice)
    done = attempt_files(attempts_dir)
    if done and not allow_rerun:
        raise SystemExit(f"Refusing to run: the final test was already started ({len(done)} attempt(s) in {attempts_dir}, finished or not). "
                         "Pass --allow-rerun only if the team accepts another look.")
    return choice


FIRST_ATTEMPT = "attempt_000_first"


def reserve_attempt(attempts_dir: Path, choice: dict, allow_rerun: bool = False) -> str:
    """Create this attempt's exclusive ledger file BEFORE any July data is read and return its id.

    The first approval is a single exclusive file that only one caller can create (``open(..., "x")`` is atomic), so two simultaneous ordinary runs cannot both be
    approved (audit finding; invariant INV5). Later attempts need ``allow_rerun`` and get unique names. Files are never renamed or overwritten, so an interrupted
    attempt stays on record and the guard keeps refusing an ordinary run (review R12, R27)."""
    attempts_dir = Path(attempts_dir)
    attempts_dir.mkdir(parents=True, exist_ok=True)
    record = {"time": dt.datetime.now().isoformat(timespec="seconds"), "choice": choice, "allow_rerun": allow_rerun}
    try:
        with open(attempts_dir / f"{FIRST_ATTEMPT}.json", "x") as f:
            f.write(json.dumps({"id": FIRST_ATTEMPT, **record}, indent=2))
        return FIRST_ATTEMPT
    except FileExistsError:
        if not allow_rerun:
            raise SystemExit(f"Refusing to run: {attempts_dir} already holds the first attempt. Pass --allow-rerun only if the team accepts another look.")
    attempt_id = f"{dt.datetime.now():%Y%m%dT%H%M%S%f}_{uuid.uuid4().hex[:8]}"
    with open(attempts_dir / f"{attempt_id}.json", "x") as f:
        f.write(json.dumps({"id": attempt_id, **record}, indent=2))
    return attempt_id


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

    fs = c.get("feature_set", "ALL")
    base, _ = pipelines.run_fold(long, fold, h, "baseline", "pooled", gap=gap)
    pred, infos = pipelines.run_fold(long, fold, h, c["model"], c["pipeline"], feature_set=fs, gap=gap)
    pred_c, base_c = ev.common_predictions([pred, base], require=ev.PRODUCTION_COLUMNS)
    name = f"{c['model']} {c['pipeline']}"
    for label, f in (("baseline", base_c), (name, pred_c)):
        rows.append({"H": h, "task": "reg", "model": label, **ev.regression_metrics(f)})
        sliced = ev.add_slices(f, regime)
        for by in ("asset", "tod", "regime"):
            slices[(by, "reg", label)] = ev.slice_metrics(sliced, by).assign(H=h, task="reg", model=label).reset_index()
    frames.update({f"reg_baseline_H{h}": base_c, f"reg_{c['model']}_{c['pipeline']}_H{h}": pred_c})
    infos_all[f"reg_H{h}"] = infos

    if "clf" in c:
        k = c["clf"]
        cb, _ = pipelines.run_fold(long, fold, h, "baseline", "pooled", task="clf", gap=gap)
        cp, cinfo = pipelines.run_fold(long, fold, h, k["model"], k["pipeline"], task="clf", feature_set=fs, gap=gap)
        cp_c, cb_c = ev.common_predictions([cp, cb], require=ev.PRODUCTION_COLUMNS)
        for label, f, is_prob in (("baseline", cb_c, False), (f"{k['model']} {k['pipeline']}", cp_c, True)):
            rows.append({"H": h, "task": "clf", "model": label, **ev.classification_metrics(f, probability=is_prob)})
            sliced = ev.add_slices(f, regime)
            for by in ("asset", "tod", "regime"):
                slices[(by, "clf", label)] = ev.slice_metrics(sliced, by, task="clf", probability=is_prob).assign(H=h, task="clf", model=label).reset_index()
        frames.update({f"clf_baseline_H{h}": cb_c, f"clf_{k['model']}_{k['pipeline']}_H{h}": cp_c})
        infos_all[f"clf_H{h}"] = cinfo
    return rows, slices, frames, infos_all


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-frozen", action="store_true")
    ap.add_argument("--allow-rerun", action="store_true")
    a = ap.parse_args(argv)
    choice = check_guard(a.confirm_frozen, a.allow_rerun)
    attempt_id = reserve_attempt(ATTEMPTS, choice, a.allow_rerun)
    out = OUT / attempt_id

    import pandas as pd

    from intraday import config, dataset, validation

    fold = validation.final_fold(config.DATA_YEAR)
    from intraday import guards

    longs = {}                                               # the only place July is loaded; one frame per frozen window configuration
    cutoff = pd.Timestamp(config.DEVELOPMENT_END, tz=config.TIMEZONE)
    for w in sorted({window_of(choice[str(h)]) for h in config.HORIZONS}):
        final_frames = dataset.attach_cross(dataset.load_own(stage="final", window=w))
        dev_frames = dataset.attach_cross(dataset.load_own(stage="dev", window=w))
        guards.assert_training_rows_unchanged(final_frames, dev_frames, cutoff)       # the scoring month must not change any training row (INV8)
        longs[w] = dataset.stack(final_frames)
    out.mkdir(parents=True, exist_ok=True)
    rows, all_slices = [], {}
    for h in config.HORIZONS:
        r, sl, frames, infos = score_horizon(longs[window_of(choice[str(h)])], fold, h, choice[str(h)])
        rows += r
        for key, df in sl.items():
            all_slices.setdefault(key[0] + "_" + key[1], []).append(df)
        for name, f in frames.items():
            f.to_parquet(out / f"final_{name}.parquet")
        for name, i in infos.items():
            (out / f"final_fits_{name}.json").write_text(json.dumps(i, default=float))
    pd.DataFrame(rows).to_csv(out / "final_metrics.csv", index=False)
    for name, parts in all_slices.items():
        pd.concat(parts).to_csv(out / f"final_slices_{name}.csv", index=False)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (out / "COMPLETE.json").write_text(json.dumps({"id": attempt_id, "time": dt.datetime.now().isoformat(timespec="seconds"), "commit": commit, "choice": choice}, indent=2))
    print(pd.DataFrame(rows).round(4).to_string())


if __name__ == "__main__":
    main()
