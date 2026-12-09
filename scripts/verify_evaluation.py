"""Independent verification of the evaluation chain (F26, F27, F28).

    python scripts/verify_evaluation.py                 # strict, complete E1 verification
    python scripts/verify_evaluation.py --mode report   # partial / cross-machine diagnostics

Part 1 needs only ``data/raw`` and the committed tables. It recomputes, with code written from the project description
and with no import from ``intraday`` (no shared parser, target, feature or metric code), for every validation row:

    the one-minute log return, the future realized volatility RV and the target y = log(RV + eps)   (description, Section 2)
    the historical-volatility baseline forecast                                                     (Section 5)
    the top-decile label with a per-asset threshold from the training period                        (Section 2)
    the market-volatility regime                                                                    (Section 7)

and from these the baseline's numbers in ``reports/results/tables`` (overall, by fold, by asset, by time of day, by
regime, and the classification rule), using the numpy-only reference metrics in ``tests/reference_metrics.py``.

Part 2 runs when prediction files exist in ``reports/results/predictions`` (they are not in git): every saved run is
scored with the reference metrics and with ``intraday.evaluation`` on the same rows, the baseline runs are compared row
by row with the Part 1 recomputation, and every row of ``e1_by_fold.csv`` whose run is present is recomputed.

The script changes nothing. Strict mode (default) requires the independent 120-run E1 design in both tables and predictions and
fails missing/duplicate table rows, different scoring row counts, or metric discrepancies. Report mode supports
partial and cross-machine refits: table discrepancies and missing predictions are explicitly UNVERIFIED, never
reported as a successful table verification. Both modes fail independent raw-row and production/reference checks.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from tests import reference_metrics as ref  # noqa: E402

RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "reports" / "results"
TABLES = RESULTS / "tables"

# The design, restated here on purpose instead of imported (project description and report Sections 2 to 7).
ASSETS = ["ABR", "AMZN", "ASML", "BA", "COIN", "GS", "NET", "NFLX", "NIO", "NKE", "NVDA", "TGP", "TSLA", "UAL", "UBS", "USX", "ZNGA"]
HORIZONS = (5, 15, 30)
EPS = 1e-8
FIRST_MINUTE, N_BARS = 9 * 60 + 30, 390                     # 09:30 .. 15:59
DEVELOPMENT_END = pd.Timestamp("2021-07-01")                # validation work never reads July
VALIDATION_MONTH = {"fold1": 3, "fold2": 4, "fold3": 5, "fold4": 6}      # training = every earlier month
MIN_TRAIN_ROWS = 2000                                       # an asset with fewer training rows has no per-asset model in that fold
TOP_QUANTILE = 0.90

failures: list[str] = []
unverified: list[str] = []


def check(name: str, got: float, want: float, rel: float = 1e-6, abs_: float = 1e-9) -> float:
    diff = abs(float(got) - float(want))
    if not diff <= abs_ + rel * abs(float(want)):
        failures.append(f"{name}: recomputed {got!r}, expected {want!r}")
    return diff


def table_issue(message: str, mode: str) -> None:
    """Report-mode table diagnostics do not relax the independent metric checks."""
    (failures if mode == "strict" else unverified).append(message)


def table_check(name: str, got: float, want: float, mode: str, rel: float = 5e-6, abs_: float = 5e-7) -> float:
    if np.isnan(got) and np.isnan(want):
        return 0.0
    diff = abs(float(got) - float(want))
    if not np.isfinite(diff) or diff > abs_ + rel * abs(float(want)):
        table_issue(f"{name}: recomputed {got!r}, expected {want!r}", mode)
    return diff


# ---------------------------------------------------------------------------
# Part 1: from the raw files

def trade_closes(asset: str) -> pd.Series:
    """Close of the trade block (the first 8 columns of the file) per minute, bars before July only."""
    raw = pd.read_csv(RAW / f"{asset}.csv", header=None, skiprows=4, usecols=[0, 2], names=["date", "close"], dtype=str)
    when = pd.to_datetime(raw["date"], format="%m/%d/%y %H:%M", errors="coerce")
    when = when.fillna(pd.to_datetime(raw["date"], format="%Y-%m-%d %H:%M:%S", errors="coerce"))
    close = pd.Series(pd.to_numeric(raw["close"], errors="coerce").to_numpy(), index=when)
    close = close[close.index.notna()]
    close = close[close.index < DEVELOPMENT_END].sort_index()
    return close[~close.index.duplicated(keep="last")]


def rolling_sum_and_count(x: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Per day (row): sum and number of the finite values among the last ``width`` columns up to and including each column."""
    finite = np.isfinite(x)
    cs = np.cumsum(np.where(finite, x, 0.0), axis=1)
    cc = np.cumsum(finite.astype(float), axis=1)
    lag_s = np.concatenate([np.zeros((x.shape[0], width)), cs[:, :-width]], axis=1)
    lag_c = np.concatenate([np.zeros((x.shape[0], width)), cc[:, :-width]], axis=1)
    return cs - lag_s, cc - lag_c


def one_asset(asset: str) -> pd.DataFrame:
    close = trade_closes(asset)
    last_bar = close.dropna().index.max()
    minute = close.index.hour * 60 + close.index.minute
    close = close[(minute >= FIRST_MINUTE) & (minute < FIRST_MINUTE + N_BARS)]
    days = sorted(d for d, s in close.groupby(close.index.normalize()) if s.notna().any())
    price = np.full((len(days), N_BARS), np.nan)
    for i, day in enumerate(days):
        s = close[close.index.normalize() == day]
        price[i, (s.index.hour * 60 + s.index.minute - FIRST_MINUTE).to_numpy()] = s.to_numpy()
    price = np.array(pd.DataFrame(price.T).ffill().to_numpy().T)      # a minute without a trade keeps the last price of the day (D8)
    if last_bar.normalize() == days[-1]:                    # nothing is known after the last bar of the file
        price[-1, max(0, int((last_bar - days[-1]).total_seconds() // 60) - FIRST_MINUTE + 1):] = np.nan
    r = np.full_like(price, np.nan)
    r[:, 1:] = np.log(price[:, 1:] / price[:, :-1])         # no return at the first bar: nothing is carried overnight
    r2 = r * r
    time = np.concatenate([pd.date_range(d + pd.Timedelta(minutes=FIRST_MINUTE), periods=N_BARS, freq="1min") for d in days])
    out = pd.DataFrame({"time": time, "asset": asset, "mso": np.tile(np.arange(N_BARS), len(days))})
    for h in HORIZONS:
        s, c = rolling_sum_and_count(r2, h)
        rv = np.full_like(r2, np.nan)                       # RV_{t,H}: returns of minutes t+1 .. t+H, all inside the day
        rv[:, : N_BARS - h] = np.where(c[:, h:] == h, np.sqrt(np.clip(s[:, h:], 0.0, None)), np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            past = np.where(c > 0, np.sqrt(h * s / c), np.nan)      # last H returns; fewer at the open, rescaled to H (D18)
        out[f"rv_{h}"], out[f"y_{h}"] = rv.ravel(), np.log(rv.ravel() + EPS)
        out[f"base_{h}"], out[f"nret_{h}"] = np.log(past.ravel() + EPS), c.ravel()
    return out


def build_rows() -> pd.DataFrame:
    rows = pd.concat([one_asset(a) for a in ASSETS], ignore_index=True)
    rows["time"] = rows["time"].dt.tz_localize("America/New_York")
    rows["month"] = rows["time"].dt.month
    return rows


def fold_rows(rows: pd.DataFrame, h: int, fold: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(training rows, validation rows) that have a target and a baseline for horizon ``h``."""
    ok = rows[rows[f"y_{h}"].notna() & rows[f"base_{h}"].notna()]
    m = VALIDATION_MONTH[fold]
    return ok[ok["month"] < m], ok[ok["month"] == m]


def scored(rows: pd.DataFrame, h: int, fold: str) -> pd.DataFrame:
    """Validation rows of the assets every pipeline can be fit for, with the label and the regime attached."""
    train, val = fold_rows(rows, h, fold)
    n_train = train.groupby("asset").size()
    val = val[val["asset"].map(n_train).fillna(0) >= MIN_TRAIN_ROWS].copy()
    threshold = train.groupby("asset")[f"rv_{h}"].quantile(TOP_QUANTILE)
    val["label"] = (val[f"rv_{h}"] >= val["asset"].map(threshold)).astype(float)
    # market level of a minute = mean over the assets observed at that minute of their past 30-minute realized volatility;
    # the tercile cut points come from the minutes of the fold's training rows only (D6)
    level = np.exp(rows["base_30"]) - EPS
    market = level.clip(lower=0.0).groupby(rows["time"]).mean()
    market_train = level.loc[train.index].clip(lower=0.0).groupby(train["time"]).mean()
    lo, hi = np.quantile(market_train.dropna().to_numpy(), [1 / 3, 2 / 3])
    m = val["time"].map(market)
    val["regime"] = np.where(m < lo, 0.0, np.where(m < hi, 1.0, 2.0))
    val.loc[m.isna(), "regime"] = np.nan
    val["tod"] = [f"{(FIRST_MINUTE + 30 * b) // 60:02d}:{(FIRST_MINUTE + 30 * b) % 60:02d}" for b in val["mso"] // 30]
    return val.assign(fold=fold, y=val[f"y_{h}"], rv=val[f"rv_{h}"], base=val[f"base_{h}"], nret=val[f"nret_{h}"])


def part1(rows: pd.DataFrame) -> dict:
    by_fold = pd.read_csv(TABLES / "e1_by_fold.csv")
    summary = pd.read_csv(TABLES / "e1_summary.csv")
    clf = pd.read_csv(TABLES / "e5_classification.csv")
    slices = {k: pd.read_csv(TABLES / f"slices_{k}.csv") for k in ("asset", "tod", "regime")}
    out, worst, frames = [], {}, {}
    for h in HORIZONS:
        parts = [scored(rows, h, fold) for fold in VALIDATION_MONTH]
        allf = pd.concat(parts)
        frames[h] = allf
        for fold, d in zip(VALIDATION_MONTH, parts):
            got = ref.regression(d["y"], d["base"], d["base"], d["rv"])
            want = by_fold[(by_fold.H == h) & (by_fold.fold == fold) & (by_fold.model == "baseline")].iloc[0]
            out.append({"H": h, "scope": fold, "n": got["n"], "n_table": int(want["n"]), "rmse": got["rmse"], "rmse_table": want["rmse"],
                        "positive_share": d["label"].mean()})
            for k, tol in (("n", 0.0), ("rmse", 1e-6), ("qlike", 1e-4)):
                worst[k] = max(worst.get(k, 0.0), check(f"baseline {k} H={h} {fold}", got[k], want[k], rel=tol))
        got = ref.regression(allf["y"], allf["base"], allf["base"], allf["rv"])
        want = summary[(summary.H == h) & (summary.model == "baseline")].iloc[0]
        out.append({"H": h, "scope": "folds 1-4", "n": got["n"], "n_table": int(want["n"]), "rmse": got["rmse"], "rmse_table": want["rmse"],
                    "positive_share": allf["label"].mean()})
        for k, tol in (("n", 0.0), ("mae", 1e-6), ("rmse", 1e-6), ("qlike", 1e-4), ("spearman", 1e-6)):
            worst[k] = max(worst.get(k, 0.0), check(f"baseline {k} H={h} folds 1-4", got[k], want[k], rel=tol))
        # the classification rule "flag the rows with the highest past volatility": the score is the baseline forecast
        order = np.lexsort((allf["asset"].to_numpy(), allf["time"].to_numpy()))        # time, then asset: the tie rule of the tables
        a = allf.iloc[order]
        # the saved forecast is stored in single precision; the ranking metrics depend on which scores tie, so use the same precision
        got = ref.classification(a["label"], a["base"].astype("float32"), probability=False)
        want = clf[(clf.H == h) & (clf.model == "baseline")].iloc[0]
        for k in ("n", "pos_rate", "pr_auc", "roc_auc", "recall_at_flag", "precision_at_flag"):
            worst["clf " + k] = max(worst.get("clf " + k, 0.0), check(f"baseline rule {k} H={h}", got[k], want[k], rel=1e-6))
        for by, table in slices.items():
            t = table[(table.H == h) & (table.model == "baseline")]
            for key, d in allf.groupby(by):
                got = ref.regression(d["y"], d["base"], d["base"], d["rv"])
                want = t[t[by] == key].iloc[0]
                worst[f"slice {by} n"] = max(worst.get(f"slice {by} n", 0.0), check(f"slice {by}={key} n H={h}", got["n"], want["n"], rel=0.0))
                worst[f"slice {by} rmse"] = max(worst.get(f"slice {by} rmse", 0.0), check(f"slice {by}={key} rmse H={h}", got["rmse"], want["rmse"]))
    print("\nPart 1. Baseline recomputed from the raw files with independent code, against the committed tables")
    print(pd.DataFrame(out).to_string(index=False, float_format=lambda v: f"{v:.6f}"))
    print("\nlargest absolute difference to the committed tables, by quantity:")
    for k, v in worst.items():
        print(f"  {k:28s} {v:.3g}")
    return frames


# ---------------------------------------------------------------------------
# Part 2: the saved runs (only when the prediction files exist)

def expected_e1_keys() -> set[tuple]:
    """Restate the design independently: 3 horizons × 4 folds × 10 configurations.

    Never infer required coverage from the artifacts being verified: deleting a
    table row and its prediction file together must still be detected.
    """
    configurations = [("baseline", "none")] + [
        (model, pipeline) for model in ("ridge", "lasso", "xgb")
        for pipeline in ("per_asset", "pooled", "pooled_ids")
    ]
    return {(h, fold, model, pipeline) for h in HORIZONS for fold in VALIDATION_MONTH
            for model, pipeline in configurations}


def validate_e1_inventory(by_fold: pd.DataFrame, files: list[Path], mode: str) -> set[str]:
    expected = expected_e1_keys()
    columns = ["H", "fold", "model", "pipeline"]
    actual = set(by_fold[columns].itertuples(index=False, name=None))
    missing_rows, extra_rows = expected - actual, actual - expected
    if missing_rows:
        table_issue(f"E1 table coverage incomplete: {len(missing_rows)} of {len(expected)} planned rows missing", mode)
    if extra_rows:
        table_issue(f"E1 table has {len(extra_rows)} unexpected configuration(s): {sorted(map(str, extra_rows))[:3]}", mode)
    duplicates = int(by_fold.duplicated(columns).sum())
    if duplicates:
        table_issue(f"E1 table has {duplicates} duplicate configuration row(s)", mode)
    required = {f"e1__reg__{model}__{pipeline}__ALL__H{h}__{fold}"
                for h, fold, model, pipeline in expected}
    present = {f.stem for f in files}
    missing = sorted(required - present)
    if missing:
        table_issue(f"E1 prediction coverage incomplete: {len(missing)} of {len(required)} planned runs missing; "
                    + ", ".join(missing[:3]) + (" ..." if len(missing) > 3 else ""), mode)
    extra = sorted(name for name in present if name.startswith("e1__") and name not in required)
    if extra:
        table_issue(f"E1 predictions have {len(extra)} unexpected configuration(s): " + ", ".join(extra[:3]), mode)
    return required


def part2(frames: dict, mode: str = "strict") -> None:
    pred_dir = RESULTS / "predictions"
    files = sorted(pred_dir.glob("*.parquet")) if pred_dir.exists() else []
    by_fold = pd.read_csv(TABLES / "e1_by_fold.csv")
    validate_e1_inventory(by_fold, files, mode)
    if not files:
        print("\nPart 2 UNVERIFIED: no prediction files; only Part 1 could be checked.")
        return
    from intraday import evaluation as ev                    # production metrics are only the thing being checked

    worst = {"production vs reference": 0.0, "row values vs Part 1": 0.0, "table (same rows)": 0.0}
    n_runs = n_base = n_table = n_other_rows = 0
    for f in files:
        exp, task, model, pipe, fs, hh, fold = f.stem.split("__")
        h = int(hh[1:])
        d = pd.read_parquet(f)
        d["asset"] = d["asset"].astype(str)
        d = d.rename_axis("time").reset_index()
        d = d[np.isfinite(d[["y", "pred"]].to_numpy(dtype=float)).all(axis=1)]
        d = d.iloc[np.lexsort((d["asset"].to_numpy(), d["time"].to_numpy()))]
        n_runs += 1
        if task == "reg":
            a, b = ev.regression_metrics(d), ref.regression(d["y"], d["pred"], d["base"], d["rv"])
            keys = ("n", "mae", "rmse", "r2_oos", "qlike", "spearman")
        else:
            prob = model != "baseline"
            a, b = ev.classification_metrics(d, probability=prob), ref.classification(d["y"], d["pred"], probability=prob)
            keys = ("n", "pos_rate", "pr_auc", "roc_auc", "recall_at_flag", "precision_at_flag") + (("ece", "brier") if prob else ())
        for k in keys:
            if np.isfinite(a[k]) or np.isfinite(b[k]):
                worst["production vs reference"] = max(worst["production vs reference"], check(f"{f.stem} {k}", a[k], b[k], rel=5e-6, abs_=5e-7))
        mine = frames[h][frames[h]["fold"] == fold]
        if model == "baseline":                              # row by row against the recomputation from the raw files
            j = d.merge(mine, on=["time", "asset"], how="inner", suffixes=("", "_raw"))
            n_base += 1
            if len(j) != len(mine):
                failures.append(f"{f.stem}: {len(mine)} recomputed rows, {len(j)} of them in the saved run")
            ref_col = "label" if task == "clf" else "y_raw"
            cols = [("y", ref_col)] + ([("rv", "rv_raw"), ("base", "base_raw"), ("nret", "nret_raw")] if task == "reg" else [])
            for c, c_raw in cols:
                worst["row values vs Part 1"] = max(worst["row values vs Part 1"], check(f"{f.stem} column {c}", np.abs(j[c] - j[c_raw]).max(), 0.0, abs_=2e-6))
        if exp == "e1" and task == "reg":                    # the by-fold table, on the rows every pipeline could score
            want = by_fold[(by_fold.H == h) & (by_fold.fold == fold) & (by_fold.model == model) & (by_fold.pipeline == pipe)]
            d2 = d.merge(mine[["time", "asset"]], on=["time", "asset"], how="inner")
            if len(want) != 1:
                table_issue(f"{f.stem}: expected exactly one E1 table row, found {len(want)}", mode)
                n_other_rows += 1
            elif len(d2) != want.iloc[0]["n"] or d2.duplicated(["time", "asset"]).any():
                table_issue(f"{f.stem}: scoring rows mismatch: recomputed {len(d2)}, table {want.iloc[0]['n']} "
                            "(keys must also be unique)", mode)
                n_other_rows += 1
            else:
                got = ref.regression(d2["y"], d2["pred"], d2["base"], d2["rv"])
                n_table += 1
                for k in ("rmse", "r2_oos", "qlike"):
                    difference = table_check(f"{f.stem} table {k}", got[k], want.iloc[0][k], mode,
                                             rel=1e-4 if k == "qlike" else 5e-6)
                    worst["table (same rows)"] = max(worst["table (same rows)"], difference)
    print(f"\nPart 2. {n_runs} saved runs scored with the production metrics and with the reference metrics")
    print(f"  largest |production - reference| over all metrics and runs: {worst['production vs reference']:.3g}")
    print(f"  {n_base} baseline runs compared row by row with Part 1 (y, rv, baseline, return count, labels): largest difference {worst['row values vs Part 1']:.3g}")
    print(f"  {n_table} rows of e1_by_fold.csv recomputed from the saved runs: largest |difference| in RMSE, R2 or QLIKE {worst['table (same rows)']:.3g}"
          + (f" ({n_other_rows} table comparisons unavailable: missing/duplicate table row or scoring-row mismatch)" if n_other_rows else ""))
    if mode == "report":
        print("  REPORT mode: committed table comparisons are diagnostic only; cross-machine differences do not verify the committed results.")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("strict", "report"), default="strict",
                        help="strict requires complete matching E1 predictions; report permits partial/cross-machine table diagnostics")
    args = parser.parse_args(argv)
    failures.clear()
    unverified.clear()
    missing = [a for a in ASSETS if not (RAW / f"{a}.csv").exists()]
    if missing:
        raise SystemExit(f"put the course CSVs in data/raw first; missing: {', '.join(missing)}")
    rows = build_rows()
    print(f"{len(rows):,} grid rows rebuilt from the raw files ({len(ASSETS)} assets, bars before {DEVELOPMENT_END:%Y-%m-%d})")
    frames = part1(rows)
    part2(frames, mode=args.mode)
    if unverified:
        print(f"\nUNVERIFIED: {len(unverified)} table/coverage issue(s)")
        for line in unverified[:40]:
            print("  " + line)
    if failures:
        print(f"\nFAILED: {len(failures)} verification issue(s) (coverage, rows, or tolerance)")
        for line in failures[:40]:
            print("  " + line)
        raise SystemExit(1)
    if args.mode == "report":
        print("\nREPORT COMPLETE: independent checks passed; committed model tables are NOT certified in report mode.")
    else:
        print("\nOK: independent checks and complete committed E1 table comparisons passed.")


if __name__ == "__main__":
    main()
