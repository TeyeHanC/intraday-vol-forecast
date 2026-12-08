"""Profile all raw files and write docs/DATA_PROFILE.md.

Usage:  python scripts/profile_data.py
Answers the data checks in docs/QUESTIONS.md section D (X1, X3, X5-X9, X11).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from intraday import config, io, targets, validation


# NYSE full-day holidays in the development period (2021-01-04 to 2021-06-30); there are no scheduled half days in it.
NYSE_HOLIDAYS = pd.to_datetime(["2021-01-18", "2021-02-15", "2021-04-02", "2021-05-31"])
SIMULTANEOUS = 5          # a minute counts as a shared gap when at least this many assets miss all three blocks at once


def coverage_section(grids: dict) -> list[str]:
    """Whole trading days that are missing between an asset's first day and 2021-06-30, and RTH minutes in which several assets miss
    trade, bid and ask at once (an upstream gap rather than a quiet minute). Diagnostics only: nothing here changes the data."""
    end = pd.Timestamp(config.DEVELOPMENT_END).normalize() - pd.Timedelta(days=1)
    expected_all = pd.bdate_range("2021-01-04", end).difference(NYSE_HOLIDAYS)
    rows, flags = [], {}
    for asset, g in grids.items():
        days = pd.DatetimeIndex(g.index.tz_localize(None).normalize().unique())
        first = days.min()
        expected = expected_all[expected_all >= first]
        missing = expected.difference(days)
        extra = days.difference(expected_all)
        rows.append((asset, len(days), len(expected), ", ".join(f"{d:%m/%d}" for d in missing) or "none", ", ".join(f"{d:%m/%d}" for d in extra) or "none"))
        none = g["trade_missing"].to_numpy() & g["b_close"].isna().to_numpy() & g["a_close"].isna().to_numpy()
        flags[asset] = pd.Series(none, index=g.index)
    allflags = pd.DataFrame(flags)                            # NaN where an asset has no row (not trading that day)
    simultaneous = allflags.fillna(False).astype(int).sum(axis=1)
    shared = simultaneous[simultaneous >= SIMULTANEOUS]
    out = [
        "", "## Whole trading days against the NYSE calendar", "",
        "Expected days are the weekdays from the asset's first day to 2021-06-30 minus the NYSE holidays 01/18, 02/15, 04/02 and 05/31 (no half days in the period). Bars before 2021-07-01 only.", "",
        "| asset | days with RTH trades | expected days | missing whole days | days with trades that are not trading days |", "|---|---|---|---|---|",
    ]
    out += [f"| {a} | {n} | {e} | {m} | {x} |" for a, n, e, m, x in rows]
    out += ["", f"## Minutes in which at least {SIMULTANEOUS} assets miss trade, bid and ask at once", ""]
    if shared.empty:
        out.append("None.")
    else:
        by_day = shared.groupby(shared.index.tz_localize(None).normalize()).agg(["size", "min", "max"])
        out += [f"{len(shared)} minutes on {len(by_day)} day(s); the number of assets missing at once is at most {int(shared.max())}.", "",
                "| date | minutes | first minute | last minute |", "|---|---|---|---|"]
        for day, r in by_day.iterrows():
            sub = shared[shared.index.tz_localize(None).normalize() == day]
            out.append(f"| {day:%Y-%m-%d} | {int(r['size'])} | {sub.index.min():%H:%M} | {sub.index.max():%H:%M} |")
    out += ["", "A missing minute in all three blocks of several assets is more likely an upstream export or feed gap than many quiet minutes; the project treats it like any missing trade minute (carry-forward of the last price, documented in QUESTIONS D8 and I8)."]
    return out


def main() -> None:
    missing = [config.RAW_DIR / f"{asset}.csv" for asset in config.ASSETS if not (config.RAW_DIR / f"{asset}.csv").is_file()]
    if missing:
        raise FileNotFoundError("Incomplete raw input; existing profile preserved: " + ", ".join(map(str, missing)))
    rows = []
    grids = {}
    for asset in config.ASSETS:
        path = config.RAW_DIR / f"{asset}.csv"
        if not path.exists():
            print(f"missing file: {path}")
            continue
        grid, diag = io.load_asset(asset, end_before=config.DEVELOPMENT_END)
        h = config.HORIZONS[-1]
        tg = targets.build_targets(grid, horizons=(h,), fill_gaps=True)
        tg_gaps = targets.build_targets(grid, horizons=(h,), fill_gaps=False)
        diag["n_valid_y30"] = int(tg[f"y_{h}"].notna().sum())
        diag["pct_valid_y30_fill"] = float(tg[f"y_{h}"].notna().mean())
        diag["pct_valid_y30_nofill"] = float(tg_gaps[f"y_{h}"].notna().mean())
        diag["last_rth_bar"] = grid.index[grid["t_close"].notna()].max()
        rows.append(diag)
        grids[asset] = grid
        print(asset, "ok")

    df = pd.DataFrame(rows).set_index("asset")
    out = Path(__file__).resolve().parents[1] / "docs" / "DATA_PROFILE.md"

    def fmt(x):
        if isinstance(x, pd.Timestamp):
            return x.strftime("%Y-%m-%d %H:%M")
        if isinstance(x, float):
            return f"{x:.8f}" if abs(x) < 1 else f"{x:.2f}"
        return str(x)

    cols = [
        "first_trade", "last_trade", "n_days_rth", "n_trade_rows", "n_bid_rows", "n_ask_rows",
        "dup_trade", "dup_bid", "dup_ask", "n_missing_trade_minutes", "pct_missing_trade",
        "n_zero_volume_trade", "pct_bid_gt_ask", "pct_no_bid_rth", "pct_no_ask_rth",
        "n_valid_y30", "pct_valid_y30_fill", "pct_valid_y30_nofill",
        "n_off_minute_bid", "n_off_minute_ask", "n_out_of_session", "last_rth_bar",
    ]
    lines = [
        "# Data profile",
        "",
        "Generated by `scripts/profile_data.py` (do not edit by hand) from bars before 2021-07-01 only. Regular trading hours only,",
        "bars labelled by minute start, timestamps assumed US Eastern (QUESTIONS D10, X3).",
        "",
        "| asset | " + " | ".join(cols) + " |",
        "|" + "---|" * (len(cols) + 1),
    ]
    for asset, r in df.iterrows():
        lines.append("| " + asset + " | " + " | ".join(fmt(r[c]) for c in cols) + " |")
    lines += [
        "",
        "Column notes: `n_*_rows` are raw rows before the RTH filter; `n_missing_trade_minutes` counts",
        "empty minutes inside the RTH grid; `pct_bid_gt_ask` is the share of RTH minutes with bid close",
        "above ask close; `n_valid_y30` is the number of rows with a valid H=30 target when missing",
        "trade minutes are forward-filled within the day (default, D8); `pct_valid_y30_fill` and",
        "`pct_valid_y30_nofill` are the share of grid rows with a valid H=30 target with and without",
        "that fill;",
        "`n_off_minute_*` counts quote bars stamped with seconds that were moved to their minute; `n_out_of_session` counts RTH minutes",
        "after the last observed trade bar of the file.",
        "",
        f"Summary: first trade date range {df['first_trade'].min():%Y-%m-%d} to {df['first_trade'].max():%Y-%m-%d}; "
        f"last trade date range {df['last_trade'].min():%Y-%m-%d} to {df['last_trade'].max():%Y-%m-%d}; "
        "All numbers use bars before 2021-07-01 only (development stage).",
        "",
    ]
    lines += coverage_section(grids)
    out.write_text("\n".join(lines))
    print("wrote", out)


if __name__ == "__main__":
    main()
