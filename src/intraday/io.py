"""Parse the raw per-asset CSVs and merge trade, bid and ask blocks.

Each raw file holds three side-by-side blocks (trade, bid, ask) of one-minute bars.
The blocks have different lengths and different time ranges (bid and ask include
extended hours), so rows are NOT aligned across blocks. Each block is parsed on its
own and the blocks are joined on timestamp.

File layout (verified on TSLA, see docs/QUESTIONS.md X4):
    rows 1-4   header (block labels, blank, asset name, column names)
    columns 0-7    trade: Dates, Open, Close, High, Low, Value, Volume, Number Ticks
    columns 9-16   bid:   same fields
    columns 18-25  ask:   same fields
Header names are not reliable across files, so columns are located by position.

Assumptions (open decisions, docs/QUESTIONS.md D10 and X3):
    - the timestamp is the start of the minute bar;
    - timestamps are US Eastern time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config

HEADER_ROWS = 4
BLOCK_START = {"trade": 0, "bid": 9, "ask": 18}
FIELDS = ["date", "open", "close", "high", "low", "value", "volume", "ticks"]
NUMERIC_FIELDS = FIELDS[1:]
N_COLUMNS = 26


def parse_timestamps(values: pd.Series) -> pd.Series:
    """Parse timestamps that may be ISO (`2021-01-11 09:30:00`) or US short
    (`1/4/21 9:30`) into naive datetimes. Unparseable entries become NaT."""
    s = values.astype("string").str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    iso = s.str.match(r"^\d{4}-\d{2}-\d{2}", na=False)
    us = s.str.match(r"^\d{1,2}/\d{1,2}/\d{2,4}", na=False)
    if iso.any():
        out[iso] = pd.to_datetime(s[iso], errors="coerce", format="ISO8601")
    if us.any():
        parsed = pd.Series(pd.NaT, index=s[us].index, dtype="datetime64[ns]")
        for fmt in ("%m/%d/%y %H:%M", "%m/%d/%Y %H:%M", "%m/%d/%y %H:%M:%S", "%m/%d/%Y %H:%M:%S"):
            todo = parsed.isna()
            if not todo.any():
                break
            parsed[todo] = pd.to_datetime(s[us][todo], errors="coerce", format=fmt)
        out[us] = parsed
    return out


def naive_eastern_cutoff(end_before) -> pd.Timestamp:
    """``end_before`` (Eastern time; a string, naive or tz-aware Timestamp) as a naive Eastern timestamp."""
    t = pd.Timestamp(end_before)
    return t.tz_localize(None) if t.tzinfo is None else t.tz_convert(config.TIMEZONE).tz_localize(None)


def read_blocks(path: str | Path, end_before=None) -> dict[str, pd.DataFrame]:
    """Read one asset file and return {'trade','bid','ask'} DataFrames.

    Each frame is indexed by a naive timestamp, sorted, with numeric columns open, close, high, low, value, volume, ticks.
    Rows with an unparseable timestamp are dropped. If ``end_before`` is given, every row at or after it is dropped as soon as
    its timestamp is parsed, before numeric parsing, duplicate handling and the counters, so later rows cannot influence
    anything that is reported (review R17).

    Bars stamped with seconds (09:30:01) are assigned to the minute that contains them (review R6). Rows are first put in
    chronological order (ties keep file order), so when two bars fall in one minute the chronologically latest one is kept
    (review R24). ``frame.attrs`` holds ``n_exact_duplicates``, ``n_minute_collisions`` (extra bars in a minute that had
    different second stamps), ``n_duplicates`` (their sum) and ``n_off_minute`` (bars moved to their minute).
    """
    raw = pd.read_csv(
        path,
        header=None,
        skiprows=HEADER_ROWS,
        names=list(range(N_COLUMNS)),
        dtype=str,
        keep_default_na=False,
        na_values=[""],
    )
    cut = naive_eastern_cutoff(end_before) if end_before is not None else None
    blocks: dict[str, pd.DataFrame] = {}
    for name, start in BLOCK_START.items():
        part = raw.iloc[:, start : start + len(FIELDS)].copy()
        part.columns = FIELDS
        part["date"] = parse_timestamps(part["date"])
        part = part[part["date"].notna()]
        if cut is not None:
            part = part[part["date"] < cut]
        part = part.copy()
        for col in NUMERIC_FIELDS:
            part[col] = pd.to_numeric(part[col], errors="coerce")
        part = part.sort_values("date", kind="stable")                       # chronological, ties keep file order
        n_exact = int(part["date"].duplicated(keep="last").sum())
        minute = part["date"].dt.floor("min")
        n_off_minute = int((part["date"] != minute).sum())
        part["date"] = minute
        n_before = len(part)
        part = part.drop_duplicates(subset="date", keep="last")              # the latest bar of each minute
        part = part.set_index("date")
        part.index.name = "time"
        part.attrs["n_duplicates"] = n_before - len(part)
        part.attrs["n_exact_duplicates"] = n_exact
        part.attrs["n_minute_collisions"] = n_before - len(part) - n_exact
        part.attrs["n_off_minute"] = n_off_minute
        blocks[name] = part
    return blocks


def localize(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Attach the Eastern time zone. Ambiguous or nonexistent local times are
    dropped by the caller (they only occur around DST changes, outside 04:00-20:00)."""
    return index.tz_localize(
        config.TIMEZONE, ambiguous="NaT", nonexistent="NaT"
    )


def merge_blocks(blocks: dict[str, pd.DataFrame], asset: str) -> pd.DataFrame:
    """Join trade, bid and ask blocks on timestamp (outer join).

    Columns are prefixed ``t_``, ``b_`` and ``a_``. The result has a tz-aware
    index and an ``asset`` column.
    """
    prefix = {"trade": "t_", "bid": "b_", "ask": "a_"}
    parts = []
    for name, frame in blocks.items():
        f = frame.add_prefix(prefix[name])
        f.index = localize(f.index)
        f = f[f.index.notna()]
        parts.append(f)
    merged = pd.concat(parts, axis=1, join="outer", sort=True).sort_index()
    merged.insert(0, "asset", asset)
    merged.index.name = "time"
    return merged


def rth_minute_grid(days, start: str = config.RTH_START, end: str = config.RTH_END):
    """All regular-trading-hours minute labels for the given dates.

    Bars are labelled by the start of the minute, so 09:30 is the first bar and
    15:59 the last (390 bars per full day).
    """
    pieces = []
    for day in sorted(set(pd.DatetimeIndex(days).normalize())):
        d = day.tz_localize(None) if day.tzinfo is not None else day
        rng = pd.date_range(
            f"{d:%Y-%m-%d} {start}",
            f"{d:%Y-%m-%d} {end}",
            freq="1min",
            inclusive="left",
            tz=config.TIMEZONE,
        )
        pieces.append(rng)
    if not pieces:
        return pd.DatetimeIndex([], tz=config.TIMEZONE)
    return pieces[0].append(pieces[1:]) if len(pieces) > 1 else pieces[0]


def to_rth_grid(merged: pd.DataFrame) -> pd.DataFrame:
    """Restrict to regular trading hours and reindex to the full minute grid.

    Only days with at least one trade bar inside RTH are kept, so weekends and
    holidays do not appear. A missing trade minute becomes an explicit row of
    NaN with ``trade_missing = True`` (decision D8: gaps are left as gaps, they
    are not forward-filled).
    """
    local = merged.index
    minutes = local.hour * 60 + local.minute
    start_m = int(config.RTH_START[:2]) * 60 + int(config.RTH_START[3:])
    end_m = int(config.RTH_END[:2]) * 60 + int(config.RTH_END[3:])
    in_rth = (minutes >= start_m) & (minutes < end_m)
    rth = merged[in_rth]
    has_trade = rth["t_close"].notna()
    days = rth.index[has_trade].normalize()
    grid = rth_minute_grid(days)
    out = rth.reindex(grid)
    out["asset"] = merged["asset"].iloc[0] if len(merged) else None
    out["trade_missing"] = out["t_close"].isna()
    # A file can end before the close (TSLA stops at 15:49 on its last day). Minutes after the last observed
    # trade bar are missing data, not minutes without trades, so they are outside the session and no price
    # may be carried into them (review R7).
    last_obs = merged["t_close"].last_valid_index()
    out["in_session"] = True
    if last_obs is not None:
        out.loc[(out.index.normalize() == last_obs.normalize()) & (out.index > last_obs), "in_session"] = False
    out.index.name = "time"
    return out


def load_asset(asset: str, raw_dir: Path | None = None, end_before=None) -> tuple[pd.DataFrame, dict]:
    """Load one asset: returns (RTH minute-grid frame, diagnostics dict).

    ``end_before`` (Eastern time, e.g. ``"2021-07-01"``) drops every bar at or after that instant from all three
    blocks before anything else is computed, so a development run cannot see the final test period."""
    raw_dir = Path(raw_dir) if raw_dir is not None else config.RAW_DIR
    path = raw_dir / f"{asset}.csv"
    blocks = read_blocks(path, end_before=end_before)
    merged = merge_blocks(blocks, asset)
    grid = to_rth_grid(merged)
    return grid, diagnostics(blocks, merged, grid, asset)


def diagnostics(blocks, merged, grid, asset: str) -> dict:
    """Numbers needed for the data profile (QUESTIONS section D)."""
    trade = blocks["trade"]
    both = grid[["b_close", "a_close"]].dropna()
    crossed = (both["b_close"] > both["a_close"]).mean() if len(both) else np.nan
    n_days = grid.index.normalize().nunique()
    return {
        "asset": asset,
        "n_trade_rows": len(blocks["trade"]),
        "n_bid_rows": len(blocks["bid"]),
        "n_ask_rows": len(blocks["ask"]),
        "dup_trade": blocks["trade"].attrs.get("n_duplicates", 0),
        "dup_bid": blocks["bid"].attrs.get("n_duplicates", 0),
        "dup_ask": blocks["ask"].attrs.get("n_duplicates", 0),
        "first_trade": trade.index.min(),
        "last_trade": trade.index.max(),
        "n_days_rth": n_days,
        "n_grid_minutes": len(grid),
        "n_missing_trade_minutes": int(grid["trade_missing"].sum()),
        "pct_missing_trade": float(grid["trade_missing"].mean()) if len(grid) else np.nan,
        "n_zero_volume_trade": int((grid["t_volume"] == 0).sum()),
        "n_off_minute_bid": int(blocks["bid"].attrs.get("n_off_minute", 0)),
        "n_off_minute_ask": int(blocks["ask"].attrs.get("n_off_minute", 0)),
        "n_out_of_session": int((~grid["in_session"]).sum()),
        "pct_bid_gt_ask": float(crossed),
        "pct_no_bid_rth": float(grid["b_close"].isna().mean()) if len(grid) else np.nan,
        "pct_no_ask_rth": float(grid["a_close"].isna().mean()) if len(grid) else np.nan,
    }
