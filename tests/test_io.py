import numpy as np
import pandas as pd

from intraday import io
from tests.helpers import write_raw_csv


def test_parse_timestamps_both_formats():
    s = pd.Series(["1/4/21 9:30", "2021-01-11 09:30:00", "12/31/21 16:00", "", "junk"])
    out = io.parse_timestamps(s)
    assert out[0] == pd.Timestamp("2021-01-04 09:30")
    assert out[1] == pd.Timestamp("2021-01-11 09:30")
    assert out[2] == pd.Timestamp("2021-12-31 16:00")
    assert pd.isna(out[3]) and pd.isna(out[4])


def test_blocks_are_not_aligned_by_row(tmp_path):
    # Bid starts earlier (pre-market) and is longer; ask is shorter.
    trade = [("1/4/21 9:30", 100.0), ("1/4/21 9:31", 101.0), ("1/4/21 9:32", 102.0)]
    bid = [("1/4/21 4:00", 90.0), ("1/4/21 9:30", 99.0), ("1/4/21 9:31", 100.5),
           ("1/4/21 9:32", 101.5), ("1/4/21 16:30", 103.0)]
    ask = [("1/4/21 9:30", 100.5), ("1/4/21 9:31", 101.5)]
    p = write_raw_csv(tmp_path / "AAA.csv", "AAA", trade, bid, ask)
    blocks = io.read_blocks(p)
    assert len(blocks["trade"]) == 3 and len(blocks["bid"]) == 5 and len(blocks["ask"]) == 2

    merged = io.merge_blocks(blocks, "AAA")
    t0930 = pd.Timestamp("2021-01-04 09:30", tz="America/New_York")
    assert merged.loc[t0930, "t_close"] == 100.0
    assert merged.loc[t0930, "b_close"] == 99.0   # joined by time, not by row number
    assert merged.loc[t0930, "a_close"] == 100.5
    assert merged.index.tz is not None


def test_both_date_formats_in_two_files(tmp_path):
    a = write_raw_csv(tmp_path / "A.csv", "A", [("1/4/21 9:30", 10.0)], [], [])
    b = write_raw_csv(tmp_path / "B.csv", "B", [("2021-01-04 09:30:00", 10.0)], [], [])
    ta = io.read_blocks(a)["trade"].index[0]
    tb = io.read_blocks(b)["trade"].index[0]
    assert ta == tb == pd.Timestamp("2021-01-04 09:30")


def test_duplicates_are_removed_and_counted(tmp_path):
    trade = [("1/4/21 9:30", 100.0), ("1/4/21 9:30", 105.0), ("1/4/21 9:31", 101.0)]
    p = write_raw_csv(tmp_path / "D.csv", "D", trade, [], [])
    t = io.read_blocks(p)["trade"]
    assert len(t) == 2
    assert t.attrs["n_duplicates"] == 1
    assert t.loc[pd.Timestamp("2021-01-04 09:30"), "close"] == 105.0  # last kept


def test_rth_grid_filters_and_marks_missing_minutes(tmp_path):
    trade = [("1/4/21 9:30", 100.0), ("1/4/21 9:32", 102.0), ("1/4/21 15:59", 110.0)]
    bid = [("1/4/21 4:00", 90.0), ("1/4/21 9:30", 99.0), ("1/4/21 16:30", 120.0)]
    ask = [("1/4/21 9:30", 101.0)]
    p = write_raw_csv(tmp_path / "G.csv", "G", trade, bid, ask)
    grid, diag = io.load_asset("G", tmp_path)

    assert len(grid) == 390                          # one full RTH day
    assert grid.index[0].strftime("%H:%M") == "09:30"
    assert grid.index[-1].strftime("%H:%M") == "15:59"
    assert grid["trade_missing"].sum() == 387        # only three trade bars present
    assert grid.loc[grid.index[1], "trade_missing"]  # 09:31 is a gap, not forward-filled
    assert np.isnan(grid.loc[grid.index[1], "t_close"])
    assert diag["n_days_rth"] == 1
    assert diag["n_missing_trade_minutes"] == 387
    # pre-market and after-hours bid rows are gone
    assert grid["b_close"].notna().sum() == 1
