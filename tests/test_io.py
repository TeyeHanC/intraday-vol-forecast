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


def test_quote_bars_stamped_with_seconds_join_their_minute(tmp_path):
    trade = [("1/4/21 9:30", 100.0), ("1/4/21 9:31", 101.0)]
    bid = [("1/4/21 9:30:01", 99.0), ("1/4/21 9:31:30", 100.0)]
    ask = [("1/4/21 9:30:59", 101.0)]
    write_raw_csv(tmp_path / "Q.csv", "Q", trade, bid, ask)
    blocks = io.read_blocks(tmp_path / "Q.csv")
    assert blocks["bid"].attrs["n_off_minute"] == 2 and blocks["ask"].attrs["n_off_minute"] == 1
    grid, diag = io.load_asset("Q", tmp_path)
    assert grid.loc[grid.index[0], "b_close"] == 99.0         # not lost at exact-minute reindexing
    assert grid.loc[grid.index[1], "b_close"] == 100.0
    assert grid.loc[grid.index[0], "a_close"] == 101.0
    assert diag["n_off_minute_bid"] == 2


def test_two_bars_in_one_minute_keep_the_last(tmp_path):
    bid = [("1/4/21 9:30:05", 99.0), ("1/4/21 9:30:40", 98.0)]
    write_raw_csv(tmp_path / "C.csv", "C", [("1/4/21 9:30", 100.0)], bid, [])
    b = io.read_blocks(tmp_path / "C.csv")["bid"]
    assert len(b) == 1 and b["close"].iloc[0] == 98.0 and b.attrs["n_duplicates"] == 1


def test_minutes_after_the_last_observed_bar_are_outside_the_session(tmp_path):
    day1 = [(f"3/1/21 {9 + (30 + k) // 60}:{(30 + k) % 60:02d}", 100.0 + k * 0.01) for k in range(390)]
    day2 = [(f"3/2/21 {9 + (30 + k) // 60}:{(30 + k) % 60:02d}", 100.0 + k * 0.01) for k in range(380)]   # stops at 15:49
    write_raw_csv(tmp_path / "T.csv", "T", day1 + day2, [], [])
    grid, diag = io.load_asset("T", tmp_path)
    assert grid["in_session"].iloc[: 390 + 380].all()
    assert not grid["in_session"].iloc[390 + 380 :].any() and (~grid["in_session"]).sum() == 10
    assert diag["n_out_of_session"] == 10


def test_rows_after_the_cutoff_cannot_change_anything_that_is_reported(tmp_path):
    """Review R17: two fabricated July bid rows must not change counters, diagnostics or the grid of a development load."""
    trade = [("6/30/21 9:30", 100.0), ("6/30/21 9:31", 101.0)]
    bid = [("6/30/21 9:30:10", 99.0), ("6/30/21 9:31", 100.0)]
    write_raw_csv(tmp_path / "A.csv", "A", trade, bid, [("6/30/21 9:30", 101.0)])
    clean_grid, clean_diag = io.load_asset("A", tmp_path, end_before="2021-07-01")
    july_bid = bid + [("7/1/21 9:30:20", 150.0), ("7/1/21 9:30:30", 151.0)]       # off-minute and a collision
    write_raw_csv(tmp_path / "B.csv", "B", trade, july_bid, [("6/30/21 9:30", 101.0)])
    grid, diag = io.load_asset("B", tmp_path, end_before="2021-07-01")
    for k in ("n_bid_rows", "dup_bid", "n_off_minute_bid", "last_trade", "n_days_rth"):
        assert diag[k] == clean_diag[k], k
    blocks = io.read_blocks(tmp_path / "B.csv", end_before="2021-07-01")
    assert blocks["bid"].attrs["n_duplicates"] == 0 and blocks["bid"].attrs["n_off_minute"] == 1 and blocks["bid"].index.max() < pd.Timestamp("2021-07-01")
    assert grid["b_close"].dropna().tolist() == clean_grid["b_close"].dropna().tolist()
    full = io.read_blocks(tmp_path / "B.csv")                                      # without the cutoff the extra rows do show up
    assert full["bid"].attrs["n_off_minute"] == 3 and full["bid"].attrs["n_duplicates"] == 1


def test_a_minute_collision_keeps_the_chronologically_latest_bar_not_the_last_csv_row(tmp_path):
    """Review R24: a 09:30:50 bar listed before a 09:30:05 bar in the file; the latest in time must win."""
    bid = [("1/4/21 9:30:50", 122.0), ("1/4/21 9:30:05", 105.0)]
    write_raw_csv(tmp_path / "K.csv", "K", [("1/4/21 9:30", 100.0)], bid, [])
    b = io.read_blocks(tmp_path / "K.csv")["bid"]
    assert len(b) == 1 and b["close"].iloc[0] == 122.0
    assert b.attrs["n_minute_collisions"] == 1 and b.attrs["n_exact_duplicates"] == 0


def test_exact_duplicates_and_minute_collisions_are_counted_separately(tmp_path):
    bid = [("1/4/21 9:30:05", 1.0), ("1/4/21 9:30:05", 2.0), ("1/4/21 9:30:40", 3.0)]
    write_raw_csv(tmp_path / "D2.csv", "D2", [("1/4/21 9:30", 100.0)], bid, [])
    b = io.read_blocks(tmp_path / "D2.csv")["bid"]
    assert b.attrs["n_exact_duplicates"] == 1 and b.attrs["n_minute_collisions"] == 1 and b.attrs["n_duplicates"] == 2
    assert b["close"].iloc[0] == 3.0
