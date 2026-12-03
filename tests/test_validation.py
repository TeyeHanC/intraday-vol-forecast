import numpy as np
import pandas as pd

from intraday import config, targets, validation


def _minutes(start, end):
    return pd.date_range(start, end, freq="1min", tz="America/New_York", inclusive="left")


def test_folds_follow_table_one():
    folds = validation.make_folds(2021)
    assert [f.val_start.month for f in folds] == [3, 4, 5, 6]
    assert folds[0].train_start == pd.Timestamp("2021-01-01", tz=config.TIMEZONE)
    assert folds[0].train_end == pd.Timestamp("2021-03-01", tz=config.TIMEZONE)
    assert folds[3].train_end == pd.Timestamp("2021-06-01", tz=config.TIMEZONE)
    final = validation.final_fold(2021)
    assert final.val_start.month == 7 and final.train_end.month == 7


def test_train_always_precedes_validation_by_at_least_the_gap():
    times = _minutes("2021-01-01", "2021-07-31")       # continuous, so the gap matters
    for gap in (5, 15, 30):
        for fold in validation.make_folds(2021) + [validation.final_fold(2021)]:
            tr, va = validation.split_masks(times, fold, gap)
            assert tr.any() and va.any()
            assert not (tr & va).any()
            assert times[tr].max() + pd.Timedelta(minutes=gap) < times[va].min()


def test_no_random_shuffling_all_train_before_all_validation():
    times = _minutes("2021-01-01", "2021-07-31")
    for fold in validation.make_folds(2021):
        tr, va = validation.split_masks(times, fold, 30)
        assert times[tr].max() < times[va].min()


def test_training_target_windows_end_before_validation_starts():
    # Every training row t has a target window using bars up to t + H.
    times = _minutes("2021-01-01", "2021-04-30")
    fold = validation.make_folds(2021)[0]
    for h in (5, 15, 30):
        tr, va = validation.split_masks(times, fold, gap_minutes=h)
        last_bar_used = times[tr].max() + pd.Timedelta(minutes=h)
        assert last_bar_used < times[va].min()


def test_final_test_month_is_not_in_any_validation_or_training_fold():
    times = _minutes("2021-01-01", "2021-07-31")
    july = times.month == 7
    for fold in validation.make_folds(2021):
        tr, va = validation.split_masks(times, fold, 30)
        assert not (tr & july).any() and not (va & july).any()


def test_leave_one_asset_out_never_trains_on_the_held_out_asset():
    assets = ["A", "B", "C", "D"]
    seen = list(validation.leave_one_asset_out(assets))
    assert len(seen) == 4
    for train, held in seen:
        assert held not in train and len(train) == 3


def test_target_of_a_row_does_not_depend_on_data_before_it_or_after_its_window():
    # Leakage check at the target level: y_t may use returns t+1..t+H only.
    idx = pd.date_range("2021-01-04 09:30", periods=100, freq="1min", tz="America/New_York")
    rng = np.random.default_rng(0)
    price = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.001, 100))), index=idx)
    base = targets.build_targets(pd.DataFrame({"t_close": price}), horizons=(10,))
    t = 40
    edited = price.copy()
    edited.iloc[:t - 1] *= 1.5          # change prices well before t-1 (a constant factor leaves returns equal)
    after = targets.build_targets(pd.DataFrame({"t_close": edited}), horizons=(10,))
    assert np.isclose(base["y_10"].iloc[t], after["y_10"].iloc[t])

    edited2 = price.copy()
    edited2.iloc[t + 11:] *= 2.0        # change prices after the window (t+10 is the last used bar)
    after2 = targets.build_targets(pd.DataFrame({"t_close": edited2}), horizons=(10,))
    assert np.isclose(base["y_10"].iloc[t], after2["y_10"].iloc[t])

    edited3 = price.copy()
    edited3.iloc[t + 5] *= 1.05         # change inside the window -> target must change
    after3 = targets.build_targets(pd.DataFrame({"t_close": edited3}), horizons=(10,))
    assert not np.isclose(base["y_10"].iloc[t], after3["y_10"].iloc[t])
