import numpy as np
import pandas as pd
import pytest

from intraday import config, dataset, guards
from tests.test_features import make_grid

N = 390


def _frames(n_days=6, seed=0):
    return {a: dataset.build_own_from_grid(make_grid(n_days, seed=seed + i, p_missing=0.02)) for i, a in enumerate("AB")}


def test_training_rows_must_be_identical_across_stages():
    """INV8: the final-stage frames restricted to the training period equal the development frames exactly."""
    full = dataset.attach_cross(_frames(6))
    cutoff = full["A"].index[4 * N]                                  # days 0-3 are 'development', days 4-5 are the 'scoring month'
    dev = dataset.attach_cross({a: f[f.index < cutoff] for a, f in _frames(6).items()})
    guards.assert_training_rows_unchanged(full, dev, cutoff)         # no exception


def test_a_changed_training_label_is_refused():
    """The audit's synthetic case: a session that ends early becomes labels once later records exist in the file."""
    frames = _frames(6)
    cutoff = frames["A"].index[4 * N]
    short = {a: f[f.index < cutoff].copy() for a, f in frames.items()}
    short["A"] = short["A"].copy()
    k = 3 * N + 200
    num = [c for c in short["A"].columns]
    short["A"].iloc[k + 1:, short["A"].columns.get_loc("y_15")] = np.nan          # development: windows after the early end have no label
    dev = dataset.attach_cross(short)
    full = dataset.attach_cross(frames)                                           # final: later records exist, so those labels exist
    with pytest.raises(ValueError, match="training value changed"):
        guards.assert_training_rows_unchanged(full, dev, cutoff)


def test_a_different_index_or_asset_set_is_refused():
    full = dataset.attach_cross(_frames(6))
    cutoff = full["A"].index[4 * N]
    dev = dataset.attach_cross({a: f[f.index < cutoff] for a, f in _frames(6).items()})
    with pytest.raises(ValueError, match="different assets"):
        guards.assert_training_rows_unchanged(full, {"A": dev["A"]}, cutoff)
    shifted = {a: f.iloc[1:] for a, f in dev.items()}
    with pytest.raises(ValueError, match="index differs"):
        guards.assert_training_rows_unchanged(full, shifted, cutoff)


def test_rows_at_or_after_the_cutoff_are_not_compared():
    full = dataset.attach_cross(_frames(6))
    cutoff = full["A"].index[4 * N]
    dev = dataset.attach_cross({a: f[f.index < cutoff] for a, f in _frames(6).items()})
    for f in full.values():
        f.iloc[4 * N:, 0] = 12345.0                                  # whatever the scoring month holds is irrelevant to this check
    guards.assert_training_rows_unchanged(full, dev, cutoff)
