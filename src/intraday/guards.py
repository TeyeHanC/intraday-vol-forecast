"""Run-time guards for the final test.

Kept outside the files that define the run identity (version.py), so adding or changing a guard never invalidates saved results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def assert_training_rows_unchanged(final_frames: dict[str, pd.DataFrame], dev_frames: dict[str, pd.DataFrame], cutoff) -> None:
    """The scoring month must not change any training row (invariant INV8).

    ``final_frames`` and ``dev_frames`` map asset -> frame (predictors and targets, cross-asset predictors attached). Every row of a final frame
    dated before ``cutoff`` must equal the development frame: same index, same columns, identical values (NaN equals NaN). Raises ValueError with the
    first difference otherwise, before anything is fitted or scored. This catches, for example, a session that ends early being turned into labels once later
    records exist in the loaded file.
    """
    cut = pd.Timestamp(cutoff)
    if cut.tzinfo is None:
        cut = cut.tz_localize("America/New_York")
    if set(final_frames) != set(dev_frames):
        raise ValueError("final and development data sets cover different assets")
    for asset, dev in dev_frames.items():
        fin = final_frames[asset]
        fin = fin[fin.index < cut]
        if not fin.index.equals(dev.index):
            raise ValueError(f"{asset}: the training rows of the final data set are not the development rows (index differs)")
        if list(fin.columns) != list(dev.columns):
            raise ValueError(f"{asset}: the final data set has different columns than the development data set")
        a, b = fin.to_numpy(dtype="float64"), dev.to_numpy(dtype="float64")
        if not np.array_equal(a, b, equal_nan=True):
            bad = np.argwhere(~((a == b) | (np.isnan(a) & np.isnan(b))))[0]
            raise ValueError(f"{asset}: a training value changed when the scoring month was loaded (row {fin.index[bad[0]]}, column {fin.columns[bad[1]]})")
