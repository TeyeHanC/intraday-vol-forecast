import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_sweeps as rs  # noqa: E402
from intraday import config, dataset, validation  # noqa: E402
from tests.test_features import make_grid  # noqa: E402


@pytest.fixture(scope="module")
def synthetic():
    own = {a: dataset.build_own_from_grid(make_grid(14, seed=i, p_missing=0.03)) for i, a in enumerate("ABC")}
    long = dataset.stack(dataset.attach_cross(own))
    fold = validation.Fold("t", pd.Timestamp("2021-03-01", tz=config.TIMEZONE), pd.Timestamp("2021-03-11", tz=config.TIMEZONE),
                           pd.Timestamp("2021-03-11", tz=config.TIMEZONE), pd.Timestamp("2021-03-20", tz=config.TIMEZONE))
    return long, fold


def test_the_sweep_data_uses_the_same_preparation_as_the_pooled_ids_pipeline(synthetic):
    """Review R19: the sweep called a function that no longer existed and, restored, would have used another feature set."""
    long, fold = synthetic
    Xtr, ytr, Xva, yva = rs.prepare(long, fold, 15)
    assert "lvol_tod" in Xtr.columns and {"id_A", "id_B", "id_C"} <= set(Xtr.columns)
    assert list(Xtr.columns) == list(Xva.columns) and len(Xtr) == len(ytr) and len(Xva) == len(yva) and len(Xva) > 0
    assert np.isfinite(ytr).all() and np.isfinite(yva).all()
    assert Xva.index.min() >= fold.val_start and Xtr.index.max() < fold.val_start


def test_a_linear_sweep_step_runs_on_the_prepared_data(synthetic):
    long, fold = synthetic
    Xtr, ytr, Xva, yva = rs.prepare(long, fold, 15)
    from intraday import models
    m = models._linear("ridge", 10.0).fit(Xtr, ytr)
    assert np.isfinite(rs.rmse(yva, m.predict(Xva)))
