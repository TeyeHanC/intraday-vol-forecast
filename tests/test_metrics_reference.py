"""The production metrics (intraday.evaluation, F26 and F27) against numpy-only reference implementations.

The synthetic frames contain what makes the real data awkward: realized volatility of exactly zero (target = log eps),
a baseline forecast at the variance floor, tied predictions, tied or constant probabilities, and float32 columns as
in the saved prediction files.
"""

import numpy as np
import pandas as pd
import pytest

from intraday import config, evaluation as ev
from tests import reference_metrics as ref

REG_KEYS = ("n", "mae", "rmse", "r2_oos", "qlike", "spearman", "base_mae", "base_rmse", "base_qlike")
CLF_KEYS = ("n", "pos_rate", "pr_auc", "roc_auc", "recall_at_flag", "precision_at_flag", "ece", "brier")


def regression_frame(seed: int, dtype: str, ties: bool) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(200, 3000))
    rv = np.exp(rng.normal(-7.5, 1.2, n))
    rv[rng.random(n) < 0.08] = 0.0                               # no price move in the window, as for TGP and USX
    y = np.log(rv + config.EPS)
    base = y + rng.normal(0, 0.9, n)
    base[rng.random(n) < 0.05] = np.log(config.EPS)              # the preceding window had no price move either
    pred = y + rng.normal(0, 0.5, n)
    if ties:
        pred = np.round(pred, 1)
    return pd.DataFrame({"y": y, "pred": pred, "base": base, "rv": rv}).astype(dtype)


def classification_frame(seed: int, kind: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(200, 3000))
    y = (rng.random(n) < rng.uniform(0.03, 0.4)).astype(float)
    y[:2] = [0.0, 1.0]                                           # both classes are always present
    p = np.clip(0.15 + 0.5 * y * rng.random(n) + rng.normal(0, 0.1, n), 0.001, 0.999)
    if kind == "ties":
        p = np.round(p, 2)
    elif kind == "constant":
        p[:] = 0.3
    return pd.DataFrame({"y": y, "pred": p})


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("ties", [False, True])
def test_regression_metrics_agree_with_the_reference(seed, dtype, ties):
    d = regression_frame(seed, dtype, ties)
    got, want = ev.regression_metrics(d), ref.regression(d["y"], d["pred"], d["base"], d["rv"])
    tol = 1e-9 if dtype == "float64" else 5e-6                    # float32 columns are summed in single precision
    for k in REG_KEYS:
        assert got[k] == pytest.approx(want[k], rel=tol, abs=tol), k


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("kind", ["plain", "ties", "constant"])
def test_classification_metrics_agree_with_the_reference(seed, kind):
    d = classification_frame(seed, kind)
    got, want = ev.classification_metrics(d), ref.classification(d["y"], d["pred"])
    for k in CLF_KEYS:
        assert got[k] == pytest.approx(want[k], rel=1e-9, abs=1e-12), k


def test_a_score_that_is_not_a_probability_has_no_calibration_in_either_implementation():
    d = classification_frame(3, "plain")
    d["pred"] = np.log(d["pred"])                                # a ranking score, like the baseline's past volatility
    got, want = ev.classification_metrics(d, probability=False), ref.classification(d["y"], d["pred"], probability=False)
    assert np.isnan(got["ece"]) and np.isnan(got["brier"]) and "ece" not in want
    for k in ("pr_auc", "roc_auc", "recall_at_flag", "precision_at_flag"):
        assert got[k] == pytest.approx(want[k], rel=1e-9), k


def test_the_qlike_examples_quoted_in_the_report():
    """Report Section 6: half the realized variance costs 0.31, twice the realized variance costs 0.19."""
    rv = np.full(50, 0.01)
    half = np.log(rv / np.sqrt(2.0) + config.EPS)                # forecast variance = realized variance / 2
    twice = np.log(rv * np.sqrt(2.0) + config.EPS)               # forecast variance = realized variance * 2
    for f in (ev.qlike, ref.qlike):
        assert f(rv, half) == pytest.approx(2.0 - np.log(2.0) - 1.0, abs=1e-5)       # 0.307
        assert f(rv, twice) == pytest.approx(0.5 + np.log(2.0) - 1.0, abs=1e-5)      # 0.193


def test_average_ranks_share_the_mean_rank_among_ties():
    assert ref.average_ranks([10.0, 20.0, 20.0, 5.0]).tolist() == [2.0, 3.5, 3.5, 1.0]


def test_reference_average_precision_on_a_case_worked_by_hand():
    # scores in descending order give labels 1, 0, 1, 1, 0: precision at each positive is 1/1, 2/3, 3/4, recall steps are 1/3
    y = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    want = (1.0 + 2.0 / 3.0 + 3.0 / 4.0) / 3.0
    assert ref.average_precision(y, s) == pytest.approx(want)
    assert ev.classification_metrics(pd.DataFrame({"y": y, "pred": s}))["pr_auc"] == pytest.approx(want)
