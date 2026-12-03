import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_tables as mt  # noqa: E402
from intraday import config, runs  # noqa: E402


def _preds(keys, seed):
    idx = pd.DatetimeIndex([k[0] for k in keys], tz=config.TIMEZONE)
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"asset": [k[1] for k in keys], "pred": rng.normal(size=len(keys)), "base": 0.0, "mso": 0.0, "y": 0.0, "rv": 0.01}, index=idx)


def test_common_rows_keeps_only_rows_every_run_predicted():
    t = pd.date_range("2021-03-01 09:30", periods=4, freq="1min")
    full = _preds([(x, "A") for x in t] + [(x, "B") for x in t], 0)
    no_b = _preds([(x, "A") for x in t], 1)
    a, b = mt.common([full, no_b])
    assert len(a) == len(b) == 4 and set(a["asset"]) == {"A"}


def test_group_common_pools_folds_after_cutting_each_fold_to_common_rows():
    S = runs.RunSpec
    t = pd.date_range("2021-03-01 09:30", periods=3, freq="1min")
    runs_ = {
        S("e1", "reg", "ridge", "pooled", "ALL", 15, "fold1"): _preds([(x, a) for x in t for a in "AB"], 0),
        S("e1", "reg", "ridge", "per_asset", "ALL", 15, "fold1"): _preds([(x, "A") for x in t], 1),
        S("e1", "reg", "ridge", "pooled", "ALL", 15, "fold2"): _preds([(x, a) for x in t for a in "AB"], 2),
        S("e1", "reg", "ridge", "per_asset", "ALL", 15, "fold2"): _preds([(x, a) for x in t for a in "AB"], 3),
    }
    g = mt.group_common(runs_, lambda s: s.exp == "e1")
    items = {spec.pipeline: f for spec, f in g[(15,)]}
    assert len(items["pooled"]) == 3 + 6 and len(items["per_asset"]) == 3 + 6    # fold1 cut to asset A, fold2 whole
    assert set(items["pooled"]["fold"]) == {"fold1", "fold2"}


def test_markdown_table_has_header_and_rows():
    out = mt.md(pd.DataFrame({"a": [1, 2], "b": [0.12345, 2.0]}))
    assert out.splitlines()[0] == "| a | b |" and "0.123" in out
