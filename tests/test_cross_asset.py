import numpy as np
import pandas as pd

from intraday import config, cross_asset, features
from tests.test_features import make_grid


def _own(values: dict[str, list[float]], start="2021-03-01 09:30", rv=0.01):
    """own-feature frames with controllable ret_1; other columns constant."""
    out = {}
    for a, v in values.items():
        idx = pd.date_range(start, periods=len(v), freq="1min", tz=config.TIMEZONE)
        out[a] = pd.DataFrame(
            {"ret_1": v, "ret_5": v, "lrv_5": np.log(rv + config.EPS), "lrv_15": np.log(rv + config.EPS), "lrv_30": np.log(rv + config.EPS)},
            index=idx,
        )
    return out


def test_mean_of_the_others_excludes_self():
    own = _own({"A": [1.0, 1.0], "B": [3.0, 3.0], "C": [5.0, 5.0]})
    x = cross_asset.cross_asset_features(own)
    assert np.allclose(x["A"]["xret_1"], (3 + 5) / 2)
    assert np.allclose(x["B"]["xret_1"], (1 + 5) / 2)
    assert np.allclose(x["C"]["xret_1"], (1 + 3) / 2)


def test_own_value_never_enters_own_features():
    own = _own({"A": [1.0, 2.0], "B": [3.0, 4.0], "C": [5.0, 6.0]})
    base = cross_asset.cross_asset_features(own)
    own2 = {k: v.copy() for k, v in own.items()}
    own2["A"]["ret_1"] = [100.0, -100.0]
    own2["A"]["lrv_5"] = 0.0
    changed = cross_asset.cross_asset_features(own2)
    pd.testing.assert_frame_equal(base["A"], changed["A"])                 # A unaffected by itself
    assert not np.allclose(base["B"]["xret_1"], changed["B"]["xret_1"])    # others see A


def test_only_assets_present_at_that_minute_are_averaged():
    a = _own({"A": [1.0, 1.0, 1.0]}, start="2021-03-01 09:30")["A"]
    b = _own({"B": [3.0, 3.0]}, start="2021-03-01 09:31")["B"]            # B has no bar at 09:30
    c = _own({"C": [5.0, 5.0, 5.0]}, start="2021-03-01 09:30")["C"]
    x = cross_asset.cross_asset_features({"A": a, "B": b, "C": c})
    assert np.isclose(x["A"]["xret_1"].iloc[0], 5.0)                        # only C is present for A
    assert np.isclose(x["A"]["xret_1"].iloc[1], 4.0)                        # B and C
    assert len(x["B"]) == 2 and x["B"].index.equals(b.index)


def test_no_other_asset_gives_nan():
    x = cross_asset.cross_asset_features(_own({"A": [1.0, 2.0]}))
    assert x["A"]["xret_1"].isna().all()


def test_rv_is_averaged_on_the_variance_free_scale_then_logged():
    own = {"A": _own({"A": [0.0]}, rv=0.01)["A"], "B": _own({"B": [0.0]}, rv=0.03)["B"]}
    x = cross_asset.cross_asset_features(own)
    assert np.isclose(x["A"]["xlrv_5"].iloc[0], np.log(0.03 + config.EPS), atol=1e-5)
    assert np.isclose(x["B"]["xlrv_5"].iloc[0], np.log(0.01 + config.EPS), atol=1e-5)


def test_excluded_asset_is_removed_from_everyone_elses_features():
    own = _own({"A": [1.0], "B": [3.0], "C": [5.0], "H": [100.0]})
    x = cross_asset.cross_asset_features(own, exclude={"H"})
    assert np.isclose(x["A"]["xret_1"].iloc[0], (3 + 5) / 2)                # H is not in anyone's pool
    assert np.isclose(x["H"]["xret_1"].iloc[0], (1 + 3 + 5) / 3)            # H itself sees the whole pool


def test_cross_features_use_only_same_minute_or_earlier_data():
    grids = {a: make_grid(4, seed=i) for i, a in enumerate("ABC")}
    own = {a: features.price_vol(g) for a, g in grids.items()}
    base = cross_asset.cross_asset_features(own)
    k = 2 * features.N_BARS + 50
    own2 = {a: f.copy() for a, f in own.items()}
    for a in own2:
        own2[a].iloc[k + 1 :] = own2[a].iloc[k + 1 :] * 1.5
    after = cross_asset.cross_asset_features(own2)
    for a in own:
        np.testing.assert_allclose(base[a].iloc[: k + 1].to_numpy(), after[a].iloc[: k + 1].to_numpy(), equal_nan=True, rtol=1e-5)
