import numpy as np
import pandas as pd

from intraday import config, dataset, features
from tests.helpers import write_raw_csv
from tests.test_features import make_grid

N = features.N_BARS


def _raw_for(tmp_path, asset, seed, n_days=6):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2021-03-01", periods=n_days)
    stamps = [t for d in days for t in pd.date_range(f"{d:%Y-%m-%d} 09:30", periods=N, freq="1min")]
    price = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, len(stamps))))
    rows = [(f"{t.month}/{t.day}/{t:%y} {t.hour}:{t.minute:02d}", float(p)) for t, p in zip(stamps, price)]
    return write_raw_csv(tmp_path / f"{asset}.csv", asset, rows, rows, rows)


def test_end_to_end_from_raw_csv(tmp_path):
    for i, a in enumerate(["AAA", "BBB", "CCC"]):
        _raw_for(tmp_path, a, i)
    own = dataset.load_own(["AAA", "BBB", "CCC"], raw_dir=tmp_path, cache=False)
    full = dataset.attach_cross(own)
    f = full["AAA"]
    assert len(f) == 6 * N
    for c in dataset.TARGET_COLS:
        assert c in f.columns
    groups = features.feature_groups(dataset.predictor_columns(f))
    assert all(groups[g] for g in groups)                     # all five groups present
    assert not (set(dataset.predictor_columns(f)) & set(dataset.TARGET_COLS))


def test_stack_and_valid_rows():
    own = {a: dataset.build_own_from_grid(make_grid(4, seed=i)) for i, a in enumerate(["A", "B"])}
    full = dataset.attach_cross(own)
    long = dataset.stack(full)
    assert set(long["asset"].cat.categories) == {"A", "B"} and len(long) == 2 * 4 * N
    for h in config.HORIZONS:
        m = dataset.valid_rows(long, h)
        assert m.any() and long.loc[m, f"y_{h}"].notna().all() and long.loc[m, f"lrv_{h}"].notna().all()
        # the last H bars of every day have no target
        assert not m.groupby([long["asset"], long.index.normalize()], observed=True).tail(1).any()


def test_ablation_sets_are_nested():
    own = {a: dataset.build_own_from_grid(make_grid(3, seed=i)) for i, a in enumerate("ABC")}
    f = dataset.attach_cross(own)["A"]
    t, tq, tqc = (set(dataset.ablation_columns(f, s)) for s in ("T", "TQ", "ALL"))
    assert t < tq < tqc
    assert not any(c.startswith(("spread", "spr_", "qimb", "x")) for c in t)


def test_predictors_do_not_use_future_bars_end_to_end():
    """Change every bar of every asset after k. Predictors up to k stay the same; targets that look
    only at bars up to k stay the same; targets that reach past k change."""
    k = 2 * N + 150
    grids = {a: make_grid(5, seed=i) for i, a in enumerate("ABC")}
    base = dataset.attach_cross({a: dataset.build_own_from_grid(g) for a, g in grids.items()})
    edited = {}
    rng = np.random.default_rng(9)
    for a, g in grids.items():
        h = g.copy()
        num = [h.columns.get_loc(c) for c in h.select_dtypes("number").columns]
        h.iloc[k + 1 :, num] *= rng.uniform(1.3, 2.5, size=(len(h) - k - 1, len(num)))
        edited[a] = h
    after = dataset.attach_cross({a: dataset.build_own_from_grid(g) for a, g in edited.items()})
    for a in grids:
        pc = dataset.predictor_columns(base[a])
        np.testing.assert_allclose(
            base[a][pc].iloc[: k + 1].to_numpy(dtype=float), after[a][pc].iloc[: k + 1].to_numpy(dtype=float),
            rtol=1e-4, atol=1e-6, equal_nan=True,
        )
        for h in config.HORIZONS:
            ok = slice(0, k - h + 1)                         # windows ending at or before bar k
            np.testing.assert_allclose(base[a][f"y_{h}"].iloc[ok], after[a][f"y_{h}"].iloc[ok], rtol=1e-8, equal_nan=True)
        assert not np.allclose(base[a]["y_5"].iloc[k - 2 : k + 3], after[a]["y_5"].iloc[k - 2 : k + 3], equal_nan=True)

def test_valid_rows_rejects_infinite_targets_and_benchmarks():
    frame = pd.DataFrame({'y_5': [0., np.inf, -np.inf, 0., 0., np.nan],
                          'lrv_5': [0., 0., 0., np.inf, -np.inf, 0.]})
    assert dataset.valid_rows(frame, 5).tolist() == [True, False, False, False, False, False]
