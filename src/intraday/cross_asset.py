"""Cross-asset predictors (group P5): the contemporaneous average return and average realized
volatility of the OTHER assets, never including the target asset itself.

For asset ``a`` at minute ``t``:
    xret_1, xret_5   mean over the other assets of their 1- and 5-minute log return
    xlrv_5/15/30     log of the mean over the other assets of their past realized volatility
Only assets that have a bar at ``t`` are averaged, so assets with different coverage (COIN starts in
April, files end on different days) are handled. The values at ``t`` use bars at ``t`` and earlier only.

``exclude`` removes assets from the pool entirely. The leave-one-asset-out experiment uses it so that
the held-out asset leaks into nobody's features: training assets are averaged over the pool without it,
and the held-out asset itself is described by the pool (all the others).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

SOURCES = {
    "xret_1": ("ret_1", False),
    "xret_5": ("ret_5", False),
    "xlrv_5": ("lrv_5", True),
    "xlrv_15": ("lrv_15", True),
    "xlrv_30": ("lrv_30", True),
}


def _panel(own: dict[str, pd.DataFrame], col: str, to_rv: bool, eps: float) -> pd.DataFrame:
    series = {}
    for a, f in own.items():
        s = f[col].astype("float64")
        series[a] = np.exp(s) - eps if to_rv else s
    return pd.concat(series, axis=1, sort=True)


def cross_asset_features(
    own: dict[str, pd.DataFrame],
    exclude: frozenset[str] | set[str] = frozenset(),
    eps: float = config.EPS,
) -> dict[str, pd.DataFrame]:
    """Cross-asset predictors for every asset in ``own`` (asset -> own-feature frame with the
    columns listed in SOURCES). Returns asset -> frame indexed like that asset's own frame."""
    assets = list(own)
    in_pool = np.array([a not in exclude for a in assets])
    out = {a: {} for a in assets}
    for name, (col, to_rv) in SOURCES.items():
        panel = _panel(own, col, to_rv, eps)
        x = panel.to_numpy()                                    # (time, asset)
        present = ~np.isnan(x)
        pool_present = present & in_pool
        total = np.where(pool_present, x, 0.0).sum(axis=1, keepdims=True)
        count = pool_present.sum(axis=1, keepdims=True)
        for j, a in enumerate(assets):
            own_x = np.where(pool_present[:, [j]], x[:, [j]], 0.0)
            own_n = pool_present[:, [j]].astype(int)
            n_other = (count - own_n)[:, 0]
            with np.errstate(invalid="ignore", divide="ignore"):
                mean_other = np.where(n_other > 0, (total - own_x)[:, 0] / n_other, np.nan)
            vals = np.log(mean_other + eps) if to_rv else mean_other
            out[a][name] = pd.Series(vals, index=panel.index).reindex(own[a].index)
    return {a: pd.DataFrame(cols).astype("float32") for a, cols in out.items()}
