"""How much of each market-volatility regime is the first half hour of the day? (report section 7, caution 3; F65)

Writes reports/results/tables/regime_open_overlap.csv: for every horizon and validation fold, the number of validation rows in each
regime, how many of them are in the first 30 minutes after the open, and the share. Development data only (stage "dev"); regime cut
points come from the fold's eligible training rows, as in make_tables.py. Diagnostics only: no model is fitted.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from intraday import config, dataset, evaluation as ev, validation

OUT = Path(__file__).resolve().parents[1] / "reports" / "results" / "tables" / "regime_open_overlap.csv"


def main() -> None:
    long = dataset.stack(dataset.attach_cross(dataset.load_own()))
    folds = {f.name: f for f in validation.make_folds(config.DATA_YEAR)}
    first30 = (long["mso"].to_numpy() < 30)
    rows = []
    for h in config.HORIZONS:
        valid = dataset.valid_rows(long, h).to_numpy()
        for name, f in folds.items():
            train, val = validation.split_masks(long.index, f, config.GAP_MINUTES)
            regime = ev.market_regime(long, train & valid)
            reg = regime.reindex(long.index.get_level_values(0)).to_numpy()
            keep = np.asarray(val, dtype=bool) & valid & np.isfinite(reg)
            for r in (0, 1, 2):
                m = keep & (reg == r)
                rows.append({"H": h, "fold": name, "regime": r, "n": int(m.sum()), "n_first30": int((m & first30).sum())})
    df = pd.DataFrame(rows)
    df["share_of_regime_in_first30"] = df["n_first30"] / df["n"]
    tot = df.groupby(["H", "fold"])["n_first30"].transform("sum")
    df["share_of_first30_rows_in_regime"] = df["n_first30"] / tot
    df.to_csv(OUT, index=False)
    print(df.round(3).to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
