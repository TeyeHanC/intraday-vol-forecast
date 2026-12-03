"""Walk-forward validation with a gap, plus leave-one-asset-out.

Rows are never split at random. Training windows are expanding and always end at
least ``gap_minutes`` before the validation window starts, so no training target
window overlaps validation time (project description, Section 6).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd

from . import config


@dataclass(frozen=True)
class Fold:
    name: str
    train_start: pd.Timestamp      # inclusive
    train_end: pd.Timestamp        # exclusive, before the gap is applied
    val_start: pd.Timestamp        # inclusive
    val_end: pd.Timestamp          # exclusive

    def describe(self) -> str:
        return (
            f"{self.name}: train [{self.train_start:%Y-%m-%d}, {self.train_end:%Y-%m-%d}) "
            f"-> val [{self.val_start:%Y-%m-%d}, {self.val_end:%Y-%m-%d})"
        )


def _month_start(year: int, month: int) -> pd.Timestamp:
    if month == 13:
        year, month = year + 1, 1
    return pd.Timestamp(year=year, month=month, day=1, tz=config.TIMEZONE)


def _fold_from_spec(name: str, year: int, spec: dict) -> Fold:
    m0, m1 = spec["train_months"]
    v = spec["val_month"]
    return Fold(
        name=name,
        train_start=_month_start(year, m0),
        train_end=_month_start(year, m1 + 1),
        val_start=_month_start(year, v),
        val_end=_month_start(year, v + 1),
    )


def make_folds(year: int) -> list[Fold]:
    """The four validation folds of Table 1 (Jan-Feb -> Mar, ..., Jan-May -> Jun)."""
    return [_fold_from_spec(f"fold{i + 1}", year, s) for i, s in enumerate(config.FOLDS)]


def final_fold(year: int) -> Fold:
    """Final test: Jan-Jun -> Jul. Do not use until every modelling choice is frozen."""
    return _fold_from_spec("final_test", year, config.FINAL_TEST)


def split_masks(
    times: pd.DatetimeIndex,
    fold: Fold,
    gap_minutes: int = config.GAP_MINUTES,
) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks (train, validation) over ``times``.

    A training row at time t is kept only if t < val_start - gap, so the target
    window of every training row ends before validation begins.
    """
    gap = pd.Timedelta(minutes=gap_minutes)
    t = pd.DatetimeIndex(times)
    train = (t >= fold.train_start) & (t < fold.train_end) & (t < fold.val_start - gap)
    val = (t >= fold.val_start) & (t < fold.val_end)
    return np.asarray(train), np.asarray(val)


def leave_one_asset_out(assets: list[str]) -> Iterator[tuple[list[str], str]]:
    """Yield (training assets, held-out asset) for the cross-asset generalization test."""
    for held_out in assets:
        yield [a for a in assets if a != held_out], held_out
