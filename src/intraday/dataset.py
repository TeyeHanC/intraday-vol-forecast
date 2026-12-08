"""Assemble the modelling data set: own predictors + cross-asset predictors + targets, per asset.

    build_own_from_grid(grid)   own predictors and targets from one asset's RTH grid
    load_own(assets)            the same for every asset, cached under data/processed/
    attach_cross(own, exclude)  add the cross-asset predictors (recomputed when a pool is changed)
    stack(frames)               one long frame with an ``asset`` column
    ablation_columns(frame, s)  predictor columns for the feature sets of experiment E2

Row timing: a row at ``t`` holds predictors from bars ``<= t`` and targets from bars ``t+1 .. t+H``.
"""

from __future__ import annotations

from pathlib import Path
from io import BytesIO
import hashlib
import json
import os
import tempfile

import numpy as np
import pandas as pd

from . import config, cross_asset, features, io, targets, version

TARGET_COLS = [c for h in config.HORIZONS for c in (f"rv_{h}", f"y_{h}", f"gap_{h}", f"nret_{h}")]

# Feature sets for the ablation experiment E2 (docs/FEATURE_MATRIX.md section B). "ALL" = trade + quote + cross-asset.
ABLATION_SETS = {
    "T": ("price_vol", "activity", "calendar"),
    "TQ": ("price_vol", "activity", "calendar", "quote"),
    "ALL": ("price_vol", "activity", "calendar", "quote", "cross"),
}


def build_own_from_grid(grid: pd.DataFrame, horizons=config.HORIZONS, window: str = "base") -> pd.DataFrame:
    """Own-asset predictors (float32) and targets for one asset. ``window`` names a features.WINDOW_CONFIGS entry."""
    feats = features.build_asset_features(grid, win=features.WINDOW_CONFIGS[window])
    tg = targets.build_targets(grid, horizons=horizons).drop(columns=["ret_1"])   # ret_1 is already a predictor
    return pd.concat([feats, tg.astype("float64")], axis=1)


def load_own(
    assets=config.ASSETS, raw_dir: Path | None = None, cache: bool = True, stage: str = "dev", window: str = "base"
) -> dict[str, pd.DataFrame]:
    """Own predictors and targets for each asset, cached as parquet.

    ``stage='dev'`` reads only bars before ``config.DEVELOPMENT_END`` (the final test month is never loaded);
    ``stage='final'`` reads up to the end of July (``config.FINAL_END``) and is for scripts/run_final.py only. The cache folder carries the stage and
    the hash of the data-pipeline code, so a changed implementation never reuses an old file."""
    if stage not in ("dev", "final"):
        raise ValueError("stage must be 'dev' or 'final'")
    end_before = config.DEVELOPMENT_END if stage == "dev" else config.FINAL_END
    folder = config.PROCESSED_DIR / f"{stage}_{window}_{version.data_version()}"
    out = {}
    for a in assets:
        path = folder / f"own_{a}.parquet"
        if cache and path.exists() and raw_dir is None:
            try:
                meta = json.loads(path.with_suffix(".json").read_text())
                payload = path.read_bytes()
                if not isinstance(meta, dict) or hashlib.sha256(payload).hexdigest() != meta.get("sha256"):
                    raise ValueError("cache checksum mismatch")
                out[a] = pd.read_parquet(BytesIO(payload))
                continue
            except (OSError, ValueError, KeyError):
                pass  # An incomplete or damaged cache is rebuilt from the raw data.
        grid, _ = io.load_asset(a, raw_dir, end_before=end_before)
        f = build_own_from_grid(grid, window=window)
        if cache and raw_dir is None:
            folder.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(dir=folder, suffix=".parquet")
            os.close(fd)
            tmp = Path(temporary)
            meta_tmp = tmp.with_suffix(".json")
            try:
                f.to_parquet(tmp)
                digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
                tmp.replace(path)
                # A reader between replacements rejects the mismatched checksum.
                meta_tmp.write_text(json.dumps({"sha256": digest}))
                meta_tmp.replace(path.with_suffix(".json"))
            finally:
                tmp.unlink(missing_ok=True)
                meta_tmp.unlink(missing_ok=True)
        out[a] = f
    return out


def attach_cross(own: dict[str, pd.DataFrame], exclude=frozenset()) -> dict[str, pd.DataFrame]:
    """Full frames: own predictors + cross-asset predictors + targets."""
    cross = cross_asset.cross_asset_features(own, exclude=exclude)
    return {a: pd.concat([own[a].drop(columns=list(cross[a].columns), errors="ignore"), cross[a]], axis=1) for a in own}


def stack(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One long frame (index = time, may repeat across assets) with an ``asset`` category column."""
    parts = []
    for a, f in frames.items():
        g = f.copy()
        g["asset"] = a
        parts.append(g)
    out = pd.concat(parts, axis=0)
    out["asset"] = pd.Categorical(out["asset"], categories=list(frames))
    return out


def predictor_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in TARGET_COLS and c != "asset"]


def ablation_columns(frame: pd.DataFrame, feature_set: str = "ALL") -> list[str]:
    """Predictor columns of a feature set. Names starting with ``W_`` (window experiment E6) use all predictors of the
    data set that was built with that window configuration."""
    if feature_set.startswith("W_"):
        feature_set = "ALL"
    groups = features.feature_groups(predictor_columns(frame))
    cols: list[str] = []
    for g in ABLATION_SETS[feature_set]:
        cols += groups[g]
    return cols


def valid_rows(frame: pd.DataFrame, horizon: int) -> pd.Series:
    """Rows that can be scored for horizon H: the target is finite and the baseline (past RV over the
    last H minutes) is finite. Using one mask for every model keeps comparisons on the same rows."""
    return np.isfinite(frame[f"y_{horizon}"]) & np.isfinite(frame[f"lrv_{horizon}"])
