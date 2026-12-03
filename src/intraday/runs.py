"""Storage for experiment runs. One run = one (experiment, task, model, pipeline, feature set, horizon, fold).

Each run writes ``predictions/<name>.parquet`` (the validation-row predictions) and ``<name>.json``
(settings, fit information, seconds) under ``reports/results/``. Reruns skip runs that already exist, so a
long job can be stopped and resumed. Metrics and figures are always computed from these files
(scripts/make_tables.py), so there is one source of truth.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from . import config, version

RESULTS_DIR = config.ROOT / "reports" / "results"
PRED_DIR = RESULTS_DIR / "predictions"


@dataclass(frozen=True)
class RunSpec:
    exp: str            # e1 (models x pipelines), e2 (ablation), e5 (classification), loao
    task: str           # reg or clf
    model: str          # baseline, ridge, lasso, xgb, logit
    pipeline: str       # per_asset, pooled, pooled_ids, loao, or none (baseline)
    feature_set: str    # T, TQ, ALL
    horizon: int
    fold: str           # fold1 .. fold4

    @property
    def name(self) -> str:
        return f"{self.exp}__{self.task}__{self.model}__{self.pipeline}__{self.feature_set}__H{self.horizon}__{self.fold}"


def _paths(spec: RunSpec, root: Path = RESULTS_DIR) -> tuple[Path, Path]:
    return root / "predictions" / f"{spec.name}.parquet", root / f"{spec.name}.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _payload_ok(p: Path, meta: dict) -> bool:
    """The prediction file is the one the metadata describes: it has the recorded checksum (a truncated, damaged or substituted file with the
    same row count fails this) and opens with the recorded number of rows (review R18, R29)."""
    try:
        return _sha256(p) == meta.get("payload_sha256") and pq.ParquetFile(p).metadata.num_rows == meta.get("n_rows")
    except Exception:
        return False


def _meta_ok(spec: RunSpec, meta: dict) -> bool:
    return meta.get("spec") == asdict(spec)               # the metadata file belongs to this run, not to another one copied over it


def exists(spec: RunSpec, root: Path = RESULTS_DIR, run_version: str | None = None) -> bool:
    """True if the run's files exist, were made by the current code and inputs (hash in the metadata), belong together and are intact."""
    p, m = _paths(spec, root)
    if not (p.exists() and m.exists()):
        return False
    try:
        meta = json.loads(m.read_text())
    except ValueError:
        return False
    want = run_version if run_version is not None else version.run_version()
    return meta.get("version") == want and _meta_ok(spec, meta) and _payload_ok(p, meta)


def save(spec: RunSpec, preds: pd.DataFrame, infos, seconds: float, root: Path = RESULTS_DIR, run_version: str | None = None) -> None:
    p, m = _paths(spec, root)
    p.parent.mkdir(parents=True, exist_ok=True)
    out = preds.copy()
    for c in ("pred", "base", "y", "rv", "mso", "gap", "nret"):
        if c in out:
            out[c] = out[c].astype("float32")
    out["asset"] = out["asset"].astype("category")
    tmp_p = p.with_suffix(".parquet.tmp")                 # write beside the target, then replace: never a half-written file
    out.to_parquet(tmp_p)
    tmp_p.replace(p)
    ver = run_version if run_version is not None else version.run_version()
    # the metadata comes last and records the payload's checksum, so metadata and payload are one unit: a crash between the two
    # replacements leaves a mismatch that exists() and load_specs() reject (review R29)
    tmp = m.with_suffix(".tmp")
    tmp.write_text(json.dumps({"spec": asdict(spec), "version": ver, "payload_sha256": _sha256(p), "seconds": round(float(seconds), 1),
                               "n_rows": int(len(preds)), "fits": infos}, default=float))
    tmp.replace(m)


def load_preds(spec: RunSpec, root: Path = RESULTS_DIR) -> pd.DataFrame:
    return pd.read_parquet(_paths(spec, root)[0])


def load_specs(root: Path = RESULTS_DIR, current_only: bool = True) -> list[tuple[RunSpec, dict]]:
    """Saved runs as (spec, meta) pairs; by default only runs made by the current code."""
    out = []
    want = version.run_version()
    for m in sorted(Path(root).glob("*.json")):
        meta = json.loads(m.read_text())
        spec = RunSpec(**meta["spec"])
        if current_only and (meta.get("version") != want or not _meta_ok(spec, meta) or not _payload_ok(_paths(spec, root)[0], meta)):
            continue
        out.append((RunSpec(**meta["spec"]), meta))
    return out
