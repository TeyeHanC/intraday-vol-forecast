"""Content hashes that identify the data pipeline and the fitting code.

A cache or a saved run is valid only for the code that produced it, so file names and metadata carry these
hashes and a changed source file makes old results recompute instead of being mixed with new ones (review R12).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

PKG = Path(__file__).resolve().parent

ROOT = PKG.parents[1]
DATA_FILES = ("config.py", "io.py", "targets.py", "features.py", "cross_asset.py", "dataset.py")
FIT_FILES = ("models.py", "pipelines.py", "prep.py", "validation.py", "version.py")
RUNNER_FILES = ("scripts/run_experiments.py",)        # what a run does is decided here too (review R18)


def raw_fingerprint(raw_dir: Path | None = None) -> str:
    """Names and sizes of the raw CSV files. A replaced or truncated export changes it, so caches and runs made from
    other input are not reused (review R18). Reading sizes is cheap; hashing 200 MB on every call is not needed."""
    d = Path(raw_dir) if raw_dir is not None else ROOT / "data" / "raw"
    items = sorted((p.name, p.stat().st_size) for p in d.glob("*.csv")) if d.exists() else []
    return hashlib.sha1(repr(items).encode()).hexdigest()[:8]


def _hash(files, extra: str = "", base: Path | None = None) -> str:
    h = hashlib.sha1(extra.encode())
    for f in files:
        p = (base or PKG) / f
        h.update(f.encode())
        h.update(p.read_bytes() if p.exists() else b"missing")
    return h.hexdigest()[:10]


def data_version() -> str:
    """Hash of the code that turns raw files into the modelling data set, and of the raw files themselves."""
    return _hash(DATA_FILES, extra=raw_fingerprint())


def run_version() -> str:
    """Hash of the data pipeline plus the fitting code, the fold design and the runner; stored with every saved run."""
    runner = _hash(RUNNER_FILES, base=ROOT)
    return _hash(FIT_FILES, extra=data_version() + runner)
