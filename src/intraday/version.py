"""Content hashes that identify the data pipeline and the fitting code.

A cache or a saved run is valid only for the code that produced it, so file names and metadata carry these
hashes and a changed source file makes old results recompute instead of being mixed with new ones (review R12).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

PKG = Path(__file__).resolve().parent

DATA_FILES = ("config.py", "io.py", "targets.py", "features.py", "cross_asset.py", "dataset.py")
FIT_FILES = ("models.py", "pipelines.py", "prep.py")


def _hash(files, extra: str = "") -> str:
    h = hashlib.sha1(extra.encode())
    for f in files:
        p = PKG / f
        h.update(f.encode())
        h.update(p.read_bytes() if p.exists() else b"missing")
    return h.hexdigest()[:10]


def data_version() -> str:
    """Hash of the code that turns raw files into the modelling data set."""
    return _hash(DATA_FILES)


def run_version() -> str:
    """Hash of the data pipeline plus the code that fits models; stored with every saved run."""
    return _hash(FIT_FILES, extra=data_version())
