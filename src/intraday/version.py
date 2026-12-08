"""Content hashes that identify the data pipeline, the fitting code and the inputs.

A cache or a saved run is valid only for what produced it, so file names and metadata carry these hashes and a changed source
file, input file or library makes old results recompute instead of being mixed with new ones (review R12, R18, R29).

Every hash is computed once per process and then pinned: a long job labels all of its results with the identity it started with,
even if a source file is edited while it runs. ``clear_cache()`` forgets the pins (tests, or a deliberate fresh start).
"""

from __future__ import annotations

import hashlib
from importlib import metadata
from pathlib import Path

PKG = Path(__file__).resolve().parent

ROOT = PKG.parents[1]
DATA_FILES = ("config.py", "io.py", "targets.py", "features.py", "cross_asset.py", "dataset.py")
FIT_FILES = ("models.py", "pipelines.py", "prep.py", "validation.py", "version.py")
RUNNER_FILES = ("scripts/run_experiments.py",)        # what a run does is decided here too (review R18)
SWEEP_FILES = ("scripts/run_sweeps.py",)
LIBRARIES = ("pandas", "numpy", "scikit-learn", "xgboost", "pyarrow", "scipy")

_PINNED: dict = {}


def clear_cache() -> None:
    _PINNED.clear()


def _pin(key, compute):
    if key not in _PINNED:
        _PINNED[key] = compute()
    return _PINNED[key]


def _file_digest(p: Path) -> str:
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def raw_fingerprint(raw_dir: Path | None = None) -> str:
    """Content hash of every raw CSV (name and bytes), so a replaced export with the same name and size is detected (review R29)."""
    d = Path(raw_dir) if raw_dir is not None else ROOT / "data" / "raw"

    def compute():
        items = sorted((p.name, _file_digest(p)) for p in d.glob("*.csv")) if d.exists() else []
        return hashlib.sha1(repr(items).encode()).hexdigest()[:8]

    return _pin(("raw", str(d)), compute)


def library_versions() -> str:
    """Versions of the libraries whose numerics decide the results."""
    def compute():
        out = []
        for name in LIBRARIES:
            try:
                out.append(f"{name}={metadata.version(name)}")
            except metadata.PackageNotFoundError:
                out.append(f"{name}=missing")
        return ";".join(out)

    return _pin(("libs",), compute)


def _hash(files, extra: str = "", base: Path | None = None) -> str:
    h = hashlib.sha1(extra.encode())
    for f in files:
        p = (base or PKG) / f
        h.update(f.encode())
        h.update(p.read_bytes() if p.exists() else b"missing")
    return h.hexdigest()[:10]


def data_version() -> str:
    """Hash of the code that turns raw files into the modelling data set, and of the raw files themselves."""
    return _pin(("data", str(PKG)), lambda: _hash(DATA_FILES, extra=raw_fingerprint() + library_versions()))


def run_version() -> str:
    """Hash of the data pipeline, the fitting code, the fold design, the runner and the library versions; stored with every saved run."""
    return _pin(("run", str(PKG)), lambda: _hash(FIT_FILES, extra=data_version() + _hash(RUNNER_FILES, base=ROOT) + library_versions()))


def sweep_version() -> str:
    """Identity of a sweep: everything a run depends on plus the sweep script itself."""
    return _pin(("sweep", str(PKG)), lambda: _hash((), extra=run_version() + _hash(SWEEP_FILES, base=ROOT)))
