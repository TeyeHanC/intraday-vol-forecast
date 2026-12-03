import json

import numpy as np
import pandas as pd
import pytest

from intraday import config, dataset, io, runs, version
from tests.helpers import write_raw_csv

N = 390


def _day_rows(date, n=N):
    m, d, y = date.month, date.day, date.strftime("%y")
    return [(f"{m}/{d}/{y} {9 + (30 + k) // 60}:{(30 + k) % 60:02d}", 100.0 + 0.01 * k) for k in range(n)]


def _raw(tmp_path, dates):
    rows = [r for d in dates for r in _day_rows(pd.Timestamp(d))]
    return write_raw_csv(tmp_path / "S.csv", "S", rows, rows, rows)


def test_development_stage_never_loads_the_final_month(tmp_path):
    _raw(tmp_path, ["2021-06-29", "2021-06-30", "2021-07-01", "2021-07-02"])
    dev, ddiag = io.load_asset("S", tmp_path, end_before=config.DEVELOPMENT_END)
    full, _ = io.load_asset("S", tmp_path)
    assert dev.index.max() < pd.Timestamp("2021-07-01", tz=config.TIMEZONE)
    assert full.index.max() >= pd.Timestamp("2021-07-02", tz=config.TIMEZONE)
    assert ddiag["last_trade"] < pd.Timestamp("2021-07-01")                  # diagnostics do not leak July either
    assert ddiag["n_trade_rows"] == 2 * N
    own_dev = dataset.load_own(["S"], raw_dir=tmp_path, cache=False, stage="dev")["S"]
    own_final = dataset.load_own(["S"], raw_dir=tmp_path, cache=False, stage="final")["S"]
    assert len(own_dev) == 2 * N and len(own_final) == 4 * N


def test_unknown_stage_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        dataset.load_own(["S"], raw_dir=tmp_path, cache=False, stage="test")


def test_versions_change_with_the_code_they_cover(tmp_path, monkeypatch):
    version.clear_cache()
    base_d, base_r = version.data_version(), version.run_version()
    assert len(base_d) == 10 and base_d != base_r
    fake = tmp_path / "pkg"
    fake.mkdir()
    for f in version.DATA_FILES + version.FIT_FILES:
        (fake / f).write_text("x")
    monkeypatch.setattr(version, "PKG", fake)
    version.clear_cache()
    d1, r1 = version.data_version(), version.run_version()
    (fake / "models.py").write_text("changed")
    version.clear_cache()
    assert version.data_version() == d1 and version.run_version() != r1      # fitting code changes runs, not the data set
    (fake / "features.py").write_text("changed")
    version.clear_cache()
    assert version.data_version() != d1
    version.clear_cache()


def test_a_run_made_by_older_code_is_not_reused(tmp_path):
    spec = runs.RunSpec("e1", "reg", "ridge", "pooled", "ALL", 15, "fold1")
    idx = pd.date_range("2021-03-01 09:30", periods=3, freq="1min", tz=config.TIMEZONE)
    preds = pd.DataFrame({"asset": list("AAA"), "pred": 1.0, "base": 0.0, "mso": 0.0, "y": 0.0, "rv": 0.01}, index=idx)
    runs.save(spec, preds, [], 1.0, tmp_path, run_version="old")
    assert runs.exists(spec, tmp_path, run_version="old")
    assert not runs.exists(spec, tmp_path)                                    # current code has a different hash
    assert runs.load_specs(tmp_path) == []                                    # and stale runs are not loaded for tables
    assert len(runs.load_specs(tmp_path, current_only=False)) == 1


def test_a_run_without_its_metadata_file_does_not_count(tmp_path):
    spec = runs.RunSpec("e1", "reg", "ridge", "pooled", "ALL", 15, "fold1")
    idx = pd.date_range("2021-03-01 09:30", periods=2, freq="1min", tz=config.TIMEZONE)
    preds = pd.DataFrame({"asset": list("AA"), "pred": 1.0, "base": 0.0, "mso": 0.0, "y": 0.0, "rv": 0.01}, index=idx)
    runs.save(spec, preds, [], 1.0, tmp_path, run_version="v")
    (tmp_path / f"{spec.name}.json").unlink()                                 # interrupted after the predictions were written
    assert not runs.exists(spec, tmp_path, run_version="v")


def test_changing_the_raw_input_or_the_fold_design_changes_the_versions(tmp_path, monkeypatch):
    """Review R18: the fold logic, the runner and the raw files are part of a run's identity."""
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "A.csv").write_text("x" * 10)
    version.clear_cache()
    f1 = version.raw_fingerprint(raw)
    (raw / "A.csv").write_text("y" * 10)                                      # a replaced export with the SAME name and the SAME size (review R29)
    version.clear_cache()
    assert version.raw_fingerprint(raw) != f1
    assert "validation.py" in version.FIT_FILES and "scripts/run_experiments.py" in version.RUNNER_FILES
    fake = tmp_path / "pkg"
    fake.mkdir()
    for f in version.DATA_FILES + version.FIT_FILES:
        (fake / f).write_text("x")
    monkeypatch.setattr(version, "PKG", fake)
    version.clear_cache()
    before = version.run_version()
    (fake / "validation.py").write_text("a different fold design")
    version.clear_cache()
    assert version.run_version() != before
    version.clear_cache()


def test_a_damaged_prediction_file_does_not_count_as_a_finished_run(tmp_path):
    spec = runs.RunSpec("e1", "reg", "ridge", "pooled", "ALL", 15, "fold1")
    idx = pd.date_range("2021-03-01 09:30", periods=4, freq="1min", tz=config.TIMEZONE)
    preds = pd.DataFrame({"asset": list("AAAA"), "pred": 1.0, "base": 0.0, "mso": 0.0, "y": 0.0, "rv": 0.01}, index=idx)
    runs.save(spec, preds, [], 1.0, tmp_path, run_version="v")
    payload = tmp_path / "predictions" / f"{spec.name}.parquet"
    assert runs.exists(spec, tmp_path, run_version="v") and len(runs.load_specs(tmp_path, current_only=False)) == 1
    payload.write_bytes(payload.read_bytes()[:50])                              # an interrupted copy: truncated, metadata still there
    assert not runs.exists(spec, tmp_path, run_version="v")
    assert not (tmp_path / "predictions" / f"{spec.name}.parquet.tmp").exists()    # no half-written leftover from the normal path


def test_a_failed_write_leaves_the_previous_payload_untouched(tmp_path, monkeypatch):
    spec = runs.RunSpec("e1", "reg", "ridge", "pooled", "ALL", 15, "fold1")
    idx = pd.date_range("2021-03-01 09:30", periods=4, freq="1min", tz=config.TIMEZONE)
    good = pd.DataFrame({"asset": list("AAAA"), "pred": 1.0, "base": 0.0, "mso": 0.0, "y": 0.0, "rv": 0.01}, index=idx)
    runs.save(spec, good, [], 1.0, tmp_path, run_version="v")
    payload = tmp_path / "predictions" / f"{spec.name}.parquet"
    before = payload.read_bytes()

    def boom(self, *a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, "to_parquet", boom)
    with pytest.raises(OSError):
        runs.save(spec, good.assign(pred=2.0), [], 1.0, tmp_path, run_version="v")
    assert payload.read_bytes() == before and runs.exists(spec, tmp_path, run_version="v")


def test_the_final_stage_stops_at_the_end_of_july(tmp_path):
    """The final stage materialized August bars where files have them; it is bounded at config.FINAL_END."""
    _raw(tmp_path, ["2021-07-29", "2021-07-30", "2021-08-02", "2021-08-03"])
    grid, _ = io.load_asset("S", tmp_path, end_before=config.FINAL_END)
    assert grid.index.max() < pd.Timestamp("2021-08-01", tz=config.TIMEZONE) and grid.index.normalize().nunique() == 2
    own = dataset.load_own(["S"], raw_dir=tmp_path, cache=False, stage="final")["S"]
    assert len(own) == 2 * N and own.index.max() < pd.Timestamp("2021-08-01", tz=config.TIMEZONE)


def test_the_identity_is_pinned_for_the_life_of_a_process(tmp_path, monkeypatch):
    """Review R29: a long job must label every result with the identity it started with, even if a source file is edited meanwhile."""
    fake = tmp_path / "pkg"
    fake.mkdir()
    for f in version.DATA_FILES + version.FIT_FILES:
        (fake / f).write_text("x")
    monkeypatch.setattr(version, "PKG", fake)
    version.clear_cache()
    start = version.run_version()
    (fake / "models.py").write_text("edited while the job is running")
    assert version.run_version() == start                                       # pinned
    version.clear_cache()
    assert version.run_version() != start                                       # a fresh process would see the edit
    version.clear_cache()


def test_the_sweep_identity_includes_the_sweep_script_and_the_libraries():
    version.clear_cache()
    assert "scripts/run_sweeps.py" in version.SWEEP_FILES and "xgboost" in version.LIBRARIES and "xgboost=" in version.library_versions()
    assert version.sweep_version() != version.run_version()


def _saved(tmp_path, spec, preds, ver="v"):
    runs.save(spec, preds, [], 1.0, tmp_path, run_version=ver)


def test_a_substituted_payload_with_the_same_row_count_is_rejected(tmp_path):
    """Review R29: a different parquet with the same number of rows used to pass the footer check and be loaded with the old fit metadata."""
    spec = runs.RunSpec("e1", "reg", "ridge", "pooled", "ALL", 15, "fold1")
    idx = pd.date_range("2021-03-01 09:30", periods=4, freq="1min", tz=config.TIMEZONE)
    a = pd.DataFrame({"asset": list("AAAA"), "pred": 1.0, "base": 0.0, "mso": 0.0, "y": 0.0, "rv": 0.01}, index=idx)
    other = tmp_path / "other"
    _saved(tmp_path, spec, a)
    _saved(other, spec, a.assign(pred=99.0))                                     # same shape, different content
    payload = tmp_path / "predictions" / f"{spec.name}.parquet"
    payload.write_bytes((other / "predictions" / f"{spec.name}.parquet").read_bytes())
    assert not runs.exists(spec, tmp_path, run_version="v") and runs.load_specs(tmp_path, current_only=True) == []


def test_metadata_copied_from_another_run_is_rejected(tmp_path):
    s1 = runs.RunSpec("e1", "reg", "ridge", "pooled", "ALL", 15, "fold1")
    s2 = runs.RunSpec("e1", "reg", "lasso", "pooled", "ALL", 15, "fold1")
    idx = pd.date_range("2021-03-01 09:30", periods=3, freq="1min", tz=config.TIMEZONE)
    a = pd.DataFrame({"asset": list("AAA"), "pred": 1.0, "base": 0.0, "mso": 0.0, "y": 0.0, "rv": 0.01}, index=idx)
    _saved(tmp_path, s1, a)
    _saved(tmp_path, s2, a)
    (tmp_path / f"{s2.name}.json").write_text((tmp_path / f"{s1.name}.json").read_text())      # metadata of run 1 over run 2
    assert runs.exists(s1, tmp_path, run_version="v") and not runs.exists(s2, tmp_path, run_version="v")


def test_a_crash_between_payload_and_metadata_leaves_a_run_that_does_not_count(tmp_path):
    spec = runs.RunSpec("e1", "reg", "ridge", "pooled", "ALL", 15, "fold1")
    idx = pd.date_range("2021-03-01 09:30", periods=3, freq="1min", tz=config.TIMEZONE)
    a = pd.DataFrame({"asset": list("AAA"), "pred": 1.0, "base": 0.0, "mso": 0.0, "y": 0.0, "rv": 0.01}, index=idx)
    _saved(tmp_path, spec, a)
    meta_before = (tmp_path / f"{spec.name}.json").read_text()
    # a refresh writes a new payload and dies before the metadata is replaced: new payload, old metadata
    new = tmp_path / "new"
    _saved(new, spec, a.assign(pred=5.0))
    (tmp_path / "predictions" / f"{spec.name}.parquet").write_bytes((new / "predictions" / f"{spec.name}.parquet").read_bytes())
    assert (tmp_path / f"{spec.name}.json").read_text() == meta_before and not runs.exists(spec, tmp_path, run_version="v")
