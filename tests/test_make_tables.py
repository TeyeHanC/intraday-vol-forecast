import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_tables as mt  # noqa: E402
from intraday import config, runs  # noqa: E402


def _preds(keys, seed):
    idx = pd.DatetimeIndex([k[0] for k in keys], tz=config.TIMEZONE)
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"asset": [k[1] for k in keys], "pred": rng.normal(size=len(keys)), "base": 0.0, "mso": 0.0, "y": 0.0, "rv": 0.01, "gap": 0.0, "nret": 15.0}, index=idx)


def test_common_rows_keeps_only_rows_every_run_predicted():
    t = pd.date_range("2021-03-01 09:30", periods=4, freq="1min")
    full = _preds([(x, "A") for x in t] + [(x, "B") for x in t], 0)
    no_b = _preds([(x, "A") for x in t], 1)
    a, b = mt.common([full, no_b])
    assert len(a) == len(b) == 4 and set(a["asset"]) == {"A"}


def _specs(fold, models=("ridge", "xgb")):
    S = runs.RunSpec
    return [S("e1", "reg", m, "pooled", "ALL", 15, fold) for m in models]


def test_group_common_pools_folds_after_cutting_each_fold_to_common_rows():
    t = pd.date_range("2021-03-01 09:30", periods=3, freq="1min")
    all_runs = {
        _specs("fold1")[0]: _preds([(x, a) for x in t for a in "AB"], 0),
        _specs("fold1")[1]: _preds([(x, "A") for x in t], 1),                      # xgb skipped asset B in fold 1
        _specs("fold2")[0]: _preds([(x, a) for x in t for a in "AB"], 2),
        _specs("fold2")[1]: _preds([(x, a) for x in t for a in "AB"], 3),
    }
    sel = lambda s: s.exp == "e1"
    g = mt.group_common(all_runs, sel, expected=set(all_runs))
    items = {spec.model: f for spec, f in g[(15,)]}
    assert len(items["ridge"]) == 3 + 6 and len(items["xgb"]) == 3 + 6               # fold1 cut to asset A, fold2 whole
    assert set(items["ridge"]["fold"]) == {"fold1", "fold2"}


def test_a_comparison_missing_a_planned_run_is_not_built():
    """Review R4: Ridge has folds 1 and 2 but XGBoost only fold 1; mixing them would conflate month and model."""
    t = pd.date_range("2021-03-01 09:30", periods=3, freq="1min")
    all_runs = {
        _specs("fold1")[0]: _preds([(x, "A") for x in t], 0),
        _specs("fold1")[1]: _preds([(x, "A") for x in t], 1),
        _specs("fold2")[0]: _preds([(x, "A") for x in t], 2),
    }
    planned = set(_specs("fold1")) | set(_specs("fold2"))
    g = mt.group_common(all_runs, lambda s: s.exp == "e1", expected=planned)
    assert g == {}


def test_duplicate_keys_are_an_error():
    t = pd.date_range("2021-03-01 09:30", periods=2, freq="1min")
    dup = _preds([(t[0], "A"), (t[0], "A"), (t[1], "A")], 0)
    with pytest.raises(ValueError, match="duplicate"):
        mt.common([dup, dup.iloc[:2]])


def test_a_nonfinite_prediction_is_removed_from_every_model_of_the_group():
    t = pd.date_range("2021-03-01 09:30", periods=3, freq="1min")
    a = _preds([(x, "A") for x in t], 0)
    b = _preds([(x, "A") for x in t], 1)
    b.iloc[1, b.columns.get_loc("pred")] = np.nan
    ca, cb = mt.common([a, b])
    assert len(ca) == len(cb) == 2 and np.isfinite(cb["pred"]).all()


def test_markdown_table_has_header_and_rows():
    out = mt.md(pd.DataFrame({"a": [1, 2], "b": [0.12345, 2.0]}))
    assert out.splitlines()[0] == "| a | b |" and "0.123" in out


def test_reset_outputs_removes_the_old_summary_tables_and_stamp(tmp_path, monkeypatch):
    """Review R30: a stale summary.md used to stay readable beside a current version stamp after a failed or partial rebuild."""
    results = tmp_path / "results"
    (results / "tables").mkdir(parents=True)
    figs = tmp_path / "figures"
    figs.mkdir()
    for f in (results / "summary.md", results / "tables" / "e1_summary.csv", results / "tables" / "VERSION.txt", figs / "fig1.png"):
        f.write_text("old generation")
    (results / "tables" / "keep.txt").write_text("not a generated table")
    monkeypatch.setattr(mt, "TABLES", results / "tables")
    monkeypatch.setattr(mt, "FIGS", figs)
    monkeypatch.setattr(runs, "RESULTS_DIR", results)
    mt.reset_outputs()
    assert not (results / "summary.md").exists() and not (results / "tables" / "VERSION.txt").exists()
    assert not (results / "tables" / "e1_summary.csv").exists() and not (figs / "fig1.png").exists()
    assert (results / "tables" / "keep.txt").exists()

def test_no_runs_preserves_existing_publication(tmp_path, monkeypatch):
    marker = tmp_path/'VERSION.txt'
    marker.write_text('published')
    monkeypatch.setattr(mt, 'TABLES', tmp_path)
    monkeypatch.setattr(mt, 'load_all', lambda: {})
    with pytest.raises(RuntimeError, match='preserved'): mt.main()
    assert marker.read_text() == 'published'

def test_failed_build_restores_previous_generation(tmp_path, monkeypatch):
    tables=tmp_path/'tables'; tables.mkdir()
    figs=tmp_path/'figs'; figs.mkdir()
    marker=tables/'VERSION.txt'; marker.write_text('old')
    csv=tables/'e1_summary.csv'; csv.write_text('old table')
    monkeypatch.setattr(mt, 'TABLES', tables)
    monkeypatch.setattr(mt, 'FIGS', figs)
    monkeypatch.setattr(runs, 'RESULTS_DIR', tmp_path)
    monkeypatch.setattr(mt, 'load_all', lambda: {'one': 1})
    monkeypatch.setattr(mt, 'expected_specs', lambda select: {'one'})
    def broken(data):
        mt.reset_outputs()
        csv.write_text('partial')
        (figs/'fig_new.png').write_text('partial')
        raise ValueError('failed generation')
    monkeypatch.setattr(mt, 'build_outputs', broken)
    with pytest.raises(ValueError, match='failed generation'): mt.main()
    assert marker.read_text() == 'old' and csv.read_text() == 'old table'
    assert not (figs/'fig_new.png').exists()

def test_publication_marker_is_restored_last(tmp_path, monkeypatch):
    tables=tmp_path/'tables'; tables.mkdir()
    figs=tmp_path/'figs'; figs.mkdir()
    for path in [tables/'VERSION.txt', tables/'e1.csv', tmp_path/'summary.md']:
        path.write_text('old')
    monkeypatch.setattr(mt, 'TABLES', tables)
    monkeypatch.setattr(mt, 'FIGS', figs)
    monkeypatch.setattr(runs, 'RESULTS_DIR', tmp_path)
    monkeypatch.setattr(mt, 'load_all', lambda: {'one': 1})
    monkeypatch.setattr(mt, 'expected_specs', lambda select: {'one'})
    def fail(data):
        mt.reset_outputs()
        raise ValueError('fail')
    monkeypatch.setattr(mt, 'build_outputs', fail)
    copied=[]
    original=mt.shutil.copy2
    def copy(src, dest):
        copied.append(Path(dest))
        return original(src, dest)
    monkeypatch.setattr(mt.shutil, 'copy2', copy)
    with pytest.raises(ValueError): mt.main()
    assert copied[-1] == tables/'VERSION.txt'
