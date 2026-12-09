"""Verification must distinguish diagnostics from certification of saved tables."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import verify_evaluation as ve
from intraday import evaluation


@pytest.fixture
def saved_run(tmp_path, monkeypatch):
    results = tmp_path / 'results'
    predictions = results / 'predictions'
    predictions.mkdir(parents=True)
    tables = results / 'tables'
    tables.mkdir()
    index = pd.date_range('2021-03-01 10:00', periods=4, freq='min', tz='America/New_York', name='time')
    d = pd.DataFrame({'asset': ['A'] * 4, 'y': [-2., -1., -3., -2.],
                      'pred': [-1.9, -1.1, -2.9, -1.8], 'base': [-1.5, -1.2, -2.5, -1.6],
                      'mso': [30., 31., 32., 33.]}, index=index)
    d['rv'] = np.exp(d.y) - ve.EPS
    path = predictions / 'e1__reg__ridge__pooled_ids__ALL__H5__fold1.parquet'
    d.to_parquet(path)
    metrics = ve.ref.regression(d.y, d.pred, d.base, d.rv)
    table = pd.DataFrame([dict(H=5, fold='fold1', model='ridge', pipeline='pooled_ids',
                               **{k: metrics[k] for k in ['n', 'rmse', 'r2_oos', 'qlike']})])
    table.to_csv(tables / 'e1_by_fold.csv', index=False)
    frames = {5: d.reset_index().assign(fold='fold1')}
    monkeypatch.setattr(ve, 'expected_e1_keys', lambda: {(5, 'fold1', 'ridge', 'pooled_ids')})
    monkeypatch.setattr(ve, 'RESULTS', results)
    monkeypatch.setattr(ve, 'TABLES', tables)
    monkeypatch.setattr(ve, 'ASSETS', [])
    monkeypatch.setattr(ve, 'build_rows', lambda: d)
    monkeypatch.setattr(ve, 'part1', lambda rows: frames)
    return table, path


def test_strict_default_passes_matching_table(saved_run, capsys):
    ve.main([])
    assert 'complete committed E1 table comparisons passed' in capsys.readouterr().out


@pytest.mark.parametrize('metric', ['rmse', 'r2_oos', 'qlike'])
def test_strict_fails_corrupted_metric(saved_run, metric):
    table, _ = saved_run
    table.loc[0, metric] += 1
    table.to_csv(ve.TABLES / 'e1_by_fold.csv', index=False)
    with pytest.raises(SystemExit) as error:
        ve.main([])
    assert error.value.code == 1
    assert any(f'table {metric}' in issue for issue in ve.failures)


@pytest.mark.parametrize('damage', ['missing_row', 'duplicate_row', 'row_count'])
def test_strict_rejects_unmatched_table_rows(saved_run, damage):
    table, _ = saved_run
    if damage == 'missing_row':
        table = table.iloc[:0]
    elif damage == 'duplicate_row':
        table = pd.concat([table, table])
    else:
        table.loc[0, 'n'] += 1
    table.to_csv(ve.TABLES / 'e1_by_fold.csv', index=False)
    with pytest.raises(SystemExit) as error:
        ve.main([])
    assert error.value.code == 1
    assert ve.failures


def test_report_marks_corrupted_table_unverified(saved_run, capsys):
    table, _ = saved_run
    table.loc[0, 'rmse'] += 1
    table.to_csv(ve.TABLES / 'e1_by_fold.csv', index=False)
    ve.main(['--mode', 'report'])
    out = capsys.readouterr().out
    assert 'UNVERIFIED' in out and 'NOT certified' in out
    assert 'OK:' not in out
    assert not ve.failures


def test_missing_predictions_fail_strict_but_are_explicit_in_report(saved_run, capsys):
    _, path = saved_run
    path.unlink()
    with pytest.raises(SystemExit) as error:
        ve.main([])
    assert error.value.code == 1
    assert any('prediction coverage incomplete' in issue for issue in ve.failures)
    ve.main(['--mode', 'report'])
    out = capsys.readouterr().out
    assert 'no prediction files' in out and 'NOT certified' in out
    assert not ve.failures  # a previous call's errors must not leak into this run


def test_partial_prediction_coverage_fails_strict(saved_run, monkeypatch):
    table, _ = saved_run
    monkeypatch.setattr(ve, 'expected_e1_keys', lambda: {(5, 'fold1', model, 'pooled_ids') for model in ['ridge', 'lasso']})
    table = pd.concat([table, table.assign(model='lasso')])
    table.to_csv(ve.TABLES / 'e1_by_fold.csv', index=False)
    with pytest.raises(SystemExit):
        ve.main([])
    assert any('1 of 2 planned runs missing' in issue for issue in ve.failures)


def test_report_still_fails_production_reference_disagreement(saved_run, monkeypatch):
    original = evaluation.regression_metrics
    def broken(frame):
        result = original(frame)
        result['rmse'] += 1
        return result
    monkeypatch.setattr(evaluation, 'regression_metrics', broken)
    with pytest.raises(SystemExit) as error:
        ve.main(['--mode', 'report'])
    assert error.value.code == 1
    assert any('rmse' in issue for issue in ve.failures)


def test_report_still_fails_independent_raw_checks(saved_run, monkeypatch):
    original = ve.part1
    def broken(rows):
        ve.check('independent baseline', 2, 1)
        return original(rows)
    monkeypatch.setattr(ve, 'part1', broken)
    with pytest.raises(SystemExit) as error:
        ve.main(['--mode', 'report'])
    assert error.value.code == 1
    assert any('independent baseline' in issue for issue in ve.failures)


def full_inventory():
    keys = ve.expected_e1_keys()
    table = pd.DataFrame(sorted(keys), columns=['H', 'fold', 'model', 'pipeline'])
    paths = [Path(f'e1__reg__{model}__{pipeline}__ALL__H{h}__{fold}.parquet')
             for h, fold, model, pipeline in sorted(keys)]
    return table, paths


def test_independent_inventory_is_the_full_120_run_design():
    table, paths = full_inventory()
    assert len(table) == len(paths) == 120
    assert set(table.H) == {5, 15, 30}
    assert set(table.fold) == {'fold1', 'fold2', 'fold3', 'fold4'}
    assert len(table[table.model == 'baseline']) == 12
    assert set(table[table.model == 'baseline'].pipeline) == {'none'}
    assert set(zip(table[table.model != 'baseline'].model, table[table.model != 'baseline'].pipeline)) == {
        (model, pipeline) for model in ('ridge', 'lasso', 'xgb') for pipeline in ('per_asset', 'pooled', 'pooled_ids')}
    ve.failures.clear()
    ve.validate_e1_inventory(table, paths, 'strict')
    assert not ve.failures


def test_omitting_both_table_row_and_prediction_is_detected():
    table, paths = full_inventory()
    ve.failures.clear()
    ve.validate_e1_inventory(table.iloc[1:], paths[1:], 'strict')
    assert any('table coverage incomplete: 1 of 120' in issue for issue in ve.failures)
    assert any('prediction coverage incomplete: 1 of 120' in issue for issue in ve.failures)


def test_inventory_rejects_unexpected_table_and_prediction_configurations():
    table, paths = full_inventory()
    table = pd.concat([table, table.iloc[[0]].assign(model='unknown')])
    paths.append(Path('e1__reg__unknown__none__ALL__H5__fold1.parquet'))
    ve.failures.clear()
    ve.validate_e1_inventory(table, paths, 'strict')
    assert any('table has 1 unexpected configuration' in issue for issue in ve.failures)
    assert any('predictions have 1 unexpected configuration' in issue for issue in ve.failures)


def test_inventory_detects_duplicate_table_keys_without_predictions():
    table, _ = full_inventory()
    table = pd.concat([table, table.iloc[[0]]])
    ve.failures.clear()
    ve.validate_e1_inventory(table, [], 'strict')
    assert any('duplicate configuration' in issue for issue in ve.failures)


def test_main_rejects_simultaneous_omission(saved_run):
    table, path = saved_run
    table.iloc[:0].to_csv(ve.TABLES / 'e1_by_fold.csv', index=False)
    path.unlink()
    with pytest.raises(SystemExit) as error:
        ve.main([])
    assert error.value.code == 1
    assert any('table coverage incomplete' in issue for issue in ve.failures)
    assert any('prediction coverage incomplete' in issue for issue in ve.failures)
