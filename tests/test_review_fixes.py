from intraday import version

def test_data_cache_identity_changes_with_libraries(monkeypatch):
    version.clear_cache()
    monkeypatch.setattr(version, 'library_versions', lambda: 'numpy=first')
    first = version.data_version()
    version.clear_cache()
    monkeypatch.setattr(version, 'library_versions', lambda: 'numpy=second')
    assert version.data_version() != first
    version.clear_cache()

import json
import pandas as pd
import pytest
from intraday import dataset, config
from tests.test_features import make_grid

@pytest.mark.parametrize('damage', ['payload', 'missing_manifest', 'null_manifest', 'wrong_digest'])
def test_bad_cache_is_rebuilt(tmp_path, monkeypatch, damage):
    monkeypatch.setattr(config, 'PROCESSED_DIR', tmp_path)
    monkeypatch.setattr(version, 'data_version', lambda: 'test')
    calls = []
    grid = make_grid(2)
    def load(*args, **kwargs):
        calls.append(1)
        return grid, {}
    monkeypatch.setattr(dataset.io, 'load_asset', load)
    original = dataset.load_own(['A'])['A']
    payload = tmp_path/'dev_base_test/own_A.parquet'
    manifest = payload.with_suffix('.json')
    if damage == 'payload': payload.write_bytes(b'broken')
    elif damage == 'missing_manifest': manifest.unlink()
    elif damage == 'null_manifest': manifest.write_text('null')
    else: manifest.write_text(json.dumps({'sha256':'wrong'}))
    rebuilt = dataset.load_own(['A'])['A']
    pd.testing.assert_frame_equal(original, rebuilt)
    assert len(calls) == 2
    pd.testing.assert_frame_equal(rebuilt, dataset.load_own(['A'])['A'])
    assert len(calls) == 2

def test_failed_cache_write_preserves_payload(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'PROCESSED_DIR', tmp_path)
    monkeypatch.setattr(version, 'data_version', lambda: 'test')
    monkeypatch.setattr(dataset.io, 'load_asset', lambda *a, **k: (make_grid(2), {}))
    dataset.load_own(['A'])
    path = tmp_path/'dev_base_test/own_A.parquet'
    original = path.read_bytes()
    path.with_suffix('.json').unlink()
    def fail(*args, **kwargs): raise OSError('disk full')
    monkeypatch.setattr(pd.DataFrame, 'to_parquet', fail)
    with pytest.raises(OSError, match='disk full'): dataset.load_own(['A'])
    assert path.read_bytes() == original
    assert list(path.parent.glob('*.parquet')) == [path]

def test_incomplete_raw_inputs_do_not_load_or_publish(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
    import profile_data
    monkeypatch.setattr(config, 'RAW_DIR', tmp_path)
    monkeypatch.setattr(config, 'ASSETS', ['A', 'B'])
    (tmp_path/'A.csv').write_text('present')
    monkeypatch.setattr(profile_data.io, 'load_asset', lambda *a, **k: pytest.fail('must preflight before loading'))
    with pytest.raises(FileNotFoundError, match='B.csv'): profile_data.main()
