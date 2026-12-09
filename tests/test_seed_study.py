import json
import sys
from types import SimpleNamespace
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_seed_study as study
from intraday import config, validation, dataset


def test_dry_run_and_invalid_fold_never_load_data(monkeypatch, tmp_path, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail("dry run must not load data or compute data identity")
    monkeypatch.setattr(study.dataset, "load_own", forbidden)
    monkeypatch.setattr(study, "identity", forbidden)
    output = tmp_path / "dry"
    assert study.main(["--dry-run", "--output", str(output)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["seeds"] == [0, 1] and plan["stage"] == "dev"
    assert plan["folds"] == ["fold1", "fold2", "fold3", "fold4"]
    assert not output.exists()
    with pytest.raises(SystemExit):
        study.main(["--dry-run", "--folds", "final_test"])


def test_refuses_existing_or_canonical_output_before_loading(monkeypatch, tmp_path):
    monkeypatch.setattr(study, "identity", lambda: pytest.fail("must reject before data identity"))
    with pytest.raises(FileExistsError):
        study.run_study(tmp_path, [0, 1], ["fold1"])
    with pytest.raises(ValueError, match="canonical"):
        study.run_study(study.ROOT / "reports/results/seed_study", [0, 1], ["fold1"])
    with pytest.raises(ValueError, match="development folds"):
        study.run_study(tmp_path / "new", [0, 1], ["final_test"])
    assert not (tmp_path / "new").exists()


def test_seeds_are_forwarded_and_predictions_are_isolated_and_aligned(monkeypatch, tmp_path):
    idx = pd.DatetimeIndex(["2021-01-04 10:00", "2021-01-05 10:00", "2021-01-04 10:00",
                            "2021-03-01 10:00", "2021-03-01 10:01", "2021-03-01 10:00"], tz=config.TIMEZONE)
    long = pd.DataFrame({"asset": pd.Categorical(["A", "A", "B", "A", "A", "B"]),
                         "y_15": -5.0, "lrv_15": -4.0}, index=idx)
    calls = []
    def load(**kwargs):
        assert kwargs == {"stage": "dev", "cache": False}
        return long
    monkeypatch.setattr(study.dataset, "load_own", load)
    monkeypatch.setattr(study.dataset, "attach_cross", lambda own: own)
    monkeypatch.setattr(study.dataset, "stack", lambda full: full)
    def masks(frame, fold, horizon, gap):
        tr, va = validation.split_masks(frame.index, fold, gap)
        ok = dataset.valid_rows(frame, horizon).to_numpy()
        return tr & ok, va & ok
    monkeypatch.setattr(study, "pipelines", SimpleNamespace(MIN_TRAIN_ROWS=2, _masks=masks, run_fold=None))
    monkeypatch.setattr(study, "identity", lambda: {"code_sha256": "test", "raw_fingerprint": "test",
                                                  "libraries": "test", "platform": "test"})
    def fit(data, fold, horizon, model, pipeline, **kwargs):
        calls.append((fold.name, horizon, model, pipeline, kwargs))
        frame = pd.DataFrame({"asset": ["A", "A", "B"], "y": [-5.0, -5.5, -6.0],
                              "pred": [-4.5, -5.3, -5.5], "base": -4.0, "rv": .01,
                              "mso": [30, 31, 30], "gap": 0, "nret": 15}, index=idx[3:])
        if kwargs["seed"] == 1:
            frame.iloc[1, frame.columns.get_loc("pred")] = float("nan")
        return frame, [{"seed": kwargs["seed"]}]
    monkeypatch.setattr(study.pipelines, "run_fold", fit)
    canonical = tmp_path / "canonical"
    monkeypatch.setattr(study.runs, "RESULTS_DIR", canonical)
    output = study.run_study(tmp_path / "isolated", [0, 1], ["fold1"])
    assert [call[-1]["seed"] for call in calls] == [0, 1]
    assert all(call[:4] == ("fold1", 15, "xgb", "pooled_ids") for call in calls)
    assert not canonical.exists()
    metrics = pd.read_csv(output / "metrics.csv")
    assert set(metrics["n"]) == {1}  # B fails train count, second A is nonfinite for one seed.
    assert set(metrics["fold"]) == {"fold1", "all"}
    metadata = []
    for seed in (0, 1):
        path, = (output / f"seed_{seed}").glob("*.json")
        meta = json.loads(path.read_text())
        metadata.append(meta)
        assert len(meta["payload_sha256"]) == 64 and meta["fits"] == [{"seed": seed}]
    assert metadata[0]["version"] != metadata[1]["version"]
    assert json.loads((output / "COMPLETE.json").read_text())["runs"] == 2
    assert json.loads((output / "manifest.json").read_text())["stage"] == "dev"


def test_final_month_rows_are_rejected_before_any_fit(monkeypatch, tmp_path):
    final_rows = pd.DataFrame(index=pd.DatetimeIndex(["2021-07-01 10:00"], tz=config.TIMEZONE))
    monkeypatch.setattr(study, "pipelines", SimpleNamespace(
        MIN_TRAIN_ROWS=2, run_fold=lambda *a, **k: pytest.fail("must not fit July rows")))
    monkeypatch.setattr(study, "identity", lambda: {})
    monkeypatch.setattr(study.dataset, "load_own", lambda **kw: final_rows)
    monkeypatch.setattr(study.dataset, "attach_cross", lambda x: x)
    monkeypatch.setattr(study.dataset, "stack", lambda x: x)
    output = tmp_path / "rejected"
    with pytest.raises(ValueError, match="final-month rows"):
        study.run_study(output, [0, 1], ["fold1"])
    assert (output / "manifest.json").exists()  # Failed attempt remains recorded and cannot be overwritten.
    assert not (output / "COMPLETE.json").exists()
    assert not list(output.rglob("*.parquet"))
