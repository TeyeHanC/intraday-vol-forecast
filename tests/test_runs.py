import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from intraday import config, runs  # noqa: E402
import run_experiments as rx  # noqa: E402


def test_specs_cover_the_grid_of_the_experiment_table():
    specs = rx.make_specs(["e1"], [5, 15, 30], ["fold1", "fold2", "fold3", "fold4"])
    assert len(specs) == 4 * 3 * (1 + 3 * 3)          # baseline + 3 models x 3 pipelines, per horizon and fold
    assert {s.pipeline for s in specs} == {"none", "per_asset", "pooled", "pooled_ids"}
    assert len({s.name for s in specs}) == len(specs)


def test_loao_only_runs_for_the_planned_horizon_and_fold():
    specs = rx.make_specs(["loao"], [5, 15, 30], ["fold1", "fold4"])
    assert {(s.horizon, s.fold) for s in specs} == {(15, "fold4")}


def test_only_validation_folds_are_used_never_the_final_test():
    assert set(rx.FOLDS) == {"fold1", "fold2", "fold3", "fold4"}
    assert "final_fold" not in (ROOT / "scripts" / "run_experiments.py").read_text().replace("never", "")


def test_save_load_roundtrip_and_resume(tmp_path):
    spec = runs.RunSpec("e1", "reg", "ridge", "pooled", "ALL", 15, "fold1")
    idx = pd.date_range("2021-03-01 09:30", periods=5, freq="1min", tz=config.TIMEZONE)
    preds = pd.DataFrame({"asset": list("ABABA"), "pred": np.arange(5.0), "base": 1.0, "mso": 0.0, "y": 2.0, "rv": 0.01}, index=idx)
    assert not runs.exists(spec, tmp_path)
    runs.save(spec, preds, [{"asset": "ALL", "alpha": 10.0, "tuning_rmse": {0.1: 1.0}}], 1.5, tmp_path)
    assert runs.exists(spec, tmp_path)
    back = runs.load_preds(spec, tmp_path)
    assert len(back) == 5 and set(back["asset"].astype(str)) == {"A", "B"}
    (found, meta), = runs.load_specs(tmp_path)
    assert found == spec and meta["fits"][0]["alpha"] == 10.0


def test_window_experiment_runs_only_for_horizon_15_with_two_alternative_window_sets():
    specs = rx.make_specs(["e6"], [5, 15, 30], ["fold1", "fold2", "fold3", "fold4"])
    assert len(specs) == 2 * 2 * 4 and {s.horizon for s in specs} == {15}
    assert {s.feature_set for s in specs} == {"W_short", "W_long"} and {s.pipeline for s in specs} == {"pooled_ids"}
    assert {rx.window_of(s) for s in specs} == {"short", "long"}
    e1 = rx.make_specs(["e1"], [15], ["fold1"])
    assert {rx.window_of(s) for s in e1} == {"base"}


def test_preflight_reports_the_plan_and_counts_stale_runs(tmp_path):
    import preflight

    planned, current, todo = preflight.plan_status(tmp_path)
    assert len(planned) == 222 and current == [] and len(todo) == 222               # nothing saved: everything has to run
    spec = planned[0]
    idx = pd.date_range("2021-03-01 09:30", periods=3, freq="1min", tz=config.TIMEZONE)
    preds = pd.DataFrame({"asset": list("AAA"), "pred": 1.0, "base": 0.0, "mso": 0.0, "y": 0.0, "rv": 0.01, "gap": 0.0, "nret": 15.0}, index=idx)
    runs.save(spec, preds, [], 1.0, tmp_path)                                         # made by the current code
    planned2, current2, todo2 = preflight.plan_status(tmp_path)
    assert current2 == [spec] and len(todo2) == 221
    runs.save(planned[1], preds, [], 1.0, tmp_path, run_version="older code")         # made by other code: counted as to run
    assert len(preflight.plan_status(tmp_path)[2]) == 221
