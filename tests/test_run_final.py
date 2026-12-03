import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_final as rf  # noqa: E402


def _choice(tmp_path, horizons=(5, 15, 30)):
    p = tmp_path / "final_choice.json"
    p.write_text(json.dumps({str(h): {"model": "xgb", "pipeline": "pooled_ids"} for h in horizons}))
    return p


def test_refuses_without_the_confirmation_flag(tmp_path):
    with pytest.raises(SystemExit, match="confirm-frozen"):
        rf.check_guard(False, False, _choice(tmp_path), tmp_path / "log.json")


def test_refuses_without_a_choice_file(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        rf.check_guard(True, False, tmp_path / "missing.json", tmp_path / "log.json")


def test_refuses_an_incomplete_choice(tmp_path):
    with pytest.raises(SystemExit, match="horizon"):
        rf.check_guard(True, False, _choice(tmp_path, (5, 15)), tmp_path / "log.json")


def test_refuses_a_second_run_unless_allowed(tmp_path):
    log = tmp_path / "log.json"
    log.write_text("[]")
    with pytest.raises(SystemExit, match="already started"):
        rf.check_guard(True, False, _choice(tmp_path), log)
    assert rf.check_guard(True, True, _choice(tmp_path), log)["15"]["model"] == "xgb"


def test_the_final_test_was_never_run_by_accident():
    assert not (ROOT / "reports" / "results" / "final").exists()
    assert not (ROOT / "reports" / "final_choice.json").exists()


def test_started_marker_is_created_before_scoring_and_blocks_a_repeat(tmp_path):
    marker = tmp_path / "final" / "STARTED.json"
    rf.reserve_attempt(marker, {"15": {"model": "xgb"}})
    assert marker.exists() and "xgb" in marker.read_text()
    # a crash after this point leaves the marker, and the guard sees it even though RUN_LOG was never written
    with pytest.raises(SystemExit, match="already started"):
        rf.check_guard(True, False, _choice(tmp_path), tmp_path / "final" / "RUN_LOG.json", marker)
    with pytest.raises(SystemExit, match="already exists"):
        rf.reserve_attempt(marker, {})


def test_rerun_keeps_the_history_of_markers(tmp_path):
    marker = tmp_path / "STARTED.json"
    rf.reserve_attempt(marker, {"a": 1})
    rf.reserve_attempt(marker, {"a": 2}, allow_rerun=True)
    old = [p for p in tmp_path.glob("STARTED.*.json")]
    assert len(old) == 1 and '"a": 1' in old[0].read_text() and '"a": 2' in marker.read_text()


def test_score_horizon_slices_regression_and_classification_on_a_validation_style_fold():
    """Exercise the final scorer on synthetic data and a March fold (never on July)."""
    import numpy as np
    import pandas as pd

    from intraday import config, dataset, validation
    from tests.test_features import make_grid

    own = {a: dataset.build_own_from_grid(make_grid(14, seed=i, p_missing=0.03)) for i, a in enumerate("ABC")}
    long = dataset.stack(dataset.attach_cross(own))
    fold = validation.Fold("t", pd.Timestamp("2021-03-01", tz=config.TIMEZONE), pd.Timestamp("2021-03-11", tz=config.TIMEZONE),
                           pd.Timestamp("2021-03-11", tz=config.TIMEZONE), pd.Timestamp("2021-03-20", tz=config.TIMEZONE))
    choice = {"model": "ridge", "pipeline": "pooled", "clf": {"model": "logit", "pipeline": "pooled"}}
    rows, slices, frames, infos = rf.score_horizon(long, fold, 15, choice)
    assert {(r["task"], r["model"]) for r in rows} == {("reg", "baseline"), ("reg", "ridge pooled"), ("clf", "baseline"), ("clf", "logit pooled")}
    assert {k[0] for k in slices} == {"asset", "tod", "regime"} and {k[1] for k in slices} == {"reg", "clf"}
    reg = [r for r in rows if r["task"] == "reg"]
    assert reg[0]["n"] == reg[1]["n"]                                  # baseline and model scored on the same rows
    assert sum(slices[("asset", "reg", "baseline")]["n"]) == reg[0]["n"]
    assert "clf_logit_pooled_H15" in frames and "reg_ridge_pooled_H15" in frames


def test_final_scorer_scores_baseline_and_model_on_the_same_rows_even_if_one_prediction_is_nonfinite(monkeypatch):
    """Review R16: reproduce the defect on a validation-style fold with one nonfinite model prediction."""
    import numpy as np
    import pandas as pd

    from intraday import config, dataset, pipelines, validation
    from tests.test_features import make_grid

    own = {a: dataset.build_own_from_grid(make_grid(14, seed=i, p_missing=0.03)) for i, a in enumerate("ABC")}
    long = dataset.stack(dataset.attach_cross(own))
    fold = validation.Fold("t", pd.Timestamp("2021-03-01", tz=config.TIMEZONE), pd.Timestamp("2021-03-11", tz=config.TIMEZONE),
                           pd.Timestamp("2021-03-11", tz=config.TIMEZONE), pd.Timestamp("2021-03-20", tz=config.TIMEZONE))
    real = pipelines.run_fold

    def broken(long_, fold_, h, kind, pipe, **kw):
        out, infos = real(long_, fold_, h, kind, pipe, **kw)
        if kind != "baseline" and kw.get("task", "reg") == "reg":
            out = out.copy()
            out.iloc[5, out.columns.get_loc("pred")] = np.nan
        return out, infos

    monkeypatch.setattr(pipelines, "run_fold", broken)
    rows, slices, frames, infos = rf.score_horizon(long, fold, 15, {"model": "ridge", "pipeline": "pooled"})
    reg = {r["model"]: r for r in rows if r["task"] == "reg"}
    assert reg["baseline"]["n"] == reg["ridge pooled"]["n"]
    assert len(frames["reg_baseline_H15"]) == len(frames["reg_ridge_pooled_H15"]) == reg["ridge pooled"]["n"]    # the saved frames are the compared ones
