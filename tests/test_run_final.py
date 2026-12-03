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
        rf.check_guard(False, False, _choice(tmp_path), tmp_path / "attempts")


def test_refuses_without_a_choice_file(tmp_path):
    with pytest.raises(SystemExit, match="not found"):
        rf.check_guard(True, False, tmp_path / "missing.json", tmp_path / "attempts")


def test_refuses_an_incomplete_choice(tmp_path):
    with pytest.raises(SystemExit, match="horizon"):
        rf.check_guard(True, False, _choice(tmp_path, (5, 15)), tmp_path / "attempts")


def test_refuses_a_second_run_unless_allowed(tmp_path):
    attempts = tmp_path / "attempts"
    rf.reserve_attempt(attempts, {"a": 1})
    with pytest.raises(SystemExit, match="already started"):
        rf.check_guard(True, False, _choice(tmp_path), attempts)
    assert rf.check_guard(True, True, _choice(tmp_path), attempts)["15"]["model"] == "xgb"


def test_the_final_test_was_never_run_by_accident():
    final = ROOT / "reports" / "results" / "final"                      # the one look was taken on 2026-12-03 (attempt_000_first)
    if final.exists():
        assert sorted(f.stem for f in (final / "attempts").glob("*.json")) == ["attempt_000_first"]   # no second look
    choice = ROOT / "reports" / "final_choice.json"
    if choice.exists():                                                 # frozen on 2026-12-03 (D20): it must stay valid
        rf.validate_frozen_choices(__import__("json").loads(choice.read_text()))


def test_an_attempt_file_exists_before_anything_is_scored_and_blocks_a_repeat(tmp_path):
    attempts = tmp_path / "final" / "attempts"
    attempt_id = rf.reserve_attempt(attempts, {"15": {"model": "xgb"}})
    assert (attempts / f"{attempt_id}.json").exists() and "xgb" in (attempts / f"{attempt_id}.json").read_text()
    # a crash after this point leaves the file; no completion marker is needed for the guard to see it
    with pytest.raises(SystemExit, match="already started"):
        rf.check_guard(True, False, _choice(tmp_path), attempts)
    with pytest.raises(SystemExit, match="first attempt"):
        rf.reserve_attempt(attempts, {})


def test_an_interrupted_explicit_rerun_cannot_reopen_the_one_look_rule(tmp_path):
    """Review R27: the old design renamed the live marker; a crash between the rename and the new file left nothing, and an ordinary run passed."""
    attempts = tmp_path / "attempts"
    first = rf.reserve_attempt(attempts, {"n": 1})
    second = rf.reserve_attempt(attempts, {"n": 2}, allow_rerun=True)               # an explicit rerun that then crashes
    assert first != second and len(rf.attempt_files(attempts)) == 2                  # nothing was renamed, both are on record
    with pytest.raises(SystemExit, match="already started"):
        rf.check_guard(True, False, _choice(tmp_path), attempts)                    # an ordinary run is still refused
    # whichever attempt files survive, the guard keeps refusing: remove the newest, the oldest still blocks
    (attempts / f"{second}.json").unlink()
    with pytest.raises(SystemExit, match="already started"):
        rf.check_guard(True, False, _choice(tmp_path), attempts)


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


def _full_choice(**over):
    base = {"model": "xgb", "pipeline": "pooled_ids"}
    return {str(h): {**base, **over} for h in (5, 15, 30)}


def test_an_empty_or_invalid_frozen_choice_is_refused_before_anything_is_reserved(tmp_path):
    """Review R20: {} for every horizon used to pass the guard and could spend the one-look marker."""
    p = tmp_path / "final_choice.json"
    attempts = tmp_path / "attempts"
    for bad in ({str(h): {} for h in (5, 15, 30)}, _full_choice(model="gbm"), _full_choice(pipeline="stacked"), _full_choice(feature_set="W_tiny"),
                _full_choice(clf={"model": "xgb"})):
        p.write_text(json.dumps(bad))
        with pytest.raises(SystemExit, match="not valid"):
            rf.check_guard(True, False, p, attempts)
    assert not attempts.exists()
    p.write_text(json.dumps(_full_choice(clf={"model": "logit", "pipeline": "pooled"}, feature_set="W_long")))
    assert rf.check_guard(True, False, p, attempts)["15"]["feature_set"] == "W_long"


def test_the_schema_is_closed_unknown_fields_are_errors(tmp_path):
    """Review R31: a bare 'window' field used to be accepted and silently resolved to the base window."""
    p = tmp_path / "final_choice.json"
    for bad in (_full_choice(window="short"), _full_choice(note="x"), _full_choice(clf={"model": "xgb", "pipeline": "pooled", "feature_set": "T"}),
                {**_full_choice(), "7": {"model": "xgb", "pipeline": "pooled"}}):
        p.write_text(json.dumps(bad))
        with pytest.raises(SystemExit, match="not valid"):
            rf.check_guard(True, False, p, tmp_path / "attempts")
    p.write_text(json.dumps([1, 2]))
    with pytest.raises(SystemExit):
        rf.check_guard(True, False, p, tmp_path / "attempts")


def test_a_frozen_window_choice_selects_its_own_data_set():
    assert rf.window_of({"feature_set": "W_short"}) == "short" and rf.window_of({"feature_set": "W_long"}) == "long"
    assert rf.window_of({"feature_set": "ALL"}) == "base" and rf.window_of({}) == "base"


def test_many_rapid_attempts_get_distinct_ledger_files(tmp_path):
    attempts = tmp_path / "attempts"
    ids = [rf.reserve_attempt(attempts, {"i": i}, allow_rerun=True) for i in range(5)]
    assert len(set(ids)) == 5 and len(rf.attempt_files(attempts)) == 5
    assert sorted(i for i in ids) == [p.stem for p in rf.attempt_files(attempts)]


def test_two_simultaneous_ordinary_runs_cannot_both_be_approved(tmp_path):
    """Audit: two ordinary reservations that both saw an empty directory were both approved, although each file was created exclusively."""
    import threading

    attempts = tmp_path / "attempts"
    n = 8
    gate = threading.Barrier(n)
    results = []

    def go(i):
        gate.wait()                                         # all callers start at the same instant
        try:
            results.append(("ok", rf.reserve_attempt(attempts, {"who": i})))
        except SystemExit:
            results.append(("refused", None))

    threads = [threading.Thread(target=go, args=(i,)) for i in range(n)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert [r[0] for r in results].count("ok") == 1 and [r[0] for r in results].count("refused") == n - 1
    assert len(rf.attempt_files(attempts)) == 1


def test_the_first_approval_has_a_fixed_name_and_later_attempts_need_the_explicit_flag(tmp_path):
    attempts = tmp_path / "attempts"
    assert rf.reserve_attempt(attempts, {}) == rf.FIRST_ATTEMPT
    with pytest.raises(SystemExit, match="first attempt"):
        rf.reserve_attempt(attempts, {})
    extra = rf.reserve_attempt(attempts, {}, allow_rerun=True)
    assert extra != rf.FIRST_ATTEMPT and len(rf.attempt_files(attempts)) == 2
