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
    with pytest.raises(SystemExit, match="already run"):
        rf.check_guard(True, False, _choice(tmp_path), log)
    assert rf.check_guard(True, True, _choice(tmp_path), log)["15"]["model"] == "xgb"


def test_the_final_test_was_never_run_by_accident():
    assert not (ROOT / "reports" / "results" / "final").exists()
    assert not (ROOT / "reports" / "final_choice.json").exists()
