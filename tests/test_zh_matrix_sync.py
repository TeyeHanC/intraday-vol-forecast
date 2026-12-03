import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import matrix_status as ms
import sync_zh_matrix as sz

EN_TEXT = (ROOT / "docs" / "FEATURE_MATRIX.md").read_text()


def test_every_capability_has_chinese_text():
    ids = {r["ID"] for r in ms.parse_capability_table(EN_TEXT)}
    zh = json.loads((ROOT / "docs" / "zh" / "capabilities.json").read_text())
    assert ids <= set(zh), f"missing Chinese text for {sorted(ids - set(zh))}"


def test_chinese_matrix_is_in_sync_with_english():
    expected = sz.render_zh(EN_TEXT)
    actual = (ROOT / "docs" / "FEATURE_MATRIX.zh.md").read_text()
    assert actual == expected, "run: .venv/bin/python scripts/sync_zh_matrix.py"
