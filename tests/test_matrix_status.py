import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import matrix_status as ms

SAMPLE = """# Feature matrix

| ID | Capability | Owner | Status | Done in |
|----|------------|-------|--------|---------|
| F01 | Parse blocks | zc | DONE | abc1234 |
| F02 | Features | | WIP | |
| F03 | Models | | OPEN (blocked) | |

Other text
| ID | Other table | x |
|----|----|----|
| F99 | ignored | |
"""


def test_parse_capability_rows_reads_only_the_first_table():
    rows = ms.parse_capability_rows(SAMPLE)
    assert [r["id"] for r in rows] == ["F01", "F02", "F03"]
    assert rows[0]["owner"] == "zc" and rows[0]["status"] == "DONE"
    assert rows[2]["status"] == "OPEN"          # extra words after the status are ignored


def test_commits_grouped_by_tag():
    log = ["aaaaaaa1\t[F01] feat: parse", "bbbbbbb2\t[F01][F02] fix: both", "ccccccc3\tchore: no tag"]
    out = ms.commits_by_feature(log)
    assert len(out["F01"]) == 2 and len(out["F02"]) == 1
    assert "F03" not in out


def test_render_counts():
    rows = ms.parse_capability_rows(SAMPLE)
    text = ms.render(rows, {})
    assert "1 of 3 capabilities done" in text
