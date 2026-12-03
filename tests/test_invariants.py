"""Meta-test: every invariant in the matrix (section A0) is enforced by tests that exist.

The first loader had no boundary against reading July because the rule lived on a single script. These checks make the rules a table that fails loudly
when someone deletes or renames the tests that enforce them, or adds an invariant without any enforcing test.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATRIX = (ROOT / "docs" / "FEATURE_MATRIX.md").read_text()
TEST_SOURCE = "\n".join(p.read_text() for p in sorted((ROOT / "tests").glob("test_*.py")))


def invariant_rows():
    start = MATRIX.index("## A0. Invariants")
    end = MATRIX.index("### A0b")                 # the proposed (not yet enforced) invariants are a separate table
    rows = []
    for line in MATRIX[start:end].splitlines():
        if line.startswith("| INV"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            rows.append({"id": cells[0], "rule": cells[1], "tests": re.findall(r"`(test_\w+)`", cells[2]), "applies": cells[3]})
    return rows


def test_the_invariants_table_has_the_expected_rules():
    ids = [r["id"].split()[0] for r in invariant_rows()]
    assert ids == [f"INV{i}" for i in range(1, len(ids) + 1)] and len(ids) >= 7


def test_every_invariant_names_at_least_one_enforcing_test():
    for r in invariant_rows():
        assert r["tests"], f"{r['id']} has no enforcing test"


def test_every_named_enforcing_test_exists_exactly_once():
    for r in invariant_rows():
        for name in r["tests"]:
            found = len(re.findall(rf"^def {name}\(", TEST_SOURCE, flags=re.M))
            assert found == 1, f"{r['id']}: test {name} found {found} times"


def test_the_chinese_matrix_lists_the_same_invariants():
    zh = (ROOT / "docs" / "FEATURE_MATRIX.zh.md").read_text()
    for r in invariant_rows():
        assert r["id"].split()[0] in zh, f"{r['id']} missing in the Chinese matrix"
