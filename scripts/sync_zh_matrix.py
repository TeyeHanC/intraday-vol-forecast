"""Generate docs/FEATURE_MATRIX.zh.md from the English matrix.

The status, owner and "done in" columns come from docs/FEATURE_MATRIX.md (section A), so progress
is edited in one place only. The Chinese capability text is in docs/zh/capabilities.json; the intro
and the reference sections B and C are in docs/zh/header.md and docs/zh/sections_bc.md.

Usage:  python scripts/sync_zh_matrix.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import matrix_status as ms  # noqa: E402

EN = ROOT / "docs" / "FEATURE_MATRIX.md"
ZH = ROOT / "docs" / "FEATURE_MATRIX.zh.md"
ZH_DIR = ROOT / "docs" / "zh"
STATUS_ZH = {"OPEN": "未开始", "WIP": "进行中", "DONE": "已完成"}


def render_zh(en_text: str, zh_dir: Path = ZH_DIR) -> str:
    text_zh = json.loads((zh_dir / "capabilities.json").read_text())
    recs = ms.parse_capability_table(en_text)
    missing = [r["ID"] for r in recs if r["ID"] not in text_zh]
    if missing:
        raise SystemExit(f"Add Chinese text in docs/zh/capabilities.json for: {', '.join(missing)}")
    lines = [
        "| 编号 | 功能 | 说明书章节 | 模块 / 函数 | 测试 | 服务于 | 负责人 | 状态 | 完成于 |",
        "|------|------|------------|-------------|------|--------|--------|------|--------|",
    ]
    for r in recs:
        status = r["Status"].split(" ")[0]
        note = "（待复核）" if "needs review" in r["Status"] else ""
        lines.append(
            "| {id} | {cap} | {spec} | {mod} | {tests} | {serves} | {owner} | {status} | {done} |".format(
                id=r["ID"],
                cap=text_zh[r["ID"]],
                spec=r["Spec section"],
                mod=r["Module / function"],
                tests=r["Tests"],
                serves=r["Serves"],
                owner=r["Owner"],
                status=STATUS_ZH.get(status, status) + note,
                done=r["Done in"],
            )
        )
    done = sum(1 for r in recs if r["Status"].split(" ")[0] == "DONE")
    wip = sum(1 for r in recs if r["Status"].split(" ")[0] == "WIP")
    summary = f"\n进度：共 {len(recs)} 项，已完成 {done} 项，进行中 {wip} 项，未开始 {len(recs) - done - wip} 项。\n\n"
    return (zh_dir / "header.md").read_text() + summary + "\n".join(lines) + "\n" + (zh_dir / "sections_bc.md").read_text()


def main() -> None:
    ZH.write_text(render_zh(EN.read_text()))
    print("wrote", ZH.relative_to(ROOT))


if __name__ == "__main__":
    main()
