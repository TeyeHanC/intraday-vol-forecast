#!/usr/bin/env python3
"""Pandoc JSON filter: publish document links on GitHub, keep images local."""
import json
import os
from pathlib import Path
import sys
from urllib.parse import quote, unquote, urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / 'reports'


def published_link(target, root=ROOT, report_dir=REPORT_DIR):
    parts = urlsplit(target)
    if parts.scheme or parts.netloc or not parts.path:
        return target
    path = (report_dir / unquote(parts.path)).resolve()
    try:
        relative = path.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f'Report link leaves the repository: {target}') from exc
    if not path.exists():
        raise ValueError(f'Missing report link target: {target}')
    kind = 'tree' if path.is_dir() else 'blob'
    ref = quote(os.environ.get('REPORT_GIT_REF', 'main'), safe='')
    url = f'https://github.com/TeyeHanC/intraday-vol-forecast/{kind}/{ref}/{quote(relative.as_posix())}'
    parsed = urlsplit(url)
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, parts.query, parts.fragment))


def rewrite(node):
    if isinstance(node, dict):
        if node.get('t') == 'Link':
            node['c'][-1][0] = published_link(node['c'][-1][0])
        for value in node.values():
            rewrite(value)
    elif isinstance(node, list):
        for value in node:
            rewrite(value)
    return node


if __name__ == '__main__':
    json.dump(rewrite(json.load(sys.stdin)), sys.stdout)
