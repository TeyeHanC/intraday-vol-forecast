"""Checks for portable PDF links and shared manuscript passages."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import report_links
import sync_report_sections


def test_links_publish_repo_documents_but_not_images(tmp_path, monkeypatch):
    root = tmp_path / 'repo'
    reports = root / 'reports'
    reports.mkdir(parents=True)
    (root / 'docs').mkdir()
    (root / 'docs' / 'a b.md').write_text('evidence')
    (reports / 'tables').mkdir()
    monkeypatch.setattr(report_links, 'published_link',
                        lambda target, original=report_links.published_link: original(target, root, reports))
    doc = {'blocks': [
        {'t':'Link','c':[['',[],[]],[],['../docs/a%20b.md#results','']]},
        {'t':'Link','c':[['',[],[]],[],['tables/','']]},
        {'t':'Image','c':[['',[],[]],[],['image.png','']]},
        {'t':'Link','c':[['',[],[]],[],['https://example.com/paper','']]},
        {'t':'Link','c':[['',[],[]],[],['#local','']]},
    ]}
    out = report_links.rewrite(doc)['blocks']
    assert out[0]['c'][-1][0].endswith('/blob/main/docs/a%20b.md#results')
    assert '/tree/main/reports/tables' in out[1]['c'][-1][0]
    assert [n['c'][-1][0] for n in out[2:]] == ['image.png','https://example.com/paper','#local']
    with pytest.raises(ValueError, match='Missing'):
        report_links.published_link('missing.csv')
    with pytest.raises(ValueError, match='leaves'):
        report_links.published_link('../../outside.md')


@pytest.mark.skipif(not shutil.which('pandoc'), reason='report build requires pandoc')
def test_shared_passages_detect_drift(tmp_path, monkeypatch):
    shutil.copytree(ROOT / 'reports/fragments', tmp_path / 'reports/fragments')
    shutil.copytree(ROOT / 'reports/overleaf/sections', tmp_path / 'reports/overleaf/sections')
    shutil.copyfile(ROOT / 'reports/report.md', tmp_path / 'reports/report.md')
    monkeypatch.setattr(sync_report_sections, 'ROOT', tmp_path)
    assert all(p.read_text() == content for p, content in sync_report_sections.outputs().items())
    source = tmp_path / 'reports/fragments/monthly-classification.md'
    source.write_text(source.read_text()+'\nAdditional evidence.\n')
    changed = {p.name for p, content in sync_report_sections.outputs().items() if p.read_text() != content}
    assert changed == {'report.md', 'shared-monthly-classification.tex'}


@pytest.mark.skipif(not shutil.which('pandoc'), reason='report build requires pandoc')
def test_full_report_filter_has_no_relative_document_links():
    output = subprocess.run(['pandoc', 'reports/report.md', '-t', 'json',
                             '--filter', 'scripts/report_links.py'], cwd=ROOT,
                            check=True, capture_output=True, text=True)
    def links(node):
        if isinstance(node, dict):
            if node.get('t') == 'Link':
                yield node['c'][-1][0]
            for value in node.values():
                yield from links(value)
        elif isinstance(node, list):
            for value in node:
                yield from links(value)
    targets = list(links(json.loads(output.stdout)))
    assert targets and all(t.startswith(('https://','http://','mailto:','#')) for t in targets)
    assert any('/docs/DATA_PROFILE.md' in t for t in targets)
