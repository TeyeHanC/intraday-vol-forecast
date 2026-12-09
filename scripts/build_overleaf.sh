#!/usr/bin/env bash
# Build the canonical LaTeX manuscript locally after refreshing paper assets.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${REPORT_PYTHON:-.venv/bin/python}
$PY scripts/sync_report_sections.py --check
$PY scripts/refresh_report_assets.py
cd reports/overleaf
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
echo "wrote reports/overleaf/main.pdf"
