#!/usr/bin/env bash
# Build reports/report.pdf from reports/report.md for the upload (the PDF is not tracked: reports/*.pdf is in .gitignore).
#   bash scripts/build_report.sh
# Needs pandoc (3.x) and a LaTeX installation with xelatex. Figures are read from chart/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${REPORT_PYTHON:-.venv/bin/python}
$PY scripts/sync_report_sections.py --check
$PY scripts/refresh_report_assets.py
# pandoc's own Markdown reader (not gfm): it wraps the wide pipe tables, with relative column widths taken from the
# number of dashes in each table's separator row. Images stay where they are in the text; their captions are the
# italic lines under them in report.md.
pandoc reports/report.md -o reports/report.pdf \
  --from markdown-implicit_figures+lists_without_preceding_blankline-blank_before_header-blank_before_blockquote \
  --pdf-engine=xelatex --resource-path=reports --filter scripts/report_links.py \
  -V geometry:margin=2.2cm -V fontsize=10pt -V colorlinks=true \
  -V title-meta="Forecasting Intraday Volatility from Trade and Quote Activity"
echo "wrote reports/report.pdf"
