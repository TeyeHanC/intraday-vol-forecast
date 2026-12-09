#!/usr/bin/env bash
# Reproduce everything except the final July test (run that once, by hand, after the team freezes its choices).
#   bash scripts/run_all.sh
# Needs data/raw/*.csv (17 files from intraday.zip) and the virtualenv from README.md.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/env.sh                       # macOS: libomp for XGBoost (harmless elsewhere)
PY=.venv/bin/python

$PY -m pytest -q                            # tests, incl. leakage checks
$PY scripts/profile_data.py                 # docs/DATA_PROFILE.md
$PY scripts/build_dataset.py                # data/processed/, docs/DATASET_PROFILE.md
$PY scripts/preflight.py                     # GO / NO-GO before the large run: identity, smoke run, rehearsal of the final path (about 10 minutes)
$PY scripts/run_experiments.py              # validation runs (resumable; about 1-2 hours on 8 cores)
$PY scripts/run_sweeps.py                   # RQ7 sensitivity sweeps
$PY scripts/make_tables.py                  # tables, figures, reports/results/summary.md
$PY scripts/refresh_report_assets.py         # paper Figure 2 and supplementary S11
echo "Validation stage done. Final test: write reports/final_choice.json, then"
echo "  $PY scripts/run_final.py --confirm-frozen"
