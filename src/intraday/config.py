"""Central configuration: paths, horizons and the validation design.

Values that are still open decisions are marked with the question id from
docs/QUESTIONS.md so they are easy to find and change in one place.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
INTERIM_DIR = ROOT / "data" / "interim"
PROCESSED_DIR = ROOT / "data" / "processed"

# The 17 assets in the course data set.
ASSETS = [
    "ABR", "AMZN", "ASML", "BA", "COIN", "GS", "NET", "NFLX", "NIO",
    "NKE", "NVDA", "TGP", "TSLA", "UAL", "UBS", "USX", "ZNGA",
]

# The data year, and the first instant that development work may NOT see. Everything before the final test
# (profiles, features, validation runs, sweeps, tables) is built from rows strictly before DEVELOPMENT_END;
# only scripts/run_final.py loads July (review R3).
DATA_YEAR = 2021
DEVELOPMENT_END = "2021-07-01"
FINAL_END = "2021-08-01"          # the final stage reads July and nothing after it

# Forecast horizons in minutes (from the project description).
HORIZONS = (5, 15, 30)

# Regular trading hours, US Eastern time.
RTH_START = "09:30"
RTH_END = "16:00"
TIMEZONE = "America/New_York"

# Q-D3: small constant inside log(RV + eps). Open; revisit after looking at RV.
EPS = 1e-8

# Q-D8: carry the last trade price forward inside a day when a minute has no trade bar.
# Leaving gaps would remove about 79% of the samples for ASML, 99% for USX and 100% for
# TGP (docs/DATA_PROFILE.md), because those names often have no trade in a minute.
FILL_GAPS = True

# Q-D4: gap (minutes) between end of train and start of validation.
# The project requires a gap of at least H; using the largest horizon is the
# safe default for every H.
GAP_MINUTES = max(HORIZONS)

# Q-D5: top-decile threshold for the classification task, fit on train only.
HIGH_VOL_QUANTILE = 0.90

# Walk-forward design from Table 1 of the project description.
# Months are calendar months of the data year. The year is read from the data.
FOLDS = [
    {"train_months": (1, 2), "val_month": 3},
    {"train_months": (1, 3), "val_month": 4},
    {"train_months": (1, 4), "val_month": 5},
    {"train_months": (1, 5), "val_month": 6},
]
FINAL_TEST = {"train_months": (1, 6), "val_month": 7}
