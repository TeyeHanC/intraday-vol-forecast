# Forecasting Intraday Volatility from Trade and Quote Activity

IEOR E4525 final project (Fall 2026). Multi-asset comparison of regularized
regression and gradient-boosted trees for predicting short-horizon realized
volatility from one-minute trade, bid and ask data for 17 US equities.

**Read these first**

- [docs/GOALS.md](docs/GOALS.md): goals, milestones and what is done. Update it whenever status changes.
- [docs/DECISION_MATRIX.md](docs/DECISION_MATRIX.md): the design decisions D1-D20 in one table (choice, why, cost, status, which F rows implement it, who confirmed it; Chinese).
- [docs/QUESTIONS.md](docs/QUESTIONS.md): the question matrix. Open decisions, research questions mapped to experiments, and unanswered questions for the instructor.
- [docs/FEATURE_MATRIX.md](docs/FEATURE_MATRIX.md) ([中文版](docs/FEATURE_MATRIX.zh.md)): the feature (功能) matrix. Every capability with module, tests and status; predictor groups; the model x pipeline x horizon experiment grid.

## Task in one paragraph

For each asset and each minute `t` in regular trading hours, predict
`y = log(RV_{t,H} + eps)` for `H` in {5, 15, 30} minutes, where
`RV_{t,H} = sqrt(sum_{j=1..H} r_{t+j}^2)` and `r` is the one-minute log return.
Secondary task: classify whether `RV_{t,H}` is in the top decile of its
(training-period) distribution. Models: historical-volatility baseline,
Ridge/Lasso, XGBoost, each trained per asset, pooled, and pooled with asset
identifiers and normalized features. Validation is walk-forward in time with a
gap of at least `H` minutes, plus a leave-one-asset-out experiment.

**Working as a team:** read [CONTRIBUTING.md](CONTRIBUTING.md) ([中文](CONTRIBUTING.zh.md)). Every task starts from a row (F-id) of the feature matrix; branches, commits and PRs carry that id.

## Layout

```
src/intraday/    importable package (io, targets, features, validation, models, evaluation)
tests/           pytest tests, run on small synthetic data (no raw data needed)
scripts/         command-line entry points
notebooks/       exploration only; logic lives in src/
data/raw/        the 17 course CSVs (git-ignored)
data/interim/    parsed and merged per-asset minute bars (git-ignored)
data/processed/  feature matrices (git-ignored)
reports/         report sources and figures
docs/            goals, question matrix, decisions
```

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

macOS only: XGBoost needs the OpenMP runtime. The permanent fix is
`brew install libomp`. Without Homebrew's copy, `source scripts/env.sh` points
the loader at the copy inside a local conda install (edit the path if yours differs).

Put the raw CSVs from `intraday.zip` in `data/raw/` (one file per asset, for
example `data/raw/TSLA.csv`).

```bash
.venv/bin/python -m pytest
```

## Reproduce the results

```bash
bash scripts/run_all.sh        # tests, data profile, data set, validation runs, sweeps, tables and figures
```

Step by step (each is resumable or fast):

| Step | Command | Output |
|---|---|---|
| data profile | `python scripts/profile_data.py` | `docs/DATA_PROFILE.md` |
| data set | `python scripts/build_dataset.py` | `data/processed/`, `docs/DATASET_PROFILE.md` |
| validation runs | `python scripts/run_experiments.py` | `reports/results/` (one file per run) |
| sensitivity sweeps | `python scripts/run_sweeps.py` | `reports/results/sweeps_*.csv` |
| tables and figures | `python scripts/make_tables.py` | `reports/results/tables/`, `summary.md`, `chart/` (all figures) |
| final July test, once | `python scripts/run_final.py --confirm-frozen` | `reports/results/final/` |

The final test needs `reports/final_choice.json`: per horizon a `model`, a `pipeline`, optionally a `feature_set` (`ALL`, `T`, `TQ`, `W_short`, `W_long`; the window variant is part of the feature set) and an optional `clf` entry (`model`, `pipeline`; it uses the same feature set). Unknown fields are errors. The file is validated before anything is reserved, `--confirm-frozen` is required, and every attempt creates its own file under `reports/results/final/attempts/` before July is read and writes its outputs to its own folder. An ordinary run is refused whenever any attempt exists (finished or interrupted); a repeat needs `--allow-rerun`, and earlier attempts are never renamed or overwritten.
The report is `reports/report.md`; `bash scripts/build_report.sh` builds `reports/report.pdf` from it for the upload (needs pandoc and xelatex).
`python scripts/verify_evaluation.py` recomputes the targets, the baseline, the labels and the baseline's table numbers from the raw files with independent code and compares them with the committed tables (it changes nothing; see `docs/reviews/verification_2026-12-07.md`).
The Markdown report is `reports/report.md`; the canonical LaTeX source mirrored to Overleaf is `reports/overleaf/main.tex`. Regenerate the paper comparison and sweep plots with `python scripts/plot_paper_comparison.py` from archived tables (no model refits). The tested local dependency snapshot is `reports/local-review-environment.txt`; it does not identify the historical training environment.

## Workflow rules

- No row-level random splits anywhere. Only time-ordered folds with a gap.
- Every feature at time `t` uses information at or before `t` only.
- Scaling, feature selection and tuning are fit on the training part of each fold only.
- Logic goes in `src/intraday/`, not in notebooks.
- Small commits, one topic each. Record decisions in `docs/QUESTIONS.md`.
