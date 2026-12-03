# Prompt for the independent code review (paste into Codex)

You are an independent reviewer. Review a student machine-learning project for correctness, leakage and compliance
with its written specification. Be skeptical: the code was written quickly by an AI assistant and has had no second reader.
Do not trust comments, docstrings, test names or the status columns in the docs; verify by reading code and running things.

## Where things are

- Repo: `/Volumes/TeyeSSD2/intraday_vol` (git, branch `main`). Raw data: `data/raw/*.csv` (git-ignored).
- Specification (the source of truth): `/Users/teye/Documents/Columbia/ML/proj/project/Intraday Trading/intraday_project.pdf`
  (extract with `pdftotext -layout`). Task: forecast `y = log(RV_{t,H} + eps)` for H = 5, 15, 30 minutes for 17 assets from one-minute
  trade/bid/ask bars, with ridge/lasso and XGBoost against a historical-volatility baseline, three training pipelines
  (per asset, pooled, pooled with asset ids and normalized features), walk-forward validation with a gap, leave-one-asset-out,
  and a top-decile classification task.
- Read first: `README.md`, `CONTRIBUTING.md`, `docs/GOALS.md` (requirement tracker), `docs/FEATURE_MATRIX.md` (capabilities F01-F35),
  `docs/QUESTIONS.md` (design decisions D1-D18 and data checks X*), `docs/DATA_PROFILE.md`, `docs/DATASET_PROFILE.md`.
- Code: `src/intraday/` = `io.py`, `targets.py`, `validation.py`, `features.py`, `cross_asset.py`, `dataset.py`, `models.py`, `pipelines.py`,
  `evaluation.py`, `runs.py`; scripts in `scripts/`; tests in `tests/`.

## Hard rules of the project (a violation is a blocker)

1. No random row-level splits anywhere. Time-ordered folds with a gap of at least H minutes between training end and validation start.
2. A predictor at time `t` may use data at or before `t` only. Bar `t` is labelled by the start of the minute and is known at the end of that minute;
   the target at `t` uses returns `t+1 .. t+H`.
3. Everything that is fit (scaling, imputation, per-asset normalization, thresholds, hyperparameters, regime cut points, time-of-day baselines)
   uses training rows of the fold only.
4. The July test set (`validation.final_fold`) is untouched until choices are frozen. **Do NOT run `scripts/run_final.py`.**
5. Models are compared on the same rows.

## Constraints for you

- **Read-only.** Do not edit, delete or move any file in the repo, except that you may create exactly one new file:
  `docs/reviews/codex_review_2026-12-02.md` (your report). Put proposed fixes in the report as diffs; do not apply them.
- A long job is running in the background: `scripts/run_experiments.py` writes into `reports/results/`. Do **not** run
  `run_experiments.py`, `run_sweeps.py`, `make_tables.py` or `build_dataset.py`, and do not touch `reports/results/` or `data/processed/`.
  You may read them.
- You may run the tests. On macOS XGBoost needs the OpenMP library, so run:
  `cd /Volumes/TeyeSSD2/intraday_vol && source scripts/env.sh && .venv/bin/python -m pytest -q`
  (use the repo's `.venv`; do not install packages; do not use `nohup`, which strips the needed environment variable).
- You may write throwaway scripts that import `src/intraday` but save them outside the repo (for example in a temp directory) and keep them read-only
  with respect to the repo.
- Do not use the network.

## What to review, in this order

1. **Leakage and timing** (highest priority). For each of `features.py`, `cross_asset.py`, `targets.py`, `dataset.py`, `pipelines.py`,
   `evaluation.py`, `models.py`: can any value used for a prediction at `t` depend on bars after `t`, on validation-period rows, on validation targets,
   or on the held-out asset (leave-one-asset-out)? Check especially:
   - `features._tod_baseline` (time-of-day volume baseline from prior days), `_roll_*` window edges and `_shift` (off-by-one), partial windows at the open;
   - `features.quote` (forward-filled quotes, treatment of crossed quotes, `q_age`), `features.activity` (zero-fill of volume on missing minutes, `mins_since_trade`);
   - `targets.future_rv` / `log_returns` (window `t+1..t+H`, day boundaries, forward-filled prices) and `fill_price_within_day`;
   - `cross_asset.cross_asset_features` (exclusion of the asset itself; the `exclude` pool in leave-one-asset-out; assets absent at a minute);
   - `pipelines.AssetNormalizer`, `_labels` (top-decile threshold), `run_fold` (`pooled_ids`, `per_asset`), `run_loao`;
   - `models.inner_split`, the tuning subsampling, XGBoost early stopping on the inner block and the `n_estimators * 1.15` refit;
   - `evaluation.market_regime` (cut points) and how `make_tables.py` uses it.
2. **Validation design**: `validation.make_folds`, `split_masks` (the gap, time zone handling, month boundaries), and that every script uses only
   folds 1-4. Confirm nothing outside `scripts/run_final.py` can reach the final fold.
3. **Metrics**: `evaluation.py` against the definitions in the specification and in `reports/report.md` section 6. QLIKE scale and floors, OOS R2
   relative to the baseline, Spearman, PR-AUC, recall at flag rate, calibration/ECE/Brier; behaviour with `rv = 0`, NaNs and a single class.
4. **Comparison fairness**: `scripts/make_tables.py` common-row logic (`common`, `group_common`), per-asset skipping rules, and whether any number
   in `reports/results/summary.md` or `tables/` (if present) is computed on different rows for different models.
5. **Data handling**: `io.py` (block parsing by column position, two timestamp formats, time zone, DST, duplicates, RTH filtering, minute grid) against the
   raw files, using `docs/DATA_PROFILE.md` as a cross-check on at least three assets of your choice.
6. **Specification coverage**: go through `docs/GOALS.md` "Requirement tracker" and the PDF line by line. List every requirement that is missing, only
   partly done, or marked DONE but not actually done.
7. **Tests**: are the tests able to fail? Look for vacuous assertions, tests that re-implement the code under test, and untested branches in the leakage-critical code.
   Try mutations in a scratch copy of the code (outside the repo) to see whether the tests catch them, for example: shift a rolling window by one bar,
   use `bfill` instead of `ffill`, fit the normalizer on all rows, put the held-out asset back into the cross-asset pool.
8. **Statistics and ML practice**: eps and zero-RV rows (decision D3), carry-forward of missing minutes (D8), imputation, scaling, hyperparameter grids
   (is Lasso/XGBoost tuning able to pick an edge value?), early stopping on a validation block that is also a differently-distributed period, class threshold drift
   (the top-decile cut-off is fixed from training, so the validation positive rate can be far from 10%).
9. **Docs vs code**: places where `FEATURE_MATRIX.md`, `QUESTIONS.md`, `GOALS.md` or `report.md` claim something the code does not do.

## How to report

Write `docs/reviews/codex_review_2026-12-02.md` with:

1. **Verdict** in three lines: can the validation numbers be trusted as they are; what must be fixed before the final test; what is optional.
2. **Findings table**, most severe first. Columns: `ID` (R1, R2, ...), `severity` (blocker / major / minor / nit), `F-id` (from `docs/FEATURE_MATRIX.md`),
   `file:line`, `what is wrong`, `concrete failing example or evidence` (a small reproduction you ran, with its output), `why it matters`, `suggested fix` (diff).
   Only report a leakage or correctness problem as a blocker if you have a concrete scenario or a reproduction; mark guesses as "suspicion".
3. **Checked and fine**: the things you verified are correct, so we know what was covered.
4. **Spec coverage gaps** from item 6.
5. **Mutation results** from item 7 (what you broke, whether a test failed).
6. **Questions for the team** (decisions D1-D18 you think are wrong or risky, with a recommendation).
7. The exact commands you ran and the commit you reviewed (`git rev-parse HEAD`).

Keep it factual and short per finding. Do not praise. Do not rewrite the project. Do not propose new features beyond what the specification requires.
