# Feature matrix / 功能矩阵

Three matrices. Update status in the same commit that changes the code.
Status: `OPEN`, `WIP`, `DONE`. Owner is blank until the team splits the work.

**Workflow: no work starts without a row here. Branches, commits (`[F11] feat: ...`) and PRs carry the F-id; the PR sets the row to DONE. See [../CONTRIBUTING.md](../CONTRIBUTING.md).** F01-F10 were done before this workflow existed, so their commits are listed by hand in `Done in`.

- **A. Capability matrix**: every function the project must have, with its module, tests and the questions it serves.
- **B. Predictor-group matrix**: the feature groups of the project description, which data each needs, which models and ablations use them.
- **C. Experiment grid**: models x training pipelines x horizons, so nothing in the comparison is forgotten.

Chinese version (generated, read-only): [FEATURE_MATRIX.zh.md](FEATURE_MATRIX.zh.md).
Related: [GOALS.md](GOALS.md) (milestones and requirement tracker), [QUESTIONS.md](QUESTIONS.md) (research questions R*, decisions D*).

---

## A. Capability matrix

| ID | Capability | Spec section | Module / function | Input -> output | Tests | Serves | Owner | Status | Done in |
|----|------------|--------------|-------------------|-----------------|-------|--------|-------|--------|---|
| F01 | Parse trade, bid, ask blocks separately by column position | 3 | `io.read_blocks` | raw CSV -> 3 frames | `test_io` | all | | DONE | 549e36b |
| F02 | Parse both timestamp formats, drop duplicates | 3 | `io.parse_timestamps` | strings -> datetimes | `test_io` | all | | DONE | 549e36b |
| F03 | Merge blocks on timestamp, Eastern time zone | 3 | `io.merge_blocks` | 3 frames -> 1 frame | `test_io` | all | | DONE (needs review) | 549e36b |
| F04 | RTH minute grid, explicit missing minutes | 3 | `io.to_rth_grid`, `io.load_asset` | merged -> grid per asset | `test_io` | all | | DONE (needs review) | 549e36b |
| F05 | Data profile for the 17 files | 3 | `scripts/profile_data.py` | raw -> `DATA_PROFILE.md` | run on real data | D8, D16, D17 | | DONE (needs review) | d7eb526 |
| F06 | One-minute log return, future RV, log RV target | 2 | `targets.build_targets` | grid -> ret_1, rv_H, y_H | `test_targets`, `test_validation` | RQ1-RQ4 | | DONE (needs review) | 47d52df |
| F07 | Gap policy (carry last price forward inside a day) | 3 | `targets.fill_price_within_day`, `config.FILL_GAPS` | price -> price | `test_targets` | D8 | | DONE (needs review) | d7eb526 |
| F08 | Top-decile label with train-only threshold | 2 | `targets.top_decile_threshold`, `high_vol_label` | rv -> 0/1 | `test_targets` | RQ5 | | DONE | 47d52df |
| F09 | Walk-forward folds with gap at least H | 6 | `validation.make_folds`, `final_fold`, `split_masks` | times -> train/val masks | `test_validation` | all | | DONE | 47d52df |
| F10 | Leave-one-asset-out generator | 6 | `validation.leave_one_asset_out` | assets -> (train set, held out) | `test_validation` | RQ3 | | DONE | 47d52df |
| F11 | Price and volatility predictors | 4.1 | `features.price_vol` | grid -> columns | | RQ1, RQ2 | Claude | DONE (needs review) | commit tagged `[F11]` |
| F12 | Trading-activity predictors | 4.2 | `features.activity` | grid -> columns | | RQ1, RQ2 | Claude | DONE (needs review) | commit tagged `[F12]` |
| F13 | Quote and liquidity predictors | 4.3 | `features.quote` | grid -> columns | | RQ2 | Claude | DONE (needs review) | commit tagged `[F13]` |
| F14 | Calendar and time-of-day predictors | 4.4 | `features.calendar` | index -> columns | | RQ4 | Claude | DONE (needs review) | commit tagged `[F14]` |
| F15 | Cross-asset predictors (mean of the other 16) | 4.4 | `cross_asset.cross_asset_features` | all grids -> columns | | RQ1, RQ3 | Claude | DONE (needs review) | commit tagged `[F15]` |
| F16 | Assemble and cache the feature matrix per asset and horizon | 3, 4 | `dataset.build_own_from_grid`, `dataset.load_own`, `dataset.attach_cross`, `data/processed/` | grids -> parquet | feature leakage test | all | Claude | DONE (needs review) | commit tagged `[F16]` |
| F17 | Leakage test for every feature (value at t unchanged if data after t is edited) | 3 | `test_features.py`, `test_cross_asset.py`, `test_dataset.py` | | itself | all | Claude | DONE (needs review) | commit tagged `[F17]` |
| F18 | Historical-volatility baseline | 5 | `models.HistoricalVol` | past RV -> forecast | | RQ1 | Claude | DONE (needs review) | commit tagged `[F18]` |
| F19 | Ridge and Lasso, alpha chosen inside the fold | 5 | `models.fit_regressor` (ridge, lasso) | X, y -> model | | RQ1, RQ7 | Claude | DONE (needs review) | commit tagged `[F19]` |
| F20 | XGBoost regressor, tuned inside the fold | 5 | `models.fit_regressor` (xgb) | X, y -> model | | RQ1, RQ7 | Claude | DONE (needs review) | commit tagged `[F20]` |
| F21 | Classifiers for the top-decile task (regularized logistic, XGBoost) | 2, 7 | `models.fit_classifier` | X, label -> model | | RQ5 | Claude | DONE (needs review) | commit tagged `[F21]` |
| F22 | Pipeline: separate model per asset | 5 | `pipelines.run_fold` (per_asset) | folds -> predictions | | RQ3 | Claude | DONE (needs review) | commit tagged `[F22]` |
| F23 | Pipeline: single pooled model | 5 | `pipelines.run_fold` (pooled) | folds -> predictions | | RQ3 | Claude | DONE (needs review) | commit tagged `[F23]` |
| F24 | Pipeline: pooled with asset ids and per-asset normalized features | 5 | `pipelines.run_fold` (pooled_ids) | folds -> predictions | | RQ3 | Claude | DONE (needs review) | commit tagged `[F24]` |
| F25 | Leave-one-asset-out runs | 6 | `pipelines.run_loao` | assets -> predictions | | RQ3 | Claude | DONE (needs review) | commit tagged `[F25]` |
| F26 | Regression metrics: MAE, RMSE (log vol), OOS R2 vs baseline, QLIKE, rank correlation | 7 | `evaluation.regression_metrics` | y, yhat -> numbers | | RQ1-RQ4 | Claude | DONE (needs review) | commit tagged `[F26]` |
| F27 | Classification metrics: PR-AUC, recall in top decile, calibration | 7 | `evaluation.classification_metrics` | label, prob -> numbers | | RQ5 | Claude | DONE (needs review) | commit tagged `[F27]` |
| F28 | Slicing by asset, horizon, time of day, market regime | 7 | `evaluation.slice_metrics` | predictions -> tables | | RQ4 | Claude | DONE (needs review) | commit tagged `[F28]` |
| F29 | Experiment runner that saves predictions and metrics per run | 6, 7 | `scripts/run_experiments.py` | config -> `reports/results/` | | all | Claude | DONE (needs review) | commit tagged `[F29]` |
| F30 | Tables and figures for the report | 7, 8 | `scripts/make_tables.py` | results -> `chart/` | | all | Claude | DONE (needs review) | commit tagged `[F30]` |
| F31 | Final run on the untouched July set | 6 | `scripts/run_final.py` | frozen choices -> final table | | all | Claude | DONE (needs review) | commit tagged `[F31]` (script written, NOT run) |
| F32 | Report with the four findings and the concept explanations | 8 | `reports/` | | | all | Claude | WIP (results and sweeps written; team contributions and the final July test pending) |  |
| F33 | Submission package: README to run everything, clean code | upload | `README.md` | | | upload | Claude | WIP |  |
| F34 | Team workflow: contributing guide, PR template, commit template, progress summary from the matrix and `[F##]` tags | all | `CONTRIBUTING.md`, `.github/pull_request_template.md`, `.gitmessage`, `scripts/matrix_status.py` | matrix + git log -> `docs/PROGRESS.md` | `test_matrix_status` | summarizing work | | DONE | commit tagged `[F34]` |
| F35 | Chinese version of the feature matrix (status columns generated from this file) and Chinese work steps | all | `scripts/sync_zh_matrix.py`, `docs/zh/`, `docs/FEATURE_MATRIX.zh.md`, `CONTRIBUTING.zh.md` | this matrix -> `docs/FEATURE_MATRIX.zh.md` | `test_zh_matrix_sync` | team usability | | DONE | commit tagged `[F35]` |
| F36 | Development vs final data stage (July is never loaded for validation work); cache and run identity include a data and code version | 6 | `config.DEVELOPMENT_END`, `io.load_asset(end_before=)`, `dataset.load_own(stage=)`, `runs` version | stage + version -> cache and run files | `test_stage_and_version` | R3, R12 | Claude | DONE (needs review) | commit tagged `[F36]` |
| F37 | Raw data fixes: floor second-offset quote bars to their minute; minutes after a file's last observed bar are outside the session | 3 | `io.read_blocks`, `io.to_rth_grid`, `targets.build_targets` | raw CSV -> grid with `in_session` | `test_io`, `test_targets` | R6, R7 | Claude | DONE (needs review) | commit tagged `[F37]` |
| F38 | Fold-fitted preparation: time-of-day volume baseline, per-asset normalization and class thresholds fitted on the fit rows only, including inside the inner tuning split | 5, 6 | `prep.FoldPrep`, `models.fit_*(prepare=)`, `pipelines` | train rows -> transformed X, labels | `test_prep`, `test_pipelines` | R1, R2 | Claude | DONE (needs review) | commit tagged `[F38]` |
| F39 | Model robustness: keep all-missing predictors, single-class classifier fallback, wider tuning grids, use the picked tree count | 5 | `models.py` |  | `test_models` | R8, R13 | Claude | DONE (needs review) | commit tagged `[F39]` |
| F40 | Fair tables: complete comparison groups only, regime cut points from eligible training rows, classification slices, metric edge cases | 7 | `make_tables.py`, `evaluation.py` | runs -> tables | `test_make_tables`, `test_evaluation` | R4, R5, R9, R11 | Claude | DONE (needs review) | commit tagged `[F40]` |
| F41 | E6 window-size experiment; D8 sensitivity (strict vs carry-forward); full-window-baseline sensitivity | 4, 5 | `features.WindowConfig`, `run_experiments.py` |  | `test_features` | R10, R7 | Claude | DONE (needs review) | commit tagged `[F41]` |
| F42 | Documentation synchronized with the code; written response to the independent review | all | `docs/reviews/response_2026-12-02.md`, `docs/*`, `reports/report.md` |  |  | R14 | Claude | DONE (needs review) | commit tagged `[F42]` |
| F43 | Time-of-day volume baseline: historical fit rows use only earlier fit days, scoring rows use the frozen full fit reference; normalization fit on that same feature | 4.2, 6 | `prep.FoldPrep`, `pipelines._fit_predict` | fit rows -> X | `test_prep` | R15 | Claude | DONE (needs review) | commit tagged `[F43]` |
| F44 | Parser applies the development cutoff before numeric parsing, duplicate handling and counters; minute collisions keep the chronologically last bar | 3, 6 | `io.read_blocks`, `io.load_asset` | raw CSV -> blocks | `test_io`, `test_stage_and_version` | R17, R24 | Claude | DONE (needs review) | commit tagged `[F44]` |
| F45 | One shared comparison helper: same keys, finite in all models, identical reference columns, canonical order, empty groups skipped; used by tables and the final scorer | 7 | `evaluation.common_predictions`, `make_tables.py`, `run_final.py` | frames -> aligned frames | `test_evaluation`, `test_make_tables`, `test_run_final` | R16, R23 | Claude | DONE (needs review) | commit tagged `[F45]` |
| F46 | Run and data identity: validation code and raw-file fingerprint in the hashes, atomic payload writes, generated tables cleared and stamped | 6 | `version.py`, `runs.py`, `make_tables.py` |  | `test_stage_and_version` | R18 | Claude | DONE (needs review) | commit tagged `[F46]` |
| F47 | Sweeps repaired on `FoldPrep`; the final script validates the frozen choice before reserving, loads the frozen window data set, and archives markers under unique names | 6, 7 | `run_sweeps.py`, `run_final.py` |  | `test_run_final`, `test_sweeps` | R19, R20 | Claude | DONE (needs review) | commit tagged `[F47]` |
| F48 | Price-derived predictors respect the session mask; audit field with the true count of baseline returns; no 10-tree floor; tests that fail when a prepare callback result is discarded | 3, 7 | `features.price_vol`, `targets.build_targets`, `models.py`, `make_tables.py` |  | `test_features`, `test_targets`, `test_models` | R21, R22, R13 | Claude | DONE (needs review) | commit tagged `[F48]` |
| F49 | Corrected smoke-run narrative, report and response wording, README rerun note | all | `docs/reviews/`, `reports/report.md`, `README.md` |  |  | R25, R24, R14 | Claude | DONE (needs review) | commit tagged `[F49]` |
| F50 | As-of predictors: price-derived predictors and peers never depend on records after t (the session flag only decides whether a LABEL exists); final stage bounded at the end of July | 3, 6 | `features.price_vol`, `dataset.load_own`, `config.FINAL_END` |  | `test_features`, `test_dataset` | R26 | Claude | DONE (needs review) | commit tagged `[F50]` |
| F51 | Append-only attempt ledger for the final test (one exclusive file and one output folder per attempt, history honoured by the guard) and a strict choice schema | 6 | `scripts/run_final.py`, `README.md` |  | `test_run_final` | R27, R31 | Claude | DONE (needs review) | commit tagged `[F51]` |
| F52 | Comparison integrity: complete schema, exact discrete audit fields, tight tolerance on continuous references, leave-one-asset-out aligned across every displayed model | 7 | `evaluation.common_predictions`, `make_tables.py` |  | `test_evaluation`, `test_make_tables` | R28, R32 | Claude | DONE (needs review) | commit tagged `[F52]` |
| F53 | Content identity: raw-file hashes and dependency versions pinned once per process, payload checksum in the run metadata, summary and sweep outputs published as one generation | 6 | `version.py`, `runs.py`, `make_tables.py`, `run_sweeps.py` |  | `test_stage_and_version` | R29, R30 | Claude | DONE (needs review) | commit tagged `[F53]` |
| F54 | Integration tests at the real forecaster boundary (matrices handed to the fitter, discrete reference fields, interrupted marker rotation) | 6, 7 | `tests/` |  | `test_pipelines`, `test_evaluation`, `test_run_final` | mutation survivors | Claude | DONE (needs review) | commit tagged `[F54]` |
| F55 | Documentation of the remaining assumptions: frozen versus historical baseline, tie policy at the flag cutoff, July exposure wording, missing bar is not proof of no trade | all | `reports/report.md`, `docs/` |  |  | R33 | Claude | DONE (needs review) | commit tagged `[F55]` |
| F56 | Holdout story: what was exposed, what it influenced (checked against the first profile in git history), what changed, what cannot be undone, and a draft disclosure | 6 | `docs/HOLDOUT_STORY.md`, `reports/report.md` |  |  | I7 | Claude | DONE (needs review) | commit tagged `[F56]` |
| F57 | Final-run readiness: rehearsal of the final scoring path on June development data, a frozen-choice proposal and a prompt for an independent runner (Codex) | 6 | `docs/CODEX_FINAL_RUN_PROMPT.md`, `scripts/run_final.py` |  |  | final July test | Claude | WIP (rehearsal on June data passed; the choice is not frozen yet and the final run has not happened) | |
| F58 | Pre-flight gate before large runs: an independent runner re-checks tests, a smoke run, the rehearsal of the final path and the run identity before the big execution; the fix flow is locate, update the matrix, modify, rerun | 6 | `CONTRIBUTING.md`, `scripts/rehearse_final.py`, `docs/CODEX_FIX_AND_RERUN_PROMPT.md` | | | process | Claude | DONE (needs review) | commit tagged `[F58]` |

---

## B. Predictor-group matrix

Every predictor at time `t` may use data at or before `t` only. "Trade", "Bid/Ask" and "Other assets" say which data the group needs.
Ablation sets are for experiment E2 (RQ2): `T` = trade only, `TQ` = trade + quote, `ALL` = trade + quote + cross-asset.

| Group | Predictors (project description) | Needs | Windows to try (D7, E6) | Baseline | Ridge/Lasso | XGBoost | Ablation sets | Functions | Status |
|-------|----------------------------------|-------|-------------------------|----------|-------------|---------|---------------|-----------|--------|
| P1 Price and volatility | log returns over 1, 5, 15, 30 min; realized volatility over the same windows; rolling high-low range; distance from recent highs and lows; short/long volatility ratios | Trade | 1, 5, 15, 30, 60 | uses only past RV over the last H | yes | yes | T, TQ, ALL | F11 | OPEN |
| P2 Trading activity | volume, dollar value, ticks; rolling totals and averages; volume acceleration; volume divided by the asset's typical volume at the same time of day | Trade | 5, 15, 30, 60 | no | yes | yes | T, TQ, ALL | F12 | OPEN |
| P3 Quote and liquidity | relative spread (ask - bid) / mid; spread change; rolling spread statistics; midpoint returns; bid-versus-ask activity imbalance | Bid/Ask | 5, 15, 30 | no | yes | yes | TQ, ALL | F13 | OPEN |
| P4 Calendar | minutes since open; day of week; flexible time-of-day terms (bucket dummies or splines) | none | n/a | no | yes | yes | T, TQ, ALL | F14 | OPEN |
| P5 Cross-asset | contemporaneous mean return and mean realized volatility of the other 16 assets (target asset excluded) | Other assets | 1, 5, 15, 30 | no | yes | yes | ALL | F15 | OPEN |
| P6 Asset identity (pipeline 3 only) | asset id (one-hot or category) and per-asset normalized versions of P1-P3 | Train-fold statistics | n/a | no | yes | yes | ALL | F24 | OPEN |
| P7 Gap flag | `trade_missing`, minutes since last trade (needed because gaps are carried forward, D8) | Trade | n/a | no | yes | yes | T, TQ, ALL | F12 | OPEN |

Rules that apply to every group: no value at `t` may depend on any bar after `t`; scaling and normalization statistics come from the
training part of the fold only; missing values are handled the same way for train and validation.

---

## C. Experiment grid

Regression target `y = log(RV + eps)`. One cell is one fitted model per fold (4 validation folds, plus the final test at the end).
Per-asset pipeline means 17 fits per cell.

| Model | Pipeline | H = 5 | H = 15 | H = 30 | Notes |
|-------|----------|-------|--------|--------|-------|
| Historical-vol baseline | none (no fit) | OPEN | OPEN | OPEN | reference for OOS R2 |
| Ridge | per-asset | OPEN | OPEN | OPEN | alpha by validation |
| Ridge | pooled | OPEN | OPEN | OPEN | |
| Ridge | pooled + ids | OPEN | OPEN | OPEN | |
| Lasso | per-asset | OPEN | OPEN | OPEN | record selected features per fold |
| Lasso | pooled | OPEN | OPEN | OPEN | |
| Lasso | pooled + ids | OPEN | OPEN | OPEN | |
| XGBoost | per-asset | OPEN | OPEN | OPEN | tune trees, learning rate, depth, min child weight, subsampling, L1/L2 |
| XGBoost | pooled | OPEN | OPEN | OPEN | |
| XGBoost | pooled + ids | OPEN | OPEN | OPEN | |
| Lasso and XGBoost | leave-one-asset-out | not run | June, fold 4 | not run | RQ3 transfer test (H = 15 only) |

Add-on grids:

| Experiment | What varies | Fixed | Status |
|------------|-------------|-------|--------|
| E2 ablation (RQ2) | predictor set T, TQ, ALL | Lasso and XGBoost, pooled + ids, all H | run_experiments `e2` |
| E5 classification (RQ5) | logistic vs XGBoost classifier vs rule from past RV | top-decile label, pooled + ids, all H; sliced by asset, time of day and regime | run_experiments `e5` |
| E6 windows (RQ6) | rolling-window sets short / base / long | Lasso and XGBoost, pooled + ids, H = 15 | run_experiments `e6` |
| D8 sensitivity | all rows vs rows whose target window has no no-trade minute (strict) | the E1 predictions, scored again (no retraining; models were trained with carry-forward labels) | `e1_summary_strict.csv` |
| D17 sensitivity | all 17 assets vs without TGP and USX | the E1 predictions, scored again (no retraining) | `e1_summary_excl_illiquid.csv` |
