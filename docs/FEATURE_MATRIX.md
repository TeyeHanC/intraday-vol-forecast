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

## A0. Invariants (true for every row below, not a function to build)

The capability table lists things to build. These are the rules that every one of those things must obey. They were missing at the start: the requirement "final July test untouched" was attached to one script (`run_final.py`),
so nothing checked the loaders and profiles, and the first profiles read July (see `docs/HOLDOUT_STORY.md`). A capability that touches loading, features, fitting or scoring must name the invariants it falls under before it is built,
and each invariant below must be enforced by named tests (checked by `tests/test_invariants.py`).

| Invariant | What must always be true | Enforced by | Applies to |
|---|---|---|---|
| INV1 holdout boundary | Nothing used before the one final test reads a row dated on or after 2021-07-01 or reports a number computed from one; the final stage reads July and nothing after it | `test_development_stage_never_loads_the_final_month`, `test_rows_after_the_cutoff_cannot_change_anything_that_is_reported`, `test_the_final_stage_stops_at_the_end_of_july`, `test_only_validation_folds_are_used_never_the_final_test` | F01-F05, F16, F29, F30, F36, F44 |
| INV2 as-of predictors | A predictor at minute t uses data at or before t only (no later bar, no later record, no flag that depends on later records) | `test_features_at_t_do_not_depend_on_later_bars`, `test_appending_a_later_session_never_changes_an_earlier_predictor_or_peer_value`, `test_predictors_do_not_use_the_session_flag`, `test_predictors_do_not_use_future_bars_end_to_end` | F11-F15, F48, F50 |
| INV3 fit rows only | Everything fitted from data (models, scaling, normalization, thresholds, baselines, tuning choices) uses the fit rows of its fold only, also inside the inner tuning split | `test_nothing_outside_the_fit_rows_changes_what_is_fitted`, `test_a_training_rows_baseline_never_uses_later_bars`, `test_validation_rows_cannot_change_the_training_matrix_or_the_candidate_matrices`, `test_predictions_do_not_depend_on_validation_targets` | F18-F25, F38, F43 |
| INV4 same rows | Models that are compared are scored on exactly the same rows, with the same references | `test_common_predictions_requires_identical_finite_rows_for_every_model`, `test_a_comparison_missing_a_planned_run_is_not_built`, `test_final_scorer_scores_baseline_and_model_on_the_same_rows_even_if_one_prediction_is_nonfinite` | F26-F28, F30, F40, F45, F52 |
| INV5 one look | The final test is looked at once: the choice is frozen and validated first, every attempt is recorded, and an ordinary rerun is refused | `test_refuses_a_second_run_unless_allowed`, `test_an_interrupted_explicit_rerun_cannot_reopen_the_one_look_rule`, `test_an_empty_or_invalid_frozen_choice_is_refused_before_anything_is_reserved`, `test_two_simultaneous_ordinary_runs_cannot_both_be_approved` | F31, F47, F51, F62 |
| INV6 results match their code and data | A saved result is reused only if it was made by the current code, libraries and raw files, and its payload is intact | `test_a_run_made_by_older_code_is_not_reused`, `test_a_substituted_payload_with_the_same_row_count_is_rejected`, `test_the_identity_is_pinned_for_the_life_of_a_process` | F16, F29, F36, F46, F53 |
| INV7 time-ordered validation | No random row splits; training ends at least H minutes before validation starts | `test_train_always_precedes_validation_by_at_least_the_gap`, `test_a_gap_shorter_than_the_horizon_is_refused` | F09, F10, F22-F25 |
| INV8 scoring month cannot change training | Whether the scoring month is present must not change any training row: the training rows of the final data set equal the development data set exactly, and an early session end cannot turn into labels once later records are loaded | `test_training_rows_must_be_identical_across_stages`, `test_a_changed_training_label_is_refused` | F04-F07, F16, F31, F37, F50, F61 |

### A0b. Proposed invariants (from the independent audit of 2026-12-03; not yet enforced, so they are not in the table above)

| Proposed | Idea | Status |
|---|---|---|
| INV9 calendar, minute labels and time zone | Every minute record has a declared exchange, time zone, start-or-end convention, regular hours and expected trading days | proposed; a whole-day-gap check against the NYSE calendar is now a diagnostic in the data profile (F63); the time-zone and bar-label conventions remain unproven assumptions (D10, I8) |
| INV10 coverage and label validity | Known non-trading, three-block outages and file interruptions must not be turned into zero returns | partly: a file's last session is masked for labels (F37); other outages cannot be identified from the exports (see I8); the 5/5 and 6/3-6/4 gaps are documented (F63) |
| INV11 units, scales and valid values | Prices, returns, volatility, targets and metrics have stated units; zero floors, binary labels and tie rules are fixed | proposed; many of these are tested individually |
| INV12 complete comparison contract | All outputs share (asset, time, fold, horizon, task), the target and the baseline, and use one eligibility mask | covered by INV4 for the shipped tables; the shared eligibility mask for every subset sensitivity is proposed |
| INV13 atomic one look | A single global first-approval lock; an interrupted attempt is never withdrawn | enforced since F62 (INV5) |
| INV14 traceable, consistent publication | Data snapshot, calendar, code, libraries, parameters, window, seeds and prediction digests reproducible; reports consume results of one generation only | covered by INV6; the development identity still hashes the whole raw files including later bytes, which is conservative and was kept (see the audit response) |

## A. Capability matrix

| ID | Capability | Spec section | Module / function | Input -> output | Tests | Serves | Owner | Status | Done in |
|----|------------|--------------|-------------------|-----------------|-------|--------|-------|--------|---|
| F01 | Parse trade, bid, ask blocks separately by column position | 3 | `io.read_blocks` | raw CSV -> 3 frames | `test_io` | all | | DONE | 549e36b |
| F02 | Parse both timestamp formats, drop duplicates | 3 | `io.parse_timestamps` | strings -> datetimes | `test_io` | all | | DONE | 549e36b |
| F03 | Merge blocks on timestamp, Eastern time zone | 3 | `io.merge_blocks` | 3 frames -> 1 frame | `test_io` | all | | DONE (needs review) | 549e36b |
| F04 | RTH minute grid, explicit missing minutes | 3 | `io.to_rth_grid`, `io.load_asset` | merged -> grid per asset | `test_io` | all | | DONE (needs review) | 549e36b |
| F05 | Data profile for the 17 files | 3 | `scripts/profile_data.py` | raw -> `DATA_PROFILE.md` | run on real data | D8, D16, D17 | Codex | DONE | PR #4; data/paper review 2026-12-07 |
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
| F16 | Assemble and cache the feature matrix per asset and horizon | 3, 4 | `dataset.build_own_from_grid`, `dataset.load_own`, `dataset.attach_cross`, `data/processed/` | grids -> parquet | feature leakage test | all | Codex | DONE | PR #4; data/paper review 2026-12-07 ; PR #5 finite eligibility / marker restoration |
| F17 | Leakage test for every feature (value at t unchanged if data after t is edited) | 3 | `test_features.py`, `test_cross_asset.py`, `test_dataset.py` | | itself | all | Claude | DONE (needs review) | commit tagged `[F17]` |
| F18 | Historical-volatility baseline | 5 | `models.HistoricalVol` | past RV -> forecast | | RQ1 | Claude | DONE (needs review) | commit tagged `[F18]` |
| F19 | Ridge and Lasso, alpha chosen inside the fold | 5 | `models.fit_regressor` (ridge, lasso) | X, y -> model | | RQ1, RQ7 | Claude | DONE (needs review) | commit tagged `[F19]` |
| F20 | XGBoost regressor, tuned inside the fold | 5 | `models.fit_regressor` (xgb) | X, y -> model | | RQ1, RQ7 | Claude | DONE (needs review) | commit tagged `[F20]` |
| F21 | Classifiers for the top-decile task (regularized logistic, XGBoost) | 2, 7 | `models.fit_classifier` | X, label -> model | | RQ5 | Claude | DONE (needs review) | commit tagged `[F21]` |
| F22 | Pipeline: separate model per asset | 5 | `pipelines.run_fold` (per_asset) | folds -> predictions | | RQ3 | Claude | DONE (needs review) | commit tagged `[F22]` |
| F23 | Pipeline: single pooled model | 5 | `pipelines.run_fold` (pooled) | folds -> predictions | | RQ3 | Claude | DONE (needs review) | commit tagged `[F23]` |
| F24 | Pipeline: pooled with asset ids and per-asset normalized features | 5 | `pipelines.run_fold` (pooled_ids) | folds -> predictions | | RQ3 | Claude | DONE (needs review) | commit tagged `[F24]` |
| F25 | Leave-one-asset-out runs | 6 | `pipelines.run_loao` | assets -> predictions | | RQ3 | Claude | DONE (needs review) | commit tagged `[F25]` |
| F26 | Regression metrics: MAE, RMSE (log vol), OOS R2 vs baseline, QLIKE, rank correlation | 7 | `evaluation.regression_metrics` | y, yhat -> numbers | `test_evaluation`, `test_metrics_reference` | RQ1-RQ4 | Claude | DONE (needs review; numbers recomputed independently on 2026-12-07, `docs/reviews/verification_2026-12-07.md`) | commit tagged `[F26]` |
| F27 | Classification metrics: PR-AUC, recall in top decile, calibration | 7 | `evaluation.classification_metrics` | label, prob -> numbers | `test_evaluation`, `test_metrics_reference` | RQ5 | Claude | DONE (needs review; numbers recomputed independently on 2026-12-07, `docs/reviews/verification_2026-12-07.md`) | commit tagged `[F27]` |
| F28 | Slicing by asset, horizon, time of day, market regime | 7 | `evaluation.slice_metrics` | predictions -> tables | `test_evaluation`; `scripts/verify_evaluation.py` | RQ4 | Claude | DONE (needs review; numbers recomputed independently on 2026-12-07, `docs/reviews/verification_2026-12-07.md`) | commit tagged `[F28]` |
| F29 | Experiment runner that saves predictions and metrics per run | 6, 7 | `scripts/run_experiments.py` | config -> `reports/results/` | | all | Claude | DONE (needs review) | commit tagged `[F29]` |
| F30 | Tables and figures for the report | 7, 8 | `scripts/make_tables.py` | results -> `chart/` | `test_report_build`, `test_verify_evaluation`, `test_seed_study` | all | Codex | DONE | PR #4; data/paper review 2026-12-07 ; PR #5 finite eligibility / marker restoration ; PR #6 Figure 2 redesign; PR #7 relative-MSE bars; PR #8 monthly-label readability; PR #9 simplified aggregate panel; PR #10 lighter figure typography; PR #11 consolidated verification/report follow-up (2026-12-09) |
| F31 | Final run on the untouched July set | 6 | `scripts/run_final.py` | frozen choices -> final table | | all | Claude | DONE (needs review) | commit tagged `[F31]`; run once on 2026-12-03 as `attempt_000_first` (results in report section 8) |
| F32 | Report with the four findings and the concept explanations | 8 | `reports/` | | | all | Claude | WIP (paper version, commit `c2dca33`, in team review on Overleaf; every number checked against the saved tables on 2026-12-07) |  |
| F33 | Submission package: README to run everything, clean code | upload | `README.md` | | | upload | Claude | WIP |  |
| F34 | Team workflow: contributing guide, PR template, commit template, progress summary from the matrix and `[F##]` tags | all | `CONTRIBUTING.md`, `.github/pull_request_template.md`, `.gitmessage`, `scripts/matrix_status.py` | matrix + git log -> `docs/PROGRESS.md` | `test_matrix_status` | summarizing work | | DONE | commit tagged `[F34]` |
| F35 | Chinese version of the feature matrix (status columns generated from this file) and Chinese work steps | all | `scripts/sync_zh_matrix.py`, `docs/zh/`, `docs/FEATURE_MATRIX.zh.md`, `CONTRIBUTING.zh.md` | this matrix -> `docs/FEATURE_MATRIX.zh.md` | `test_zh_matrix_sync` | team usability | | DONE | commit tagged `[F35]` |
| F36 | Development vs final data stage (July is never loaded for validation work); cache and run identity include a data and code version | 6 | `config.DEVELOPMENT_END`, `io.load_asset(end_before=)`, `dataset.load_own(stage=)`, `runs` version | stage + version -> cache and run files | `test_stage_and_version` | R3, R12 | Codex | DONE | PR #4; data/paper review 2026-12-07 |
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
| F57 | Final-run readiness: rehearsal of the final scoring path on June development data, a frozen-choice proposal and a prompt for an independent runner (Codex) | 6 | `docs/CODEX_FINAL_RUN_PROMPT.md`, `scripts/run_final.py` |  |  | final July test | Claude | DONE (needs review) (rehearsal passed; choice frozen (D20); the one July run `attempt_000_first` completed and is reported in section 8) | |
| F58 | Pre-flight gate before large runs: an independent runner re-checks tests, a smoke run, the rehearsal of the final path and the run identity before the big execution; the fix flow is locate, update the matrix, modify, rerun | 6 | `CONTRIBUTING.md`, `scripts/rehearse_final.py`, `docs/CODEX_FIX_AND_RERUN_PROMPT.md` | | | process | Claude | DONE (needs review) | commit tagged `[F58]` |
| F59 | Invariants table (A0) in the matrix and a test that every invariant is enforced by tests that exist; a new capability must name its invariants before it is built | process | `docs/FEATURE_MATRIX.md`, `tests/test_invariants.py`, `CONTRIBUTING.md` | | `test_invariants` | process | Claude | DONE (needs review) | commit tagged `[F59]` |
| F60 | Spec and data audit by an independent reader before the matrix is frozen: read the whole PDF and all 17 data files (statistics only before 2021-07-01), list requirements, missing invariants and unproven data assumptions | process | `docs/CODEX_SPEC_AND_DATA_AUDIT_PROMPT.md` | | | process, I7 | Claude | DONE (needs review) | commit tagged `[F60]` |
| F61 | Training rows of the final data set must equal the development data set exactly (predictors and targets), so the presence of the scoring month cannot change a training label; checked in the final script and rehearsed on development data with an earlier pseudo-cutoff | 6 | `guards.assert_training_rows_unchanged`, `run_final.py`, `rehearse_final.py` |  | `test_guards` | audit I-a (INV8) | Claude | DONE (needs review) | commit tagged `[F61]` |
| F62 | Atomic first approval of the final test: one exclusive file that only one caller can create, so two simultaneous ordinary runs cannot both be approved | 6 | `run_final.reserve_attempt` |  | `test_run_final` | audit I-b (INV5) | Claude | DONE (needs review) | commit tagged `[F62]` |
| F63 | Data coverage diagnostics: whole-day gaps against the NYSE calendar and minutes missing in several assets at once; corrections of the data facts in QUESTIONS and the report | 3 | `scripts/profile_data.py`, `docs/DATA_PROFILE.md`, `docs/QUESTIONS.md` |  |  | audit II | Claude | DONE (needs review) | commit tagged `[F63]` |
| F64 | Pre-flight steps inside run_all.sh; invariants proposed by the audit listed in A0b with their status; wording limits in the holdout story; response to the audit | process | `scripts/run_all.sh`, `docs/FEATURE_MATRIX.md`, `docs/reviews/response_audit_2026-12-03.md` |  | `test_invariants` | audit III | Claude | DONE (needs review) | commit tagged `[F64]` |
| F65 | Report revision after the independent read-through (RP1-RP17): corrected holdout disclosure, QLIKE mechanism, fold winners, strict-window sensitivity, wording and stale statuses; regime/open overlap table | 8 | `reports/report.md`, `scripts/regime_overlap.py`, `docs/reviews/codex_report_read_2026-12-03.md` |  |  | report | Claude | DONE (needs review) | commit tagged `[F65]` |
| F66 | Decision matrix for the team: every design decision D1-D20 in one table with the choice, why, its cost, status, the F rows that implement it and who confirmed it (Chinese and English) | process | `docs/DECISION_MATRIX.md`, `docs/QUESTIONS.md` |  |  | team understanding | Claude | DONE (needs review) | commit tagged `[F66]` |
| F67 | Report section 4.1: equations (1)-(5) and Table 1 comparing the benchmark with Ridge, Lasso and XGBoost (a real table, not a figure) | 8 | `reports/report.md` |  |  | benchmark | Claude | DONE (needs review) | commit tagged `[F67]` |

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
