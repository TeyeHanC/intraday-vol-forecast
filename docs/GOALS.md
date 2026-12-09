# Goals and status / 目标与进度

Keep this file current. When a goal or date changes, edit the row and add a line to the
update log at the bottom in the same commit.

## Main goal

Deliver a report and all code for the Intraday Volatility project that answers the four
research questions in [QUESTIONS.md](QUESTIONS.md) (RQ1–RQ4) and satisfies every item in the
project description, then defend it in the 30-minute project review (12/8–12/11, slot not yet
announced).

Hard date to plan against: **report and code ready by 12/7**, because the upload must be
done before the review and the upload deadline has not been announced (QUESTIONS I1).
Last updated: 2026-12-07.

## Milestones

| # | Milestone | Target date | Owner | Status |
|---|-----------|-------------|-------|--------|
| M0 | Repo, config, environment, question matrix | 12/2 | | DONE |
| M1 | Parse all 17 CSVs, merge trade/bid/ask, restrict to regular trading hours, data profile | 12/3 | | DONE 12/2 |
| M2 | Targets (RV, log RV, top-decile label), walk-forward folds with gap, leakage tests | 12/3 | | DONE 12/2 |
| M3 | Feature groups: price/volatility, activity, quote/liquidity, calendar, cross-asset | 12/4 | Claude | DONE 12/2 (needs review) |
| M4 | Models: historical baseline, Ridge, Lasso, XGBoost; three training pipelines | 12/5 | Claude | DONE 12/2 (needs review) |
| M5 | Evaluation: all metrics, slices, leave-one-asset-out, classification | 12/6 | Claude | DONE 12/3 (222 validation runs); metrics, slices and the baseline's numbers recomputed independently 12/7 (needs review) |
| M6 | Report draft with tables, figures, concept explanations | 12/6 | Claude | DONE (paper version `c2dca33` in team review on Overleaf; every number checked against the saved tables 12/7) |
| M7 | Final run on the untouched July test set, freeze results | 12/7 | | OPEN (needs the team's frozen choices) |
| M8 | Clean repo, README run instructions, upload, rehearse the review | 12/7 | | WIP (README and run_all.sh done) |
| M9 | Independent review (Codex, 5 blockers + 9 other findings), fixes F36-F42, second review (11 new findings), fixes F43-F49, full rerun of the validation runs | 12/3 | Claude | WIP (three review rounds handled and pushed; validation rerun pending; fourth review optional) |

## Requirement tracker

The capability-level view (every function, its module and tests) is in [FEATURE_MATRIX.md](FEATURE_MATRIX.md).

Every item of the project description, mapped to where it will live in the code. Status
changes here as modules land.

| Section | Requirement | Code location | Status |
|---------|-------------|---------------|--------|
| 3 | Parse trade, bid, ask blocks independently | `src/intraday/io.py` | DONE |
| 3 | Attach asset id, common time zone | `io.py` | DONE |
| 3 | Merge by asset and timestamp (not by row) | `io.py` | DONE |
| 3 | Remove duplicates, diagnose missing minutes | `io.py`, `scripts/profile_data.py`, `docs/DATA_PROFILE.md` | DONE |
| 3 | Check bid does not systematically exceed ask | `scripts/profile_data.py` | DONE |
| 3 | Features use information at or before t | `features.py`, `cross_asset.py`, `tests/test_features.py`, `test_cross_asset.py`, `test_dataset.py` | DONE (needs review) |
| 3 | Drop targets crossing close or non-trading gaps | `targets.py` | DONE |
| 2 | Target log(RV + eps) for H = 5, 15, 30 | `targets.py` | DONE |
| 2 | Top-decile label (secondary task) | `targets.py` (threshold fit on train only) | DONE |
| 4.1 | Past log returns and RV over 1, 5, 15, 30 min | `features.py` | DONE (needs review) |
| 4.1 | Rolling high-low range, distance from highs and lows, vol ratios | `features.py` | DONE (needs review) |
| 4.2 | Volume, value, ticks; rolling totals and averages; acceleration; time-of-day standardized volume | `features.py` | DONE (needs review) |
| 4.3 | Relative spread, spread changes, rolling spread stats, midpoint returns, bid/ask imbalance | `features.py` | DONE (needs review) |
| 4.4 | Minutes since open, day of week, flexible time-of-day variables | `features.py` | DONE (needs review) |
| 4.4 | Cross-asset mean return and RV of the other 16 assets | `features.py` | DONE (needs review) |
| 5 | Historical-volatility baseline | `models.py` | DONE (needs review) |
| 5 | Ridge and Lasso, hyperparameters chosen within fold | `models.py` | DONE (needs review) |
| 5 | XGBoost | `models.py` | DONE (needs review) |
| 5 | Pipeline: separate model per asset | `pipelines.py` | DONE (needs review) |
| 5 | Pipeline: single pooled model | `pipelines.py` | DONE (needs review) |
| 5 | Pipeline: pooled with asset ids and normalized features | `pipelines.py` | DONE (needs review) |
| 6 | Walk-forward folds (Table 1) with gap at least H | `validation.py` | DONE |
| 6 | Scaling, selection, tuning inside training part only | `validation.py`, `pipelines.py` | DONE (needs review) |
| 6 | Final July test untouched until choices are frozen | `scripts/run_final.py` | DONE (choices frozen as D20; run once as `attempt_000_first` on 2026-12-03, report section 8) |
| 6 | Leave-one-asset-out | `validation.py` (generator), `pipelines.run_loao`, `run_experiments.py` (loao) | DONE (needs review; runs for H=15, June, Lasso and XGBoost) |
| 7 | MAE, RMSE on log vol, OOS R² vs baseline | `evaluation.py` | DONE (needs review) |
| 7 | QLIKE, rank correlation | `evaluation.py` | DONE (needs review) |
| 7 | PR-AUC, recall in top decile, calibration | `evaluation.py` | DONE (needs review) |
| 7 | Results by asset, horizon, time of day, market regime | `evaluation.py` | DONE (needs review) |
| 8 | Four findings answered in the report | `reports/report.md` sections 1 and 7 | DONE |
| all | Research and explain the marked concepts | QUESTIONS section C, `reports/report.md` section 6 (equations (5)-(10)) | DONE |

## Suggested workstreams for five people

Assign owners in the tables above when the team agrees. Workstreams 1 and 2 unblock the rest.

1. Data pipeline: M1 (parser, merge, profile).
2. Targets, folds and leakage tests: M2.
3. Features: price/activity (M3a) and quote/cross-asset (M3b).
4. Models and pipelines: M4, then leave-one-asset-out.
5. Evaluation, figures, concept write-ups, report: M5 and M6.

Everyone writes up the part they own and must be able to explain it in the review.

## Update log

| Date | Change |
|------|--------|
| 2026-12-02 | Created. Goals set from the project description and the instructor's announcement (reviews 12/8–12/11, report and code uploaded before the review). |
| 2026-12-02 | M1 and M2 done. Profiling all 17 files changed the plan: (1) the files cover different periods (COIN only from 4/14, July test set is 8 to 21 days), see QUESTIONS D16 and I6; (2) illiquid assets TGP and USX would lose almost every sample if gaps were dropped, so the default for missing minutes is now carry-forward (D8); (3) TGP and USX need a sensitivity check (D17). Next: M3 features. |
| 2026-12-02 | Added FEATURE_MATRIX.md (capability matrix, predictor-group matrix, experiment grid) after the team asked for a feature matrix. |
| 2026-12-02 | M3 done (F11-F17), marked needs review. Data set built for 17 assets (93 own + 5 cross predictors). Finding: at H=5 the target is exactly log(eps) for 21% of TGP and 11% of USX rows (D3). New decision D18 (partial windows at the open). |
| 2026-12-02 | M4 done and M5 code done (F18-F31, marked needs review). Validation runs (about 200) in progress. Final July script is written and guarded but NOT run. Report skeleton written. |
| 2026-12-03 | Independent review registered (`docs/reviews/`). Fixes F36-F42 done and pushed, each commit tagged with its F-id; our response says which findings we accepted, accepted with another severity, or declined. All validation results made before the fixes are discarded and being recomputed (222 runs). Measured effect: quote bars recovered (NIO no-bid share 0.75% to 0.01%), profiles now use bars before July only, the listed one-fold smoke-run RMSEs moved by at most 0.006 (the ordering is not the same, see the correction in the response). The final July test has not been run. New decisions D19, I7, I8. |
| 2026-12-03 | Second independent review registered: 4 of the 14 original findings fixed, 10 partly fixed, 11 new (R15-R25, three blockers). Rows F43-F49. The validation rerun that was in progress is discarded again because R15 changes the predictors. Our response corrects the earlier smoke-run narrative (R25). |
| 2026-12-03 | Second-round fixes F43-F49 done and pushed: training rows' time-of-day baseline uses only earlier fit days (R15); one shared helper makes tables and the final scorer compare the same finite rows and checks the reference columns (R16, R23); the parser applies the development cutoff before counting anything (R17); run identity covers the fold design, the runner and the raw files, with atomic writes (R18); sweeps repaired and the final choice validated before reserving, with the frozen window data set (R19, R20); session mask in price features and an audit field for the real number of baseline returns (R21, R22); the corrected smoke-run narrative (R25). Tests 128 to 154. The validation runs are rerun from scratch with this code. The final July test has still not been run. |
| 2026-12-03 | Third independent review: 7 of R15-R25 fixed, 4 partly; three new blockers (R26 the session flag made predictors depend on later records, R27 an interrupted rerun could re-open the one-look marker, R28 the comparison helper accepted inexact discrete fields), four major, one minor. Rows F50-F55. The rerun in progress is discarded again. One fix deliberately differs from the review (R26: as-of predictors, flag only for labels). |
| 2026-12-03 | Third-round fixes F50-F55 done and pushed: predictors are as-of and the session flag only decides whether a label exists (R26); the final test keeps an append-only attempt ledger and a closed choice schema (R27, R31); the comparison helper requires the full schema and exact audit fields and leave-one-asset-out is aligned across all models shown (R28, R32); identities are content-based, pinned per process and tied to a payload checksum, and summary and sweep outputs are published as one generation (R29, R30); integration tests catch the outer-call mutant (F54); assumptions documented (R33). Tests 154 to 169. The validation runs must be rerun with this code. |
| 2026-12-03 | Independent spec and data audit (67 requirements, all 17 files read, statistics only before July): 22 profile fields agree for all assets; new facts (BA, GS, UAL miss 6/3 and 6/4; nine assets share a gap on 5/5 11:27-11:31); two protocol gaps found by synthetic probes and fixed (training rows must not depend on the presence of the scoring month, INV8; the first approval of the final test is atomic). Rows F61-F64; saved runs stay valid (run identity unchanged). Seven further invariants proposed (matrix A0b). Matrix: ready to freeze for what the project builds; open items are data assumptions and the instructor disclosure (I7). |
| 2026-12-03 | Final choice frozen (D20): XGBoost, pooled+ids, all predictors at H = 5, 15, 30; classifier XGBoost pooled+ids; file `reports/final_choice.json` committed before the July test. The test itself is run once by an independent runner (`docs/CODEX_FINAL_RUN_PROMPT.md`) and has NOT been run yet. |
| 2026-12-03 | The final July test was run ONCE by an independent runner (`attempt_000_first`, commit d077873, 10 minutes, no rerun): R2 0.494 / 0.540 / 0.710 at H = 5 / 15 / 30 against the baseline's 0 (validation 0.476 / 0.538 / 0.702); classifier PR-AUC 0.51 / 0.62 / 0.63 against 0.26 / 0.34 / 0.33. Report section 8 filled. Any further look at July needs a team decision (INV5). |
| 2026-12-03 | Independent read-through of the report (`docs/reviews/codex_report_read_2026-12-03.md`: 0 blockers, 5 major, 11 minor, 1 nit). Row F65. We checked the main findings against the saved files and accepted them: the holdout note now states the 3.28-point strict-retention change and that the profile comparison cannot prove independence; QLIKE mechanism corrected; H = 30 fold-3 winner corrected; strict-window sensitivity reported (new caution 4); new table `regime_open_overlap.csv`. Response: `docs/reviews/response_report_read_2026-12-03.md`. |
| 2026-12-07 | Evaluation rows F26-F28 recomputed independently (note `docs/reviews/verification_2026-12-07.md`). `scripts/verify_evaluation.py` rebuilds targets, baseline, labels and regimes from the raw files with code that shares nothing with `src/` and reproduces the baseline's numbers in the tables (identical row counts in every slice, values to six decimals); `tests/test_metrics_reference.py` checks the metrics against numpy-only references (88 cases). 60 of the 222 validation runs were repeated on a second machine: baseline identical, Lasso to six decimals, Ridge within 0.0005 of R2 in a fold (single-precision solve at small alpha), XGBoost within 0.003 with another tuned depth in 3 of 12 fits; on one machine a repeat is identical. Consequence for RQ1 and D20: the 0.001 lead of XGBoost at H = 5 and 15 is the size of its own run-to-run variation. Paper version of the report (`c2dca33`) checked number by number: no discrepancy; added the run-to-run variation (4.1), AP by validation month (4.4), tuning stability (Appendix A) and the check itself (Reproducibility). New Figure S11 (`scripts/plot_model_gap.py`) plots XGBoost minus the best linear model by month with the repeated fits, because R2 bars of the models cannot be told apart (a log axis would not separate them either). RP13, RP15, RP16 and RP17 handled (F65). Still open: the decision confirmations (F66) and a review of F26-F28 by a person. The final July test was not touched. |
| 2026-12-07 | Local data/paper audit checked 15 candidates, corrected 10 prioritized issues and replaced Figure 2 with log error ratios plus a difference panel. All 17 development data sets rebuilt; independent follow-up found and fixed cache recovery/race and Markdown synchronization defects. See `docs/reviews/data_paper_review_2026-12-07.md`. Archived model scores preserved; July not rerun. |
| 2026-12-08 | Redesigned Figure 2 after visual review and user feedback: compact horizontal log-ratio interval bars plus signed monthly/aggregate difference bars; retained archived results and synchronized captions. See `docs/reviews/figure2_design_2026-12-08.md`. |

| 2026-12-09 | Consolidated follow-up: strict verification separates incomplete/cross-machine diagnostics from certified E1 comparisons; reviewed report passages share a Markdown source with generated LaTeX; Figure 2/S11 refresh in builds; PDF evidence links point to GitHub; an isolated development seed-study entry point records provenance. No July refit or scoring. |
