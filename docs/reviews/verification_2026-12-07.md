# Independent verification of the evaluation rows and of the report's numbers (2026-12-07)

Rows F26, F27 and F28 (metrics and slices), with evidence for F29, F45, F46 and F53, and a check of every number in the report (`reports/report.md`, the paper version of commit `c2dca33`).
Asked for by Yang Dai (yd2915), who owns the evaluation, results and report rows, and carried out with an AI assistant (Claude) on a second
machine: a fresh clone of commit `b2096af` (its code is the same as in `c2dca33`, which changed only the report and two chart files), a new virtual environment and the 17 raw files as distributed by the course.
Nothing in `src/` was changed. No model or metric read a July row: the team's code ran in its development stage and the verification
script drops every bar from 2021-07-01 on when a file is parsed. `scripts/run_final.py` was not run.

## 1. What was checked and what came out

| # | Check | How | Result |
|---|---|---|---|
| 1 | Targets, baseline forecast, labels, regimes | `scripts/verify_evaluation.py`, Part 1: recomputed for every validation row from the raw files, with code written from the project description that imports nothing from `intraday` | Same rows as the baseline prediction files that the team's code writes (re-made on the second machine, because prediction files are not in git) in all 12 horizon-fold combinations (506,904 to 542,204 scored rows per horizon). `y`, `rv` and the baseline forecast agree to single precision (largest difference 4.8e-7), the count of returns in the baseline window agrees exactly, and no top-decile label differs. |
| 2 | The baseline's numbers in the committed tables | Same script: reference metrics on the recomputed rows, compared with `e1_by_fold.csv`, `e1_summary.csv`, `e5_classification.csv`, `slices_asset.csv`, `slices_tod.csv`, `slices_regime.csv` | Row counts identical everywhere, including every asset, time-of-day and regime slice. RMSE agrees to 2e-7 in every fold and over the four folds, MAE and Spearman over the four folds to 2e-8, the RMSE of every slice to 4e-7, and QLIKE to 0.005 on values of about 10^5; PR-AUC, ROC-AUC, recall and precision of the baseline rule to 1e-15 once the score is rounded to the single precision in which it is stored. |
| 3 | The metric code (F26, F27) | `tests/reference_metrics.py`: numpy-only implementations with no scikit-learn or scipy. `tests/test_metrics_reference.py` (88 cases with zero volatility, forecasts at the variance floor, tied and constant scores, single-precision columns) and Part 2 of the script on the re-run prediction files | The production metrics equal the reference on every case and on every re-run file. The largest difference is 1.3e-7 (sums in single precision). |
| 4 | Reproducibility of the saved runs (F29, F46, F53) | `scripts/build_dataset.py`, `scripts/profile_data.py` and 60 of the 222 validation runs repeated on the second machine | The run identity is the same (`7501868d47`): same code, same raw-file hash (`941ab43f`), same library versions. `docs/DATA_PROFILE.md` regenerates byte for byte and `docs/DATASET_PROFILE.md` with the same numbers. The 24 baseline runs are identical. Of the learned models, Ridge (12 runs) moves by at most 0.0005 of R2 in a fold; Lasso (4 runs) is reproduced to six decimals of R2; XGBoost (12 runs) moves by at most 0.0030 of R2 in a fold. See Section 2. |
| 5 | Every number in the report | The paper version (commit `c2dca33`): text, Tables 1 to 4 and the values printed in Figure 2, read against `reports/results/tables/`, `reports/results/final/attempt_000_first/`, the run files and the two data profiles | All agree at the printed precision (Section 4). |

## 2. Repeating runs on a second machine

Same commit, same raw files, same library versions (pandas 3.1.2, numpy 2.5.5, scikit-learn 1.9.1, xgboost 3.4.1), same seeds, and the
same run identity hash. The machine is different (Linux with 2 cores; the saved runs were made on another computer; `n_jobs` stays 8).
All runs are the pooled pipeline with asset identifiers and all predictors. R2 is relative to the baseline, on the common rows of the
committed tables; `**` marks a fit whose tuned setting differs from the committed run.

| model | H | fold | R2 committed | R2 re-run | difference | tuned setting committed | tuned setting re-run |
|---|---|---|---|---|---|---|---|
| Ridge | 5 | 1 | 0.4667 | 0.4667 | -0.0000 | alpha 10000 | alpha 10000 |
| Ridge | 5 | 2 | 0.4716 | 0.4719 | +0.0004 | alpha 10 | alpha 1 ** |
| Ridge | 5 | 3 | 0.4613 | 0.4613 | +0.0000 | alpha 0.1 | alpha 1 ** |
| Ridge | 5 | 4 | 0.4764 | 0.4764 | +0.0000 | alpha 0.01 | alpha 0.01 |
| Ridge | 5 | 1-4 | 0.4691 | 0.4692 | +0.0001 | RMSE 1.6906 | RMSE 1.6904 |
| Ridge | 15 | 1 | 0.5754 | 0.5754 | -0.0000 | alpha 1000 | alpha 1000 |
| Ridge | 15 | 2 | 0.5392 | 0.5392 | -0.0000 | alpha 1000 | alpha 1000 |
| Ridge | 15 | 3 | 0.5247 | 0.5252 | +0.0005 | alpha 10 | alpha 0.01 ** |
| Ridge | 15 | 4 | 0.5175 | 0.5175 | -0.0000 | alpha 0.01 | alpha 0.01 |
| Ridge | 15 | 1-4 | 0.5348 | 0.5350 | +0.0001 | RMSE 0.5945 | RMSE 0.5944 |
| Ridge | 30 | 1 | 0.7277 | 0.7277 | -0.0000 | alpha 1000 | alpha 1000 |
| Ridge | 30 | 2 | 0.6899 | 0.6899 | +0.0000 | alpha 10 | alpha 10 |
| Ridge | 30 | 3 | 0.7053 | 0.7052 | -0.0000 | alpha 0.01 | alpha 0.1 ** |
| Ridge | 30 | 4 | 0.6572 | 0.6572 | -0.0000 | alpha 1000 | alpha 1000 |
| Ridge | 30 | 1-4 | 0.6931 | 0.6931 | -0.0000 | RMSE 0.2921 | RMSE 0.2921 |
| Lasso | 15 | 1 | 0.5745 | 0.5745 | -0.0000 | alpha 0.0001 | alpha 0.0001 |
| Lasso | 15 | 2 | 0.5374 | 0.5374 | -0.0000 | alpha 0.001 | alpha 0.001 |
| Lasso | 15 | 3 | 0.5233 | 0.5233 | +0.0000 | alpha 1e-06 | alpha 1e-06 |
| Lasso | 15 | 4 | 0.5144 | 0.5144 | +0.0000 | alpha 0.0003 | alpha 0.0003 |
| Lasso | 15 | 1-4 | 0.5330 | 0.5330 | +0.0000 | RMSE 0.5957 | RMSE 0.5957 |
| XGBoost | 5 | 1 | 0.4699 | 0.4695 | -0.0004 | depth 2, weight 100, 355 trees | depth 2, weight 400, 320 trees ** |
| XGBoost | 5 | 2 | 0.4758 | 0.4775 | +0.0017 | depth 3, weight 100, 195 trees | depth 3, weight 400, 304 trees ** |
| XGBoost | 5 | 3 | 0.4716 | 0.4736 | +0.0020 | depth 3, weight 400, 219 trees | depth 3, weight 400, 310 trees ** |
| XGBoost | 5 | 4 | 0.4860 | 0.4864 | +0.0004 | depth 3, weight 20, 521 trees | depth 3, weight 400, 348 trees ** |
| XGBoost | 5 | 1-4 | 0.4763 | 0.4773 | +0.0010 | RMSE 1.6791 | RMSE 1.6775 |
| XGBoost | 15 | 1 | 0.5782 | 0.5811 | +0.0029 | depth 3, weight 400, 403 trees | depth 5, weight 400, 169 trees ** |
| XGBoost | 15 | 2 | 0.5339 | 0.5343 | +0.0004 | depth 7, weight 400, 102 trees | depth 7, weight 400, 123 trees ** |
| XGBoost | 15 | 3 | 0.5320 | 0.5339 | +0.0020 | depth 2, weight 400, 527 trees | depth 5, weight 400, 182 trees ** |
| XGBoost | 15 | 4 | 0.5222 | 0.5225 | +0.0002 | depth 3, weight 400, 424 trees | depth 3, weight 400, 425 trees ** |
| XGBoost | 15 | 1-4 | 0.5379 | 0.5392 | +0.0013 | RMSE 0.5925 | RMSE 0.5917 |
| XGBoost | 30 | 1 | 0.7404 | 0.7393 | -0.0011 | depth 3, weight 400, 690 trees | depth 3, weight 400, 673 trees ** |
| XGBoost | 30 | 2 | 0.6833 | 0.6862 | +0.0030 | depth 5, weight 100, 438 trees | depth 3, weight 100, 733 trees ** |
| XGBoost | 30 | 3 | 0.7187 | 0.7203 | +0.0016 | depth 3, weight 400, 349 trees | depth 3, weight 100, 422 trees ** |
| XGBoost | 30 | 4 | 0.6705 | 0.6711 | +0.0006 | depth 3, weight 400, 782 trees | depth 3, weight 400, 798 trees ** |
| XGBoost | 30 | 1-4 | 0.7023 | 0.7033 | +0.0010 | RMSE 0.2877 | RMSE 0.2872 |

The same numbers are in `verification_2026-12-07_repeats.csv`; `scripts/plot_model_gap.py` draws the XGBoost rows against the best linear model as Figure S11 of the report.

What this shows:

- **Ridge** (12 runs): the largest change of R2 in a fold is 0.00046, and 4 of the 12 fits choose another alpha. The cause is single-precision arithmetic. The predictors are stored in single precision, so the Ridge solve runs in single precision, and for alpha of 10 or less the matrix is ill-conditioned (scipy reports a reciprocal condition number of about 1e-9 to 1e-8). There the inner-validation RMSE is not monotone in alpha and differs between the machines: at H = 30, fold 3, alpha 0.01, 0.1, 1 and 10 give 0.2901, 0.2901, 0.3147, 0.2917 in the saved run and 0.2816, 0.2779, 0.2869, 0.2899 in the repeat, while for alpha of 1000 and more the two agree to four decimals. This was checked by refitting two of these runs (H = 15 and 30, fold 3) in a scratch copy with the inputs cast to double precision: no warning, a smooth curve (0.2901, 0.2901, 0.2901, 0.2903 for the same alphas) and a validation R2 within 0.0005 of the saved runs. So a tuned Ridge alpha of 10 or less is partly numerical noise, and the effect on the reported R2 is below 0.0005.
- **Lasso** (4 runs, H = 15): reproduced to six decimals of R2 in every fold, with the same alpha in all 4 fits.
- **XGBoost** (12 runs): the change of R2 in a fold lies between -0.0011 and +0.0030, and the tuned setting differs in 12 of the 12 fits. Over the four folds the repeat gives 0.4773 against 0.4763 at H = 5, 0.5392 against 0.5379 at H = 15, 0.7033 against 0.7023 at H = 30. 10 of the 12 fold changes are positive and the pooled R2 is about 0.001 higher at every horizon; whether that is chance was not established.
- **Consequence for finding 1.** The committed tables put XGBoost with identifiers 0.001 above the best linear model at H = 5 and H = 15 (0.476 against 0.475, 0.538 against 0.537) and 0.009 above it at H = 30 (0.702 against 0.693). A second run of the same XGBoost configuration differs from the first by 0.001 over the four folds and by up to 0.003 in one fold. The lead at H = 5 and 15 is therefore of the same size as the difference between two runs of XGBoost itself and cannot be read as a ranking; the lead at H = 30 is about three times the largest change seen in a fold.

### The tuning candidates of XGBoost

Depth is chosen first, among 2, 3, 5 and 7 at minimum child weight 100, by RMSE on an inner validation split. "Gap" is the difference
between the best and the second-best depth; "moved" is the largest difference of one candidate's RMSE between the two machines.

| H | fold | depth committed | depth re-run | trees committed | trees re-run | gap committed | gap re-run | moved |
|---|---|---|---|---|---|---|---|---|
| 5 | 1 | 2 | 2 | 355 | 320 | 0.0029 | 0.0042 | 0.0038 |
| 5 | 2 | 3 | 3 | 195 | 304 | 0.0013 | 0.0002 | 0.0017 |
| 5 | 3 | 3 | 3 | 219 | 310 | 0.0017 | 0.0034 | 0.0028 |
| 5 | 4 | 3 | 3 | 521 | 348 | 0.0015 | 0.0004 | 0.0040 |
| 15 | 1 | 3 | 5 | 403 | 169 | 0.0008 | 0.0006 | 0.0012 |
| 15 | 2 | 7 | 7 | 102 | 123 | 0.0007 | 0.0007 | 0.0010 |
| 15 | 3 | 2 | 5 | 527 | 182 | 0.0004 | 0.0002 | 0.0007 |
| 15 | 4 | 3 | 3 | 424 | 425 | 0.0003 | 0.0007 | 0.0011 |
| 30 | 1 | 3 | 3 | 690 | 673 | 0.0004 | 0.0009 | 0.0009 |
| 30 | 2 | 5 | 3 | 438 | 733 | 0.0010 | 0.0006 | 0.0012 |
| 30 | 3 | 3 | 3 | 349 | 422 | 0.0002 | 0.0037 | 0.0053 |
| 30 | 4 | 3 | 3 | 782 | 798 | 0.0008 | 0.0017 | 0.0007 |

The chosen depth changed in 3 of the 12 fits (2 of 4 at H = 15, 1 of 4 at H = 30, 0 at H = 5), the minimum child weight in 4 and the number of trees in 12. At H = 15 and 30 the best and the second-best depth of the saved runs differ by 0.0002 to 0.0010 of RMSE, while the RMSE of one candidate differs by 0.0007 to 0.0053 between the two machines: which depth wins is decided by differences smaller than the difference between two runs. At H = 5 the gaps are 0.0013 to 0.0029 on an RMSE of about 1.5 to 1.8 and the depth did not change, although the candidates moved by 0.0017 to 0.0040. The tuned depth of the pooled model is therefore not a stable property of the data at H = 15 and 30, and the shares of depths reported in Appendix A of the report describe near-ties, not a preference for one depth.

A possible cause, not verified: XGBoost draws its row and column subsamples (both 0.8 here) with distributions of the C++ standard library, which need not give the same stream on two platforms for the same seed. The code, the raw files, the library versions and the seeds were the same in the two runs.

### The same run with another seed, on one machine

To see whether a change of this size is what a different random stream produces, the four H = 15 runs were repeated once more on the second machine with seed 1 instead of 0 (the seed of the tuning subsample and of XGBoost; set through the default argument of `models.fit_regressor` in a scratch copy, nothing in the repository was changed).

| fold | R2 seed 0 | R2 seed 1 | difference | setting seed 0 | setting seed 1 |
|---|---|---|---|---|---|
| 1 | 0.5811 | 0.5810 | -0.0001 | depth 5, weight 400, 169 trees | depth 5, weight 400, 158 trees |
| 2 | 0.5343 | 0.5325 | -0.0017 | depth 7, weight 400, 123 trees | depth 5, weight 100, 143 trees |
| 3 | 0.5339 | 0.5356 | +0.0017 | depth 5, weight 400, 182 trees | depth 3, weight 400, 363 trees |
| 4 | 0.5225 | 0.5222 | -0.0003 | depth 3, weight 400, 425 trees | depth 3, weight 400, 409 trees |
| 1-4 | 0.5392 | 0.5393 | +0.0001 | | |

With another seed the R2 of a fold changes by -0.0017 to +0.0017 and the R2 over the four folds by +0.0001; the chosen depth changes in 2 of the 4 folds and the number of trees in all 4. That is the same order of magnitude as the change between the two machines at this horizon (+0.0002 to +0.0029 in a fold), so the difference between machines is no larger than what another random stream produces. The three runs of this configuration (saved run, repeat with seed 0, repeat with seed 1) give 0.5379, 0.5392 and 0.5393 over the four folds. The candidates' inner-validation RMSEs are not comparable between the two seeds, because the seed also draws the rows used for tuning (at most 100,000 for fitting and for scoring).

On one machine a run repeats exactly: the fits of folds 1 and 3 at H = 15 were made a second time with seed 0 and gave the same tuning record and the same prediction in every row. The differences above therefore come from the platform and from the seed, not from the multi-threaded fit.

## 3. The classification task by validation month

The label threshold is fixed from each asset's training period, so the share of positive rows differs a lot between validation months
(H = 15: 15.9% in March, 2.3% in April, 5.0% in May, 2.2% in June; these shares come from the recomputation of check 1 and equal the
saved runs). Nearly two thirds of the positive rows of the pooled table are March rows. The table repeats the H = 15 classification runs
and scores each month separately; the pooled re-run line can be compared with the committed table. The 10% flag is applied inside the
rows of each line.

| model | month | rows | positive share | PR-AUC | ROC-AUC | recall at 10% flag | precision at 10% flag | ECE | Brier | mean probability minus positive share |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline rule | March | 137,631 | 0.159 | 0.517 | 0.820 | 0.368 | 0.583 |  | | |
| baseline rule | April | 125,663 | 0.023 | 0.221 | 0.831 | 0.584 | 0.137 |  | | |
| baseline rule | May | 127,159 | 0.050 | 0.299 | 0.819 | 0.468 | 0.234 |  | | |
| baseline rule | June | 137,631 | 0.022 | 0.229 | 0.842 | 0.573 | 0.129 |  | | |
| baseline rule | all four, re-run | 528,084 | 0.065 | 0.375 | 0.851 | 0.501 | 0.325 |  | | |
| baseline rule | all four, committed table | 528,084 | 0.065 | 0.375 | 0.851 | 0.501 | 0.325 |  | | |
| logistic regression | March | 137,631 | 0.159 | 0.788 | 0.934 | 0.525 | 0.833 | 0.0200 | 0.0653 | -0.0133 |
| logistic regression | April | 125,663 | 0.023 | 0.443 | 0.917 | 0.802 | 0.188 | 0.0155 | 0.0183 | +0.0138 |
| logistic regression | May | 127,159 | 0.050 | 0.567 | 0.935 | 0.772 | 0.386 | 0.0113 | 0.0302 | +0.0105 |
| logistic regression | June | 137,631 | 0.022 | 0.474 | 0.928 | 0.835 | 0.188 | 0.0089 | 0.0161 | +0.0077 |
| logistic regression | all four, re-run | 528,084 | 0.065 | 0.683 | 0.946 | 0.774 | 0.502 | 0.0056 | 0.0328 | +0.0044 |
| logistic regression | all four, committed table | 528,084 | 0.065 | 0.683 | 0.946 | 0.774 | 0.502 | 0.0058 | 0.0328 | |
| XGBoost | March | 137,631 | 0.159 | 0.790 | 0.937 | 0.526 | 0.834 | 0.0161 | 0.0643 | -0.0109 |
| XGBoost | April | 125,663 | 0.023 | 0.459 | 0.923 | 0.825 | 0.193 | 0.0184 | 0.0188 | +0.0183 |
| XGBoost | May | 127,159 | 0.050 | 0.587 | 0.934 | 0.786 | 0.393 | 0.0118 | 0.0297 | +0.0111 |
| XGBoost | June | 137,631 | 0.022 | 0.474 | 0.934 | 0.831 | 0.187 | 0.0114 | 0.0164 | +0.0114 |
| XGBoost | all four, re-run | 528,084 | 0.065 | 0.691 | 0.947 | 0.779 | 0.505 | 0.0075 | 0.0327 | +0.0072 |
| XGBoost | all four, committed table | 528,084 | 0.065 | 0.689 | 0.947 | 0.778 | 0.504 | 0.0073 | 0.0328 | |

- PR-AUC is far higher in March than in the other three months for every model (0.79 against 0.46 to 0.59 for XGBoost), because a rule with no skill already scores the positive share. The pooled PR-AUC (0.69 for XGBoost) is mostly a March number.
- XGBoost and logistic regression stay close in every month: their PR-AUC differs by 0.0001 to 0.0197 (pooled table: 0.0055).
- In March the 10% flag budget cannot find more than 63% of the positive rows (10% / 15.9%); XGBoost finds 53%. In the other months it finds 79% to 83%.
- The probabilities of XGBoost are too low in March (by 0.011) and too high in April to June (by 0.011 to 0.018). The calibration error of a single month (0.011 to 0.018) is therefore larger than the pooled 0.007, in which the two directions partly cancel.
- The pooled re-run line differs from the committed table by at most 0.0027 (XGBoost, PR-AUC) and 0.0001 (logistic regression); the baseline rule is identical.

## 4. The report's numbers

The paper version of the report (commit `c2dca33`) was read number by number against the saved tables: the abstract, Sections 2 to 4.5 with
Tables 1 to 4, the values printed in Figure 2, Appendix A, and the profile facts of Section 2 and Appendix A against `docs/DATA_PROFILE.md`.
Every number agrees with its source at the printed precision. In the NVDA example of Figure 2(a), the target, the benchmark forecast and the
benchmark's error equal the recomputation of check 1; the XGBoost forecast (-5.979) comes from the saved run, whose prediction file is not in
git, and the repeat of Section 2 gives -5.988, a difference of the size described there. The reference Kassis et al. (2026) exists
(arXiv:2609.00065, submitted on 30 August 2026, with the authors and title given).

The previous version (commit `b2096af`) had five small discrepancies. The paper version contains none of them:

| In `b2096af` | What was wrong | In the paper version |
|---|---|---|
| Section 7, caution 3 | opening rows "42-46%" of the turbulent rows in fold 2; `regime_open_overlap.csv` gives 0.4229, 0.4358 and 0.4546 (42-45%) | only the June fold is quoted (53-54%), which is right |
| Section 7.2 | XGBoost QLIKE "0.2925 to 0.2975" when the peer group is added at H = 15; TQ is 0.292652 (0.2925 is the trade-only value, 0.292505) | 0.2927 to 0.2975 |
| Section 7.6 | XGBoost QLIKE "short 0.287, base 0.298"; `e6_windows.csv` gives 0.286493 and 0.297498 | only the ranking is given |
| Section 2 | quote bars stamped with seconds in "ASML, ABR, UBS, NIO and TGP"; `docs/DATA_PROFILE.md` shows nine assets with 267 to 961 such bid bars each (also BA, GS, UAL and ZNGA) | no list of assets |
| Section 4.1, equation (4) | XGBoost forecast written without its initial constant (`base_score`) | the initial score $b$ is in the formula |

Added to the paper version, from the repeats above and from files that were already saved (no new look at July): the run-to-run variation
(Section 4.1), the classification by validation month (Section 4.4), the instability of the tuned XGBoost depth and of small Ridge penalties
(Appendix A), and a sentence on this check (Reproducibility).

## 5. What was not checked

- The other 162 validation runs were not repeated: the per-asset and plain pooled pipelines (72), Lasso with identifiers at H = 5 and 30 (8), the feature-set and window experiments (64), the classifiers at H = 5 and 30 (16) and leave-one-asset-out (2). Their numbers in the report were compared with the committed tables only. The June-only sweeps of Section 7.8 were not repeated either.
- The predictors (F11 to F17) were checked only through the baseline (which is one of them, `lrv_H`) and through the repeated runs.
- The final July run was not repeated and must not be (INV5). Its numbers in Section 4.5 were compared with the saved files of `attempt_000_first`.
- The prediction files of the committed runs are not in git. On the machine that has them, `python scripts/verify_evaluation.py` also scores every saved run with the reference metrics and recomputes `e1_by_fold.csv` from them (Part 2).
- Why two machines give different XGBoost fits from the same code, data, library versions and seeds was not isolated (for Ridge it was: single precision, Section 2).

## 6. How to repeat it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt      # the 17 CSVs go in data/raw/
.venv/bin/python -m pytest tests/test_metrics_reference.py              # reference metrics against intraday.evaluation
.venv/bin/python scripts/verify_evaluation.py --mode report             # raw baseline checks; explicitly uncertified partial/cross-machine model comparisons
.venv/bin/python scripts/verify_evaluation.py --mode strict             # requires complete E1 predictions and matching committed tables
.venv/bin/python scripts/plot_model_gap.py                              # Figure S11 from the committed tables and verification_2026-12-07_repeats.csv
```


## Reproduction tooling update (2026-12-09)

The original seed-1 experiment above used an uncommitted scratch edit. Future repetitions can use `scripts/run_seed_study.py --seeds 0 1 --horizon 15 --output reports/seed_studies/seed0-1-h15` after inspecting `--dry-run`. This isolates outputs, forwards seeds to both tuning and fitting, and records environment and prediction checksums. It does not rerun July or promise bit-for-bit recovery of the historical repeats. The script's manifest states its scoring population explicitly.

The verifier now defaults to strict mode: incomplete E1 prediction coverage, row mismatches, and table metric differences fail. Use report mode for the partial/cross-machine checks described in this historical note; the completion message explicitly does not certify the committed model tables. Independent raw-data and production/reference metric checks still fail in either mode.
