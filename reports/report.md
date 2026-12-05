# Forecasting Intraday Volatility from Trade and Quote Activity

IEOR E4525, Fall 2026. A multi-asset comparison of regularized regression and gradient-boosted trees.

> Status: complete draft for the team's review. Sections 1-6 and 9 describe what the code does, Section 7 reports the
> **validation** results (walk-forward folds 1-4) and Section 8 the single July evaluation, made after the choices were frozen.
> Team members and contributions: Section 11 (each member fills in their own).

## 1. Question

How accurately can recent trading activity, bid-ask behavior, cross-asset information and time-of-day effects predict an
asset's volatility over the next H = 5, 15 or 30 minutes, and does a boosted-tree model beat the historical-volatility
baseline and regularized linear models? We study 17 US equities with one-minute trade, bid and ask bars (January to July 2021).
Four findings are asked for: (1) trees versus baseline and linear models, (2) the value of quote data beyond trade data,
(3) pooled versus per-asset models and transfer to an unseen asset, (4) accuracy by asset, horizon and time of day.

*Short answer.* In validation (January to June) every learned model beats the historical-volatility baseline at every horizon (R2 0.45 to 0.70), but XGBoost is within 0.001 of the best linear model at H = 5 and 15 and 0.009 at H = 30, which is not a material difference; quote data and peer assets add little (0.001 to 0.024 of R2); pooling with asset ids matches per-asset training; accuracy differs by asset and is hardest to read around the open, where the baseline is handicapped. The frozen XGBoost then scored R2 0.494, 0.540 and 0.710 on July (Section 8), after a data-profiling exposure of July that Section 2 discloses.

## 2. Data

Each file holds three side-by-side blocks (trade, bid, ask) of one-minute bars with open, close, high, low, value, volume and
number of ticks. The blocks have different lengths, because bid and ask include extended hours, so rows are **not aligned across
blocks**. We parse each block by column position, drop duplicates (none were found), read the timestamps as US Eastern time
and each bar's label as the start of its minute, and join on timestamp. Both are assumptions (the files carry no time zone or label convention; trade bars start at 09:30 and quotes near 04:00, which is consistent with them; decision D10, question I8).
We keep regular trading hours, bars 09:30 to 15:59 (390 per day), and put every asset on the full minute grid so that missing
minutes are explicit. Details and counts per asset are in `docs/DATA_PROFILE.md`.

What the profile showed, and what we did about it:

- **Different periods.** The files start on 1/4, 1/11 or 2/1 (COIN on its listing day, 4/14) and end between 7/13 and 8/13. The "July" test
  set is therefore 8 to 21 trading days depending on the asset, and COIN has no training data in the first two folds. We keep calendar-month
  folds as specified. The per-asset pipeline skips an asset with fewer than 2,000 training rows in a fold; the pooled models still predict for such an asset (COIN in the first two folds, with a missing time-of-day baseline and no asset-specific statistics).
- **Sparse trading.** Some names often have no trade in a minute: TGP 62% and USX 46% of regular-hours minutes, ASML 12%, ABR 7%, UBS 6%, the
  remaining 12 assets under 1.3%. We treat a minute with no trade bar as a minute without a trade and carry the last trade price forward within the day (a zero return). This is an assumption: the export cannot prove that a missing bar means no trade, and it is the only reading under which the sparse names have usable targets. Targets exist only for minutes up to the last bar of a file.
  Dropping every window that touches a gap would have kept 0.02% of TGP, 0.8% of USX and 23 to 34% of ASML, ABR and UBS (decision D8). The specification asks to remove forward windows that cross non-trading intervals; carrying the price forward treats every missing bar as a quiet minute, which the files cannot confirm, so full compliance with that requirement is an open qualification (Section 7, caution 4, shows the strict alternative). Minutes after the last bar of a file (TSLA stops at 15:49 on its last day) are missing data, not no-trade minutes, and are outside the session.
- **Zero volatility.** When the price does not move for H minutes, RV is exactly 0 and the target is log(eps). At H = 5 this is 21% of TGP and
  11% of USX target rows over January to June (22% and 12% of the March to June validation rows; 1% of UBS); at H = 30 it is essentially zero (decision D3, `docs/DATASET_PROFILE.md`).
- **Quote bars with seconds.** Some bid and ask bars are stamped with seconds (for example 09:30:01); they are assigned to their minute (ASML, ABR, UBS, NIO and TGP have hundreds each). Assuming that is the right reading is decision I8.
- Bid above ask is essentially absent (2 of 46,405 matched regular-hours minutes for NIO, about 0.0043%, and none for the other assets), and no regular-hours trade bar has zero volume (zero-volume bars exist only at 16:00 and later).
- **Missing days and shared gaps.** BA, GS and UAL have no data at all on 3 and 4 June (all three blocks; other assets trade those days), and on 5 May 11:27-11:31 nine assets miss trade, bid and ask together. Whole missing days create no rows; the shared minutes are treated like any missing trade minute. The data profile lists both (`docs/DATA_PROFILE.md`).

**Holdout note.** The specification asks that the final test month stays untouched until all choices are made, and this project did not fully meet that. Our first data profiles were computed on all dates of each file, including July and, for six assets, early August. They gave per-asset coverage facts (the July test set has 8 to 21 trading days depending on the asset, and the files end on different dates) and
per-asset shares of exactly-zero targets and of retained rows, and two preprocessing decisions (D3, the constant eps; D8, carry-forward of minutes without a trade) cite those shares. July was therefore not strictly untouched when those decisions were made, and the comparison below cannot prove that they were unaffected.
What did not happen: no model was ever fit on July and no forecast or score on July was computed before the choices were frozen; the final script was run exactly once, afterwards (Section 8).
What we did: after an independent review pointed the problem out, every profile, feature, run and table was rebuilt from bars before 2021-07-01 only (`config.DEVELOPMENT_END`; the parser reads whole files but discards rows from July on as soon as their timestamps are parsed, before it counts, de-duplicates or computes anything), and only `scripts/run_final.py` loads July. The rebuilt profiles reproduce the sparsity diagnosis: the displayed shares of exactly-zero targets differ from the all-dates profile by at most 0.001
(for example TGP at H = 5: 20.9% against 20.8%), but the share of rows kept by the strict window rule changes by up to 3.28 percentage points (COIN 86.2% to 89.5%, NFLX 84.4% to 87.1%, the others by less than 2 points). These are rounded profile cells from two versions of the preprocessing, so they show that the diagnosis does not hinge on July, not that the exposure had no influence. The exposure cannot be undone: the July result in Section 8 is one evaluation of the frozen models on data that no model was fit on, made after the coverage facts and the zero-target shares of July had been seen. `docs/HOLDOUT_STORY.md` has the full account.

## 3. Targets and predictors

With P_t the trade close, r_t = log(P_t / P_{t-1}) inside a day (no overnight return) and
RV_{t,H} = sqrt(sum_{j=1..H} r_{t+j}^2), the target is y_{t,H} = log(RV_{t,H} + eps), eps = 1e-8. A row at minute t uses predictors
from bars up to and including t (the forecast is made when the bar labelled t is complete) and a target from bars t+1 to t+H. Windows never cross the close.

Predictors (98 per row: 97 computed from the bars, plus the time-of-day volume baseline that is fitted per fold; groups in `docs/FEATURE_MATRIX.md` section B):

| Group | Contents |
|---|---|
| Price and volatility | log returns and log past RV over 1, 5, 15, 30 (RV also 60) minutes; rolling high-low range and distance from the high and low over 5-60 minutes; ratios of short to long volatility |
| Trading activity | log volume, value and ticks (current, rolling sums over 5-60, means over 5 and 30), volume acceleration, volume relative to the asset's usual level at that time of day (fitted per fold, decision D19: a training row uses the mean over strictly earlier training days of the same time bucket, a scored row uses the mean over all training days; a bucket needs at least 25 eligible rows, about five days, before it has a baseline), trade-gap flags |
| Quotes and liquidity | relative spread in basis points, its change and rolling mean, standard deviation and maximum; midpoint returns and midpoint realized volatility; bid-versus-ask volume and tick imbalance; quote activity; quote age |
| Calendar | minutes since the open, minutes to the close, harmonics of the time of day, day-of-week indicators |
| Cross-asset | mean return and log of mean past RV of the other assets at the same minute, the target asset excluded |

At the open a window uses the bars available so far (its RV is rescaled to a full-window scale) and "minutes since open" tells the model how short it is (decision D18).

## 4. Models and training pipelines

Models: the **historical-volatility baseline** (forecast log(RV over the preceding H minutes)); **Ridge** and **Lasso** (median imputation,
standardization); **XGBoost** (histogram trees). Hyperparameters are chosen only on training rows: the training days are split in time,
the earliest 80% of days fit candidate settings and the latest 20% score them, and the chosen setting is refit on all training rows. Everything that depends on data (the time-of-day baseline, per-asset normalization, class thresholds) is refit on the inner-fit days inside this tuning, so the days that score a candidate never shape its preprocessing. XGBoost searches the depth (2, 3, 5, 7) and then the minimum child weight (20, 100, 400) and refits with the tree count picked on the inner block; Lasso and Ridge use wide alpha grids that were extended after a first run picked values at the edge.

Pipelines: **per asset** (one model per asset), **pooled** (one model on all assets, with no asset indicator and no per-asset standardization; the predictors are still the asset's own) and **pooled with identifiers**
(asset indicators plus per-asset z-scores, from fit-row statistics, of the price, activity, quote and cross-asset predictors; the calendar terms and the trade-missing flag are not normalized). **Leave-one-asset-out** trains a pooled model on 16
assets, recomputes the cross-asset predictors without the held-out asset so that it influences nobody's features, and predicts the 17th.

### 4.1 The benchmark and the three models: formulas and Table 1

All models forecast the same target from the same rows. With the one-minute log return $r_t = \log(P_t / P_{t-1})$ (inside one trading day), the target is

$$y_{t,H} = \log\left(RV_{t,H} + \varepsilon\right), \qquad RV_{t,H} = \sqrt{\sum_{j=1}^{H} r_{t+j}^{2}}, \qquad \varepsilon = 10^{-8} \tag{1}$$

**Benchmark (historical volatility).** The forecast is the realized volatility of the past $H$ minutes, with no parameters (at the open it uses the returns available so far, rescaled to a full window, decision D18):

$$\hat{y}^{\,\mathrm{base}}_{t,H} = \log\left(\sqrt{\sum_{j=0}^{H-1} r_{t-j}^{2}} + \varepsilon\right) \tag{2}$$

**Ridge and Lasso.** Both are linear in the $K$ standardized predictors $z_k$ (median imputation, then standardization):

$$\hat{y}_{t,H} = b_0 + \sum_{k=1}^{K} b_k z_k, \qquad \hat{b}^{\mathrm{ridge}} = \arg\min_{b} \sum_t \left(y_t - \hat{y}_t\right)^2 + \alpha \sum_k b_k^{2}, \qquad \hat{b}^{\mathrm{lasso}} = \arg\min_{b} \frac{1}{2n}\sum_t \left(y_t - \hat{y}_t\right)^2 + \alpha \sum_k \left|b_k\right| \tag{3}$$

**XGBoost.** A sum of $M$ regression trees, each fitted to the error left by the trees before it, with learning rate $\eta = 0.05$ and an L2 penalty $\lambda = 1$ on the leaf values:

$$\hat{y}_{t,H} = \sum_{m=1}^{M} \eta \, f_m\left(x_t\right) \tag{4}$$

**Skill relative to the benchmark.** Out-of-sample $R^2$ is measured against the benchmark, so the benchmark scores $0$ and a perfect forecast $1$:

$$R^{2} = 1 - \frac{\sum_t \left(y_t - \hat{y}_t\right)^{2}}{\sum_t \left(y_t - \hat{y}^{\,\mathrm{base}}_t\right)^{2}} \tag{5}$$

Table 1 states, for each row, the one thing that changes relative to the row above.

**Table 1.** The benchmark and the three models. $R^2$ and RMSE (of log volatility) are for $H = 15$, pooled models with asset ids, validation folds 1-4 (Section 7.1).

| Model | Idea | What changes relative to the row above | $R^2$ | RMSE |
|---|---|---|---|---|
| Benchmark (historical volatility) | the next $H$ minutes look like the last $H$ minutes, eq. (2) | nothing is learned | 0 | 0.872 |
| Ridge | a weight for each predictor, all weights shrunk toward 0, eq. (3) | weights are learned from the predictors | 0.535 | 0.594 |
| Lasso | same, but weak predictors are dropped, eq. (3) | the penalty $\alpha \sum \lvert b_k \rvert$ replaces $\alpha \sum b_k^{2}$, so many weights become exactly 0 | 0.533 | 0.596 |
| XGBoost | many small if-then trees added together, eq. (4) | weights are replaced by rules, which allows interactions and non-linear effects | 0.538 | 0.593 |

*Notes to Table 1.* $K = 98$ predictors (115 columns once the asset indicators are added). Ridge searches $\alpha \in \{0.01, 0.1, \dots, 10^{5}\}$ (8 values) and Lasso $\alpha \in \{10^{-6}, \dots, 0.3\}$ (12 values), on the last 20% of the training days (Section 4). XGBoost searches the depth $\{2, 3, 5, 7\}$ and the minimum child weight $\{20, 100, 400\}$ and stops adding trees by early stopping (at most 800). Fit time per run: Ridge 13-20 s, Lasso 39-104 s, XGBoost 48-84 s. The three learned models are within 0.005 of each other in $R^2$, so in this data most of the gain over the benchmark comes from the extra information in the predictors, not from the form of the model (Section 7.1).

## 5. Validation

No random splits. Four expanding walk-forward folds (train Jan-Feb, validate Mar; Jan-Mar then Apr; Jan-Apr then May; Jan-May then Jun),
with a gap of 30 minutes between the end of training and the start of validation (at least H for every horizon). Scaling, normalization,
class thresholds and tuning are computed from training rows of each fold only. The final test (Jan-Jun train, July) was run once, after the choices were frozen (Section 8); before that no July forecast or score had been computed, though the earlier all-dates profiles are disclosed in the holdout note in Section 2. Tests in `tests/` check that predictors do not move when later bars change, that predictions do not depend on validation targets,
and that the held-out asset has no influence in leave-one-asset-out.

All models of a comparison group are compared on **common rows**: for each horizon and fold, only the (time, asset) rows every model of that group predicted. The groups have different rows: at H = 15 the main comparison (Section 7.1) has 528,084, the feature-set and window experiments 532,711, and the June sweeps 137,631.

## 6. Metrics and the concepts behind them

- **Realized volatility (RV).** The square root of the sum of squared one-minute log returns over a window. It estimates how much the price
  moved in that window from high-frequency data. It is persistent, which is why it can be forecast.
- **Rolling high-low range.** The highest high minus the lowest low over the last k minutes (we divide by the price). A range-based volatility proxy
  that also uses information inside the minute bars.
- **Pooled model.** One model fitted on the stacked rows of all assets, instead of one model per asset. It has more data and tests whether patterns transfer between assets.
- **Asset-specific normalized features.** The selected price, activity, quote and peer predictors are rescaled with the mean and standard deviation of that asset in the fit rows, so
  assets with different volume or volatility levels become comparable; asset indicators let the model recover level differences.
- **MAE, RMSE** on log volatility, and **out-of-sample R2 relative to the baseline**: 1 - SSE(model) / SSE(baseline). Zero means no better than the
  historical-volatility rule; one means perfect.
- **QLIKE.** A loss for variance forecasts. With realized variance v = RV^2 and forecast h, QLIKE = v/h - log(v/h) - 1. It is zero when h = v and penalizes under-forecasts (h much smaller than v) far more than over-forecasts of the same ratio. It is among the losses (with squared error on variances) whose ranking of competing forecasts is preserved when the realized variance is replaced by a noisy proxy, provided the proxy is conditionally unbiased for the true variance given the information used (Patton, 2011, "Volatility forecast comparison using imperfect volatility proxies", Journal of Econometrics 160(1), 246-256); we treat that as an approximation.
  We use h = max(exp(prediction) - eps, 0)^2 and floor both variances at 1e-12, so a forecast at the floor against a realized variance well above it gives a huge ratio v/h. QLIKE is a different criterion from the log-scale R2, RMSE and Spearman and can rank models differently.
- **Rank correlation.** Spearman correlation between predicted and realized log volatility: the correlation of their ranks, so only the ordering matters.
- **PR-AUC.** Area under the precision-recall curve (average precision) for the rare top-decile class. A model with no skill scores the share of positive rows, not 0.5.
- **Recall among the highest-volatility intervals.** The share of true top-decile rows found when the 10% of rows with the highest score are flagged (we also report precision at that point). Scores that tie at the cut-off are ordered by time and then asset, a deterministic convention that favours early rows when a model predicts a constant.
- **Calibration.** Whether predicted probabilities match observed frequencies: a reliability table over up to ten probability-quantile bins (identical probabilities stay in one bin), the expected calibration error (weighted mean gap) and the Brier score.
- **Ridge and Lasso.** Both shrink coefficients; Ridge (L2 penalty) shrinks them smoothly, Lasso (L1) sets many exactly to zero and so selects predictors. The strength alpha is the key choice.
- **XGBoost settings.** Number of trees; learning rate (shrinks each tree's contribution); maximum depth; minimum child weight (the minimum sum of second-derivative weights in a leaf, which for squared error is a minimum number of rows); row and column subsampling per tree; L2 (lambda) and L1 (alpha) penalties on leaf weights.

The top-decile **label** is 1 when RV is at or above the 90th percentile of that asset's training-period RV. Because the cut-off is fixed from the past, the share of positive rows in a later month can differ from 10%. The **flag budget** used for recall and precision is a different thing: the 10% of evaluated rows with the highest score within each reported slice, which does not use the label threshold. PR-AUC is computed as average precision. Baseline probabilities do not exist (its score is a volatility), so its calibration and Brier cells are blank.

## 7. Validation results

All numbers below are from the 222 validation runs of `scripts/run_experiments.py` (four walk-forward folds, January to June 2021, horizons 5, 15 and 30 minutes), made with the final code
(`reports/results/summary.md` and the tables in `reports/results/tables/` hold every number; the figures are in `chart/`). Models of a table are compared on common rows (Section 5); the sweeps of 7.8 are a separate June-only set of runs. "R2" is the
out-of-sample R2 relative to the historical-volatility baseline (0 = no better than the baseline). There is no uncertainty quantification (no bootstrap or fold-level interval), so small differences
should not be read as rankings.

**Three cautions that apply to every table.**

1. *The baseline is weak exactly where the gains are largest.* At the open the baseline sees only the minutes since 09:30 (rescaled, decision D18). In the 09:30 half hour its RMSE is 1.37 at both H = 15 and H = 30, against
   0.45 and 0.25 for XGBoost; in the rest of the day the baseline is 0.82 and 0.37 against 0.60 and 0.29. Restricted to rows where the baseline sees a full H-minute window (`e1_summary_fullwindow.csv`), the best R2 is 0.45 at H = 15 and 0.38 at H = 30,
   not 0.54 and 0.70. Read the headline R2 as "gain over a baseline that is handicapped at the open".
2. *H = 5 is dominated by two illiquid names.* TGP and USX have a realized volatility of exactly zero (target = log eps = -18.4) in 22% and 12% of the H = 5 validation rows (21% and 11% over January to June in the data profile). Without them (`e1_summary_excl_illiquid.csv`, the same fits scored on fewer rows) the baseline RMSE falls from 2.32 to 0.88; the best model's RMSE is 1.68 with them (XGBoost, pooled with ids) and 0.64 without (Lasso per asset, a different winner), and the best R2 is 0.465 against 0.476. Absolute H = 5 errors are therefore not comparable with H = 15 and 30. QLIKE is more fragile still: on the sparse names the baseline's forecast (the preceding window's volatility) is often at the variance floor while the realized variance is not, which makes the baseline's QLIKE about 10^5 at every horizon; the July by-asset slices put the largest QLIKE on TGP, USX and ABR (Section 8).
3. *The market-volatility regime is mostly the time of day.* In every fold all rows of the first 30 minutes of the day are in the "turbulent" regime and none of the "calm" or "middle" rows is; these opening rows are 20-21%, 42-46%, 32-35% and 53-54% of the turbulent rows in folds 1 to 4 (H = 5, 15, 30; `regime_open_overlap.csv`). The high R2 of XGBoost in the turbulent regime (0.76 at H = 15 and 0.92 at H = 30, against 0.47 and 0.36 in the calm regime; `fig4_by_regime.png`)
   therefore mostly repeats caution 1 and does not show that the models are better in turbulent markets; the regime comparison is descriptive.
4. *Missing bars are treated as quiet minutes.* The specification asks to remove forward windows that cross non-trading intervals. We carry the last price forward instead (D8), because the files cannot tell a quiet minute from an export gap or a halt (the shared gap on 5 May 11:27-11:31 shows that a missing bar is not always quiet). Restricting to windows without any missing trade minute (`e1_summary_strict.csv`, the same fits rescored) keeps 445,618, 405,879 and 369,443 rows at H = 5, 15 and 30 (against 542,204, 528,084 and 506,904) and gives a best R2 of 0.463, 0.420 and 0.500 (against 0.476, 0.538 and 0.702). The kept rows are mostly the liquid names (TGP keeps 0.02%), so part of the change is the different cohort. Full compliance with the specification on this point is an open qualification.

### 7.1 Do boosted trees beat the baseline and the linear models? (RQ1, `fig1_r2_models_pipelines.png`)

Every model beats the historical-volatility baseline clearly, at every horizon and in every pipeline: R2 0.45 to 0.48 at H = 5, 0.50 to 0.54 at H = 15 and 0.60 to 0.70 at H = 30 (RMSE of log volatility 0.59 against 0.87 at H = 15, 0.29 against 0.53 at H = 30).

XGBoost versus the best linear model is not a material difference at H = 5 and H = 15: the best R2 is 0.476 (XGBoost, pooled with ids) against 0.475 (Lasso, per asset) at H = 5, and 0.538 against 0.537 (Lasso) and 0.536 (Ridge) at H = 15. At H = 30 it is 0.702 against 0.693 (Ridge, pooled with ids), about
one point. The pool is nine learned configurations (three models by three pipelines) per horizon and fold. The winners by fold at H = 15 are XGBoost with ids, Ridge with ids, XGBoost with ids and Lasso per asset; at H = 30 XGBoost with ids, Ridge with ids, plain pooled XGBoost (0.727, ahead of XGBoost with ids at 0.719) and Ridge per asset. The fold-to-fold spread of XGBoost with ids (0.52 to 0.58 at H = 15, 0.67 to 0.74 at H = 30) is larger than the gap between models. The one clear difference is the pooled pipeline without asset information:
Ridge and Lasso lose a lot there (R2 0.503 against about 0.535 with ids at H = 15; 0.604 against about 0.69 at H = 30, and a QLIKE about ten times worse), whereas XGBoost does not (0.531 and 0.696), presumably because trees can recover an asset's level from the other predictors.
(Fit time, mean per run: Ridge 13 to 20 s, Lasso 39 to 104 s, XGBoost 48 to 84 s; `fits_summary.csv`.)

### 7.2 Do quote variables add to trade data? (RQ2, `fig5_ablation.png`)

A little, mostly at the longer horizons, and the cross-asset predictors add a little more. With pooled models with ids, going from trade-only to trade + quotes to everything gives R2 0.466, 0.467, 0.469 (Lasso) and 0.474, 0.475, 0.476 (XGBoost) at H = 5; 0.513, 0.523, 0.530 and 0.525, 0.531, 0.533 at H = 15; and
0.638, 0.662, 0.681 and 0.662, 0.683, 0.690 at H = 30. So quotes add 0.001 to 0.024 and the cross-asset group a further 0.001 to 0.019, almost nothing at H = 5. The R2 gains are positive in all six comparisons (RMSE and Spearman agree), but QLIKE is mixed: it worsens for Lasso at H = 5 (23, 95, 105) and for XGBoost at H = 15 and 30 when the peer group is added (0.2925 to 0.2975 and 0.164 to 0.168), so the conclusion is about the log scale. With no interval estimate we claim no more than "small and consistent in R2".

### 7.3 Pooled, per-asset and unseen assets (RQ3, `fig1`, `fig7_leave_one_asset_out.png`)

Pooled with ids and per-asset training are almost the same for Ridge and Lasso at H = 15 and 30 (R2 within 0.004); at H = 5 per-asset Ridge is lower (0.447 against 0.469) and per-asset Lasso higher (0.475 against 0.469); XGBoost is better pooled than per asset (0.702 against 0.678 at H = 30, 0.538 against 0.528 at H = 15). Pooling without ids is the weak option for linear models (7.1).
Leave-one-asset-out (H = 15, fold 4 only, mean over the 17 assets of the per-asset R2, `loao.csv`): XGBoost transfers reasonably (unseen asset 0.368, against 0.410 pooled and 0.430 pooled with ids, where the asset was in training); Lasso transfers badly (0.239 against 0.316 and 0.413), with NKE (-0.47) and UBS (-0.13) worse than the baseline.
All 17 XGBoost leave-one-asset-out R2 values are positive, but the unseen-asset model beats the seen plain pooled model on only 2 of 17 assets and the seen pooled model with ids on 3 of 17, so the transfer loss is real, if moderate. This is one fold and one horizon. In `fig7` the plotted seen comparator is the plain pooled model.

### 7.4 By asset, horizon, time of day and regime (RQ4, `fig2`, `fig3`, `fig4`)

No asset has a negative R2 for XGBoost with ids. At H = 15 the R2 runs from 0.32 (COIN) to 0.59 (USX) with a median of 0.38; at H = 30 from 0.27 (COIN) to 0.83 (USX), median 0.48; at H = 5 from 0.34 to 0.49. The sparse names (USX, TGP, UBS) have the largest gains, probably because their baseline is poor (not tested).
By time of day (`fig2_error_by_time_of_day.png`) the XGBoost error peaks around 13:00 at H = 5 and 15 and ranges only from 0.24 to 0.36 over the day at H = 30; the baseline's error is much larger in the first half hour at H = 15 and 30 (caution 1), while at H = 5 its worst bucket is 13:30 (RMSE 2.60, against 2.17 at 09:30). For the regime see caution 3. Longer horizons are easier in log terms: RMSE 1.68, 0.59 and 0.29 at H = 5, 15 and 30 for the best model.

### 7.5 Top-decile classification (RQ5, `fig6_classification.png`)

The label is "realized volatility at or above the 90th percentile of the asset's training-period distribution". Because that cut-off is fixed from the past, the share of positive rows in validation is 6.9%, 6.5% and 6.3% (H = 5, 15, 30), not 10%, and varies by month. PR-AUC for the baseline rule is 0.30, 0.38, 0.36, for logistic regression 0.57, 0.68, 0.71 and for XGBoost
0.57, 0.69, 0.72; ROC-AUC 0.80 to 0.86 for the baseline and 0.92 to 0.95 for both models. Flagging the top 10% of rows by score finds 67% (H = 5), 78% (H = 15) and 81% (H = 30) of the true high-volatility rows with XGBoost, at a precision of 0.46 to 0.51. Pooled calibration is good (expected calibration error 0.005 to 0.008 over quantile bins; Brier 0.042, 0.033, 0.030), though not uniformly so by asset (COIN at H = 15: 0.022 in validation, 0.029 in July).
In the first 30 minutes the positive share is 37% (H = 15) and the 10% flag budget finds only 25% of them, the lowest recall of any bucket, although the ranking itself is good there (average precision 0.78, the highest of any bucket, against 0.26 at 15:30): the budget, not the ranking, is what limits the opening. The weakest asset is TGP (PR-AUC 0.33 at H = 15), the strongest NIO (0.82).

### 7.6 Window sizes (RQ6, `fig10_window_sizes.png`)

For H = 15 with pooled models with ids, the short, base and long rolling-window sets give R2 0.523, 0.530, 0.532 (Lasso) and 0.532, 0.533, 0.536 (XGBoost). Longer windows help very slightly; the effect is smaller than the fold-to-fold spread. The experiment varies a bundle of windows and the number of predictors together (73, 97 and 114 predictors computed from the bars; 74, 98 and 115 once the fitted time-of-day baseline is added), so it does not isolate a single window length. QLIKE does not rank the sets as R2 does (XGBoost: short 0.287, base 0.298, long 0.292).

### 7.7 Regularization and tuning (RQ7)

Tuned settings (E1, the 222 individual fits per model family stored in the run files; `fits.csv` holds per-run averages): Lasso alpha has a median of about 1e-3 (6% of fits at the smallest value of the grid, 1e-6); Ridge alpha a median of about 1e3 (5% at the smallest, 3% at the largest value); Lasso keeps 43 of the predictors per asset on average and 84 to 97 in pooled models. XGBoost chose depth 2 in 52% of fits (depth 3: 25%, 5: 17%, 7: 7%) and the
minimum child weight is spread evenly over 20, 100 and 400; the median number of trees is 116. **Depth 2 is the lowest depth we offered, so the grid is still too narrow at the shallow end** (a depth-1 setting was not tried), and at least one fit reached 799 of the 800 trees allowed. The sensitivity sweeps (`fig8`, `fig9`) are described in 7.8.
The Lasso coefficients of the pooled models with ids (`lasso_features.csv`) show short-window volume and range, and minutes since open, as the largest at H = 5, and asset indicators (USX, NIO, UBS) and time-of-day terms at H = 15 and 30.

### 7.8 Sensitivity sweeps

These sweeps are descriptive: pooled models with ids, H = 15, trained on January to May and scored on June (one fold), one setting changed at a time around a fixed base configuration (XGBoost: depth 6, minimum child weight 100,
learning rate 0.1, row and column subsampling 0.8, L2 penalty 1, L1 penalty 0, 400 trees; it is not the tuned setting of Section 4). Nothing was selected from them. Validation RMSE of log volatility; `chart/fig8_regularization.png`, `chart/fig9_xgboost_sweeps.png`,
`reports/results/sweeps_linear.csv`, `sweeps_xgb.csv`.

*Ridge and Lasso (RQ7: the effect of the regularization parameter).* Ridge is almost insensitive: RMSE 0.6347 for alpha from 0.01 to 1, 0.6359 at 1e3 and 0.6421 at 1e5. Lasso is equally flat while it keeps almost every predictor (0.6352 to 0.6353 for alpha up to 3e-5 with 114 or 115 of the 115 predictors; 0.6356 at 1e-4 with 106),
then worsens as it prunes: 0.6377 with 72 predictors (alpha 1e-3), 0.6447 with 43 (1e-2), 0.658 with 33, 0.729 with 18 and 0.849 with 2 (alpha 0.3). So light shrinkage costs nothing, and a model with 43 predictors is within 0.01 of the best RMSE; the best Ridge and the best Lasso are both 0.635.

*XGBoost (RQ7: trees, learning rate, depth, minimum child weight, subsampling, L1 and L2).* The base setting scores 0.6508. What helps is making the model simpler: learning rate 0.03 gives 0.6361 (0.3 gives 0.6946); depth 3 gives 0.6347 (depth 9 gives 0.6589); minimum child weight 500 gives 0.6417
(1 gives 0.6595); and the number of trees, where the base setting is best at about 50 trees (0.6393) and drifts up to 0.6508 at 400 (the later trees overfit at this learning rate). What barely matters is subsampling (rows 0.5 or 1.0: 0.6519 and 0.6523; columns 0.5 or 1.0: 0.6456 and 0.6505)
and the L1 and L2 leaf penalties (all within 0.006 of the base; L2 of 100 gives 0.6448, L1 of 10 gives 0.6486). Among the changes at 400 trees the best is depth 3, which brings XGBoost to 0.6347, the same as the best Ridge (the lowest value among all saved points is 0.6332, minimum child weight 500 with 100 trees), which agrees with the main comparison (7.1): with these predictors boosted trees can match but not clearly beat a regularized linear model.
Terms: the learning rate shrinks the contribution of each new tree; the minimum child weight is the smallest sum of second-derivative weights allowed in a leaf (for squared error, a minimum number of rows), so larger values forbid leaves that fit a few rows; the L1 and L2 penalties shrink the leaf values.

## 8. Final evaluation (July)

*Protocol.* The final test trains on January to June and scores July 2021, once, with the choices frozen in `reports/final_choice.json` before July is read: per horizon the model, pipeline and feature set (chosen from the validation results of Section 7), and the classifier. The script (`scripts/run_final.py`) refuses to run without `--confirm-frozen`, validates the frozen choice before it reserves anything,
creates its own exclusive attempt file before it reads July, writes its outputs to its own folder and refuses an ordinary second run while any attempt file exists. The baseline is scored on exactly the same rows as the model; results are reported overall and by asset, time of day and market regime, with the same cautions as Section 7.
The run is made by an independent runner who changes nothing after seeing the result.

*Result.* One attempt (`attempt_000_first`, code commit `d077873`, run by an independent runner in about 10 minutes; the runner reported that all 180 tests and the June rehearsal passed first, a transcript of which is not stored in the repository). Baseline and model were scored on exactly the same rows (n = 101,709 / 99,059 / 95,084 at H = 5 / 15 / 30; 17 assets, July 1 to July 30; about 28% fewer rows than a June fold, consistent with files that end early in July; not broken down by cause). Frozen choice for every horizon: XGBoost, pooled with ids, all predictors; classifier XGBoost, pooled with ids.

| H | model | R2 oos | RMSE | MAE | Spearman | baseline RMSE |
|---|---|---|---|---|---|---|
| 5 | XGBoost pooled+ids | 0.494 | 1.699 | 0.719 | 0.641 | 2.388 |
| 15 | XGBoost pooled+ids | 0.540 | 0.619 | 0.263 | 0.836 | 0.914 |
| 30 | XGBoost pooled+ids | 0.710 | 0.259 | 0.185 | 0.894 | 0.480 |

Top-decile classification (flag = per-asset top-decile threshold from the fit rows; the July positive rate is 6.2% / 5.9% / 5.4%):

| H | model | PR-AUC | ROC-AUC | recall at flag | precision at flag | ECE | Brier |
|---|---|---|---|---|---|---|---|
| 5 | baseline | 0.264 | 0.778 | 0.399 | 0.249 | | |
| 5 | XGBoost | 0.513 | 0.925 | 0.663 | 0.413 | 0.004 | 0.040 |
| 15 | baseline | 0.340 | 0.834 | 0.488 | 0.286 | | |
| 15 | XGBoost | 0.625 | 0.947 | 0.764 | 0.448 | 0.002 | 0.033 |
| 30 | baseline | 0.332 | 0.843 | 0.507 | 0.272 | | |
| 30 | XGBoost | 0.634 | 0.949 | 0.790 | 0.424 | 0.005 | 0.030 |

*Reading.* The July R2 (0.494, 0.540, 0.710) is close to the validation R2 of the same configuration (0.476, 0.538, 0.702): the model did not fall apart on unseen data, and it beats the historical-volatility baseline at every horizon (the baseline R2 is zero by construction, RMSE falls by 29% to 46%). Spearman is also higher than the baseline's at every horizon. The classifier's probabilities are well calibrated (ECE at most 0.005) and PR-AUC is about twice the baseline's.
Cautions that apply to July as to Section 7: the baseline QLIKE is enormous (about 10^5 at all horizons, and the XGBoost QLIKE at H = 5 is 1,157). The by-asset slices place it on the sparse names: at H = 5 the baseline's QLIKE is 1.5 million on USX and 1.3 million on TGP, and XGBoost's is 14,568 on TGP and 51 on USX, below 1 for every other asset; the cause is forecasts at or near the variance floor against realized variance that is not (Section 6), not a verified decomposition of rows. QLIKE is a separate criterion from R2 and is informative here only for the models at H = 15 and 30 (0.333 and 0.150); the per-asset table shows R2 from 0.34 (NET) to 0.64 (UBS) at H = 15; the H = 30 classification slice at 14:30 has no positive at all (7,950 rows), so its PR-AUC is undefined; the test is one month, so the differences between XGBoost and the linear models seen in validation (about 0.001 at H = 5 and 15) are far too small to be tested here and were not re-examined. Only the frozen XGBoost configuration and the baseline were scored on July (no linear model), and it is a single evaluation after the disclosed exposure of Section 2. Nothing was tuned or changed after the result was seen (INV5). Full tables: `reports/results/final/attempt_000_first/` (`final_metrics.csv`, slices by asset, time of day and regime).

## 9. Decisions and limitations

All design choices that the description leaves open are listed with their status in `docs/QUESTIONS.md` (D1-D20). The main ones: missing minutes are carried
forward (D8), eps = 1e-8 (D3), windows are partial at the open (D18), per-asset top-decile thresholds (D1), regime terciles of the cross-asset mean volatility (D6), a time-of-day volume baseline frozen on the fit rows (D19). The independent review of 2026-12-02 and our response are in `docs/reviews/`; its findings changed the data handling, the validation protocol and the tables, and every validation result in this report was produced after those fixes.
Limitations: about six months of data from one year; assets with different coverage; illiquid names (TGP, USX) have a large share of exactly-zero volatility at H = 5;
the July test set is short; predictions of log volatility are not bias-corrected before QLIKE; there are no uncertainty intervals; the time zone, the bar-label convention and the meaning of missing bars are assumptions (D8, D10, I8); the XGBoost depth grid is cut at its shallow end; and July was exposed through the early data profiles (Section 2).

## 10. Reproducing the results

See `README.md`: build the data set (`scripts/build_dataset.py`), run the validation experiments (`scripts/run_experiments.py`, `scripts/run_sweeps.py`),
build tables and figures (`scripts/make_tables.py`, `scripts/regime_overlap.py`). The final test was run once (`attempt_000_first`; its saved tables are in `reports/results/final/attempt_000_first/`); its command, `scripts/run_final.py --confirm-frozen`, is documented in `README.md` but is refused while that attempt file exists, so reproduction of Section 8 means reading the saved files.

## 11. Team and contributions

Team of five (Columbia IEOR E4525). The capabilities column is to be filled by each member with the F-ids in `docs/FEATURE_MATRIX.md` that they own, can explain and defend in the review; nothing is pre-filled on anyone's behalf.

| member | UNI | capabilities (F-ids) they own and can explain |
|---|---|---|
| Zitian (Teddy) Chen | zc2949 | *to be filled* |
| Hancen Fan | hf2553 | *to be filled* |
| Bowen Wang | bw2953 | *to be filled* |
| David Guo | zg2626 | *to be filled* |
| Yang Dai | yd2915 | *to be filled* |
