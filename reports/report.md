# Forecasting Intraday Volatility from Trade and Quote Activity

IEOR E4525, Fall 2026. A multi-asset comparison of regularized regression and gradient-boosted trees.

> Status: draft written alongside the code. Sections 1-6 and 9 describe what the code does. Section 7 reports the
> **validation** results (walk-forward folds 1-4); the July test set is reported in Section 8 only after the team freezes
> its choices and runs `scripts/run_final.py` once. Team members and contributions: see Section 11 (to be filled by the team).

## 1. Question

How accurately can recent trading activity, bid-ask behavior, cross-asset information and time-of-day effects predict an
asset's volatility over the next H = 5, 15 or 30 minutes, and does a boosted-tree model beat the historical-volatility
baseline and regularized linear models? We study 17 US equities with one-minute trade, bid and ask bars (January to July 2021).
Four findings are asked for: (1) trees versus baseline and linear models, (2) the value of quote data beyond trade data,
(3) pooled versus per-asset models and transfer to an unseen asset, (4) accuracy by asset, horizon and time of day.

## 2. Data

Each file holds three side-by-side blocks (trade, bid, ask) of one-minute bars with open, close, high, low, value, volume and
number of ticks. The blocks have different lengths, because bid and ask include extended hours, so rows are **not aligned across
blocks**. We parse each block by column position, drop duplicates (none were found), convert timestamps to US Eastern time
(the files carry no time zone; trade bars start at 09:30 and quotes near 04:00, which is consistent), and join on timestamp.
We keep regular trading hours, bars 09:30 to 15:59 (390 per day), and put every asset on the full minute grid so that missing
minutes are explicit. Details and counts per asset are in `docs/DATA_PROFILE.md`.

What the profile showed, and what we did about it:

- **Different periods.** The files start on 1/4, 1/11 or 2/1 (COIN on its listing day, 4/14) and end between 7/13 and 8/13. The "July" test
  set is therefore 8 to 21 trading days depending on the asset, and COIN has no training data in the first two folds. We keep calendar-month
  folds as specified. The per-asset pipeline skips an asset with fewer than 2,000 training rows in a fold; the pooled models still predict for such an asset (COIN in the first two folds, with a missing time-of-day baseline and no asset-specific statistics).
- **Sparse trading.** Some names often have no trade in a minute: TGP 62% and USX 46% of regular-hours minutes, ASML 12%, ABR 7%, UBS 6%, the
  rest under 2%. We treat a minute with no trade bar as a minute without a trade and carry the last trade price forward within the day (a zero return). This is an assumption: the export cannot prove that a missing bar means no trade, and it is the only reading under which the sparse names have usable targets. Targets exist only for minutes up to the last bar of a file.
  Dropping every window that touches a gap would have kept 0.02% of TGP, 0.8% of USX and 23 to 34% of ASML, ABR and UBS (decision D8). Minutes after the last bar of a file (TSLA stops at 15:49 on its last day) are missing data, not no-trade minutes, and are outside the session.
- **Zero volatility.** When the price does not move for H minutes, RV is exactly 0 and the target is log(eps). At H = 5 this is 21% of TGP and
  11% of USX target rows (1% of UBS); at H = 30 it is essentially zero (decision D3, `docs/DATASET_PROFILE.md`).
- **Quote bars with seconds.** Some bid and ask bars are stamped with seconds (for example 09:30:01); they are assigned to their minute (ASML, ABR, UBS, NIO and TGP have hundreds each). Assuming that is the right reading is decision I8.
- Bid above ask is essentially absent (at most 0.004% of minutes), and no trade bar has zero volume.

**Holdout note.** The first data profiles were computed on all dates, including July and August, and two decisions (D3, D8) quoted their per-asset shares of exactly-zero targets and of retained rows. No forecast and no model score on July was ever computed. After the independent review, all profiles, features, runs and tables use bars before 2021-07-01 only (`config.DEVELOPMENT_END`), and the numbers in this report were recomputed that way; only `scripts/run_final.py` loads July.

## 3. Targets and predictors

With P_t the trade close, r_t = log(P_t / P_{t-1}) inside a day (no overnight return) and
RV_{t,H} = sqrt(sum_{j=1..H} r_{t+j}^2), the target is y_{t,H} = log(RV_{t,H} + eps), eps = 1e-8. A row at minute t uses predictors
from bars up to and including t and a target from bars t+1 to t+H. Windows never cross the close.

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

Pipelines: **per asset** (one model per asset), **pooled** (one model on all assets, no asset information) and **pooled with identifiers**
(asset indicators plus per-asset z-scores, from fit-row statistics, of the price, activity, quote and cross-asset predictors; the calendar terms and the trade-missing flag are not normalized). **Leave-one-asset-out** trains a pooled model on 16
assets, recomputes the cross-asset predictors without the held-out asset so that it influences nobody's features, and predicts the 17th.

## 5. Validation

No random splits. Four expanding walk-forward folds (train Jan-Feb, validate Mar; Jan-Mar then Apr; Jan-Apr then May; Jan-May then Jun),
with a gap of 30 minutes between the end of training and the start of validation (at least H for every horizon). Scaling, normalization,
class thresholds and tuning are computed from training rows of each fold only. The final test (Jan-Jun train, July) is untouched until the
end: no July forecast or score has been computed, though the earlier all-dates profiles are disclosed in the holdout note in Section 2. Tests in `tests/` check that predictors do not move when later bars change, that predictions do not depend on validation targets,
and that the held-out asset has no influence in leave-one-asset-out.

All models are compared on **common rows**: for each horizon and fold, only the (time, asset) rows every compared model predicted.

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
- **QLIKE.** A loss for variance forecasts. With realized variance v = RV^2 and forecast h, QLIKE = v/h - log(v/h) - 1. It is zero when h = v, penalizes
  under-forecasts more than over-forecasts of the same ratio. It is one of the losses (with squared error on variances) whose ranking of competing forecasts is preserved when the realized variance is only a noisy proxy for the true one (Patton, 2011); that robustness assumes the forecasts and the proxy are both on the variance scale, as here.
  We use h = max(exp(prediction) - eps, 0)^2, and floor both variances at 1e-12.
- **Rank correlation.** Spearman correlation between predicted and realized log volatility: the correlation of their ranks, so only the ordering matters.
- **PR-AUC.** Area under the precision-recall curve (average precision) for the rare top-decile class. A model with no skill scores the share of positive rows, not 0.5.
- **Recall among the highest-volatility intervals.** The share of true top-decile rows found when the 10% of rows with the highest score are flagged (we also report precision at that point). Scores that tie at the cut-off are ordered by time and then asset, a deterministic convention that favours early rows when a model predicts a constant.
- **Calibration.** Whether predicted probabilities match observed frequencies: a reliability table over up to ten probability-quantile bins (identical probabilities stay in one bin), the expected calibration error (weighted mean gap) and the Brier score.
- **Ridge and Lasso.** Both shrink coefficients; Ridge (L2 penalty) shrinks them smoothly, Lasso (L1) sets many exactly to zero and so selects predictors. The strength alpha is the key choice.
- **XGBoost settings.** Number of trees; learning rate (shrinks each tree's contribution); maximum depth; minimum child weight (the minimum sum of second-derivative weights in a leaf, which for squared error is a minimum number of rows); row and column subsampling per tree; L2 (lambda) and L1 (alpha) penalties on leaf weights.

The top-decile label is 1 when RV is at or above the 90th percentile of that asset's training-period RV. Because the cut-off is fixed from the past, the share of positive rows in a later month can differ from 10%.

## 7. Validation results

To be filled from `reports/results/summary.md` once the validation runs made by the fixed code finish: common-row comparison of models and pipelines (E1), the quote and cross-asset ablation (E2), the window-size experiment (E6), the top-decile classification (E5) and leave-one-asset-out, and errors by asset, horizon, time of day and regime, always with row counts. Sensitivity tables: rows with a full H-minute baseline window, strict target windows (no no-trade minute), and without TGP and USX.

## 8. Final evaluation (July)

Reserved. Filled only after the team freezes its choices (`reports/final_choice.json`) and runs `scripts/run_final.py --confirm-frozen` once.

## 9. Decisions and limitations

All design choices that the description leaves open are listed with their status in `docs/QUESTIONS.md` (D1-D19). The main ones: missing minutes are carried
forward (D8), eps = 1e-8 (D3), windows are partial at the open (D18), per-asset top-decile thresholds (D1), regime terciles of the cross-asset mean volatility (D6), a time-of-day volume baseline frozen on the fit rows (D19). The independent review of 2026-12-02 and our response are in `docs/reviews/`; its findings changed the data handling, the validation protocol and the tables, and every validation result in this report was produced after those fixes.
Limitations: about six months of data from one year; assets with different coverage; illiquid names (TGP, USX) have a large share of exactly-zero volatility at H = 5;
the July test set is short; predictions of log volatility are not bias-corrected before QLIKE.

## 10. Reproducing the results

See `README.md`: build the data set (`scripts/build_dataset.py`), run the validation experiments (`scripts/run_experiments.py`, `scripts/run_sweeps.py`),
build tables and figures (`scripts/make_tables.py`), and, once, the final test (`scripts/run_final.py --confirm-frozen`).

## 11. Team and contributions

To be filled by the team: each member's name, UNI and the capabilities (F-ids in `docs/FEATURE_MATRIX.md`) they own and can explain in the review.
