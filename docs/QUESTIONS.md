# Question matrix / 问题矩阵

The single place where every open question lives. Five sections:

- **A.** Research questions mapped to experiments (what the report must answer)
- **B.** Design decisions (things the project description leaves to us)
- **C.** Concepts we must research and explain (the description says "research and report")
- **D.** Data checks (things to verify in the raw files)
- **E.** Questions for the instructor

Status: `OPEN` not started, `WIP` in progress, `DONE` answered (fill in the Answer column
and, if it changes code, the commit). Update this file in the same commit that resolves a row.
Owner is blank until the team splits the work.

---

## A. Research questions → experiments

These are the four findings the project description says the project will produce
(RQ1–RQ4), plus extra questions we think the review will probe (RQ5–RQ7).

| ID | Question | Experiment | Models / variants compared | Metrics | Output | Status |
|----|----------|------------|----------------------------|---------|--------|--------|
| RQ1 | Do boosted trees materially beat the historical-volatility baseline and regularized linear models? | E1: same features, same folds, three model families, for each H in {5,15,30} | baseline, Ridge, Lasso, XGBoost | OOS R² vs baseline, MAE, RMSE (log vol), QLIKE, rank corr | Table by H; bar chart of R² vs baseline | DONE on the validation folds (report section 7.1); July not used |
| RQ2 | Do bid-ask and quote-activity variables add predictive value beyond trade data? | E2: feature-group ablation | three sets: trade-only (T), trade+quote (TQ), trade+quote+cross-asset (ALL); Lasso and XGBoost, pooled with ids | change in R² and QLIKE vs trade-only (the permutation importance of the first plan was not done; the description does not ask for it) | Ablation table and figure | DONE on the validation folds (report section 7.2); July not used |
| RQ3 | Does a pooled multi-asset model beat independently fitted models? Does it transfer to an unseen asset? | E3: three pipelines. E3b: leave-one-asset-out (train on 16, test on the 17th) | per-asset, pooled, pooled + asset ids and normalized features | per-asset metrics, win count across 17 assets; LOAO vs in-sample pooled | Table by asset; LOAO table | DONE on the validation folds (report section 7.3); July not used |
| RQ4 | How does accuracy change across assets, horizons, time of day and market regime? | E4: slice the E1/E3 predictions, no new fitting | best model per pipeline | metrics by asset, H, 30-minute bucket of the day, volatility regime | Heatmaps and line plots | DONE on the validation folds (report section 7.4); July not used |
| RQ5 | Can we detect top-decile volatility intervals? | E5: classification of RV in the top decile of the training distribution | logistic (regularized), XGBoost classifier, baseline rule from past RV | PR-AUC, recall in the top decile, calibration curve | PR curves; calibration plot | DONE on the validation folds (report section 7.5); July not used |
| RQ6 | How sensitive are results to rolling-window sizes? (description: "experiment with the window size") | E6: vary window set for rolling features | three window sets (short: up to 15 minutes, base: up to 60, long: up to 120; returns and past RV always include 1, 5, 15, 30); Lasso and XGBoost, pooled with ids, H = 15; nothing was chosen from them, the base set is the default | validation R², QLIKE | Sensitivity table and figure; paragraph in report 7.6 | DONE on the validation folds (report section 7.6); July not used |
| RQ7 | How strong should regularization be, and which features survive Lasso? | E7: regularization path | Ridge/Lasso alpha grid; XGBoost depth, learning rate, trees, minimum child weight, subsampling, L1 and L2, one setting at a time (June, H = 15) | validation curves; tuned settings of every fit; share of folds in which Lasso keeps each predictor (`lasso_features.csv`) | Path plots; counts of stably selected predictors in report 7.7 | DONE on the validation folds (report section 7.7-7.8); July not used |

---

## B. Design decisions

Defaults are what the code uses until the team decides otherwise. When a decision is made,
write the final choice and the reason in the Answer column.

| ID | Decision | Options | Default now | Why it matters | Owner | Status | Answer / reason |
|----|----------|---------|-------------|----------------|-------|--------|-----------------|
| D1 | Top-decile threshold for the classification label | per asset vs pooled; always computed on the training part of each fold | per asset, train fold only | A threshold using test data leaks the future | | WIP | Implemented in prep.FoldPrep (per asset, fit rows only, also inside the tuning split). Team to confirm |
| D2 | What counts as the final "July" test set | use all July data that exists; per-asset end dates differ | all available July rows, report n per asset | The files end on 7/13 for 4 assets (AMZN, NET, TSLA, USX) and on 7/15 or later for the rest, so July is 8 to 21 trading days (X1) | | OPEN | |
| D3 | Constant eps in log(RV + eps) | 1e-8, smaller than the smallest positive RV, or drop RV = 0 rows | `1e-8` in `config.EPS` | RV is exactly 0 when the price does not move; eps changes the lower tail a lot. Measured on the features: TGP has 21% of 5-minute past windows with RV = 0 (log eps = -18.4), TSLA 0.01% | | WIP | Measured on the targets with bars before July only (DATASET_PROFILE.md): at H=5 the target is log(eps) for 20.8% of TGP rows, 10.8% of USX, 1.3% of UBS (under 1% elsewhere); at H=15 only TGP 2.0%, USX 0.4%; H=30 about 0. Team to decide eps (a larger eps compresses the gap) or report H=5 for TGP and USX separately |
| D4 | Gap between train end and validation start | H for each H, or 30 min for all | 30 minutes for all (`config.GAP_MINUTES`) | Required to be at least H; one gap for all keeps folds identical across H | | OPEN | |
| D5 | Definition of "asset-specific normalized features" for pipeline 3 | z-score with train-fold mean and std per asset; divide by asset's train-fold median; time-of-day normalization | z-score per asset with train-fold statistics | Must be fit on train only | | WIP | Implemented in prep.AssetNormalizer (per-asset z-score from the fit rows, pooled fallback). Team to confirm |
| D6 | Definition of "market-volatility regime" for slicing results | terciles or quartiles of the cross-asset mean RV; thresholds from training data | terciles of cross-asset mean RV | Needed for RQ4 | | WIP | Implemented in evaluation.market_regime (terciles of the cross-asset mean past RV, cut points from the eligible training rows per horizon and fold). Team to confirm |
| D7 | Rolling window sizes | {5,15,30,60} minutes and longer ones | decide in E6, validation folds only | Must be justified in the report | | OPEN | |
| D8 | Minutes with no trade (missing bars) | leave gaps and drop affected samples; carry the last trade price forward inside the day (return 0, volume 0) | **carry forward** (`config.FILL_GAPS = True`); keep `trade_missing` as a flag and use "leave gaps" as a sensitivity check | We assume a missing bar means no trade happened, so the price did not change; the export cannot prove it. Dropping gaps keeps only 0.02% of TGP, 0.8% of USX, 23% of ASML, 29% of ABR and 34% of UBS samples (H=30, bars before July), versus 92% for all with the fill (DATA_PROFILE.md) | | WIP | Changed on 2026-12-02 after profiling all 17 files. Team to confirm. |
| D9 | Price used for returns | trade close vs bid-ask midpoint | trade close | The description defines returns from the trade price P_t | | OPEN | |
| D10 | Timestamp convention for a bar | label is the start of the minute vs the end | assume start of the minute; verify with the first bar at 09:30 | Decides which bar is the last one before 16:00 and when the target window ends | | OPEN | |
| D11 | Hyperparameter tuning scheme | tune on the four walk-forward folds; nested inner time split | the four folds; final July set untouched until all choices are frozen | Description: tuning only on training portions; test untouched | | WIP | Implemented in models.py: tuning on an inner time split (last 20% of training days) of each fold, with all preprocessing refit on the inner-fit days; the final test was untouched until the choices were frozen (D20). Team to confirm |
| D12 | Cross-asset features when some assets have no bar at a minute | average the assets that are present; require at least k present | average the assets present at that minute (the count is not recorded) | The "other 16" definition must exclude the target asset | | WIP | Implemented in cross_asset.py (assets present at that minute, target excluded). Team to confirm |
| D13 | Days with early close (half days) and windows crossing the close | drop any sample whose target window crosses the last bar of the day | drop | Required by data-preparation step 7 | | OPEN | |
| D14 | Metric for model selection inside folds | MAE on log vol, RMSE, QLIKE | RMSE on log vol | Needs one primary metric so tuning is not ambiguous | | WIP | RMSE on log vol is the tuning metric in models.py. Team to confirm |
| D15 | QLIKE on which scale | QLIKE uses variance (RV²) not log RV; define exactly | variance scale, state formula in report | Easy to compute on the wrong scale | | WIP | Implemented in evaluation.qlike (variance scale, forecast (exp(pred)-eps)^2, floor 1e-12). Team to confirm |
| D16 | Assets cover different periods, so the folds have uneven or empty training sets | per-asset folds on calendar months as in Table 1, skip an asset in a fold where it has no train data; or restrict to the common window from 2/1 | calendar-month folds as in Table 1; an asset with no training data in a fold is skipped for that fold. COIN has no data before 4/14, so it has no fold 1, no fold 2 training and is only a late member of the pooled set | Files are three batches: starts 1/4, 1/11, 2/1 (COIN 4/14); ends 7/13 to 8/13. The "July" test set is 8 to 21 trading days depending on the asset | | OPEN | |
| D17 | Illiquid assets (TGP 62% and USX 46% of RTH minutes have no trade; ASML 12%, ABR 7%, UBS 6%; bars before July) | keep all 17 and report by asset; or exclude TGP and USX from pooled training and report them separately | keep all 17, report per asset, and report a scoring-only table without TGP and USX (the models are still trained with them; a refit without them is not done) | Their RV is mostly zero returns, which can distort pooled models and averages | | OPEN | |
| D18 | Rolling windows at the open | partial windows (bars so far); full windows only (NaN until the window is full); skip the first W minutes | partial windows, with past RV rescaled to a full-window scale and `mso` (minutes since open) as a feature | Dropping the first 30 minutes loses 8% of the day, which is the most volatile part | | WIP | Implemented in `features.py`; change here if the team prefers another choice |
| D19 | Time-of-day volume baseline | historical form for fit rows (mean over strictly earlier fit days of the asset and 5-minute bucket, NaN until 25 eligible rows) and frozen full-fit form for scored rows | both forms, built from fit rows only (`prep.FoldPrep`); the normalizer is fit on the historical form the model trains on | The causal version has no future information but is refit on validation days (review R2) | | WIP | Changed after the review; the inputs are the historical form for fit rows and the frozen full-fit form for scored rows (no form that uses validation days is an input) |
| D20 | Final model choice (frozen 2026-12-03, before the July test) | best of ridge / lasso / xgb x per-asset / pooled / pooled+ids x feature sets, read from the four validation folds only | XGBoost, pooled+ids, all predictors (ALL) at H = 5, 15 and 30; top-decile classifier: XGBoost, pooled+ids. Rule: highest pooled validation R² per horizon (0.476, 0.538, 0.702) | Margins over the best linear model are small (about 0.001 at H = 5 and 15, about 0.009 at H = 30), so the choice is not a strong claim; the report states this. Fixed in `reports/final_choice.json`, which the final script checks (closed schema) before it reserves the one attempt | | DONE | Frozen by the team lead on 2026-12-03. Changing it after the July test is run would be a second look (INV5) |

---

## C. Concepts to research and report

The description marks each of these with "research this" or "what is this?". Each needs a
short, correct explanation in the report because it will come up in the review.

| ID | Concept | Where it appears | Our one-line understanding (edit as we learn) | Owner | Status |
|----|---------|------------------|-----------------------------------------------|-------|--------|
| C1 | Realized volatility | feature 4.1, target | square root of the sum of squared one-minute log returns over a window | | OPEN |
| C2 | Rolling high-low range | feature 4.1 | max high minus min low over the last k minutes, often divided by price | | OPEN |
| C3 | Pooled model | Section 5 | one model fit on rows from all assets together | | OPEN |
| C4 | Asset-specific normalized features | Section 5 | features rescaled by each asset's own typical level so assets are comparable | | OPEN |
| C5 | QLIKE | Section 7 | a volatility-forecast loss that penalizes under-prediction more than over-prediction; robust ranking property | | OPEN |
| C6 | Rank correlation | Section 7 | Spearman or Kendall correlation between predicted and realized volatility | | OPEN |
| C7 | PR-AUC | Section 7 | area under the precision-recall curve; suited to the rare top-decile class | | OPEN |
| C8 | Recall among top-decile intervals | Section 7 | share of the true high-vol intervals the model flags | | OPEN |
| C9 | Calibration | Section 7 | whether predicted probabilities match observed frequencies | | OPEN |
| C10 | Regularization effect (Ridge vs Lasso) | RQ7 | shrinkage; Lasso also selects features | | OPEN |
| C11 | XGBoost hyperparameters | RQ7 | learning rate, depth, min child weight, subsampling, L1 and L2 on leaf weights | | OPEN |

---

## D. Data checks

Checked means we actually looked at the file, not that the description says so.

| ID | Check | Finding so far | Status |
|----|-------|----------------|--------|
| X1 | Date range per asset | All 17 checked (first on all dates, since the review R3 on bars before July only; see I7). Three batches start on 1/4 (AMZN, NET, NVDA, TSLA, USX), 1/11 (BA, GS, NIO, NKE, UAL, ZNGA) and 2/1 (ABR, ASML, NFLX, TGP, UBS); COIN starts 4/14 13:25 (its listing day). Last trade date runs from 7/13 to 8/13. July test set is 8 to 21 days per asset. The last day of some files is cut before 16:00 (TSLA 7/13 ends 15:49). **Whole trading days are missing for BA, GS and UAL on 6/3 and 6/4** (all three blocks; other assets trade those days, so it is a coverage gap, not a market closure); no other asset misses a whole day (independent audit and `docs/DATA_PROFILE.md`, calendar check, F63) | DONE (raises D16, I6, I8) |
| X2 | Timestamp format | TSLA uses `1/4/21 9:30`; NIO uses `2021-01-11 09:30:00`. The parser accepts both; every dated record of all 17 files parses (some files, for example AMZN, NFLX and NKE, have undated text lines before the first dated record of a block, which are ignored) | DONE |
| X3 | Time zone | Consistent with US Eastern: trade blocks start at 09:30 for 15 of 17 assets (NFLX 09:31, COIN 13:25 on its listing day), bid/ask start near 04:00. The files do not say it, so keep as an assumption | DONE (assumption) |
| X4 | File layout | Rows 1–4 are headers (`BarTp,Trade`, blank, asset name, column names). Trade block is columns 0–7, bid block 9–16, ask block 18–25, each with Dates, Open, Close, High, Low, Value, Volume, Number Ticks. NIO's header row says `Unnamed: n`, so do not rely on header names | WIP |
| X5 | Row counts | TSLA: trade 51,625, bid 121,213, ask 120,955 rows. Matches the description (about 51,625 and 121,000) | DONE for TSLA |
| X6 | Bid and ask extended hours | Bid/ask run to 16:01+ and, for NIO, until 19:59; trade blocks also have a few bars after 16:00. The grid keeps 09:30–15:59 only | DONE |
| X7 | Bid > ask violations | Bid close above ask close in 0 of the matched RTH minutes for 16 assets and in 2 of 46,405 (about 0.0043%; 3/25 09:58 and 3/31 15:54) for NIO. Not systematic. Pre-market quotes look noisy (first TSLA bid row: open 450, close 709) but they are outside RTH | DONE |
| X8 | Duplicate timestamps | None in any block of any asset | DONE |
| X9 | Missing minutes within RTH | Very uneven. Under 1% for 11 assets (COIN is 1.2%, 250 of 21,450 minutes); ABR 7%, UBS 6%, ASML 12%, USX 46%, TGP 62% (bars before July). Also 0 to 50% of RTH minutes have no bid or ask (TGP: no ask in 49.8%, USX 31%). On 5/5 11:27-11:31 nine assets miss trade, bid and ask at once, which looks like an upstream gap (data profile, section on shared gaps). See D8, D17 and I8 | DONE (raises D8, D17, I8) |
| X10 | Meaning of Value for bid and ask blocks | Not clear (price times size?). Only matters if we use it as a feature | OPEN |
| X11 | Zero-volume trade bars | None in regular hours for any asset (a bar exists only if there was a trade). Zero-volume bars do exist outside regular hours (2,953 in the development period, all at 16:00 or later), so state this as a regular-hours fact | DONE |

---

## E. Questions for the instructor

Course rule: post on Ed Discussion before going to office hours. Do not email to request a
time slot. A team of 5 does not need to send the roster email.

| ID | Question | Why we need it | Status |
|----|----------|----------------|--------|
| I1 | Where do we upload the report and code, and by when (before 12/8, or before our own slot)? | The announcement says "we will indicate how to do so shortly" | OPEN, not yet asked |
| I2 | Report format and length; code format; include data or only a README? | Avoid a rejected submission | OPEN, not yet asked |
| I3 | Review format: slides needed? Does each member present a part? | 30-minute review per project | OPEN, not yet asked |
| I4 | Is there a grading rubric? | Prioritize the work | OPEN, not yet asked |
| I5 | Should the report state each member's contribution? | The announcement requires a substantial part per member | OPEN, not yet asked |
| I6 | The 17 files cover different periods (starts 1/4, 1/11, 2/1, COIN 4/14; ends 7/13 to 8/13), so the July test set is 8 to 21 days depending on the asset. Is that intended, and should we use calendar months as in Table 1? | See X1, D2, D16 | OPEN, all 17 files now checked, ready to ask |
| I7 | Disclose to the instructor that, before the July freeze, the team saw per-asset shares of exactly-zero volatility targets and of retained rows computed over all dates including July and August (no forecasts, no July model scores)? | Review R3; honesty about the holdout | WIP: the team decided on 2026-12-03 to mention it to the instructor; the email text is in `docs/HOLDOUT_STORY.md` section 7 and is not sent yet |
| I8 | Do quote bars stamped with seconds (for example 09:30:01) belong to their enclosing minute? | Review R6; NIO and TGP | OPEN, ask or state as an assumption |

Draft Ed post for I1 to I5 (choose Question, Public; search Ed for "project" first):

> **Final project: submission and review details**
>
> Hi Professor Bienstock and TAs,
>
> Our team (5 members) is working on the Intraday Volatility project. A few things we're unsure about:
>
> 1. **Upload:** Where do we upload the report and code, and what is the deadline (before 12/8, or before our own review slot)? Is there a required format or page limit for the report?
> 2. **Review:** Do we need slides, or do we walk through the report and code directly? Does each member present a part?
> 3. **Grading:** Is there a rubric or grading breakdown for the report and the review?
> 4. **Work split:** Should the report state each member's contribution?
>
> Thank you!

## Data and publication review, 2026-12-07

The review in `reviews/data_paper_review_2026-12-07.md` closes cache integrity and missing-input publication defects without changing feature/target formulas. Missing independent-refit records remain an evidence limitation: the report no longer treats those unarchived numerical claims as verified. No new modelling choice or July scoring attempt was made.
