# Forecasting Intraday Volatility from Trade and Quote Activity

*IEOR E4525 project report · Fall 2026*

## Abstract

We forecast realized volatility over the next 5, 15, and 30 minutes using one-minute trade and quote bars for 17 US equities. We compare a historical-volatility benchmark, Ridge, Lasso, and gradient-boosted trees on shared scoring rows in four expanding walk-forward folds. Pooled XGBoost with asset identifiers achieved benchmark-relative out-of-sample $R^2$ of 0.476, 0.538, and 0.702 at the three horizons. The gains over the best linear configurations were approximately 0.001, 0.001, and 0.009. Quote and peer-asset features modestly improved log-scale forecast accuracy. Restricting evaluation to rows with a full benchmark window reduced $R^2$ to 0.450 and 0.384 at 15 and 30 minutes. The frozen XGBoost configuration scored 0.494, 0.540, and 0.710 in a single July evaluation. Earlier descriptive profiles included July aggregates, so this evaluation measures the performance of the frozen model under that disclosed exposure. Most of the observed improvement was relative to the persistence benchmark, and its size depended on the scoring population and the benchmark's available history.

## 1. Introduction

Recent realized volatility provides a natural starting point for intraday forecasting. The question is how much information remains in trading activity, bid and ask quotes, and contemporaneous activity in other equities once recent volatility is observed. The HAR-RV literature motivates measuring realized volatility at several time scales. Our study uses minute-scale windows and a same-horizon historical-volatility rule as the benchmark. [Corsi (2009)](https://doi.org/10.1093/jjfinec/nbp001)

The study separates three comparisons. First, we compare regularized linear models and boosted trees under the same time-ordered protocol. Second, we add quote and peer features in stages to measure their incremental value, and compare separate asset models with two pooling strategies. Third, we examine how results vary by horizon, asset, time of day, and market-volatility regime. The regression task forecasts log realized volatility. The secondary classification task ranks intervals by their likelihood of exceeding a training-period high-volatility threshold.

## 2. Data and prediction tasks

### 2.1 Market data and observation grid

The sample contains trade, bid, and ask bars for 17 US equities in 2021. Each source file has three side-by-side blocks with different coverage, including extended-hours quotes. We parse the blocks independently, align them by asset and timestamp, and retain a regular-session grid from 09:30 through 15:59 Eastern time. The export lacks time-zone and bar-label metadata. We interpret each timestamp as Eastern and each label as the start of its minute. We floor second-offset quotes to the enclosing minute and retain the latest record if timestamps collide after flooring. A forecast labelled $t$ is made after that minute's bar is complete. Quote features update only when both quotes are positive and the ask is at least the bid. Otherwise both sides carry forward the last valid pair within the session; leading minutes without a valid pair remain missing. The per-asset profiles document raw coverage, missing minutes and quote checks. [Data profile](../docs/DATA_PROFILE.md)

We carry the last observed trade price forward over missing bars within a session, producing zero returns until the next trade. We keep leading minutes before the first observed trade and minutes beyond the file's final trade as unavailable for price-based calculation. Missing bars can also reflect gaps in the export or a halt. Nine equities lack trade and quote records during the same five-minute interval on 5 May. The primary analysis treats such within-session gaps as quiet minutes and the strict-window sensitivity retains only targets whose defining window is fully observed. TGP and USX are especially sensitive to this choice because 62% and 46% of their development-period grid minutes lack a trade bar, respectively. [Missingness and session diagnostics](../docs/DATA_PROFILE.md)

### 2.2 Regression and classification outcomes

Let $P_t$ be the trade close, after within-session carry-forward where applicable. Define the one-minute log return within a session as $r_t=\log(P_t/P_{t-1})$. For a horizon of $H\in\{5,15,30\}$ minutes, realized volatility (RV) is the square root of the sum of squared future one-minute returns. The regression target is

$$
RV_{t,H}=\left(\sum_{j=1}^{H}r_{t+j}^{2}\right)^{1/2},\qquad
y_{t,H}=\log(RV_{t,H}+\varepsilon),\qquad \varepsilon=10^{-8}.
\tag{1}
$$

The $H$ future returns start after the predictor bar and remain inside the same trading session. For classification, the label is one at or above the asset- and horizon-specific 90th percentile of RV in the fit rows. The fraction of positives can change across validation months as the distribution moves relative to this training threshold. [Target and threshold implementation](../src/intraday/targets.py)

## 3. Methods

### 3.1 Predictors

The base specification uses 98 predictors before adding asset indicators. Ninety-seven are computed from the bars. The remaining predictor measures volume relative to the asset's typical activity in the same five-minute time-of-day bucket.

| Group | Examples |
|---|---|
| Prices and volatility | Current and trailing log returns, past RV, high–low range scaled by the current price, distances from recent extrema, and ratios of past volatility windows |
| Trading activity | Volume, value, tick counts, rolling totals and averages, volume acceleration, and trade-gap flags |
| Quotes and liquidity | Relative bid–ask spread, changes and rolling spread statistics, midpoint returns and RV, quote-side activity imbalances, and quote age |
| Calendar | Minutes from open and to close, intraday harmonics, and day of week |
| Peer assets | Mean contemporaneous return and log of mean past RV across available peers, excluding the forecast asset |

For ask $A_t$, bid $B_t$, and midpoint $M_t=(A_t+B_t)/2$, the relative spread is $(A_t-B_t)/M_t$. The feature expresses this difference in basis points. The rolling range is the highest high minus the lowest low in the trailing window. Near the open the feature calculations use the available within-session bars, and a clock-time predictor indicates proximity to the open. A training row's time-of-day volume baseline uses strictly earlier fit days. Scored rows use the baseline estimated over the fit block. At least 25 eligible rows are required in the asset and time bucket. [Predictor definitions](../docs/FEATURE_MATRIX.md#b-predictor-group-matrix)

### 3.2 Benchmark and learned models

The historical-volatility benchmark forecasts the next $H$ minutes from the preceding $H$ minutes. Let $\mathcal{I}_{t,H}$ index the $k$ available returns in that trailing window. On eligible rows its forecast is

$$
\widehat y^{\mathrm{base}}_{t,H}
=\log\!\left(\sqrt{\frac{H}{k}\sum_{i\in\mathcal{I}_{t,H}}r_i^2}+\varepsilon\right),
\qquad 1\leq k\leq H.
\tag{2}
$$

Here $H/k$ rescales the sum of squared returns when fewer than $H$ returns are available. The full-window sensitivity isolates rows where the benchmark has all $H$ returns. The historical log-RV forecast also serves as a ranking score for classification.

Ridge and Lasso use the same linear predictor $\widehat y=b_0+\sum_k b_k z_k$, with median imputation followed by standardization. For residuals $e_i=y_i-\widehat y_i$, the objectives are

$$
\mathrm{Ridge}:\quad \sum_i e_i^2+\alpha\sum_k b_k^2,
\qquad
\mathrm{Lasso}:\quad \frac{1}{2n}\sum_i e_i^2+\alpha\sum_k |b_k|.
\tag{3}
$$

Ridge shrinks the fitted coefficients toward zero, and Lasso can set them exactly to zero. XGBoost fits an additive sequence of regression trees, $\widehat y=b+\eta\sum_{m=1}^M f_m(x)$, where $b$ is the initial score, $\eta=0.05$ is the learning rate, and the leaf-weight L2 penalty is 1 in the main model. The secondary classification comparison uses regularized logistic regression and XGBoost with the pooled asset-identifier pipeline. [Chen and Guestrin (2016)](https://doi.org/10.1145/2939672.2939785)

### 3.3 Pooling and temporal validation

We compare three training pipelines. The **per-asset** pipeline fits a model for each equity and skips assets with fewer than 2,000 training rows. The **pooled** pipeline shares one model across equities and omits explicit asset identifiers and per-asset standardization. The **pooled with identifiers** pipeline adds asset indicators and standardizes selected price, activity, quote, and peer predictors within each asset using fit-row statistics. Calendar variables and the trade-missing flag retain their original encoding. In the leave-one-asset-out analysis, the model is fit on 16 equities and peer features are rebuilt without the held-out stock. [Pipeline implementation](../src/intraday/pipelines.py)

The four outer folds train on January–February, January–March, January–April, and January–May. Their corresponding validation months are March, April, May, and June. A 30-minute gap separates the fit and score periods and covers the longest target horizon. Hyperparameters are selected with a time split inside each training fold. Approximately the earliest 80% of eligible training days fit the candidates with their own preprocessing and thresholds, and the remaining days score them. Within these time-separated blocks, candidate fits use a seeded random subsample of at most 100,000 rows for regression and 150,000 for classification. XGBoost also caps the inner validation block at the same limit; linear models score the full inner validation block. These subsamples do not mix training and validation periods. The selected configuration is refit on all eligible rows in the outer training period. Regression tuning minimizes inner-block RMSE. Ridge and Lasso tune the penalty strength, and XGBoost tunes depth and minimum child weight, using early stopping to choose the tree count. Logistic regression selects regularization using inner-block AP. The XGBoost classifier selects its tree count by inner-block log loss. [Validation and tuning implementation](../src/intraday/validation.py), [model implementation](../src/intraday/models.py)

![Eight-panel overview of the intraday forecasting workflow and validation and July results](../chart/intraday-workflow-overview-E.png)

**Figure 1. Study workflow and evaluation.** Panels A–D describe the minute bars, forecast outcomes, predictor groups, and learners. The candlesticks in A are schematic. Panel E shows the repeated development loop and the separate final evaluation. Panels F–H give the fold schedule and the saved scores for the pooled XGBoost model with asset identifiers. The July estimates are from the single evaluation of the frozen configuration. [Vector figure](../chart/intraday-workflow-overview-E.pdf)

### 3.4 Comparisons and evaluation metrics

Within each comparison group, fold, and horizon, metrics use the intersection of scorable asset–minute rows across all compared models and the benchmark. The intersection differs across experiments. At 15 minutes, the main regression comparison contains 528,084 rows, feature and window comparisons contain 532,711, and the June-only sweeps contain 137,631. [Validation result tables](results/tables/)

On the log-volatility scale we report mean absolute error (MAE), root mean squared error (RMSE), and benchmark-relative out-of-sample $R^2$:

$$
R^2_{\mathrm{OOS}}=1-\frac{\sum_i(y_i-\widehat y_i)^2}
{\sum_i(y_i-\widehat y^{\mathrm{base}}_i)^2}.
\tag{4}
$$

The benchmark has $R^2_{\mathrm{OOS}}=0$ when the denominator is positive. Spearman correlation compares the ranks of realized and predicted log volatility. QLIKE evaluates variance forecasts, $v/h-\log(v/h)-1$, where $v=RV^2$ and $h=\max(\exp(\widehat y)-\varepsilon,0)^2$. Both variances are floored at $10^{-12}$. Very small forecasts of non-negligible realized variance can dominate this loss. The usual robustness result assumes a conditionally unbiased variance proxy. [Patton (2011)](https://doi.org/10.1016/j.jeconom.2010.03.034)

Classification metrics include average precision (AP), ROC-AUC, and recall and precision at a 10% flag budget. AP summarizes the precision–recall curve and its no-skill reference is the positive prevalence. The budget selects about 10% of the scored rows with the highest model scores within the evaluation slice. It is distinct from the fit-period RV threshold that defines the outcome. Tied scores are resolved in timestamp and asset order. Probability forecasts are evaluated with the Brier score (mean squared probability error) and the expected calibration error (ECE) across up to ten probability-quantile bins. The historical score has no probability calibration metrics. Market-volatility regimes use training terciles of the cross-asset mean past RV, separately by fold and horizon. [Metric definitions](../src/intraday/evaluation.py)

### 3.5 Final scoring protocol and prior exposure

The final protocol froze one model, pipeline, and feature set per horizon in a recorded configuration. The selected regression model and classifier both used XGBoost with asset identifiers and the full feature set. An independent runner fit on January–June and scored July in a single recorded attempt. The figure and final tables use that attempt's stored results. [Frozen configuration](final_choice.json), [run record](results/final/attempt_000_first/COMPLETE.json)

The earliest data and target profiles included July and some August records. The team saw aggregate coverage and shares of near-zero targets and retained rows, and those summaries informed the discussion of the epsilon and carry-forward policies. Before the final attempt there were no July forecasts or July scores, and July observations were never used for fitting. Development profiles and experiments were rebuilt using the pre-July data. The rebuilt profiles support the same qualitative sparsity diagnosis, with strict-window retention changing by as much as 3.28 percentage points across the old and rebuilt summaries. Those summaries do not identify the effect of prior exposure on the decisions. The single July score should therefore be interpreted under the disclosed exposure. [Holdout history](../docs/HOLDOUT_STORY.md)

## 4. Results

### 4.1 Skill against historical volatility and regularized regression

All nine learned configurations achieved positive benchmark-relative $R^2$ at all three horizons when performance was aggregated across the four development folds. Table 1 isolates the model-family comparison at 15 minutes for the pooled asset-identifier pipeline. The three learned models scored within 0.005 $R^2$ of each other at this horizon.

**Table 1. Benchmark and model comparison at $H=15$ minutes.** Results use 528,084 common validation rows across the four outer folds. Learned models use pooled training with asset identifiers and 98 numeric predictors, plus 17 asset indicators.

| Model | Forecast rule | $R^2$ | RMSE |
| --- | --- | --- | --- |
| Historical-volatility benchmark | Past realized volatility over the same horizon | 0.000 | 0.872 |
| Ridge | Linear regression with an L2 penalty | 0.535 | 0.594 |
| Lasso | Linear regression with an L1 penalty | 0.533 | 0.596 |
| XGBoost | Gradient-boosted regression trees | 0.538 | 0.593 |

Pooled XGBoost with asset identifiers achieved $R^2$ of 0.476, 0.538, and 0.702 at 5, 15, and 30 minutes. The best linear model at each horizon scored 0.475, 0.537, and 0.693, respectively. The leading model changed across validation months. For example, at 30 minutes plain pooled XGBoost scored 0.727 in the May fold and XGBoost with identifiers scored 0.719. Across folds, $R^2$ for the selected XGBoost configuration ranged from 0.522 to 0.578 at 15 minutes and from 0.671 to 0.740 at 30 minutes. The study reports these as descriptive differences and does not estimate uncertainty intervals. [Model and pipeline comparison](../chart/fig1_r2_models_pipelines.png), [fold-level results](results/tables/e1_by_fold.csv)

<!-- BEGIN SHARED refit-review -->
A repeat on a second machine changed the pooled 15-minute XGBoost $R^2$ from 0.5379 to 0.5392; a repeat with seed 1 gave 0.5393. The cross-machine change is comparable to the original gap of about 0.001 over the best linear configuration. These repeats include hyperparameter selection and fitting, so they describe variability of the full procedure rather than a fixed fitted model. They do not provide a confidence interval. Figure S11 compares the archived and repeated results. [Verification note](https://github.com/TeyeHanC/intraday-vol-forecast/blob/main/docs/reviews/verification_2026-12-07.md).
<!-- END SHARED refit-review -->

Figure 2 shows model-to-model differences across forecast horizons.

![MSE reductions relative to Ridge and differences from the best linear model](overleaf/figures/benchmark.png)

**Figure 2. Forecasting gains in walk-forward validation.** (a) Percentage reduction in MSE relative to Ridge, $100(\mathrm{MSE}_{\mathrm{Ridge}}-\mathrm{MSE}_{m})/\mathrm{MSE}_{\mathrm{Ridge}}$, for pooled Lasso and XGBoost with asset identifiers. Ridge uses the same pipeline and is the zero reference; positive values indicate lower error. All horizons share a linear scale. (b) XGBoost with identifiers minus the best linear configuration selected from the four-fold summary: per-asset Lasso at 5 and 15 minutes, Ridge with identifiers at 30 minutes. Bars combine all validation rows, rather than averaging monthly differences. Differences are in percentage points of R². These are descriptive differences, not estimates of statistical significance; monthly results are reported in the fold-level results table. [Vector figure](overleaf/figures/benchmark.pdf).

### 4.2 Feature ablation and cross-asset transfer

Adding quotes to trade-based predictors increased $R^2$ by 0.001–0.024 across Lasso and XGBoost and the three horizons. Adding peer-asset predictors increased it by a further 0.001–0.019. At 30 minutes, Lasso rose from 0.638 to 0.662 to 0.681, and XGBoost rose from 0.662 to 0.683 to 0.690. QLIKE rankings were mixed. For example, after peer features were added, XGBoost's QLIKE rose from 0.2927 to 0.2975 at 15 minutes. [Feature ablation table](results/tables/e2_ablation.csv), [ablation figure](../chart/fig5_ablation.png)

Per-asset and pooled-with-identifiers linear models were within 0.004 $R^2$ at 15 and 30 minutes. Plain pooling reduced both linear models' $R^2$ to roughly 0.503 and 0.604 at these horizons. In the 15-minute June leave-one-asset-out comparison, mean per-asset XGBoost $R^2$ was 0.368 on unseen assets, 0.410 for plain pooling with the asset seen in training, and 0.430 for pooling with identifiers with the asset seen in training. The corresponding Lasso values were 0.239, 0.316, and 0.413. The unseen-asset XGBoost result was positive for all 17 assets and higher than the seen plain-pooled result for two. This comparison covers one month and one horizon. [Transfer table](results/tables/loao.csv), [transfer figure](../chart/fig7_leave_one_asset_out.png)

### 4.3 Sensitivity to the opening benchmark and missing trades

The 15- and 30-minute benchmark had an opening half-hour RMSE of 1.37 at both horizons. The pooled XGBoost model with identifiers scored 0.45 and 0.25 in that period. Across the rest of the day, the benchmark scored 0.82 and 0.37, compared with XGBoost's 0.60 and 0.29. Requiring the benchmark to have all $H$ past returns reduced the best $R^2$ to 0.450 and 0.384 at 15 and 30 minutes. The large turbulent-regime gains overlap with this opening effect: the first 30 minutes were always classified as turbulent in the validation comparisons, accounting for 53–54% of turbulent rows in the June fold across horizons. [Time-of-day results](results/tables/slices_tod.csv), [regime overlap](results/tables/regime_open_overlap.csv)

At 5 minutes, exactly zero RV occurred in 22% of validation target rows for TGP and 12% for USX. Without these assets in the scoring population, the benchmark RMSE fell from 2.320 to 0.878 and the best learned RMSE from 1.679 to 0.642. The winning model on the smaller population was per-asset Lasso. Table 2 separates this scoring sensitivity from the restriction to complete target windows. All restrictions rescore the already-fitted models. [Illiquid-asset sensitivity](results/tables/e1_summary_excl_illiquid.csv), [asset slices](results/tables/slices_asset.csv)

**Table 2. Best validation $R^2$ under alternative scoring populations.** Each cell gives the best value across the evaluated model configurations and the number of common rows. Model rankings may differ across restrictions.

| Scoring population | 5 min | 15 min | 30 min |
| --- | --- | --- | --- |
| All common rows | 0.476 (542,204) | 0.538 (528,084) | 0.702 (506,904) |
| Full benchmark window | 0.472 (536,556) | 0.450 (508,316) | 0.384 (465,956) |
| No missing trade minute in target window | 0.463 (445,618) | 0.420 (405,879) | 0.500 (369,443) |
| Exclude TGP and USX | 0.465 (476,156) | 0.417 (463,756) | 0.491 (445,156) |

Across assets at 15 minutes, XGBoost with identifiers ranged from 0.323 $R^2$ for COIN to 0.594 for USX. At 30 minutes the range was 0.270–0.832 for the same two assets. Detailed results are available by asset, time of day, and realized market regime. [Asset figure](../chart/fig3_by_asset.png), [time-of-day figure](../chart/fig2_error_by_time_of_day.png), [regime figure](../chart/fig4_by_regime.png)

### 4.4 High-volatility classification

At 5, 15, and 30 minutes, XGBoost achieved AP of 0.573, 0.689, and 0.721 compared with 0.298, 0.375, and 0.365 for the historical score and 0.566, 0.683, and 0.710 for logistic regression. Under the 10% flag budget it retrieved approximately 67%, 78%, and 81% of positives. Positive prevalence was 6.9%, 6.5%, and 6.3%, respectively. Pooled binned ECE for XGBoost was approximately 0.006–0.008. Calibration varied across assets, reaching 0.022 ECE for COIN at 15 minutes in validation. [Aggregate classification results](results/tables/e5_classification.csv), [classification figure](../chart/fig6_classification.png)

<!-- BEGIN SHARED monthly-classification -->
Monthly diagnostics show why pooled classification metrics require care. At 15 minutes, positives made up 15.9% of March validation rows but 2.2–5.0% from April to June. In a repeat of the classification runs, XGBoost's AP was 0.79 in March and 0.46–0.59 in later months, compared with 0.52 and 0.22–0.30 for the historical score. Its probabilities were too low on average in March and too high afterwards; single-month ECE (0.011–0.018) exceeded the pooled value. These diagnostics come from the repeated runs, whereas the headline scores use the archived runs. [Verification note](https://github.com/TeyeHanC/intraday-vol-forecast/blob/main/docs/reviews/verification_2026-12-07.md).
<!-- END SHARED monthly-classification -->

At 15 minutes the opening half-hour had 37% positives. A 10% flag budget retrieved 25% of them, even though this bucket had the highest AP (0.78). This contrast separates ranking quality from the number of alerts allowed. Across assets at the same horizon, AP ranged from 0.33 for TGP to 0.82 for NIO. [Time-of-day slices](results/tables/e5_slices_tod.csv), [asset slices](results/tables/e5_slices_asset.csv), [regime slices](results/tables/e5_slices_regime.csv)

### 4.5 Single July evaluation

The frozen XGBoost configuration scored 0.494, 0.540, and 0.710 at 5, 15, and 30 minutes. Its RMSE was 29–46% lower than the historical benchmark across the three horizons. The benchmark and XGBoost were scored on identical rows spanning 17 assets from 1 to 30 July. July evaluated the frozen configuration against the historical benchmark. The comparisons between XGBoost and the linear models come from development folds. [Saved July metrics](results/final/attempt_000_first/final_metrics.csv)

**Table 3. July regression results for the frozen pooled XGBoost model with identifiers.** The benchmark and XGBoost share the scoring population at each horizon.

| H (min) | Rows | $R^2$ | RMSE | MAE | Spearman | Benchmark RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | 101,709 | 0.494 | 1.699 | 0.719 | 0.641 | 2.388 |
| 15 | 99,059 | 0.540 | 0.619 | 0.263 | 0.836 | 0.914 |
| 30 | 95,084 | 0.710 | 0.259 | 0.185 | 0.894 | 0.480 |

**Table 4. July classification results.** Recall and precision use the 10% flag budget. Calibration metrics apply to the XGBoost probabilities. The historical benchmark supplies a raw volatility ranking score.

| H (min) | Model | AP | ROC-AUC | Recall | Precision | ECE | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | Benchmark | 0.264 | 0.778 | 0.399 | 0.249 | — | — |
| 5 | XGBoost | 0.513 | 0.925 | 0.663 | 0.413 | 0.004 | 0.040 |
| 15 | Benchmark | 0.340 | 0.834 | 0.488 | 0.286 | — | — |
| 15 | XGBoost | 0.625 | 0.947 | 0.764 | 0.448 | 0.002 | 0.033 |
| 30 | Benchmark | 0.332 | 0.843 | 0.507 | 0.272 | — | — |
| 30 | XGBoost | 0.634 | 0.949 | 0.790 | 0.424 | 0.005 | 0.030 |

At 15 minutes, asset-level July $R^2$ ranged from 0.341 for NET to 0.640 for UBS. The 30-minute classification slice beginning at 14:30 had zero positives among 7,950 rows, leaving AP, ROC-AUC, and recall undefined. The July baseline's QLIKE was approximately $10^5$ at all three horizons. XGBoost's QLIKE was 1,157, 0.333, and 0.150. The per-asset losses show a concentration on sparse assets at five minutes. The summaries do not apportion the loss by individual forecast row. [Asset regression slices](results/final/attempt_000_first/final_slices_asset_reg.csv), [time-of-day classification slices](results/final/attempt_000_first/final_slices_tod_clf.csv)

## 5. Discussion

The historical benchmark and the learned models differ both in forecast form and in information available to them. The large gains over the benchmark establish the value of the learned pipelines relative to persistence in this sample. The small gaps among Ridge, Lasso, and XGBoost on shared input sets show how much smaller the observed model-family effect was. The ablation estimates incremental quote and peer value on the chosen scoring sets. They do not separately identify what proportion of the improvement over persistence was due to each predictor group.

The partial-window and strict-window results show that conclusions depend on the scoring population and the construction of the baseline. A shortened history limits the historical benchmark at the open. Forward-filling makes evaluation possible for sparse names and can suppress measured variation in intervals with unobserved prices. The strict-window sensitivity retains a more liquid population, which changes the estimand as well as the rows. The study cannot resolve the source of every missing bar or establish full compliance with excluding windows that cross genuine nontrading intervals. Time of day and market-volatility regime also overlap strongly in this sample.

The study covers 17 equities over part of 2021, with March–June validation and one July evaluation. Adjacent forecast windows overlap, and the report provides no dependence-aware interval estimates for model differences. The model comparisons are descriptive. QLIKE depends on the variance floor and the transformation from predicted log RV, with no retransformation bias correction. The early profiling exposure and the limited July coverage further constrain the holdout interpretation. The July result documents the performance of the frozen configuration under the observed conditions.

## 6. Conclusion

Across all three horizons, learned forecasts improved on the historical-volatility benchmark. The observed advantage of boosted trees over the best regularized linear models was small, and quote and peer information yielded modest additional log-scale gains. At longer horizons the opening contributed substantially to headline benchmark-relative gains. Reporting both the common-population comparison and the restricted-window evaluation makes that dependence visible.

## Reproducibility and contributions

<!-- BEGIN SHARED reproducibility -->
The repository includes development profiles, model and evaluation code, saved tables, and plotting scripts. An independent check rebuilt targets, benchmark forecasts, labels, and regimes from the raw files without importing the production parser, target, or metric functions. It reproduced the benchmark's validation results overall and by slice; 60 of the 222 validation runs were also refit. The verification script distinguishes strict table verification from a report of cross-machine differences and incomplete coverage. A separate seed-study runner records seeds, configuration, environment, and prediction checksums in an isolated output directory. Historical repeats remain archived evidence; the new runner does not establish bit-for-bit reproduction of those earlier runs. [Verification note](https://github.com/TeyeHanC/intraday-vol-forecast/blob/main/docs/reviews/verification_2026-12-07.md), [reproduction instructions](https://github.com/TeyeHanC/intraday-vol-forecast/blob/main/README.md). The course data are supplied separately. July results are read from the single recorded attempt and are not rerun for these checks. [July results](https://github.com/TeyeHanC/intraday-vol-forecast/tree/main/reports/results/final/attempt_000_first).
<!-- END SHARED reproducibility -->

The author contributions are listed below. AI-assisted editing supported the organization and evidence checks for this draft using the Scientific Agent Skills writing guidance. [Kassis et al. (2026)](https://arxiv.org/abs/2609.00065)

| Author | Contribution | Feature IDs |
| --- | --- | --- |
| Bowen Wang | Data ingestion, target construction, and temporal folds | F01–F10, F36, F37, F44, F63 |
| Zitian (Teddy) Chen | Feature construction and preprocessing | F11–F17, F38, F41, F43, F48, F50, F55 |
| Hancen Fan | Models, training pipelines, and robustness checks | F18–F25, F33, F39, F47, F49, F54 |
| Yang Dai | Evaluation, results, and report writing | F26–F30, F32, F40, F45, F46, F52, F53, F65, F67 |
| David Guo | Final-test protocol, research integrity, and project workflow | F31, F34, F35, F42, F51, F56–F62, F64, F66 |

## References

- Chen, T., and Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794. [DOI](https://doi.org/10.1145/2939672.2939785)
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174–196. [DOI](https://doi.org/10.1093/jjfinec/nbp001)
- Kassis, T., Agarwal, V., He, Y., Patel, D., and Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. arXiv:2609.00065. [Preprint](https://arxiv.org/abs/2609.00065)
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256. [DOI](https://doi.org/10.1016/j.jeconom.2010.03.034)

## Appendix A. Diagnostics and tuning sensitivity

The development calendar contains coverage gaps for BA, GS, and UAL on 3–4 June. No regular-session trade bar in the profile has zero volume. NIO has two crossed closes among 46,405 matched bid–ask minutes. Under the strict window rule, valid 30-minute labels represent 0.02% of TGP's grid rows and 0.8% of USX's. The corresponding shares for ASML, ABR, and UBS range from 23% to 34%. [Development data profile](../docs/DATA_PROFILE.md), [development target profile](../docs/DATASET_PROFILE.md)

The 15-minute window experiment compares short, base, and long predictor bundles. Their fitted numeric dimensions are 74, 98, and 115 before asset indicators. Lasso yields $R^2$ of 0.523, 0.530, and 0.532 and XGBoost yields 0.532, 0.533, and 0.536. XGBoost's QLIKE ranks the short bundle first. These bundles jointly change several window lengths and the feature count. [Window ablation](results/tables/e6_windows.csv), [window figure](../chart/fig10_window_sizes.png)

Ridge and Lasso search 8 and 12 penalty strengths respectively. XGBoost regression first compares depths 2, 3, 5, and 7 with child weight 100, then tries weights 20 and 400 at the selected depth: six candidates, rather than a Cartesian grid. Each candidate allows up to 800 trees with early stopping. The classifier fixes depth 3 and child weight 20 and selects only the tree count. For squared-error regression, minimum child weight bounds the sum of Hessian weights in a leaf. In 222 individual fits per family, the median penalty was $10^3$ for Ridge and $10^{-3}$ for Lasso. XGBoost selected depth 2 in 115 fits and used a median of 116 trees. Depth 2 was the shallowest candidate and depth 1 remains untested. The largest recorded model used 799 trees. Lasso retained an average of 43 predictors in the per-asset pipeline and 84–97 in the pooled pipelines, according to the per-run fit summary. [Fit summaries](results/tables/fits_summary.csv), [Lasso coefficients](results/tables/lasso_features.csv)

The separate June-only sweeps used the 15-minute target and pooled models with identifiers. The best Ridge and Lasso RMSEs round to 0.635. At 400 trees the strongest one-factor XGBoost change was depth 3 (RMSE 0.635). Across all recorded sweep trajectories, the lowest XGBoost RMSE was 0.633 at child weight 500 and 100 trees. The sweeps are descriptive. [Linear sweep and figure](results/sweeps_linear.csv), [regularization figure](overleaf/figures/s08.png), [XGBoost sweep](results/sweeps_xgb.csv), [XGBoost figure](overleaf/figures/s09.png)

## Appendix B. Supplementary figures

![Model and pipeline comparison](../chart/fig1_r2_models_pipelines.png)

**Figure S1. Model and pipeline comparison.** Benchmark-relative out-of-sample R² for Ridge, Lasso, and XGBoost under the three training pipelines, across the four development folds.

![Error by time of day](../chart/fig2_error_by_time_of_day.png)

**Figure S2. Error by time of day.** Half-hour log-volatility RMSE for historical persistence, pooled Lasso with identifiers, and pooled XGBoost with identifiers, across the development folds.

![Performance by equity](../chart/fig3_by_asset.png)

**Figure S3. Performance by equity.** Asset-level XGBoost performance at 15 minutes and pooled-with-identifiers performance across all forecast horizons in development.

![Market-volatility regime](../chart/fig4_by_regime.png)

**Figure S4. Market-volatility regime.** Benchmark-relative development R² by training-defined market-volatility regime, horizon, and model for the pooled-with-identifiers pipeline.

![Trade, quote, and peer ablation](../chart/fig5_ablation.png)

**Figure S5. Trade, quote, and peer ablation.** Development R² for trade-only, trade-plus-quote, and all predictors, for pooled Lasso and XGBoost with identifiers.

![High-volatility classification](../chart/fig6_classification.png)

**Figure S6. High-volatility classification.** Precision–recall and probability calibration for the 15-minute development comparison. Historical volatility appears as a ranking score.

![Leave-one-asset-out transfer](../chart/fig7_leave_one_asset_out.png)

**Figure S7. Leave-one-asset-out transfer.** Asset-level 15-minute R² in June. The comparison uses plain pooled fits with the asset present or excluded from training.

![Regularization sweep](overleaf/figures/s08.png)

**Figure S8. Regularization sweep.** June 15-minute validation RMSE versus the penalty for Ridge and Lasso, with the count of active Lasso predictors.

![XGBoost sensitivity sweep](overleaf/figures/s09.png)

**Figure S9. XGBoost sensitivity sweep.** One-at-a-time June 15-minute validation RMSE sweeps and the base configuration trajectory as trees are added.

![Rolling-window bundles](../chart/fig10_window_sizes.png)

**Figure S10. Rolling-window bundles.** Short, base, and long predictor bundles in the 15-minute development comparison for pooled Lasso and XGBoost with identifiers.

![XGBoost against the best linear model](../chart/fig11_model_gap.png)

**Figure S11. XGBoost against the best linear model.** Difference in benchmark-relative development $R^2$ between pooled XGBoost with identifiers and the best linear configuration at each horizon (per-asset Lasso at 5 and 15 minutes, Ridge with identifiers at 30 minutes). Grey points are single validation months and filled diamonds the four folds together. Hollow markers repeat hyperparameter selection and fitting on a second machine or, at 15 minutes, with another seed. These archived repeats are descriptive, not confidence intervals.
