# Independent code review — 2026-12-02

## Verdict

The current validation output is unsuitable for model selection or headline comparisons. The inspected snapshot has matching keys within its displayed comparisons, but the reporting path can quietly compare different folds.
Before July scoring, fix the train-only fit and holdout violations, enforce common samples, resolve the session and quote timestamps, then regenerate validation runs under a fresh cache identity.
The choice of epsilon, the exact flag-rate tie policy, and wider tuning grids can be decided on corrected January–June data after the required rolling-window experiment.

## Findings

The diffs below are proposed changes. Diffs with named helper calls show where to make the change and specify the helper contract in the accompanying text.

| ID | Severity | F-id | File:line | What is wrong | Concrete failing example or evidence | Why it matters | Suggested fix |
|---|---|---|---|---|---|---|---|
| R1 | blocker | F08, F19–F21, F24 | `src/intraday/pipelines.py:91,126,153–159`, `src/intraday/models.py:142–148,164–172,218–223,234–238` | The outer training fit supplies both candidate inputs and classification labels before the inner split. | Holding the 2,244 inner-fit rows fixed and changing only inner-validation volume and RV changed the first inner-fit normalized volume from −0.748397 to −0.591150 and the positive labels from 203 to 0. The probe captured the actual pipeline handoff and applied the same `inner_split` as the model. | Candidate preprocessing sees its scoring period. For tree thresholds and classification, tuning scores can change. A candidate logit can lose both-class support. Outer-validation target perturbations alone cannot catch this. | [R1 diff](#r1) |
| R2 | blocker | F12, F16–F17 | `src/intraday/features.py:156–173,192`, `src/intraday/dataset.py:32–48` | The time-of-day volume baseline keeps fitting on prior days of the scored fold. | Multiplying only the first outer-validation day's volumes by 1,000 moved the second day's 10:00 `lvol_tod` from −0.157708 to −0.925202. | The feature is causal within the session and still violates the separate train-only fit rule. A frozen validation pipeline and an online-updating pipeline answer different questions. | [R2 diff](#r2) |
| R3 | blocker | F05–F07, F16, F31 | `scripts/profile_data.py:26–36`, `scripts/build_dataset.py:22–42`, `docs/QUESTIONS.md:43,48`, `docs/DATASET_PROFILE.md:5–23` | Pre-freeze profiling uses July outcomes. The profiling script directly calls `final_fold`; the dataset profile publishes realized-target counts and near-zero shares across all dates, including July and some August. | The generated profile reports TGP H5 near-zero targets at 20.9% over all modeled dates. D3 cites that value while considering epsilon, and D8 cites all-date target retention for the carry decision. The code has no pre-July mask at those aggregations. | July outcome information was exposed before freezing. There is concrete exposure and citation in design discussion. The evidence does not establish anyone manually scored or inspected individual July forecasts. | [R3 diff](#r3) |
| R4 | blocker | F22, F26–F30 | `scripts/make_tables.py:49–81,123–135,279–287,313–320,362–378,487–497` | Intersection is within each fold's available runs. Fold sets can differ across the resulting model summaries. Membership also leaves duplicate keys untouched. | Two rows supplied for Ridge across folds 1 and 2, one for XGBoost in fold 1. `group_common` returned Ridge `[fold1, fold2]` and XGBoost `[fold1]`. Live metadata had four out of ten E1 cells for H15/fold4 and H30/fold1 during the read. | Headline, ablation, classification and slices can conflate month and model. A job in progress is enough to trigger the defect. | [R4 diff](#r4) |
| R5 | blocker | F09, F28, F30 | `scripts/make_tables.py:168–169`, `src/intraday/evaluation.py:108–117`, `src/intraday/pipelines.py:28–31` | Regime cut points use every timestamp before a cutoff, including keys outside the fold's training rows. Missing market values also fall through to regime 2. | With pre-cutoff market values `[-10, 0, 10]`, where −10 is outside training, a validation value of 2 was regime 1. With only eligible `[0, 10]`, it was regime 0. A NaN market value returned 2. In the default run the cutoff still admits day-end rows with unavailable forward targets. | Slice assignment depends on ineligible rows. The documented mean RV also differs from the arithmetic mean of log RV used here. | [R5 diff](#r5) |
| R6 | major | F01–F05, F13 | `src/intraday/io.py:77–84,108–112,148–159` | Second-offset quote bars pass the RTH filter, then disappear at exact-minute reindexing. | Before July, NIO had 390 bid and 390 ask closes off-minute, with zero within-side collisions after flooring. TGP had 184 bid and 214 ask closes off-minute, also with zero collisions. TGP bid 12.17 at 2021-02-01 09:30:01 became NaN at 09:30. | NIO loses both RTH quote streams on its first session. Missingness, quote age, spread, imbalances and quote-ablation results inherit the error. | [R6 diff](#r6) |
| R7 | major | F04, F06–F07, F18 | `src/intraday/io.py:118–159`, `src/intraday/targets.py:95–103`, `src/intraday/features.py:116–120` | The default labels windows through missing minutes and assumes the scheduled 16:00 close even if a file/session ends earlier. At the open, the baseline uses rescaled partial RV. | Pre-July H5 had 39,096 TGP rows and 85 COIN rows with a label only under carry-forward. A synthetic 15:49 truncation produced five zero-RV H5 labels for 15:50–15:54. The tracked profile gives TSLA's file end as 15:49. | PDF §3.7 requires dropping windows crossing nontrading intervals. Missing observations and confirmed no-trade minutes require different treatment. The rescaled opening baseline also differs from an actual preceding H-minute RV. | [R7 diff](#r7) |
| R8 | major | F17, F19, F21, F23–F24 | `src/intraday/models.py:98–115,212–226`, `src/intraday/pipelines.py:148–158` | An all-missing predictor is dropped by the imputer, but coefficients are assigned to the original columns. Logistic fitting also assumes candidate and refit samples have both classes. | Ridge fit on `ret_1` and all-NaN `lvol_tod` succeeded, then `importance()` raised `ValueError: Length of values (1) does not match length of index (2)`. All-positive logit raised the solver's two-class error. Baseline suite emitted 28 missing-column warnings. | A pooled run can fail after fitting, and a strict-gap, late-asset or drifting-label run can abort the comparison. | [R8 diff](#r8) |
| R9 | major | F27–F28, F30–F32 | `scripts/make_tables.py:172–194,313–332`, `scripts/run_final.py:64–76`, `reports/report.md:99` | E5 outputs aggregate horizon/model scores only. Final runner accepts and scores one regression choice per horizon only and produces no asset, time-of-day, regime or classification results. | E5 builds rows with keys H/model and emits aggregate calibration. The only slice-table caller uses E1. Final loop calls default regression and emits two aggregate metric rows per H. | The requested complete evaluation and four conclusions cannot be read from the deliverables. If classification slices are waived, the waiver needs to be explicit. | [R9 diff](#r9) |
| R10 | major | F11–F13, F20, F25, F29, F32 | `src/intraday/features.py:31–36`, `src/intraday/dataset.py:24–29`, `scripts/run_experiments.py:33–55,76` | PDF §4 asks for a window-size experiment. No E6 path changes windows. The internal TQC and ALL sets are identical. LOAO only runs H15 in June for two models. | Feature window tuples are fixed and the experiment dispatcher recognizes E1, E2, E5 and LOAO. `ABLATION_SETS["ALL"]` aliases TQC. D8/D17 sensitivity runners are absent. | Window claims lack evidence. Labeling TQC and ALL separately creates a redundant comparison. The delivered LOAO design covers the PDF's complementary experiment in principle, while the matrix's per-horizon plan is partial. | [R10 diff](#r10) |
| R11 | major | F26–F27 | `src/intraday/evaluation.py:34–56,63–95` | Regression propagates NaNs into aggregate losses. Classification returns all scores missing for a single class, including defined Brier and precision. Rank-first calibration splits identical scores by row order. | All-positive labels with probs 0.2/0.4 returned NaN Brier although the mean squared probability error is 0.50. Twenty forecasts of 0.5 gave ECE 0.5 with positives grouped and 0.0 with alternating labels. Zero vs zero QLIKE was 0; RV 0.001 against zero forecast was 999,985.18. | Order drives ECE when probabilities tie. Missing/nonfinite rows require one common policy to preserve comparisons. The floor can make errors on zero forecasts dominate QLIKE. | [R11 diff](#r11) |
| R12 | major | F16, F29, F31 | `src/intraday/dataset.py:39–51`, `src/intraday/runs.py:38–68`, `scripts/run_final.py:33–45,62–80` | Cache names have no feature/data version. Run resume checks existence only. The final guard checks a log written after all scoring. | A same-name cache survives a changed EPS or feature implementation. A failure after writing H5 final metrics inputs and before line 80 leaves the log absent, so another ordinary invocation can score July again. Both follow directly from the file checks and write order. | Old and new predictions can be silently mixed after fixes. A partial final run can bypass the one-look rule. | [R12 diff](#r12) |
| R13 | minor | F08, F18–F21 | `src/intraday/models.py:25–39,163–186,230–241`, `src/intraday/pipelines.py:91–98,129–135` | Lasso and XGBoost select edge settings; uplift from inner best trees to final trees is fixed at 15% with a 20-tree minimum. A quantile with ties can label more than 10%. The historical classification benchmark ranks by past log RV. | In a live metadata snapshot Lasso chose 1e−5 or 0.1 in 4/36 fits. XGBoost picked the two corner configurations in 36/36 fits (23 and 13), with zero trials selecting the 600-tree ceiling. The saved June H15 class share was about 2.2%. A training sample with every RV equal labels every row positive under `>=`. | The edge evidence motivates a time-ordered check. Class prevalence changes average precision and flag-rate interpretation. Fixed tree uplift is a choice requiring validation evidence. | [R13 diff](#r13) |
| R14 | minor | F05, F07, F15–F16, F22, F24, F29–F33 | `docs/GOALS.md:46,54,68`, `docs/FEATURE_MATRIX.md:35–51,71,82`, `docs/QUESTIONS.md:51–52,95`, `reports/report.md:3,29–32,36,62–63,74,88,99`, `README.md:75` | Implementation and reporting claims are ahead of the evidence or point to stale symbols. | No `features.build_all` or `scripts/make_figures.py`; COIN can be scored by pooled regression without an asset fit; Lasso per-asset saves nonzero counts but no names; normalized groups include cross plus own groups and omit calendar and `trade_missing`; no contributor names or results sections. D12's promised peer count is absent. | Readers cannot trace which comparisons, columns and safeguards actually exist. The PDF title page says IEOR 4500, while the report says IEOR E4525. Confirm the course identifier. The claimed QLIKE noise robustness needs conditions and an explanation of the floor. | [R14 diff](#r14) |

## Checked and fine

- **Timing.** The grid is ordered. Trailing sums and means include bar `t` and up to `w−1` previous in-day bars. `_shift` leaves the start of each day missing. Rolling extrema and activity flags are causal. Missing volume/value/ticks become zero and trade age resets on an observed trade. Spread and midpoint use a same-minute noncrossed positive pair or the last such pair that day. Crossed-pair activity volumes and ticks still enter activity-imbalance features as observed data. Quote age comes from the last accepted pair.
- **Targets and peer features.** With valid minute closes, group rolling followed by `shift(-H)` gives `t+1…t+H` exactly. Leading gaps stay missing and day boundaries reset. Own target columns are kept out of predictor groups. Peer features align on timestamp, subtract self, ignore missing peer values, and average RV before taking logs. Carry-derived peer observations can enter even when the raw minute has no trade. LOAO recomputes the peer pool without the omitted asset and trains only on the other assets. The exclusion mutation failed.
- **Fold design.** Outer folds use Eastern month starts, expanding January origins and strict `t < val_start − 30min`, with half-open bounds. For H5/15/30 the default gap is sufficient. Inner folds split by whole RTH dates and have an overnight embargo larger than H. Row subsampling occurs separately inside assigned blocks. Ridge/Lasso and logistic median imputation and standardization are fitted per candidate on its fit rows and refitted on outer train. Tree early stopping uses the inner block. R1 covers the earlier preprocessing stage. For a reusable custom gap argument, enforce `gap >= horizon` in both pipeline entry points. The experiments' fold map comes from `make_folds`, sweeps use fold4, and the separately guarded final scorer is the only normal model-scoring entry point for July. Raw and outcome profiling fall outside that statement as detailed in R3. No final choice file or final artifact directory was present during inspection.
- **Metrics on finite, nondegenerate data.** MAE/RMSE use the log target, OOS R² uses `1−SSE_model/SSE_baseline` and is undefined for zero baseline SSE, and Spearman uses ranks with ties. AP implements the step-weighted precision–recall summary. Recall and precision use the rounded 10% score budget with stable ordering on ties. The Brier formula and size-weighted calibration gap match the report on populated multi-class samples. Variance QLIKE matches §6 as written. With the current eps of 1e−8, squaring a negative inverse-transform forecast is masked by the 1e−6 RV floor. If eps is changed, clip implied RV to zero before squaring.
- **Actual saved comparisons.** On the published snapshot, matched E1 parquet predictions to the listed E1 by-fold rows. H5/fold1 had 141,311 identical unique keys per displayed model and H15/fold4 had 137,631. Recomputed RMSE matched the CSV. E5 H15/fold4 baseline and logit had 137,631 identical ordered keys and labels. The existing asset, time-of-day, and regime tables had 66, 52, and 12 rows with matching counts within displayed slice groups. The source checks apply to the inspected snapshot; the live run was growing. E2 and LOAO tables were absent in the inspection. A pooled model can predict for COIN in April, while the per-asset fit skips it. A complete fold-level intersection removes those rows from that comparison. Final code intersects model/baseline keys before aggregate scoring.
- **Raw checks.** Independently counted TSLA/COIN/TGP raw timestamp cells by CSV column (below). Counts, zero duplicates, RTH day totals, missing counts and sampled crossed-quote diagnostics agree with the tracked profile as generated. NIO has a crossed fraction of 0.00003827 among matched quote pairs (0.003827%). This denominator is matched pairs, and the grid already loses the offset quotes. TSLA US-short and COIN/TGP/NIO ISO parse. The separate blocks have different positions and lengths. The March 12/15 DST test preserved 09:30 at offsets −05:00 and −04:00. Minute-start and Eastern conventions are inferred from the export, with source semantics still to confirm (R6).

| Asset | Trade / bid / ask populated timestamp cells | RTH days | Missing RTH trade grid minutes |
|---|---:|---:|---:|
| TSLA | 51,625 / 121,213 / 120,955 | 132 | 10 |
| COIN | 33,319 / 61,180 / 60,495 | 86 | 322 |
| TGP | 21,015 / 32,613 / 32,006 | 136 | 32,433 |
| NIO | 53,053 / 123,763 / 123,304 (parser counts) | 135 | 5 |

## Spec coverage gaps

| PDF / tracker | Coverage at this commit |
|---|---|
| §1 scope; §2 regression target and secondary classification; GOALS 47–48 | All 17 assets configured and separate H5/H15/H30 tasks. Regression math implemented, subject to R7. Classification thresholds are train-only at the outer boundary but leak across the inner boundary (R1). The reported 870,870 RTH grid rows are a different count from the PDF's approximate raw observations. |
| §3 steps 1–7; GOALS 40–46 | Independent parsing, asset ids, Eastern alignment, dedupe, missing and crossed-quote diagnostics exist. Silent loss of second-offset quotes makes alignment and diagnostics incomplete (R6). Causal predictors pass the inspected prefix checks but TOD fitting violates the fold rule (R2). Dropping nontrading windows is marked DONE and default targets permit them (R7). |
| §4/4.1–4.4; GOALS 49–54 | The range, distance, return/RV, ratios, activity sums/means/acceleration, spread/midpoint/imbalance, calendar and peer groups are implemented. P4 uses harmonics and weekdays. TOD is a log difference versus a bucket mean, without a variance standardization. §4 requests varying window sizes, which is missing (R10). Peer count is a D12 document promise, not a PDF deliverable. |
| §5; GOALS 55–60 | All three pipeline implementations and regression model families exist. Candidate transforms and opening baseline differ from the strict interpretations above (R1/R7). Pooled training with no asset IDs and per-asset training follow their stated modes. The partial live results do not establish the full comparison. |
| §6 and Table 1; GOALS 61–64 | Default gaps and months match. Inner preprocessing leakage, outcome profiling before the July freeze, and final guard recovery remain open. LOAO code meets the basic 16-to-1 design. Only June/H15 is wired, and no LOAO table was available. The internal per-horizon LOAO grid is still open. |
| §7; GOALS 65–68 | Main metric formulas exist. Common rows fail with incomplete fold coverage. Regime selection is inconsistent with the fit scope and documented level. Classification slices and complete final evaluation remain incomplete. See R4/R5/R9/R11. |
| §8 and marked concepts; GOALS 69–70 | Draft explains RV, ranges, the pooled variants, QLIKE, rank correlation, AP, recall and calibration, with R11/R14 qualifications. The four findings sections are absent. No final conclusion about trees, quotes, pooling or time-of-day variation can be drawn from the current report. The internal D8/D17 checks, RQ2 permutation importance, RQ3 win counts, per-asset Lasso names and RQ7 full path analysis remain open in the delivery. |
| Submission milestones M6–M8 | README/run script and draft exist. Report conclusions, complete validated output, July result, contributions and submission/rehearsal are unfinished. Delivery logistics are outside the evidence reviewed. |

## Mutation results

Each mutation was run independently against the relevant scratch suite. All source edits were outside the repository.

| Mutation | Result |
|---|---|
| Lag input to trailing sums by one bar | Caught by `test_returns_and_past_rv_match_definition` and `test_activity_values_and_flags`. |
| Replace within-day trade-price `ffill` with `bfill` | Caught by `test_build_targets_fill_gaps_option` and `test_fill_does_not_cross_days_or_use_the_future`. |
| Fit pooled asset normalization on `tr \| va` | Survived all pipeline tests. `test_normalizer_uses_training_rows_only` slices the inputs itself. Validation target perturbation leaves the validation predictors used by the mutant untouched. |
| Remove the held-out asset exclusion from the LOAO caller | Caught by `test_loao_never_uses_the_held_out_asset_in_training`. |
| Include validation RV in the label threshold fit | Caught by `test_classification_threshold_comes_from_training_rows`. |
| Include current-day volume in the TOD baseline | Caught by `test_time_of_day_baseline_uses_prior_days_only`. The real prior-validation-day dependence in R2 remains. |

Baseline suite: **90 passed, 28 warnings**. Add integration assertions for the normalization fit mask, inner-fold feature and label isolation, a missing fold and duplicate key in a comparison, and regime membership with ineligible and NaN rows. The target tests establish the numeric horizon and day boundary. The exact rolling-return test reuses the production return helper, so it cannot independently establish return sign or the missingness convention.

## Questions for the team

- **D1, D5, D11, D14.** Will the inner split be treated as an actual holdout for thresholds and transforms? Fit preprocessing and labels on the inner fit side, refit after tuning on outer train, and document a policy for zero or one class. Keep June sweeps descriptive if June is part of the reported validation evidence.
- **D2, D3, D8, D17.** Has a replacement holdout been approved given July-inclusive outcome profiling? Record exactly which summaries were exposed and resolve with the instructor before any July scoring. Freeze epsilon and any illiquid-asset treatment on the corrected validation protocol. Report zero-RV shares, positive-RV scores and strict-versus-carry sensitivity on common keys. Do not infer TGP's latent price stayed flat from an absent export row.
- **D6, D12, D16.** Is the market measure mean RV as stated, or the mean of log RV? Match the code, report and cutoff universe. Disclose changing peer counts and the April COIN exclusion on comparisons that require a per-asset fit.
- **D7, D18.** Which windows will be compared and under what opening policy? Use the same eligible timestamps for each comparison and identify exactly how the historical rule handles the open.
- **D10, D13.** Can the data owner confirm the second-offset quote-bar timestamp convention, distinguish file truncation from no trade, and supply session endpoints? Fix alignment and interval validity before scoring.

## Suggested diffs

### R1

Pass an optional inner-preparation callback into the existing model fitters. It receives position masks over the outer training rows. It fits the normalizer on the inner fit positions, transforms both inner partitions, and derives their labels using per-asset cutoffs from those fit positions. Unseen assets in inner validation get missing labels and are excluded from classifier tuning diagnostics with counts. The full-training X/y already passed to each fitter remain the inputs to the final refit. Apply the candidate change in all four tuning branches (linear and XGB regression, logistic and XGB classification).

```diff
--- a/src/intraday/pipelines.py
+++ b/src/intraday/pipelines.py
@@ run_fold, before branching on pipeline @@
+    prepare_inner = inner_fold_preparer(long.loc[tr], cols, horizon, task, pipeline)
@@ pooled_ids, pass the same callback to pooled classification @@
-        fit = _fit(task, kind, Xn[tr_in], target[tr].to_numpy(), times[tr], **fit_kw)
+        fit = _fit(task, kind, Xn[tr_in], target[tr].to_numpy(), times[tr],
+                   prepare_inner=prepare_inner, **fit_kw)
--- a/src/intraday/models.py
+++ b/src/intraday/models.py
@@ linear candidate loop (same partition contract in the other loops) @@
-            itr = _subsample(tr, max_tune_rows, rng)
-            Xv, yv = X[va], y[va]
+            Xi, yi = prepare_inner(tr, va) if prepare_inner else (X, y)
+            itr = _subsample(tr & np.isfinite(yi), max_tune_rows, rng)
+            iva = va & np.isfinite(yi)
+            Xv, yv = Xi[iva], yi[iva]
@@
-                m = _linear(kind, a).fit(X.iloc[itr], y[itr])
+                m = _linear(kind, a).fit(Xi.iloc[itr], yi[itr])
```

### R2

Move `lvol_tod` from the cached predictors to fold assembly. Use `lvol_ma_5` as the existing raw input. For training rows, the reference is a given asset/bucket's previous eligible **training** dates. For evaluation rows, use all the eligible training dates and keep the reference fixed. Require five distinct reference dates as now. Apply the same helper to the nested masks from R1. In LOAO the unseen asset has no fitted history. Use missing under the existing imputation contract unless the team explicitly freezes a pooled training fallback.

```diff
--- a/src/intraday/features.py
+++ b/src/intraday/features.py
@@ activity @@
-    cols["lvol_tod"] = np.log1p(ma[5]) - _tod_baseline(np.log1p(ma[5]))
--- a/src/intraday/pipelines.py
+++ b/src/intraday/pipelines.py
@@ run_fold @@
-    cols = dataset.ablation_columns(long, feature_set)
     tr, va = _masks(long, fold, horizon, gap)
+    long = add_fold_tod(long, tr)
+    cols = dataset.ablation_columns(long, feature_set)
@@ run_loao @@
-    cols = dataset.ablation_columns(long, feature_set)
     tr, va = _masks(long, fold, horizon, gap)
     is_h = (long["asset"].astype(str) == held_out).to_numpy()
     tr_fit, va_h = tr & ~is_h, va & is_h
+    long = add_fold_tod(long, tr_fit)
+    cols = dataset.ablation_columns(long, feature_set)
```

### R3

Add an exclusive Eastern end bound to `io.load_asset` and `dataset.load_own`, apply it before diagnostics and targets, and include it in cache identity. All pre-freeze entry points should request the development bound, including cache-miss paths. Keep raw coverage inventory separate from performance/target profiling. Restrict the final role to the frozen runner and document the existing exposure before choosing the remaining evaluation protocol.

```diff
--- a/scripts/profile_data.py
+++ b/scripts/profile_data.py
@@
-        grid, diag = io.load_asset(asset)
+        grid, diag = io.load_asset(asset, end_before=config.DEVELOPMENT_END)
@@
-        final = validation.final_fold(grid.index[0].year)
-        _, val = validation.split_masks(grid.index, final)
@@
-        diag["n_july_rows"] = int(val.sum())
-        diag["n_july_days"] = int(grid.index[val].normalize().nunique())
--- a/scripts/build_dataset.py
+++ b/scripts/build_dataset.py
@@
-    own = dataset.load_own(config.ASSETS, cache=False)
+    own = dataset.load_own(config.ASSETS, cache=False, end_before=config.DEVELOPMENT_END)
```

### R4

Define the identities from the planned grid, including the E1 ALL references for E2. With a partial cache, display fold-level estimates only for explicitly defined comparison cells with every required member. A headline requested for folds 1–4 must require all four. Apply the same invariant to E1, E2 and E5. Verify unique keys and equal target/baseline values on the intersection. Exclude any nonfinite prediction on the intersection from **every** model or fail the group. LOAO should require its matching comparators and assert identical held-asset keys before aggregating.

```diff
--- a/scripts/make_tables.py
+++ b/scripts/make_tables.py
@@ common @@
     keys = [_key(f) for f in frames]
+    if any(not key.is_unique for key in keys):
+        raise ValueError("duplicate time/asset prediction key")
@@ group_common @@
     for g, by_fold in groups.items():
+        if not comparison_is_complete(g, by_fold, expected_runs):
+            continue
         per_run: dict[runs.RunSpec, list] = {}
@@ load_all @@
     for spec, _ in runs.load_specs():
+        if spec.fold not in FOLDS:
+            raise ValueError(f"unexpected validation fold: {spec.fold}")
         p = runs.load_preds(spec)
```

### R5

Use observed eligible training rows for cut points and all contemporaneously available assets for application. Fit per horizon if its eligibility mask is used. Keep missing regimes missing and disclose the missing slice count.

```diff
--- a/src/intraday/evaluation.py
+++ b/src/intraday/evaluation.py
@@ market_regime @@
-    long: pd.DataFrame, train_end: pd.Timestamp, column: str = "lrv_30", q: tuple[float, float] = (1 / 3, 2 / 3)
+    long: pd.DataFrame, train: np.ndarray, column: str = "lrv_30", q: tuple[float, float] = (1 / 3, 2 / 3)
@@
-    mkt = long[column].groupby(level=0).mean()
-    lo, hi = mkt[mkt.index < train_end].quantile(list(q)).to_numpy()
-    return pd.Series(np.where(mkt < lo, 0, np.where(mkt < hi, 1, 2)), index=mkt.index, name="regime")
+    rv = (np.exp(long[column].astype(float)) - config.EPS).clip(lower=0)
+    mkt = rv.groupby(level=0).mean()
+    lo, hi = rv.loc[train].groupby(level=0).mean().quantile(list(q)).to_numpy()
+    regime = pd.Series(np.where(mkt < lo, 0, np.where(mkt < hi, 1, 2)), index=mkt.index, name="regime")
+    return regime.where(mkt.notna() & np.isfinite(lo) & np.isfinite(hi))
--- a/scripts/make_tables.py
+++ b/scripts/make_tables.py
@@ within regimes and slice_tables @@
-    return {name: ev.market_regime(long, f.val_start - pd.Timedelta(minutes=config.GAP_MINUTES)) for name, f in FOLDS.items()}
+    return {(h, name): ev.market_regime(long, validation.split_masks(long.index, f)[0] & dataset.valid_rows(long, h).to_numpy())
+            for h in HORIZONS for name, f in FOLDS.items()}
@@
-                    parts.append(ev.add_slices(ff, regime_by_fold[fold]))
+                    parts.append(ev.add_slices(ff, regime_by_fold[h, fold]))
```

### R6

If the export owner confirms that the second-offset quote bars describe their enclosing minute, floor them before joining. Keep a count of adjusted bars and explicitly resolve/reject collisions. Keep the existing duplicate-timestamp handling for exact duplicates. This makes the 09:30:01 data available at the end of the 09:30 bar. If the source semantics differ, update the alignment and timing test accordingly.

```diff
--- a/src/intraday/io.py
+++ b/src/intraday/io.py
@@ read_blocks, after exact timestamp deduplication @@
         part = part.drop_duplicates(subset="date", keep="last")
+        minute = part["date"].dt.floor("min")
+        if minute.duplicated().any():
+            raise ValueError(f"{path}: multiple {name} bars in the same minute")
+        part.attrs["n_off_minute"] = int(part["date"].ne(minute).sum())
+        part["date"] = minute
```

### R7

Use strict target windows by default until there is an approved way to flag confirmed tradable, observed no-trade minutes. A verified session/coverage mask can later allow a causal carry inside those intervals. If the historical baseline requires full H returns, add a separate exact baseline column and exclude it from predictors, and use its availability in the same validity mask across models. Under a documented D18 convention the partial predictor features can still be retained.

```diff
--- a/src/intraday/config.py
+++ b/src/intraday/config.py
@@
-FILL_GAPS = True
+FILL_GAPS = False
--- a/src/intraday/targets.py
+++ b/src/intraday/targets.py
@@ build_targets @@
     price = grid[price_col]
     if fill_gaps:
         price = fill_price_within_day(price)
+    if "in_observed_session" in grid:
+        price = price.where(grid["in_observed_session"])
--- a/docs/GOALS.md
+++ b/docs/GOALS.md
@@
-| 3 | Drop targets crossing close or non-trading gaps | `targets.py` | DONE |
+| 3 | Drop targets crossing close or non-trading gaps | `io.py`, `targets.py` | WIP (verify observed session ends and rerun with strict labels) |
```

### R8

Keep imputer feature positions. Before each classifier candidate/refit, require both classes or apply a documented train-only constant-probability fallback. Log the fallback and prevalence, and preserve the comparison set.

```diff
--- a/src/intraday/models.py
+++ b/src/intraday/models.py
@@ _linear @@
-    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)
+    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), est)
@@ fit_classifier @@
-        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=c, max_iter=300))
+        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
+                             StandardScaler(), LogisticRegression(C=c, max_iter=300))
```

### R9

Use the same common E5 frames for the classification breakdowns and calibration. Each final evaluation plan should freeze which models/tasks and slices are included before one invocation. Reuse development scoring, including fit-only regime cut points and one shared mask per final comparison. Add the conclusions to the report when the metrics exist.

```diff
--- a/scripts/make_tables.py
+++ b/scripts/make_tables.py
@@ classification, inside the existing per-horizon loop @@
+            f = add_fold_slices(f, h, regime_by_fold)
+            for by in ("asset", "tod", "regime"):
+                scores = ev.slice_metrics(f, by, task="clf", probability=spec.model != "baseline")
+                slice_rows[by].append(scores.assign(H=h, model=spec.model).reset_index())
--- a/scripts/run_final.py
+++ b/scripts/run_final.py
@@ main, after training and scoring the frozen comparison @@
+        write_frozen_slice_tables(common_predictions, train_fit_regimes, h)
--- a/reports/report.md
+++ b/reports/report.md
@@
-<!-- RESULTS: sections 7 and 8 are filled from reports/results/summary.md once the validation runs finish -->
+## 7. Validation results
+
+Report common-row model and pipeline comparisons, quote ablation, LOAO, window sensitivity,
+and errors by asset, horizon, time of day and regime. Give row counts with the metrics.
+
+## 8. Reserved final evaluation
+
+Populate after the evaluation protocol and choices are frozen.
```

### R10

Define at least two prespecified rolling-window configurations while retaining the required 1/5/15/30 predictor definitions. Carry each candidate configuration through the dataset and result cache identity. Keep H, fold and target eligibility constant. Implement the documented gap and illiquidity checks on their planned cases. Treat TQC and ALL as a single column set unless the team specifies which required feature separates them.

```diff
--- a/src/intraday/dataset.py
+++ b/src/intraday/dataset.py
@@
-ABLATION_SETS["ALL"] = ABLATION_SETS["TQC"]
+ABLATION_SETS["ALL"] = ABLATION_SETS["TQC"]  # same predictors, publish a single comparison cell
--- a/scripts/run_experiments.py
+++ b/scripts/run_experiments.py
@@ make_specs @@
+            if "e6" in exps and h == 15:
+                out.extend(window_comparison_specs(fold, h, model="xgb", pipeline="pooled"))
--- a/docs/FEATURE_MATRIX.md
+++ b/docs/FEATURE_MATRIX.md
@@
-| E2 ablation (RQ2) | predictor set T, TQ, TQC, ALL | Lasso and XGBoost, best pipeline, all H | OPEN |
+| E2 ablation (RQ2) | T, TQ, ALL (TQC) | Lasso and XGBoost, pooled + ids, all H | OPEN |
```

### R11

Handle nonfinite inputs at the shared-frame boundary in R4. Retain defined single-class statistics and report undefined discrimination metrics as missing. Use quantile edges with dropped duplicates and put equal probabilities in the same bin, including a single-bin fallback. Explicitly identify AP and the scoring-time 10% budget in the report. Use float64 for aggregation and clip inverse forecasts before squaring.

```diff
--- a/src/intraday/evaluation.py
+++ b/src/intraday/evaluation.py
@@ qlike @@
-    h = np.maximum((np.exp(np.asarray(log_pred, dtype="float64")) - eps) ** 2, VAR_FLOOR)
+    forecast_rv = np.maximum(np.exp(np.asarray(log_pred, dtype="float64")) - eps, 0)
+    h = np.maximum(forecast_rv ** 2, VAR_FLOOR)
@@ calibration_table @@
-    d["bin"] = pd.qcut(d["p"].rank(method="first"), bins, labels=False, duplicates="drop")
+    d["bin"] = (0 if d["p"].nunique() == 1
+                else pd.qcut(d["p"], bins, labels=False, duplicates="drop"))
@@ classification_metrics @@
-    if len(np.unique(y)) < 2:
-        return {**out, "pr_auc": np.nan, "roc_auc": np.nan, "recall_at_flag": np.nan, "precision_at_flag": np.nan, "ece": np.nan, "brier": np.nan}
     rec, prec = recall_at_flag_rate(y, s, flag_rate)
-    out.update(pr_auc=float(average_precision_score(y, s)), roc_auc=float(roc_auc_score(y, s)),
+    both_classes = len(np.unique(y)) == 2
+    out.update(pr_auc=float(average_precision_score(y, s)) if both_classes else np.nan,
+               roc_auc=float(roc_auc_score(y, s)) if both_classes else np.nan,
                recall_at_flag=rec, precision_at_flag=prec)
```

Return an explicit empty-result dict before flagging when there are zero rows. The suggested AP policy marks all single-class slices as unsuitable for discrimination comparisons.

### R12

Include a development/final stage, raw-input fingerprint, feature/target settings and code version in cache identity, and the dataset fingerprint and run settings in run identity. Write data and metadata atomically, committing metadata last. Audit the final choice before accessing outcomes. Use an exclusive marker created before the first July access, followed by atomic completion metadata. An incomplete prior attempt must be visible to the team.

```diff
--- a/src/intraday/dataset.py
+++ b/src/intraday/dataset.py
@@
-        path = config.PROCESSED_DIR / f"own_{a}.parquet"
+        path = config.PROCESSED_DIR / cache_identity / f"own_{a}.parquet"
--- a/src/intraday/runs.py
+++ b/src/intraday/runs.py
@@ exists @@
-    return p.exists() and m.exists()
+    return p.exists() and metadata_matches(m, expected_run_fingerprint)
--- a/scripts/run_final.py
+++ b/scripts/run_final.py
@@ main, immediately after check_guard @@
     choice = check_guard(a.confirm_frozen, a.allow_rerun)
+    validate_frozen_choices(choice)
+    reserve_final_attempt(OUT, choice, allow_rerun=a.allow_rerun)
@@ check_guard @@
-    if log_path.exists() and not allow_rerun:
+    if (log_path.exists() or log_path.with_name("STARTED.json").exists()) and not allow_rerun:
```

### R13

Compare the inner-picked tree count with the uplift under the corrected validation protocol. A conservative initial refit uses the picked count. Expand edges only from development evidence, and record threshold, prevalence, boundary ties and flag counts by fold. Do not re-cut the labels to force validation prevalence to 10%.

```diff
--- a/src/intraday/models.py
+++ b/src/intraday/models.py
@@ fit_regressor @@
-            n_trees = max(20, int(best_trees * 1.15))
+            n_trees = best_trees
@@ fit_classifier @@
-            n_trees = max(20, int((int(m.best_iteration) + 1) * 1.15))
+            n_trees = int(m.best_iteration) + 1
```

### R14

After the fixes, synchronize all tracker references and mark incomplete rows WIP. Use the actual outcome protocol and disclose the original profile access. If following the matrix's Lasso selection requirement, save per-asset coefficient names with the fit info.

```diff
--- a/docs/GOALS.md
+++ b/docs/GOALS.md
@@ requirement tracker @@
-  Cross-asset implementation reference: features.py
+  Cross-asset implementation reference: src/intraday/cross_asset.py
--- a/docs/FEATURE_MATRIX.md
+++ b/docs/FEATURE_MATRIX.md
@@ related module cells @@
-  features.cross_asset; features.build_all; scripts/make_figures.py
+  cross_asset.cross_asset_features; dataset.build_own_from_grid / load_own / attach_cross; scripts/make_tables.py
--- a/reports/report.md
+++ b/reports/report.md
@@ sections 2, 4–6 @@
-  We skip an asset in a fold where it has no training rows.
+  The per-asset pipeline skips assets with fewer than 2,000 training rows. Pooled regression can score unseen assets.
-  Asset indicators plus each predictor z-scored per asset with training statistics.
+  Asset indicators plus per-asset z-scores for price, activity, quote and cross features, excluding the trade-missing flag.
-  Its ranking of forecasts is not distorted by noise in the realized proxy.
+  Describe the conditions for QLIKE's robustness to a noisy realized-variance proxy and report the implemented floors.
--- a/src/intraday/pipelines.py
+++ b/src/intraday/pipelines.py
@@ per_asset @@
-            infos.append({"asset": a, **fit.info})
+            info = {"asset": a, **fit.info}
+            if kind == "lasso":
+                info["selected_features"] = fit.importance().loc[lambda coef: coef != 0].index.tolist()
+            infos.append(info)
--- a/README.md
+++ b/README.md
@@
-The final test needs `reports/final_choice.json` (chosen model and pipeline per horizon) and refuses a second run.
+The final test needs `reports/final_choice.json` and the freeze confirmation. A repeat requires the explicit rerun flag.
```

Align the target and grid docstrings with the chosen carry policy, clarify the distinct fold scopes in D11, and state the implemented D12 peer-pool rule. Correct the course identifier after confirmation.

## Commands and revision

Reviewed `main` at **`7d2eacbe2604182c0cd6b7e6aefbde66877367ca`**. No tracked worktree differences were present at inspection. The untracked results and figures were changing during the review. Their presence does not tie the files to HEAD. No network or package changes were used. The review ran no production data-build, experiment, sweep, table-generation or final-scoring entry point. The probes loaded validation outputs and raw metadata read-only. Raw target calculations stopped before July.

Exact test and probe invocations (scratch scripts are under the projectless workspace's `work/` directory):

```sh
cd /Volumes/TeyeSSD2/intraday_vol
cat docs/CODEX_REVIEW_PROMPT.md
pdftotext -layout '/Users/teye/Documents/Columbia/ML/proj/project/Intraday Trading/intraday_project.pdf' -
git rev-parse HEAD
git status --short --branch
git diff --stat HEAD
git log -4 --oneline
git ls-files reports
source scripts/env.sh && PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/codex-intraday-mpl .venv/bin/python -m pytest -q -p no:cacheprovider
source scripts/env.sh && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. .venv/bin/python /Users/teye/Documents/Codex/2026-12-02/you-are-an-independent-reviewer-review/work/repro.py
source scripts/env.sh && PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/codex-intraday-mpl .venv/bin/python /Users/teye/Documents/Codex/2026-12-02/you-are-an-independent-reviewer-review/work/mutations.py
source /Volumes/TeyeSSD2/intraday_vol/scripts/env.sh
cd /Volumes/TeyeSSD2/intraday_vol && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. .venv/bin/python /Users/teye/Documents/Codex/2026-12-02/you-are-an-independent-reviewer-review/work/more.py
cd /Volumes/TeyeSSD2/intraday_vol && source scripts/env.sh && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. .venv/bin/python /Users/teye/Documents/Codex/2026-12-02/you-are-an-independent-reviewer-review/work/artifacts.py
```

The mutation driver used the original absolute `.venv/bin/python` and ran `-m pytest -q -p no:cacheprovider` in its scratch tree. Its exact test arguments, in mutation order, were:

```text
tests/test_features.py
tests/test_targets.py tests/test_features.py tests/test_dataset.py
tests/test_pipelines.py
tests/test_pipelines.py
tests/test_pipelines.py
tests/test_features.py tests/test_dataset.py
```

Read-only inspection commands, from the repository root unless absolute:

```sh
cat README.md CONTRIBUTING.md docs/GOALS.md docs/FEATURE_MATRIX.md docs/QUESTIONS.md docs/DATA_PROFILE.md docs/DATASET_PROFILE.md
ls -ld docs/reviews
rg --files src scripts tests reports
for f in features cross_asset targets dataset pipelines evaluation models; do nl -ba src/intraday/$f.py; done
cat docs/GOALS.md docs/FEATURE_MATRIX.md; ls -la docs/reviews; ls -ld data/raw; cat scripts/env.sh
nl -ba src/intraday/pipelines.py; nl -ba src/intraday/models.py; nl -ba src/intraday/dataset.py
nl -ba src/intraday/validation.py; nl -ba src/intraday/evaluation.py; nl -ba scripts/make_tables.py
sed -n '1,150p' scripts/make_tables.py; nl -ba src/intraday/evaluation.py; nl -ba src/intraday/validation.py
nl -ba src/intraday/dataset.py; nl -ba src/intraday/io.py; rg -n 'final|fold|sweep|test|pytest' scripts/*.py scripts/run_all.sh tests/test_run_final.py
cat src/intraday/config.py src/intraday/dataset.py; nl -ba scripts/run_final.py; nl -ba scripts/run_sweeps.py; nl -ba src/intraday/runs.py; cat reports/results/summary.md; ls data/raw
cat tests/test_features.py tests/test_cross_asset.py tests/test_pipelines.py tests/test_make_tables.py tests/test_models.py; nl -ba src/intraday/targets.py | tail -50
cat README.md CONTRIBUTING.md; nl -ba docs/QUESTIONS.md; nl -ba reports/report.md; nl -ba scripts/build_dataset.py; nl -ba scripts/profile_data.py
rg -n '^\| (D[0-9]|RQ[0-9]|X[0-9])|^#' docs/QUESTIONS.md; cat scripts/run_experiments.py; nl -ba src/intraday/targets.py | tail -38
nl -ba docs/GOALS.md | sed -n '30,69p'; nl -ba scripts/make_tables.py | sed -n '47,84p'; nl -ba src/intraday/models.py | sed -n '210,247p'; cat pyproject.toml; nl -ba README.md | sed -n '30,140p'; head -10 reports/results/tables/e1_by_fold.csv
nl -ba docs/FEATURE_MATRIX.md | sed -n '25,111p'; nl -ba src/intraday/dataset.py | sed -n '30,105p'
test ! -e reports/results/final && test ! -e reports/final_choice.json && printf '%s\n' 'final artifacts absent'
ls -l reports/results/summary.md reports/results/tables/e1_by_fold.csv
```
