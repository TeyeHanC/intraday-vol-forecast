# Independent re-review — 2026-12-02

## Verdict

The nested fitting and complete-fold validation comparisons passed the synthetic checks. Treat the current validation outputs as provisional until their data and run provenance is verified and the training-row timing issue is resolved.  
Before July scoring, enforce identical finite scoring rows, close the development profiling leak, validate the frozen configuration, and resolve how to report the prior July-inclusive exposure.  
Wider grids and a different tie policy are optional. A cleanly labeled sensitivity table can accompany the primary results once its eligibility rule is correct.

## New findings

| ID | Severity | F-id | File:line | What is wrong and evidence | Why it matters | Suggested diff |
|---|---|---|---|---|---|---|
| R15 | blocker | F12, F17, F38 | `src/intraday/prep.py:67–88`, `src/intraday/pipelines.py:54–67` | The frozen time-of-day mean is applied retrospectively to the same rows used to fit it. Holding an early training row and all bars at or before it fixed, changing only later fit days moved its **unscaled** `lvol_tod` from −0.139046 to −7.931715. This is separate from the inner/outer boundary checks, which passed. | The constructed predictor at a historical training time uses later bars, contrary to the stated per-timestamp rule. The fit and application rows also use different information sets in live use. This finding concerns the volume reference itself, before the permitted fitted feature scaler. | [R15](#r15) |
| R16 | blocker | F26–F28, F31, F40 | `scripts/run_final.py:79–106`, `src/intraday/evaluation.py:42–50,86–90` | Final scoring intersects keys, then each metrics call removes its own invalid rows. On a synthetic March fold with one nonfinite model prediction, the baseline scored 3,740 rows and Ridge scored 3,739. The development helper returned 3,739 for each. Final membership also leaves duplicate keys and saves the unfiltered predictions. | The final comparison can silently violate the same-row rule. The validation fix never reaches the final scorer. | [R16](#r16) |
| R17 | blocker | F05, F31, F36 | `src/intraday/io.py:64–93,177–193,207–218`, `scripts/profile_data.py:26` | The cutoff is applied after full-file numeric parsing, duplicate handling and timestamp counters. On a scratch CSV, appending only two fabricated July bid rows left the development grid identical but changed published `dup_bid` from 0 to 1 and `n_off_minute_bid` from 1 to 3. | Post-cutoff information reaches an ordinary development profile. The observed path exposes quote/ingestion diagnostics. I found no route from those July sentinel values into the fitted arrays. | [R17](#r17) |
| R18 | major | F16, F29–F30, F36 | `src/intraday/version.py:14–34`, `src/intraday/runs.py:38–79`, `src/intraday/dataset.py:48–60`, `scripts/make_tables.py:527–543,566–602` | Source version excludes `validation.py` and experiment entry points. Raw input and runtime settings also lack an identity. A scratch `validation.py` edit left the run hash identical. A simulated interrupted replacement damaged Parquet while `exists=True` and `load_specs` still returned one current run. Sweep CSVs and pre-existing summaries/figures have no current-generation check. | A changed fold or input can silently reuse a run. An interrupted force refresh can leave a file which claims to be complete. Old outputs can remain visible when incomplete groups are skipped. | [R18](#r18) |
| R19 | major | F29–F30, F38–F39, F42 | `scripts/run_sweeps.py:40–51`, `src/intraday/pipelines.py:18–19`, `README.md` reproduction steps | The sweep still calls deleted `pipelines._add_ids`. Extracting only `prepare` and providing synthetic data reproduced `AttributeError: module 'intraday.pipelines' has no attribute '_add_ids'`. Even with that call restored, the old preparation omits `lvol_tod`. | The RQ7 sweep and the documented full reproduction path fail. A quick shim would still compare using a different feature set. | [R19](#r19) |
| R20 | major | F31, F36, F41 | `scripts/run_final.py:35–61,83–99,116–129`, `src/intraday/dataset.py:38–49,87–95` | The guard checks horizon keys, so incomplete or invalid model settings can reach the reservation and load phase. `W_short` and `W_long` become ALL on whichever frame was passed. Final main builds only base. The pure guard accepted empty choice objects for all three horizons, and `W_short` on base selected exactly the ALL columns. On scratch, three authorized attempts with the same timestamp left marker records only for attempts 2 and 3. | A valid E6 winner cannot be accurately reproduced by the final path. An invalid choice can spend the one-look reservation. Explicit rerun history can lose an attempt, though the ordinary second invocation is blocked. | [R20](#r20) |
| R21 | major | F04, F06–F07, F15, F37 | `src/intraday/io.py:146–172`, `src/intraday/targets.py:105–117`, `src/intraday/features.py:140–155`, `src/intraday/cross_asset.py:31–55` | `in_session` only trims the last trade date in the input, and the price predictor ignores it. A synthetic nonterminal session ending at 12:59 still produced 175 H5 labels on forecast rows after that close. On a flagged terminal tail at 15:51, own H5 target was NaN while own past log RV and the other asset's peer log RV both equaled −6.804860. | A known closure or outage on a different date remains a fake trading interval. Price-derived peer inputs can describe a feed that has already ended. The actual presence of an internal outage in these exports is unverified. | [R21](#r21) |
| R22 | major | F18, F28, F40–F41 | `scripts/make_tables.py:159–172`, `src/intraday/features.py:130–144` | Full-window sensitivity uses wall-clock `mso >= H` as a proxy for H available returns. With a first trade at 09:50, the 09:51 row has `mso=21` and passes the H5 filter with only one known return. Its rescaled log baseline was −6.013950. | The sensitivity includes rescaled partial baselines for late starts, including the type of start documented for COIN. Strict and ex-illiquid tables are evaluation subsets and cannot answer retraining sensitivity questions. | [R22](#r22) |
| R23 | major | F26–F28, F30, F40 | `scripts/make_tables.py:66–80,105–112,229–232,399–409`, `src/intraday/evaluation.py:64–69` | Shared keys and finiteness are checked, but reference fields are not aligned and verified. A +5 change in one model's saved `y` kept all 3,740 keys. Model ordering is also left unchanged, and fold concatenation follows a set. Stable score sorting breaks ties by incoming row order. Ten identical scores with a single positive gave recall/precision (1, 1) or (0, 0) solely from reordering. | Different saved labels, baseline values or slice flags can invalidate comparisons on ostensibly identical keys. For ties the headline recall/precision can depend on ordering across frames or processes. An empty common intersection also reaches `pd.concat([])` in slice generation. | [R23](#r23) |
| R25 | major | F30, F32, F42 | `docs/reviews/response_2026-12-02.md:46–61`, `docs/GOALS.md:94` | The new smoke-run narrative reverses its own table. After fixes per-asset Ridge is 0.6300, below pooled+IDs Ridge at 0.6348 and the best listed XGBoost at 0.6329. The pooled+IDs Ridge/XGBoost ordering also flips between columns (0.6351 vs 0.6379 before, 0.6348 vs 0.6329 after). | The claims that XGBoost is best overall, pooled+IDs wins both families, and the ordering did not change are contradicted by the displayed June data. The intermediate grid is also different from the reviewed runner. | [R25](#r25) |
| R24 | minor | F02, F05, F37, F42 | `src/intraday/io.py:81–92`, `docs/reviews/response_2026-12-02.md` R6, `reports/report.md:21,30,86,96,121` | Collisions keep the last CSV row after flooring. A scratch 09:30:50 bid of 122 followed by a 09:30:05 bid of 105 returned 105. The response says collisions raise. The report still says ten equal-count calibration bins and each predictor normalized, and its team section is still a placeholder. | Export-order behavior differs from the latest chronological quote and from the response. The documentation also overstates implementation details. | [R24](#r24) |

## Status of original findings

| ID | Status | Evidence and remaining work |
|---|---|---|
| R1 | fixed | Direct `FoldPrep` and end-to-end Ridge/Lasso/logit/XGBoost probes isolate the candidate fit rows. The response is right about outer validation isolation. The original finding's severity followed the stated rule for every fitted fold stage, including inner candidate fits. The surviving callback mutants show a test gap. |
| R2 | partly fixed | Earlier validation days no longer refit the volume baseline. R15 demonstrates lookahead within the fit rows when creating the historical predictor. |
| R3 | partly fixed | Development feature frames and targets are cut before July, and the prior aggregate exposure is documented. Some July ingestion facts still reach development diagnostics (R17). Regenerating development profiles cannot restore a blind July holdout. |
| R4 | partly fixed | Planned development groups require complete model/fold sets. Missing-run, nonfinite and duplicate coverage exists. Final comparisons use a weaker path, and matching keys can carry different reference data (R16/R23). |
| R5 | fixed | Per-(H, fold) cut points use eligible training rows on the RV scale. Missing levels stay missing. The all-rows mutation failed both cutoff tests. The market input can still contain a carried price on an out-of-session peer row (R21). |
| R6 | partly fixed | Raw NIO/TGP opening quotes now join. Collision behavior and response disagree. The data owner's timestamp interpretation is still open. |
| R7 | partly fixed | Terminal tail targets are masked. Daily close coverage, late opening and peer rows still need attention. D8 retention counts justify studying a carry-based target. They cannot establish that unlabeled minutes were no-trade minutes. |
| R8 | fixed | All-missing feature positions are kept through imputation. Both classifiers have a train-only smoothed fallback for globally single-class labels and skip tuning on degenerate inner blocks. Baseline suite passes these paths. |
| R9 | fixed | Development classification slices use the comparison frames. The pure final scoring helper emits regression and optional classification slices on a synthetic March fold. The final candidate must include the optional classification choice to exercise that path. R16 concerns row fairness in this scorer. |
| R10 | partly fixed | Short/base/long E6 exists and keeps required columns and eligible horizons. T/TQ/ALL is one three-step comparison. The frozen final path cannot select a non-base frame, and the D8/D17 tables are scoring-only. LOAO is explicitly scoped to H15 June. |
| R11 | partly fixed | QLIKE clips before squaring, single-class Brier and precision are retained, and calibration no longer splits ties by rank order. Common nonfinite handling has not reached the final scorer. Stable fixed-budget recall remains order sensitive (R16/R23). |
| R12 | partly fixed | Listed source hashes and stage folders exclude old-version runs in the tested case. Fingerprints and coherent writes remain incomplete. Exclusive STARTED creation blocks an ordinary repeat after interruption. Same-second explicit rerun archives can overwrite history (R18/R20). |
| R13 | partly fixed | Lasso grid wider, tree depth now 2/3/5/7 with coordinate weight search. The 15% uplift is gone, but both XGB branches still apply a 10-tree floor, so an inner optimum below 10 is overridden. No complete post-fix results were verified for edge frequency. Quantile labels stay fixed from fit data. |
| R14 | partly fixed | Major stale references and the LOAO scope were corrected. The response, README and report still need the wording corrections below. Per-asset Lasso records counts, but no selected names are serialized. The report's four contributions remain empty. The new smoke-run narrative misstates the table (R25). Course identifier is a team/syllabus clarification. |

## Checked and fine

- **Fit isolation.** Perturbed all rows outside the fit mask and compared TOD bucket means, cutoffs, per-asset and pooled means and standard deviations, transformed fit rows and labels. At the pipeline boundary, changing outer-validation predictors and RV/targets left every captured prep object, estimator state and tuning result unchanged in five trials. Changing inner-validation rows left candidate inputs/labels, linear/logistic imputer statistics, scaler statistics, coefficients/intercepts, and the common prefixes of XGB candidate trees unchanged. Inner scores, selected settings and early-stopping length can respond to the inner scoring block. The final refits legitimately use that block as outer training. No random row split was introduced. Per-asset minimum rows, the unseen-asset label exclusion, the overnight inner gap and the H-minute outer guard are covered by the existing tests. LOAO fits only the other assets and recomputes their peer pool. Its held-out TOD statistic is missing. The smoke data were synthetic March bars. Lasso emitted convergence warnings at low alphas in the stress probe. The baseline suite issued seven Ridge ill-conditioning warnings.
- **Development boundary.** Profile passes a cutoff explicitly. Builder uses dev, while experiments, sweeps and tables inherit dev. Ordinary tests use synthetic/raw scratch fixtures. Production dev frames drop all three post-cutoff blocks before merge, grid, feature or target construction. Cache names distinguish stage, window configuration and data-code hash. Cache hits trust file contents. The post-cutoff parsing/counter leak is R17. Final loads an unrestricted final frame after reservation and then scores July only. It also materializes unused August rows where present.
- **Independent raw checks.** Copied just pre-July block records into scratch and reran the parser. TSLA, TGP and NIO respectively yielded 48,360, 40,950 and 46,410 grid rows, ending June 30 at 15:59 Eastern. Their trade/bid/ask counts were 48,505/114,350/114,118, 15,928/25,587/24,941 and 46,765/109,545/109,146. Off-minute bid/ask counters were 0/0, 267/301 and 961/961. These three agree with the checked-in profile. TGP Feb 1 09:30 joins bid/ask 12.17/12.22. NIO Jan 11 09:30 joins 63.36/63.43. This verifies alignment under the enclosing-minute assumption.
- **Tables and E6.** Extracted functions only, with a memory-only table writer. Plans require 40 E1, 24 E2 and 12 E5 cells per H, 24 E6 cells at H15, and two LOAO runs plus the matching E1 references. In synthetic E1 the main, full-window, strict and ex-illiquid counts were 15, 7, 7 and 11 for every model after sharing a nonfinite exclusion. Removing one of 40 expected runs suppressed the pooled H15 comparison. All three window configs passed a raw-prefix perturbation and retained the baseline, five-minute volume and peer dependencies. ALL (also W-prefixed) selected 73/97/114 cached predictors for short/base/long, with TOD appended at fit time; every variant had 2,244 eligible H15 rows in that test. Short still deliberately retains the 30- and 60-minute volume acceleration inputs. The experiment varies a bundle of windows and feature count together. The saved summary gives no version header, so I did not certify completed run provenance or numerical conclusions from the live output.
- **Metrics.** The baseline denominator, MAE/RMSE and rank definitions are unchanged. QLIKE uses floored variance and now clips negative implied RV. Calibration groups identical probabilities and can return fewer than ten bins. Average precision and ROC AUC are suppressed by policy on single-class groups. Single-class Brier is valid and preserved. The 10% flag budget remains a pooled scoring convention, and the positive share can drift or ties at the class cutoff can make it exceed 10%.
- **Specification and coverage.** PDF §§2–7 now have working core paths for the modeled targets, groups, three pipelines, walk-forward and LOAO plus classification and breakdowns. Remaining coverage concerns are §§3–5 session/gap assumptions and exact historical windows, §6 holdout provenance, and §7 comparison checks. PDF §8's four conclusions and team contributions are still pending in the checked-in report. RQ7 sweep is currently broken. The D17 question asks about pooled training without TGP/USX, which the F41 table does not test.

## D8 carry-forward decision

The retention argument is sound as a warning about selection. The tracked pre-July profile reports H30 strict-window retention of about 0.02% for TGP and 0.81% for USX, versus about 92.31% with carry. Restricting to dense trade sequences changes the forecasting population, particularly in sparse assets. If the vendor confirms a complete event extract and the market was trading, carrying the last executed price defines a last-trade-price RV target. A zero marked return then means the recorded last trade did not change during that minute. It does not establish that latent price or quote midpoint was unchanged. The absence of a zero-volume bar does not establish complete export coverage.

Keep carry inside verified open, covered intervals; mask known closures and outages independently of trade density. If coverage cannot be verified, state the assumption and report H5 zero-RV shares and errors by asset and gap/age stratum. Compare strict-label and carry-label training on a common strict scoring set, with counts and horizon-level eligibility. The existing strict table is useful as a conditional scoring check because the target agrees on an uninterrupted window, but it does not estimate the effect of fitting with strict labels. The ex-illiquid table leaves pooled training unchanged. Use a matched liquid-asset scoring set for a refit comparison if retaining the D17 training question.

## Mutation results

Each mutation was independent in a scratch source copy using the repository Python. The full baseline was **128 passed, 7 warnings**.

| Mutation | Test result |
|---|---|
| Ignore `fit_mask` in `FoldPrep.fit` | Caught. Three `test_prep` failures, including statistics isolation, later-day baseline invariance and the unseen asset case. |
| Drop the target `in_session` mask | Caught by `test_no_label_reaches_into_minutes_outside_the_session`. |
| Remove STARTED from `check_guard` | Caught by `test_started_marker_is_created_before_scoring_and_blocks_a_repeat`. |
| Fit regime cut points on all rows | Caught by both cutoff isolation tests. |
| Regressor calls `prepare` but throws away its return | Survived all 29 selected tests. |
| Classifier calls `prepare` but throws away its return | Survived all 29 selected tests. |

The current callback unit test checks the mask passed to the callback, and the callback returns the same original arrays. Use purposely distinct arrays and assert what candidate estimators receive. The integration probe in this review compares candidate fit state after real out-of-fit perturbations and would expose regressions the callback-only tests miss. Add checks for synthetic July diagnostics, final scoring with nonfinite predictions, and frozen E6 choices.

## Questions for the team

- **D19.** Should the TOD predictor meet the same historical per-timestamp definition as the rolling predictors? Use earlier eligible fit days for historical fit rows and freeze the fit-only reference for evaluation.
- **D2 / I7.** Has the instructor agreed on how to characterize July after the aggregate exposure? Resolve the protocol before reserving a final run. Disclose the exact exposure and distinguish it from July scoring.
- **D8 / D13 / D18 / I8.** Can the data owner establish quote timestamp meaning, coverage, halts and session endings independently of trade density? Use known boundaries and actual available-return counts for the window sensitivity.
- **D7 / D11.** Will E6 inform the final feature choice? Extend and validate the frozen file before accessing July if it will. Keep June sweep curves descriptive unless the reported evaluation accounts for their role in selection.
- **D1 / D17.** How will tied probabilities be ranked at the flag cutoff, and is the illiquidity question about the reporting sample or the fit population? State both denominators and match the sensitivity to the question.

## Suggested diffs

These are proposed patch excerpts. Where a helper is named, the adjacent text specifies its contract.

### R15

Compute a per-asset/bucket reference for historical fit rows by aggregating strictly prior eligible fit dates, with warm-up missing values. Use the frozen, full fit reference for scoring rows. Fit the normalizer on the resulting historical-fit volume feature, then apply it unchanged to evaluation rows. Apply the split in both outer and inner preparation.

```diff
--- a/src/intraday/prep.py
+++ b/src/intraday/prep.py
@@ FoldPrep.fit and transform @@
-            X0 = self._base(fit)
+            X0 = self._base(fit, tod=prior_fit_day_tod(fit))
@@ FoldPrep.transform @@
-        X = self._base(frame)
+        X = self._base(frame, tod=self._tod(frame) if not historical_fit else prior_fit_day_tod(frame))
--- a/src/intraday/pipelines.py
+++ b/src/intraday/pipelines.py
@@ _fit_predict @@
-    X, y = prep.transform(Ftr), prep.target(Ftr).to_numpy()
+    X, y = prep.transform(Ftr, historical_fit=True), prep.target(Ftr).to_numpy()
@@ prepare @@
-        return p.transform(Ftr), p.target(Ftr).to_numpy()
+        return transform_fit_and_scoring_rows(p, Ftr, fit_mask), p.target(Ftr).to_numpy()
```

The inner helper must preserve original row order and use only `Ftr[fit_mask]` to compute historical fit-day aggregates.

### R16

Move the shared implementation into evaluation and use its aligned frames for both metrics and persisted comparison inputs. Reject duplicate keys and explicitly handle an empty comparison before publishing results.

```diff
--- a/scripts/run_final.py
+++ b/scripts/run_final.py
@@ score_horizon @@
-    pred_c, base_c = common_rows(pred, base)
+    pred_c, base_c = ev.common_predictions([pred, base])
@@
-        cp_c, cb_c = common_rows(cp, cb)
+        cp_c, cb_c = ev.common_predictions([cp, cb])
--- a/scripts/make_tables.py
+++ b/scripts/make_tables.py
@@ comparison helper @@
-    # local key intersection and finite filter
+    # call evaluation.common_predictions on the full comparison group
```

### R17

Pass the cutoff into the parser. Isolate each side-by-side block by parsed timestamp before interpreting numeric fields, incrementing diagnostics or deduping. Bound final-stage inputs at the end of July as well. A CSV containing all months still has to be scanned for date fields unless a pre-separated development export is available.

```diff
--- a/src/intraday/io.py
+++ b/src/intraday/io.py
@@
-def read_blocks(path: str | Path) -> dict[str, pd.DataFrame]:
+def read_blocks(path: str | Path, end_before=None) -> dict[str, pd.DataFrame]:
@@
         part = part[part["date"].notna()]
+        if end_before is not None:
+            part = part.loc[part["date"] < naive_eastern_cutoff(end_before)].copy()
         for col in NUMERIC_FIELDS:
@@ load_asset @@
-    blocks = read_blocks(path)
-    # clip already processed blocks
+    blocks = read_blocks(path, end_before=end_before)
```

### R18

Compute a pinned version once per process. Include fold and runner logic, raw input revision or a digest of allowed-period data, stage, window scheme and fit settings. Publish immutable prediction payloads and atomically replace their metadata pointer only after completion. This avoids a new payload replacing an old one that a reader has already located. Apply equivalent identity to data cache writes, sweep inputs and derived tables/figures.

```diff
--- a/src/intraday/version.py
+++ b/src/intraday/version.py
@@
-FIT_FILES = ("models.py", "pipelines.py", "prep.py")
+FIT_FILES = ("models.py", "pipelines.py", "prep.py", "validation.py", "version.py")
@@ run_version @@
-    return _hash(FIT_FILES, extra=data_version())
+    return _hash(FIT_FILES, extra=run_identity(data_version(), input_revision, runner_revision, settings))
--- a/src/intraday/runs.py
+++ b/src/intraday/runs.py
@@ save @@
-    out.to_parquet(p)
+    payload = publish_immutable_parquet(out, p)
@@
-    tmp.write_text(json.dumps({"spec": asdict(spec), "version": ver, ...}))
+    tmp.write_text(json.dumps({"spec": asdict(spec), "version": ver, "payload": payload.name, ...}))
```

Validate manifest/payload identity when loading, and write a versioned table manifest before referencing any artifacts in the report.

### R19

```diff
--- a/scripts/run_sweeps.py
+++ b/scripts/run_sweeps.py
@@ prepare @@
-    assets = long["asset"].astype(str)
-    norm = pipelines.AssetNormalizer(pipelines.normalizer_columns(cols)).fit(long.loc[tr, cols], assets[tr])
-    both = tr | va
-    Xn = pipelines._add_ids(norm.transform(long.loc[both, cols], assets[both]), assets[both], long["asset"].cat.categories)
-    tr_in, va_in = tr[both], va[both]
-    y = long.loc[both, f"y_{H}"].to_numpy()
-    return Xn[tr_in], y[tr_in], Xn[va_in], y[va_in]
+    p = prep.FoldPrep(cols, H, normalize=True, categories=long["asset"].cat.categories).fit(long, tr)
+    train, val = long.loc[tr], long.loc[va]
+    return p.transform(train), p.target(train).to_numpy(), p.transform(val), p.target(val).to_numpy()
```

Import `prep` and use the historical-fit transform once R15 lands. Add a synthetic test of `prepare`. Confirm whether the sweep studies its old grid or the current model defaults and label the plots accordingly.

### R20

Validate task, model, pipeline, feature set and window for every horizon before reserving or reading July. Select the actual dataset by its frozen window config. Use a unique exclusive attempt directory or marker filename with a UUID, preserve output per attempt, and include the chosen run/data fingerprint. Serialize explicit reruns with a lock so rotating the marker cannot allow a concurrent look.

```diff
--- a/scripts/run_final.py
+++ b/scripts/run_final.py
@@
-    return choice
+    return validate_frozen_choices(choice)
@@ reserve_attempt @@
-        started_path.rename(started_path.with_name(f"STARTED.{dt.datetime.now():%Y%m%dT%H%M%S}.json"))
+        archive_started_with_unique_name(started_path)
@@ main @@
-    own = dataset.load_own(stage="final")
-    long = dataset.stack(dataset.attach_cross(own))
+    long_by_window = load_frozen_window_frames(choice, stage="final")
@@
-        r, sl, frames, infos = score_horizon(long, fold, h, choice[str(h)])
+        c = choice[str(h)]
+        r, sl, frames, infos = score_horizon(long_by_window[c["window"]], fold, h, c)
```

### R21

Use verified session/coverage metadata for every date. Do not approximate every session close by each asset's last trade, which would remove legitimate sparse minutes. Mask price-derived source rows outside known coverage before peer averaging and regime construction.

```diff
--- a/src/intraday/io.py
+++ b/src/intraday/io.py
@@ to_rth_grid @@
-    out["in_session"] = True
+    out["in_session"] = observed_open_and_covered(out.index, session_coverage)
--- a/src/intraday/features.py
+++ b/src/intraday/features.py
@@ price_vol @@
     price = targets.fill_price_within_day(grid["t_close"])
+    if "in_session" in grid:
+        price = price.where(grid["in_session"])
```

After computing trailing statistics, also mask the returned peer source columns at those forecast timestamps. A trailing mean may otherwise remain finite with a missing current return.

### R22

Carry an audit field for the actual count of finite in-session returns in the baseline window. Keep it out of the estimator feature set and assert that it is shared across comparison frames.

```diff
--- a/src/intraday/pipelines.py
+++ b/src/intraday/pipelines.py
@@ _prediction_frame @@
+    out["base_n_returns"] = v[f"base_n_returns_{horizon}"].to_numpy()
--- a/scripts/make_tables.py
+++ b/scripts/make_tables.py
@@ E1 sensitivity @@
-            rows_fw.append({..., **ev.regression_metrics(f[f["mso"] >= h])})
+            rows_fw.append({..., **ev.regression_metrics(f[f["base_n_returns"] == h])})
```

### R23

Enforce identical targets, baseline, RV and slice eligibility after reindexing. Use the same canonical ordering for score ties and skip empty groups with a clear diagnostic. Sort fold keys explicitly before concatenation.

```diff
--- a/scripts/make_tables.py
+++ b/scripts/make_tables.py
@@ common @@
-    return [f[k.isin(good_keys)] for f, k in zip(frames, keys)]
+    aligned = align_on_time_asset(frames, keys, good_keys.sort_values())
+    assert_shared_reference_columns(aligned, ("y", "rv", "base", "mso", "gap"))
+    return aligned
@@ group_common @@
-        for fold, ss in by_fold.items():
+        for fold, ss in sorted(by_fold.items()):
```

Share this helper with final scoring as in R16.

### R24

Use the original timestamp for chronological collisions if the team means latest event. Preserve the last CSV row as the tie-break for identical timestamps. Count exact duplicates and minute collisions separately. If file order is authoritative, retain the current code and document that policy.

```diff
--- a/src/intraday/io.py
+++ b/src/intraday/io.py
@@ read_blocks @@
-        part["date"] = minute
-        part = part.sort_values("date", kind="stable")
+        part = part.sort_values("date", kind="stable")
+        part["date"] = minute.reindex(part.index)
--- a/reports/report.md
+++ b/reports/report.md
@@ metrics and pipeline explanations @@
- ten equal-count bins
+ up to ten probability-quantile bins, with identical probabilities kept together
- Each predictor is rescaled
+ The selected price, activity, quote and peer predictors are rescaled
```

Also qualify the README's one-run description with the explicit rerun option, use `max(exp(prediction) - eps, 0)^2` in the QLIKE explanation, update the response's XGB grid and tree-count descriptions, and state that COIN has April pooled predictions but no March observations. Align the D17 tracker wording with its scoring-only output or implement the promised refit. Log per-asset Lasso feature names if keeping the matrix commitment.

### R25

```diff
--- a/docs/reviews/response_2026-12-02.md
+++ b/docs/reviews/response_2026-12-02.md
@@ Measured effect @@
-The headline numbers moved by at most 0.006 and the ordering did not change (pooled + ids is best for both model families, XGBoost best overall).
+In the listed June H15 intermediate runs, per-asset Ridge has the lowest RMSE in both columns.
+Pooled + IDs is the best listed XGBoost pipeline. The pooled + IDs Ridge/XGBoost ordering changes.
+Record the two run versions and common-row counts before interpreting changes across versions.
--- a/docs/GOALS.md
+++ b/docs/GOALS.md
@@ update log, 2026-12-03 @@
- one-fold RMSE moved by at most 0.006 with the same ordering
+ the listed one-fold smoke-run RMSEs moved by at most 0.006
```

## Revision and commands

Reviewed `main` at **`246c7590c5bff261a2163ceed4be8d252c6a022c`**, with the previous review at `7d2eacb`. The suite and probes ran at `04646bf6b9e145c21b433b0975cf1e7203ec9cc0`. The only intervening commit changed documentation, including the smoke-run interpretation addressed in R25. No tracked modifications were present during the checks. The untracked result/figure directories already existed. No production runner or reporting entry point was executed. The final tests imported helpers and used synthetic folds and scratch markers. No July model fit or score was computed. Only the re-review report was written in the repository.

Exact tests and analysis probes:

```sh
cd /Volumes/TeyeSSD2/intraday_vol
cat docs/CODEX_REVIEW_PROMPT.md
cat docs/CODEX_REREVIEW_PROMPT.md
git log --oneline 7d2eacb..HEAD
git rev-parse HEAD
git status --short --branch
cat docs/reviews/response_2026-12-02.md
git diff --stat 7d2eacb HEAD
git diff --name-only 7d2eacb HEAD
git diff --check 7d2eacb HEAD
git log --oneline 04646bf..HEAD
git diff --name-status 04646bf HEAD
git diff --stat 04646bf HEAD
git diff 04646bf HEAD -- docs/reviews/response_2026-12-02.md docs/GOALS.md
git diff --unified=1 7d2eacb HEAD -- scripts/run_sweeps.py
pdftotext -layout '/Users/teye/Documents/Columbia/ML/proj/project/Intraday Trading/intraday_project.pdf' -
source scripts/env.sh && PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/codex-intraday-rereview-mpl .venv/bin/python -m pytest -q -p no:cacheprovider
source scripts/env.sh && PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/codex-intraday-rereview-mpl .venv/bin/python /Users/teye/Documents/Codex/2026-12-02/you-are-an-independent-reviewer-review/work/rereview/mutations.py
source scripts/env.sh && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. .venv/bin/python /Users/teye/Documents/Codex/2026-12-02/you-are-an-independent-reviewer-review/work/rereview/probes.py
source scripts/env.sh && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. .venv/bin/python /Users/teye/Documents/Codex/2026-12-02/you-are-an-independent-reviewer-review/work/rereview/tables.py
source scripts/env.sh && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. .venv/bin/python /Users/teye/Documents/Codex/2026-12-02/you-are-an-independent-reviewer-review/work/rereview/edges.py
```

Mutation subprocesses used the same absolute repo interpreter with `-m pytest -q -p no:cacheprovider` in the mutation scratch tree. Test args, in order, were:

```text
tests/test_prep.py tests/test_pipelines.py
tests/test_targets.py tests/test_io.py
tests/test_run_final.py
tests/test_evaluation.py tests/test_make_tables.py
tests/test_prep.py tests/test_pipelines.py tests/test_models.py
tests/test_prep.py tests/test_pipelines.py tests/test_models.py
```

Source inspection used `nl -ba`, `sed -n`, `cat` and `rg` on the source paths cited above, the prompt and response, validation and cross-asset modules, and the modified tests and trackers. Read `head -5 reports/results/summary.md` to check for a version header. No report production commands were invoked.
