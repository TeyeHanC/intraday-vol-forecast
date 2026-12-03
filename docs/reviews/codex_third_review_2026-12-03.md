# Third independent review — 2026-12-03

## Verdict

The historical time-of-day feature, cutoff diagnostics, and sweep preparation passed direct checks. The validation output remains provisional because a peer predictor can look past its forecast date and saved run identity can accept stale inputs.  
Before July scoring, make coverage independent of future trades, make the reservation append-only, reject inconsistent comparison references, and freeze an explicit configuration and input revision. Resolve how to disclose the original July-inclusive profiling.  
A different tie policy and strict-label refits are optional if the report states the current policy and the limits of the scoring-only sensitivity.

## Findings

| ID | Severity | F-id | File:line | What is wrong and evidence | Why it matters | Suggested diff |
|---|---|---|---|---|---|---|
| R26 | blocker | F04, F15, F37, F48 | `src/intraday/io.py:182–188`, `src/intraday/features.py:140–169`, `src/intraday/dataset.py:48–57,65–68` | Peer coverage depends on whether a date happens to be the **last date of the loaded file**. On scratch, A stopped at 15:49 on March 1. At 15:51, B had an eligible H5 forecast and its peer log RV was NaN. Appending just A's March 2 opening bar changed the March 1 peer value to −8.698030 and manufactured an A log target of −18.420681. Every March 1 record was unchanged. | The new feature session mask consumes future information. The same mechanism can have final-window effects because the final stage loads past July. No incidence in the actual forecasts was established. | [R26](#r26) |
| R27 | blocker | F31, F47 | `scripts/run_final.py:82–98,148–159,174–177` | The guard ignores archived attempt markers. On scratch, reserve a first attempt without a completion log, then interrupt an explicit rerun after its archive rename and before the new exclusive open. The live marker is gone, one archive exists, and a subsequent **ordinary** guard and reservation both succeed. | After an interrupted attempt that may already have read July, another look can proceed without `--allow-rerun`. The archive is visible on disk but does not trigger enforcement. Concurrent explicit reruns also share mutable output and log paths. | [R27](#r27) |
| R28 | blocker | F26, F30, F40, F45, F48 | `src/intraday/evaluation.py:34–71`, `scripts/make_tables.py:152–162` | The common-row helper treats discrete audit fields as approximate and accepts missing reference columns. On two common frames with H15 counts `15` and `14.999999`, it accepted both, then the production full-window predicate returned **3 versus 2** rows. Missing `nret` was accepted. Near-floor RV differences also passed and produced QLIKE **0 versus 0.663146** with identical forecasts. | Exact downstream filtering can use different rows after common alignment, and metric references can differ materially near zero. The fractional count example is a bad artifact, not an output I observed from the lawful count builder. The integrity check is supposed to reject that artifact. | [R28](#r28) |
| R29 | major | F16, F29, F36, F46 | `src/intraday/version.py:14–45`, `src/intraday/runs.py:43–92`, `src/intraday/dataset.py:48–60`, `scripts/run_experiments.py:92–110` | Raw identity uses filename and byte length. Same-size `123` → `909` left the fingerprint unchanged. A same-row-count Parquet substitution was accepted by both `exists` and `load_specs`; it returned prediction 99 with fit metadata from the old payload. Metadata and payload swaps are separate, so the same coherence gap exists if a replacement stops between them. Cache reads only check existence, and run hashes are read from disk again at save time. | Corrected input can reuse old model output, or a long job can label results with source changes made after it started. Parquet footer checks catch a truncated file but cannot establish payload identity. Dependency versions and effective runtime fit parameters are absent. | [R29](#r29) |
| R30 | major | F30, F42, F46–F47 | `scripts/make_tables.py:524–529,567–587,599–614`, `scripts/run_sweeps.py:91–97`, `src/intraday/version.py:15–17` | In scratch `reset_outputs` deleted old CSV and figure files, published a new version stamp and left the old `summary.md` intact. Main can immediately exit with no complete E1 group. A sweep stamp uses the experiment-run hash, which omits the sweep source, and the two CSVs are overwritten before the stamp changes. | A stale summary remains readable beside a current stamp. Editing only the sweep script leaves the old stamp valid. A same-version failed sweep refresh can combine new linear and old XGBoost output. | [R30](#r30) |
| R31 | major | F31, F41, F47, F49 | `scripts/run_final.py:42–68,116–132,148–163`, `README.md:75` | The README promises an optional window, but the guard accepts `window: "short"` and silently resolves the choice to **base**. Unknown keys and classifier-specific feature/window settings are ignored. Only top-level `feature_set: "W_short"` selects short and the classifier inherits the regression configuration. | A syntactically accepted plan can consume July while evaluating a different feature matrix from the one a user thought they froze. | [R31](#r31) |
| R32 | major | F25, F28, F30, F45 | `scripts/make_tables.py:449–475,610–611` | LOAO applies its common filter once per model family, then puts the family estimates in one table/summary. With three synthetic rows and one nonfinite Lasso LOAO forecast, the four Lasso rows each reported n=2 and the four XGB rows each reported n=3. Empty comparisons also reach figure code through a columnless table. | Within-family transfer comparisons have shared rows. The displayed table does not support a cross-family comparison on one cohort. Label the scope or align every model in the displayed comparison. | [R32](#r32) |
| R33 | minor | F32, F42, F43, F49 | `reports/report.md:39,52,73–77,95,113,124`, `docs/QUESTIONS.md:48,59`, `scripts/make_tables.py:439` | The report and D19 still describe a uniformly frozen TOD input. Validation calls July untouched despite the separate exposure note. The calibration plot title still promises ten equal-count bins. D8's tracker still equates a missing bar with no trade. Team contributions and the results sections remain placeholders. | A reader can infer a different feature, coverage assumption, holdout or metric than what was evaluated. The smoke-run ordering **was** corrected in the appended response and GOALS. | [R33](#r33) |

## Status of the second review findings

| ID | Status | Evidence and remaining work |
|---|---|---|
| R15 | fixed | Through the actual outer and inner preparation callback, later fit-day volume changes left the unscaled March 9 feature at 0.085103. The fitted normalizer mean matched the historical-form means. See R26 for independent session-mask lookahead. |
| R16 | fixed | Final scoring imports the shared helper, tests show a nonfinite prediction removes the key from both scores, and saved frames are the aligned frames. R28 is a remaining weakness of reference checks, especially for the development sensitivities. |
| R17 | fixed | Two synthetic July sessions, including the exact cutoff and duplicate offset quotes, changed neither the development grid nor any diagnostic. The code scans whole CSV records but cuts parsed dates before numeric work/counters. Full-file sizes still enter versioning, and earlier profiling exposure remains a fact. |
| R18 | partly fixed | Fold/runner source participates and an interrupted write before atomic payload swap preserves the old payload. Footer row-count validation rejects truncation. Raw contents, pair coherence, pinned versions and derived artifacts still need R29/R30. |
| R19 | fixed | Synthetic fold: all 8,976 training rows and 2,244 scoring rows, each with 100 columns, matched the pooled+IDs pipeline arrays exactly. This verifies fold preparation, not that the sweep and experiment search grids are identical. |
| R20 | partly fixed | Empty horizon entries and unsupported named models/pipelines/feature sets fail before reservation. W-prefixed configurations select their window, and ordinary sequential markers and unique archival names work. The documented bare-window field and interrupted-rerun transition fail in R31/R27. |
| R21 | partly fixed | An already-flagged tail has no price-derived predictors, so peers ignore it. Unknown outages cannot be recovered from absence alone. That limitation does not justify determining a predictor's mask by later file records (R26). |
| R22 | fixed | H5 counts at the first, second and sixth bars after a late start were 0, 1 and 5 with carry. On the first out-of-session bar the trailing count was 4, then reached zero. Eligible scored rows use actual count equality. Its cross-file reference check still needs R28. |
| R23 | partly fixed | Canonical time/asset sorting and joint finite filtering work. Planned development groups with no shared rows are skipped. Tolerance and schema holes remain and LOAO groups differ across families (R28/R32). Final scoring can report zero rows when correctly shaped frames have an empty intersection. |
| R24 | fixed | Reversed 09:30:50 / 09:30:05 input kept the chronological close 122, with one minute collision. The three sampled pre-July assets had zero within-minute collisions. Keeping the latest bar is reasonable if records are competing bar revisions. If records represent distinct updates, OHLC/activity may need aggregation. Vendor semantics remain an assumption. |
| R25 | fixed | The appended correction explicitly supersedes the earlier wording and accurately reads the table. Per-asset Ridge is lowest in both columns and the pooled+IDs Ridge/XGB ordering flips. No full-validation claim was verified. |

## Touched findings from the first review

- **R1/R2/R8/R13.** Outer validation and inner scoring rows did not move the corresponding fit inputs in the boundary checks. Ridge/Lasso and classifier callback mutants are now detected. The candidate tree refit uses the selected positive tree count. Single-class handling was covered by the baseline tests. No new random row split was introduced.
- **R3/R6/R7/R12.** Parser diagnostics are pre-July and offset quotes align under the stated assumption. Historic disclosure remains necessary. The actual past-return count and terminal mask fix the narrow cases reported previously, but the mask's source leaks future presence and the marker/cache persistence still has the cited holes.
- **R4/R5/R9/R10/R11.** Complete planned groups, per-horizon eligible-train regime cuts, classification slices and E6 still exist. The common scorer now reaches final regression and classification. R28/R32 qualify the comparison promise. E6 uses the short/base/long frame and no target fields are added to the feature set. Scoring-only strict and ex-illiquid tables still cannot establish the effect of refitting.
- **R14.** Per-asset Lasso now serializes selected names. D17 now accurately describes a scoring-only table. The terminology and remaining report coverage gaps are listed under R33.

## What was checked

- **Time of day.** The historical aggregation groups by asset, five-minute bucket and date, then subtracts the current day's aggregate from the cumulative total. The normalizer estimates moments on this historical version. Evaluation rows get the fixed training reference. The regular-session opening minute is bucket 0, minutes 0–4 share it, and minute 5 begins bucket 1. The threshold is 25 finite bucket rows, which equals five complete prior buckets and can take longer with missing or ineligible minutes. An entirely unobserved reference remains missing. Data enter the pipeline on an Eastern RTH grid. On synthetic March RTH data spanning DST, translating the same timestamps to UTC left all 4,488 historical reference outputs unchanged, with 2,610 finite. If supporting arbitrary zones or non-RTH data, derive the day in the explicit exchange timezone instead of the incoming index timezone.
- **Raw and cutoff.** Three local raw files were compared using pre-July-only scratch copies. For **TSLA**, grid/trade/bid/ask counts were 48,360/48,505/114,350/114,118 with 0/0 adjusted bids/asks. **TGP** was 40,950/15,928/25,587/24,941 with 267/301. **NIO** was 46,410/46,765/109,545/109,146 with 961/961. All grids ended June 30 at 15:59 Eastern and agree with the tracker. UTC cutoff 04:00 equals July 1 midnight Eastern on these fixtures. Whole-file date scanning still assumes structurally valid CSVs; a malformed trailing physical record can prevent parsing, which is distinct from post-cutoff data reaching the diagnostics.
- **Scoring and sensitivities.** Canonical alignment gives final and aggregate E1/E2/E5/E6 comparisons the same order of shared keys, dropping a bad forecast jointly. Stable score sorting therefore breaks tied probability scores by chronological time then asset in those paths. That is deterministic but can favor particular times/assets for constant predictions. Define it in the report or assign expected fractional credit to the tied cutoff group. The strict mask uses t through t+H without missing trades. The ex-illiquid mask excludes TGP/USX from scoring only. In the count probe, an interior missing trade gave H5 count 5 with carry and 3 with strict mode at offset 25. Both counts are for the returns actually available under the chosen convention, including imputed zero returns in carry mode.
- **Frozen stage.** Subject to the two guard findings, validation runs before reservation and the marker before the first final load. Default runs use dev. The final frame still materializes any August bars and should have a July-exclusive upper bound at August 1, even after separating coverage metadata. I exercised only pure guard/reservation functions with scratch markers and synthetic scoring/unit-test fixtures. I did not inspect live run payloads or report outputs in this round.
- **Delivery/spec.** No newly identified material omission in the existing nested model, baseline or E6 feature families. PDF §3 still depends on verified market closures/feed intervals. §6 still needs the holdout and timing decisions. §7 needs the comparison fixes. The four §8 conclusions are still to be written after current comparisons, without using the intermediate one-fold ranking as the deliverable.

## Mutation results

Full baseline **154 passed, 22 warnings**. Warnings were seven ill-conditioned Ridge fits and 15 Lasso convergence warnings in the synthetic suite. Each mutation was independent and applied only to a scratch copy.

| Mutation | Result |
|---|---|
| Apply the frozen TOD feature to fit rows inside `FoldPrep.transform` | Caught by three prep tests (historical invariance, mixed fit/scoring mode and historical normalization). |
| Omit the historical flag only in the outer pipeline call | **Survived 21 tests.** Direct prep and sweep tests passed even though the actual forecaster would train on frozen TOD. |
| Move cutoff below counters and deduplication | Caught by `test_rows_after_the_cutoff_cannot_change_anything_that_is_reported`. |
| Remove nonfinite keys only from the affected frame | Caught by the evaluation, validation table and final scorer tests. |
| Omit validation of the frozen choice | Caught by `test_an_empty_or_invalid_frozen_choice_is_refused_before_anything_is_reserved`. |
| Drop `nret` from the compared reference columns | **Survived 37 tests.** |
| Ignore `in_session` in price features | Caught by the own-feature and peer-feature session tests. |
| Call `prepare` in all tuning branches but discard its return | Caught by two model tests, including XGBoost and classifier paths. |

Add an integration assertion at the actual forecaster's train and candidate matrices, with both later-fit-day and scoring-day perturbations. For comparisons, test missing and inexact discrete audit fields and check output counts after each sensitivity mask. Include a test that interrupts marker rotation after renaming.

## Questions for the team

- **D8/D13 and I8.** Can the data owner provide as-of session/feed coverage, including early closes or known outages independently of subsequent trades? Treat minute collisions as same-minute revisions only if the export semantics support that. Keep strict and illiquidity checks labeled as scoring restrictions.
- **D2/I7.** Has the instructor agreed on how to present July after the prior aggregate exposure? Record the agreement and freeze the input revision, model/window plan and attempt ledger before any final score.
- **D7/D11.** Is the selected window allowed to differ between regression and classification? Express the accepted settings explicitly in the schema. Run all plan checks and verify data availability using development metadata before consuming the reservation.
- **D19 and D1.** Document 25 prior eligible bucket rows and the distinct historical/scoring reference forms. Choose whether the deterministic earliest-time/asset tie policy at the 10% flag cutoff is the statistic the team wants to report.

## Suggested diffs

These are patch excerpts. Named helpers describe the intended contract.

### R26

Use an as-of session or coverage policy whose output for time t is invariant to records after t. Include known calendar closures, and use an independently supplied coverage manifest when available. Without that metadata, a scheduled-open convention with a bounded stale-feed policy is defensible if the assumptions and affected scoring cohort are stated. Do not infer that an earlier gap was open because a later day exists. Verify common train/dev and final frame prefixes under that policy.

```diff
--- a/src/intraday/io.py
+++ b/src/intraday/io.py
@@ to_rth_grid @@
-    last_obs = merged["t_close"].last_valid_index()
-    out["in_session"] = True
-    if last_obs is not None:
-        out.loc[(out.index.normalize() == last_obs.normalize()) & (out.index > last_obs), "in_session"] = False
+    out["in_session"] = coverage_as_of(out.index, session_calendar, feed_manifest)
--- a/src/intraday/dataset.py
+++ b/src/intraday/dataset.py
@@ load_own @@
-    end_before = config.DEVELOPMENT_END if stage == "dev" else None
+    end_before = config.DEVELOPMENT_END if stage == "dev" else final_month_end
```

### R27

Keep the first exclusive marker permanent. Serialize explicit reruns and add one exclusive marker and one output directory per attempt. A normal guard should also honor any legacy archived marker even when the live marker and completion log are absent.

```diff
--- a/scripts/run_final.py
+++ b/scripts/run_final.py
@@ check_guard @@
-    if (log_path.exists() or started.exists()) and not allow_rerun:
+    if (log_path.exists() or started.exists() or has_attempt_history(started.parent)) and not allow_rerun:
@@ reserve_attempt @@
-        started_path.rename(started_path.with_name(f"STARTED.{dt.datetime.now():%Y%m%dT%H%M%S%f}.{uuid.uuid4().hex[:8]}.json"))
+        return reserve_unique_attempt_without_moving_first_marker(started_path, choice)
```

### R28

Require the complete persisted comparison schema for production frames. Compare discrete audit fields and labels exactly, using their integer domains. For floating references require identical persisted values, or use one verified canonical reference vector for every metric. Apply each named sensitivity mask once and reuse it for every frame.

```diff
--- a/src/intraday/evaluation.py
+++ b/src/intraday/evaluation.py
@@ common_predictions @@
+    validate_comparison_schema(frames, required=(*FINITE_COLUMNS, "asset", "mso", "gap", "nret"))
@@
-        present = [f for f in out if c in f]
-        for other in present[1:]:
-            if not np.allclose(present[0][c].to_numpy(dtype=float), other[c].to_numpy(dtype=float), rtol=tol, atol=tol, equal_nan=True):
+        for other in out[1:]:
+            if not np.array_equal(out[0][c].to_numpy(dtype=float), other[c].to_numpy(dtype=float), equal_nan=True):
                 raise ValueError(f"reference column {c!r} differs between the compared prediction frames")
```

### R29

Use content identities or trusted immutable input revisions, computed once at run start. Include stage, relevant dependencies and effective fit settings. Use an immutable payload name and atomically commit its pointer and checksum in the manifest. Return the verified payload reference to readers. Apply atomic writes to feature caches and validate cached schema and stage bounds.

```diff
--- a/src/intraday/version.py
+++ b/src/intraday/version.py
@@ raw_fingerprint @@
-    items = sorted((p.name, p.stat().st_size) for p in d.glob("*.csv")) if d.exists() else []
+    items = sorted((p.name, asset_input_digest(p)) for p in d.glob("*.csv")) if d.exists() else []
--- a/scripts/run_experiments.py
+++ b/scripts/run_experiments.py
@@ main @@
-    todo = [s for s in specs if a.force or not runs.exists(s)]
+    fingerprint = build_run_fingerprint()
+    todo = [s for s in specs if a.force or not runs.exists(s, run_version=fingerprint)]
@@
-        runs.save(spec, preds, infos, time.time() - t)
+        runs.save(spec, preds, infos, time.time() - t, run_version=fingerprint)
--- a/src/intraday/runs.py
+++ b/src/intraday/runs.py
@@ save @@
-    tmp_p.replace(p)
+    payload = publish_immutable_payload(tmp_p)
+    # Atomically publish metadata pointing to payload.name and its content digest.
```

Use a development input revision tied to the allowed data. That avoids rebuilding validation artifacts for changes confined to July.

### R30

Publish a table/summary/figure generation together, identified by the input run manifests and reporting code. Invalidate an old root-level summary before a partial rebuild or keep it accessible under its former generation. Publish both sweep CSVs under one manifest using a sweep-specific source hash.

```diff
--- a/scripts/make_tables.py
+++ b/scripts/make_tables.py
@@ reset_outputs @@
-    (TABLES / "VERSION.txt").write_text(f"run_version {version.run_version()}\n")
+    (runs.RESULTS_DIR / "summary.md").unlink(missing_ok=True)
+    (TABLES / "VERSION.txt").unlink(missing_ok=True)
@@ after publishing complete outputs @@
+    publish_table_generation_manifest()
--- a/scripts/run_sweeps.py
+++ b/scripts/run_sweeps.py
@@ publish @@
-    (runs.RESULTS_DIR / "sweeps_VERSION.txt").write_text(f"run_version {version.run_version()}\n")
+    publish_sweep_manifest_for_both_outputs(version.sweep_version())
```

### R31

Use one unambiguous schema and reject unknown fields before reservation. The small patch below chooses the existing top-level `feature_set` syntax. If retaining a separate `window` field, validate it and resolve conflicts explicitly, and do the same for classifier fields. Update the README examples.

```diff
--- a/scripts/run_final.py
+++ b/scripts/run_final.py
@@ validate_frozen_choices @@
+    if not isinstance(choice, dict):
+        raise SystemExit("The frozen choice must be a JSON object.")
@@
+        if set(c) - {"model", "pipeline", "feature_set", "clf"}:
+            problems.append(f"horizon {h}: unknown frozen choice fields")
@@
         if "clf" in c:
             k = c["clf"]
+            if isinstance(k, dict) and set(k) - {"model", "pipeline"}:
+                problems.append(f"horizon {h}: unknown classifier fields")
```

### R32

Require all planned LOAO and comparator runs, intersect across every member of the table, and skip empty comparisons. If the plots are meant only as within-family contrasts, show separate families and their denominators.

```diff
--- a/scripts/make_tables.py
+++ b/scripts/make_tables.py
@@ loao @@
-    for ls in loao_specs:
-        # build a per-family comparison
-        fr = common([f for _, f in comps])
+    aligned = common([all_runs[s] for s in ordered_required_specs])
+    if not len(aligned[0]):
+        return pd.DataFrame()
+    for spec, f in zip(ordered_required_specs, aligned):
+        # score each asset on the shared LOAO cohort
```

### R33

```diff
--- a/reports/report.md
+++ b/reports/report.md
@@ predictors and validation @@
- a baseline frozen on the fold's fit rows
+ a baseline from earlier fit days for historical fit rows, frozen on all fit rows for scoring
@@ final test @@
- The final test (Jan-Jun train, July) is untouched until the end.
+ July forecasts and scores are reserved until the freeze, with the original aggregate exposure disclosed above.
--- a/scripts/make_tables.py
+++ b/scripts/make_tables.py
@@ classification plot @@
-    axes[1].set_title("Calibration (10 equal-count bins)", loc="left")
+    axes[1].set_title("Calibration (up to 10 quantile bins)", loc="left")
```

Apply the same wording to D19 and replace D8's inference with the stated completeness assumption. Report actual comparison cohorts and complete the findings and contributions when results are ready.

## Commands and revision

Reviewed **`624215a1d5788bf3e266060292b7b0317d8ac084`** on `main`, comparing with `246c759`. The pre-existing untracked figures/results directories were left alone. No prohibited production entry point was executed. The final helper probes used scratch markers and synthetic frames. No July forecasts or scores were computed.

```sh
cd /Volumes/TeyeSSD2/intraday_vol
cat docs/CODEX_REVIEW_PROMPT.md
cat docs/CODEX_THIRDREVIEW_PROMPT.md
git log --oneline 246c759..HEAD
git rev-parse HEAD
git status --short --branch
tail -65 docs/reviews/response_2026-12-02.md
git diff --stat 246c759 HEAD
git diff --check 246c759 HEAD
source scripts/env.sh && PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/codex-intraday-third-mpl .venv/bin/python -m pytest -q -p no:cacheprovider
source scripts/env.sh && PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR=/tmp/codex-intraday-third-mpl .venv/bin/python /Users/teye/Documents/Codex/2026-12-02/you-are-an-independent-reviewer-review/work/third/mutants.py
source scripts/env.sh && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. .venv/bin/python /Users/teye/Documents/Codex/2026-12-02/you-are-an-independent-reviewer-review/work/third/probes.py
source scripts/env.sh && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:. .venv/bin/python /Users/teye/Documents/Codex/2026-12-02/you-are-an-independent-reviewer-review/work/third/coverage.py
```

The baseline was run with bytecode and pytest cache writes disabled. The first attempt at `probes.py` stopped on a comparison of two unlike index types in the scratch assertion. After comparing ordered numeric values, the full probe passed. The mutation harness used the absolute repo interpreter, `-m pytest -q -p no:cacheprovider`, and these exact test arguments in order:

```text
tests/test_prep.py tests/test_pipelines.py tests/test_sweeps.py
tests/test_prep.py tests/test_pipelines.py tests/test_sweeps.py
tests/test_io.py tests/test_stage_and_version.py
tests/test_evaluation.py tests/test_make_tables.py tests/test_run_final.py
tests/test_run_final.py
tests/test_evaluation.py tests/test_make_tables.py tests/test_run_final.py
tests/test_features.py tests/test_pipelines.py tests/test_targets.py
tests/test_models.py tests/test_prep.py tests/test_pipelines.py
```

Read-only source inspection used `nl -ba`, `sed -n`, `rg -n` and `cat` on the cited paths, the modified test cases and the tracker and response files. F48 coverage probes used only pre-July values from raw exports, and checked the previously extracted PDF requirements on timing, validation, models and evaluation. `git diff --check` reported the two Markdown line breaks in the previous review as trailing whitespace.
