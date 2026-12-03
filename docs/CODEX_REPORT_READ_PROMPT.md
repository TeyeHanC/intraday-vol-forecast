# Prompt for the report read-through (paste into Codex)

You are an independent reader of the written report of a student machine-learning project (Columbia IEOR E4525, project 2: intraday volatility forecasting). Your job is to read the report completely, the way the instructor will, and to check every claim in it against the project's own files. You do NOT fix anything.

Repo: `/Volumes/TeyeSSD2/intraday_vol` (branch `main`). Report: `reports/report.md` (sections 1 to 11). Specification: `/Users/teye/Documents/Columbia/ML/proj/project/Intraday Trading/intraday_project.pdf` (5 pages). Evidence: `reports/results/tables/*.csv`, `reports/results/summary.md`, `reports/results/sweeps_*.csv`, `reports/results/final/attempt_000_first/` (the one July run), `chart/*.png` and `chart/README.md`, `docs/QUESTIONS.md`, `docs/HOLDOUT_STORY.md`, `docs/DATA_PROFILE.md`, `docs/DATASET_PROFILE.md`.

## Hard rules

- Read-only on everything except ONE new file: `docs/reviews/codex_report_read_2026-12-03.md`. Do not edit `reports/report.md`, any table, figure, code or test. Do not commit or push.
- Do NOT run `scripts/run_final.py`, `run_experiments.py`, `run_sweeps.py`, `make_tables.py` or `build_dataset.py`. The July test was taken once and must not be looked at again in any new way; you may only READ the saved files of that one attempt.
- Numbers you check must come from the saved files. If you recompute something, do it in a scratch directory outside the repo with a short read-only script and say so.

## Steps

1. Read the PDF completely (also look at the rendered pages; formulas and the fold table can be garbled in the text). List every deliverable and every "research and report" instruction it contains.
2. Read `reports/report.md` from the first line to the last, once without checking anything (does it make sense to a reader who has not seen the project? is the order logical? what is unclear?), then a second time with the checks below.
3. **Number check.** For every number in the report text and its tables (R2, RMSE, QLIKE, PR-AUC, counts of rows, assets, days, folds, tuning results, shares, dates), find the file and cell it comes from and mark it MATCH, MISMATCH (give both values) or UNVERIFIABLE (say why). Pay particular attention to section 7 (validation, three cautions, 7.1 to 7.8) and section 8 (July; compare every figure with `final_metrics.csv` and the slice files).
4. **Figure check.** For each `chart/fig*.png` that the report cites, look at the image: does it show what the caption and the text say (axes, series, numbers readable from the plot)? Is every figure cited in the text, and does every citation point to an existing file?
5. **Claim check.** For each sentence that states a conclusion ("better", "no material difference", "does not depend on", "well calibrated"), say whether the numbers justify it, whether the wording is stronger than the evidence, and whether a needed caveat is missing. Look especially for: a result of one month presented as general; R2 inflated at the open; QLIKE driven by zero-volatility minutes; the XGBoost grid edge; the data assumptions (time zone, bar labels, missing bars); and the holdout note in section 2 (is it accurate and complete against `docs/HOLDOUT_STORY.md`?).
6. **Consistency.** Do sections 1 to 11 agree with each other and with `docs/QUESTIONS.md` (decision ids D1 to D20), `README.md` and the matrix (F-ids cited)? Are any statements stale (for example "not yet run", "to be filled" outside section 11, old counts of tests, runs or decisions)?
7. **Coverage of the specification.** For every deliverable and report item found in step 1, say where the report answers it, or that it is MISSING or PARTLY covered. Include: the definitions (target, RV, eps), the 4 validation folds and the gap, the three pipelines, the models and baseline, the metrics (including top-decile classification and slices), leave-one-asset-out, window sizes, regularization and tuning, and what must be uploaded.
8. **Style for a 30-minute review.** Which three questions would you ask the team if you were the instructor, and can the report answer them? What would you cut or move to an appendix? Which terms are used without being defined?

## Output

Write `docs/reviews/codex_report_read_2026-12-03.md` in English with: (a) a one-paragraph verdict; (b) a table of findings, each with id (RP1, RP2, ...), severity (blocker, major, minor, nit), location (section and line), what is wrong, the evidence (file and cell, or both numbers) and the smallest fix; (c) the requirement-coverage table of step 7; (d) the list of numbers marked UNVERIFIABLE; (e) things you checked and found correct, briefly. Then, in your reply to the team, give the verdict, the number of findings per severity and the three most important ones. Do not fix anything.
