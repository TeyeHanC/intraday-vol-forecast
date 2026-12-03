# Prompt: read the whole spec and the whole data set, then check the feature matrix against them (paste into Codex)

You are an independent reader. Your job is to read the project specification (the PDF) completely and to examine all 17 raw data files completely, and then to say whether the project's feature matrix and rules (`docs/FEATURE_MATRIX.md`, including the invariants table A0) cover everything the spec requires
and everything the data forces. You are read-only. You produce one report. The matrix will be frozen from it before anything else is built or rerun.

Why this exists: the first code of this project (the loader, the folds and the data profile) was written before the feature matrix existed, and even the matrix listed functions to build but not the rules every function must obey. A requirement that the final test set may not be looked at was attached to one script, so the loaders and the profiling scripts
read July. We do not want a second surprise of this kind. Read everything first.

Repo: `/Volumes/TeyeSSD2/intraday_vol` (branch `main`). Spec: `/Users/teye/Documents/Columbia/ML/proj/project/Intraday Trading/intraday_project.pdf` (5 pages). Raw data: `data/raw/*.csv` (17 files). Read as context: `README.md`, `CONTRIBUTING.md`, `docs/FEATURE_MATRIX.md`, `docs/QUESTIONS.md`, `docs/GOALS.md`, `docs/DATA_PROFILE.md`, `docs/DATASET_PROFILE.md`, `docs/HOLDOUT_STORY.md`.

## The one rule about the data that you must not break

The test set is **July 2021**. The raw files contain July and, for six assets (ABR, ASML, COIN, NFLX, TGP, UBS), early August. Decisions of this project may use data **before 2021-07-01 only**; the first profiles read all dates and that is the very problem you are helping to prevent from happening again. Therefore:

- For every statistic, count, distribution, price, volume, spread, return, volatility, share of zero targets, missing-minute count or anomaly list that could influence a recommendation, use only rows before 2021-07-01. Get them through `io.load_asset(asset, end_before="2021-07-01")` or `dataset.load_own(stage="dev")`, or through your own parser that drops rows at or after the cutoff before computing anything.
- For rows on or after 2021-07-01 you may check **structure only**: that the file parses, the three blocks are present, timestamps are well formed and ordered, the column layout does not change, and where the file ends. You must NOT compute or quote any value, count of anomalies, or statistic of those rows, and nothing you recommend may rest on them.
- If you are unsure whether a check is structure or content, treat it as content and do not do it. Say in the report what you deliberately did not look at.

## Part 1: the spec, read completely

1. Extract all pages (`pdftotext -layout`) and also render each page to an image (`pdftoppm -r 110 -png ...` into a scratch directory outside the repo) and look at them, because formulas and the validation table can be garbled in the text.
2. Produce a numbered list REQ-1, REQ-2, ... of **every** requirement, definition, constraint, deliverable, evaluation metric and "research this / report this" instruction in the PDF, in order, each with: page and section, a short quote (at most 15 words), the type (definition, data preparation, predictor, model, pipeline, validation, metric, deliverable, "research and report"), and where it is implemented now (the matrix row F-id and the code, or `MISSING`, or `PARTLY` with what is missing).
3. List every place where the text is ambiguous or inconsistent (for example the title page says IEOR 4500 while the syllabus says IEOR E4525; what "highest decile of its historical distribution" means; how the 4 pooled/normalized pipelines are defined) and say which reading the repo adopted and whether the adoption is recorded in `docs/QUESTIONS.md`.

## Part 2: the data, read completely

For each of the 17 files, from the file itself (not from our documents):
- the physical layout: header rows, the three side-by-side blocks (trade, bid, ask), their column positions and names, units, and how the three blocks differ in length and time range;
- the timestamp formats (there are at least two), the time zone evidence, whether timestamps are the start or the end of a bar, and where quotes are stamped with seconds;
- before 2021-07-01: first and last day, number of trading days against the real NYSE calendar for 2021 (holidays such as 2021-02-15, 2021-04-02 and 2021-05-31 must not appear; every normal weekday should), duplicate and off-minute timestamps, missing regular-hours minutes, zero-volume bars, bid above ask, non-positive or absurd prices, extended-hours rows, rows outside 09:30 to 16:00, early closes, and any day that is cut short or has a gap;
- the structure of everything after the cutoff: that it parses, where each file ends, and nothing else.
Then **recompute independently** (with your own parser, not by calling `src/intraday/io.py`) the numbers in `docs/DATA_PROFILE.md` for at least five assets including TGP, USX, COIN and NIO, and say where you disagree with the repo's numbers or with the facts in `docs/QUESTIONS.md` section D (X1 to X11).

## Part 3: compare the repo with Parts 1 and 2

Produce these lists, each item with evidence:
a. Spec requirements that have no matrix row, or whose row is marked DONE but is not fully done.
b. Matrix rows that serve no spec requirement (and so may be dropped or marked optional).
c. **Missing invariants**: cross-cutting rules that the spec or the data impose on every function (like INV1 to INV7 in the matrix section A0), each with a proposed ID, the wording, which rows it applies to, and the test that would enforce it. Think about holdout boundaries, timing of predictors, what is fitted on which rows, row identity across models, calendar and time-zone handling, handling of cut files and interruptions, units and scales of targets and metrics, and reproducibility.
d. Data facts the repo relies on without proof (for example that a missing bar means no trade, that second-stamped quotes belong to their minute, that timestamps are US Eastern) and, for each, how it could be wrong and what check would show it.
e. Statements in `docs/` or `reports/report.md` that the data or the spec contradict.

## Output

Write `docs/reviews/codex_spec_data_audit_<date>.md` containing: a three-line verdict (is the matrix complete enough to freeze, yes or no and why); Part 1 table; Part 2 findings per asset (a compact table) and the disagreements; Part 3 lists a to e; "what I deliberately did not look at"; the exact commands you ran and the commit you read.
That file is the only thing you may create in the repo.

## Constraints

Read-only: do not edit, move or delete any file except creating that one report. Do not run `run_experiments.py`, `run_sweeps.py`, `make_tables.py`, `build_dataset.py`, `run_final.py` or `rehearse_final.py`. Do not create or edit `reports/final_choice.json`. Scratch scripts go outside the repo.
Run tests only with `source scripts/env.sh && .venv/bin/python -m pytest -q` if you need them. No `nohup`. No network. If something in this prompt does not match what you find, say so and continue; do not improvise around the data rule.
