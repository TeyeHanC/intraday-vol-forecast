# Prompt: locate, record, fix, verify, rerun (paste into Codex)

You are the engineer for the next round of a student machine-learning project (forecasting intraday volatility of 17 stocks; spec: `/Users/teye/Documents/Columbia/ML/proj/project/Intraday Trading/intraday_project.pdf`).
Unlike earlier rounds you may edit and commit. Work in the order below. Do not skip a phase and do not start a large run before the pre-flight (phase 4) passes.

Repo: `/Volumes/TeyeSSD2/intraday_vol` (branch `main`). Read first: `README.md`, `CONTRIBUTING.md`, `docs/HOLDOUT_STORY.md`, `docs/GOALS.md`, `docs/FEATURE_MATRIX.md`, `docs/QUESTIONS.md`, `docs/reviews/response_2026-12-02.md`.

## Phase 0: use the audit

If  exists (see ), read it first: its missing invariants, unproven data assumptions and uncovered requirements are inputs to phase 1. Do not read data dated on or after 2021-07-01 for anything but structure, in any phase.

## The problem you must locate (phase 1)

The test set is **July 2021 (and nothing after the end of July)**; training, tuning and every modelling decision may use data **before 2021-07-01 only**. The project's first loader had no boundary between development and final data:
it read every date of every file (including July and, for six assets, early August) and the early profiles, which fed two design decisions (D3, D8), were computed over all of them. We have since added a development stage (`config.DEVELOPMENT_END`,
`io.load_asset(end_before=)`, `dataset.load_own(stage=)`), a parser cutoff, and checks, and we claim in `docs/HOLDOUT_STORY.md` and `reports/report.md` that nothing used before the final test can see July.
**Do not trust that claim. Find every way in which data dated on or after 2021-07-01, or a number computed from it, can still reach anything used before the final test, and every sentence in the repo that says otherwise.** Also record any other defect you find that makes a validation number untrustworthy.

Audit at least: every entry point (`scripts/*.py`, `src/intraday/*.py`, the tests, notebooks if any); every cache and saved artifact (`data/processed/*` folders and their names, `reports/results/*.json`, the version hashes in `src/intraday/version.py`, files left over from before the stage boundary);
the raw-file scan in `io.read_blocks`; the way `make_tables.py` and `run_final.py` pick data; every number or claim in `docs/` and `reports/report.md` that was derived from all-dates data; and verify each fact stated in `docs/HOLDOUT_STORY.md` (for example the 0.001 comparison, using `git show 017b50b:docs/DATASET_PROFILE.md`).
Prove each finding with a small probe you actually ran (output included), not by reading alone.

## Phases

**Phase 1, locate (read-only).** Write `docs/reviews/codex_locate_<date>.md`: one row per finding (ID L1, L2, ...; severity blocker/major/minor; file:line; what the probe showed; why it matters; proposed fix and the test that will prove it). Also list what you checked and found fine.
If a finding changes how the final test itself is defined (the holdout protocol), STOP after writing the file and report instead of changing anything.

**Phase 2, update the feature matrix (before any code change).** For each finding add a row to section A of `docs/FEATURE_MATRIX.md` (next free F-id, spec section, module/function, tests, which finding it serves, Owner `Codex`, Status `WIP`), add its Chinese text to `docs/zh/capabilities.json`,
run `.venv/bin/python scripts/sync_zh_matrix.py`, and commit with `[F58...] docs: register ...` (see `CONTRIBUTING.md` for the commit format). Rows of existing capabilities that your finding affects go back to `WIP (review fixes)`.

**Phase 3, modify.** One row at a time: write a test that FAILS on the current code (it must reproduce the finding), fix the code minimally, show the test passes, mutation-test it (re-introduce the defect in a scratch copy outside the repo and confirm a test fails), run the full suite, set the row to `DONE (needs review)` and `Done in` to `commit tagged [F##]`,
run `sync_zh_matrix.py`, commit `[F##] ...`. Do not weaken or delete an existing test. Keep every claim in the docs true: if a fix changes behaviour, update the sentence that describes it. Do not push.

**Phase 4, pre-flight (mandatory before any large run).** Write `docs/reviews/preflight_<date>.md` with the result of each step and a GO / NO-GO line:
1. `git status --short` shows no tracked changes you did not commit; `source scripts/env.sh && .venv/bin/python -m pytest -q` passes (report the count).
2. Identity: `.venv/bin/python -c "import sys; sys.path.insert(0,'src'); from intraday import version; print(version.run_version(), version.data_version(), version.sweep_version())"`; compare with the `version` stored in `reports/results/*.json` and say how many of the 222 saved runs are still current and how many would be recomputed. **If no file that enters the hash changed, no rerun is needed; say so and stop after phase 6.**
3. Smoke run on real development data: `.venv/bin/python -W ignore scripts/run_experiments.py --exp e1 --horizons 15 --folds fold1 --models baseline ridge` finishes without error and its rows are all dated before 2021-07-01.
4. Rehearsal of the final path on development data: `.venv/bin/python -W ignore scripts/rehearse_final.py` prints `REHEARSAL OK` (takes about 8 minutes).
5. A probe that proves, for the data set the runs will use, that `long.index.max()` is before 2021-07-01 and that the files in `data/processed/` the run will read carry the current data version in their folder name.
If any step fails: NO-GO, stop, report.

**Phase 5, rerun (only after GO and only if the run identity changed).** `source scripts/env.sh`; run in the foreground in one terminal, never with `nohup` (macOS strips the environment variable XGBoost needs):
`.venv/bin/python -W ignore scripts/run_experiments.py > reports/results/run_log.txt 2>&1` (resumable; expect 2 to 3 hours for 222 runs; do not run two copies), then `scripts/run_sweeps.py` if the sweep version changed, then `scripts/make_tables.py`.
Open every figure in `chart/` and check it by eye (legends not covering data, base points present, sensible axes). Compare the new `reports/results/summary.md` with the one in git (`git diff --stat`, then the numbers) and update the numbers in `reports/report.md` section 7 that changed; do not rewrite a conclusion unless the numbers support the new one, and say which conclusions moved.
Commit tables, run metadata, figures and report with `[F30][F32]`. The large prediction files stay git-ignored.

**Phase 6, report to the user** (in Chinese, in plain words): a table of findings with their F-ids and commits; tests before and after; whether a rerun was needed and why; which numbers or conclusions changed; anything left open; and the line **"the final July test was NOT run"**.

## Hard rules

- **Never run `scripts/run_final.py`** and never create or edit `reports/final_choice.json` (the final test is a separate step with its own prompt, `docs/CODEX_FINAL_RUN_PROMPT.md`). Never load data dated on or after 2021-07-01 in any probe: use `end_before="2021-07-01"` or `stage="dev"`.
- Do not push, force anything, or rewrite history. Do not delete files in `reports/results/` by hand (the version stamp decides what is current). Do not edit anything under `docs/reviews/codex_*` that an earlier review wrote.
- Keep the workflow: every code change has a matrix row first (F-id), commits carry `[F##]`, tests come first, the Chinese matrix is regenerated, not hand-edited.
- No network. If something does not match this prompt, stop and say so instead of improvising.
