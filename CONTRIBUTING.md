# How we work (everyone, including Claude)

All work is driven by the capability matrix, section A of [docs/FEATURE_MATRIX.md](docs/FEATURE_MATRIX.md).
**No work starts without a row (an F-id) in that matrix.** This keeps pushes and PRs small, avoids two people
doing the same thing, and lets us summarize who did what at the end.

## Steps

1. **Pick a row** with status `OPEN`. Tell the team in chat, then push a one-line commit straight to `main`
   that sets `Owner` and `Status = WIP`. Claiming does not need a PR.
2. **No row for what you want to do?** Add one first (next free F-id, with module, tests and the research
   question it serves) in its own small PR, then start.
3. **Branch** named after the row: `f11-price-vol-features`. Several ids are fine: `f11-f12-features`.
4. **Commit** with the id in the message and one topic per commit:
   `[F11] feat: price and volatility predictors`. Types: `feat`, `fix`, `test`, `docs`, `chore`.
   Enable the template once: `git config commit.template .gitmessage`.
5. **Open a PR** using the PR template. The same PR must:
   - set the row to `DONE` and fill `Done in` with the PR number (or the commit);
   - include the tests listed in the row, with a leakage test for anything that builds features;
   - update [docs/QUESTIONS.md](docs/QUESTIONS.md) if it settles or raises a decision (D*), data check (X*) or question (I*);
   - add a line to the update log in [docs/GOALS.md](docs/GOALS.md) if a goal or date changed;
   - if you edited the English matrix, run `.venv/bin/python scripts/sync_zh_matrix.py` to refresh the Chinese
     version (a test fails if the two are out of sync). A new row also needs its Chinese text in `docs/zh/capabilities.json`.
6. **Review**: code that affects results needs a second person before merging: F11-F17 (features, leakage),
   F19-F21 (models), F26-F28 (metrics, slicing), F31 (final run). Docs, config text and small fixes can be
   merged by the author. Use squash merge with the title `[F11] ...` so the id stays in history.

Exempt from the matrix: typo and wording fixes in docs (commit straight to `main` as `docs: ...`) and
throwaway exploration in notebooks. Anything we report must be moved into `src/` or `scripts/` under an F-id.

Chinese version of these steps: [CONTRIBUTING.zh.md](CONTRIBUTING.zh.md).

## Before any large run

A run that takes more than about ten minutes, or that cannot be repeated (the final July test), is started only after a pre-flight by an independent runner (Codex):
tests pass, a smoke run on one fold and one horizon works, `scripts/rehearse_final.py` works on development data, and the run identity says which saved runs would be reused or
become stale. The prompt is `docs/CODEX_FIX_AND_RERUN_PROMPT.md` (phase 4 is the pre-flight). Fixing a problem follows the order **locate, update the feature matrix, modify, rerun**.

## Rules from the project description (non-negotiable)

- No random row-level splits. Time-ordered folds with a gap of at least H only.
- A feature at time `t` uses data at or before `t` only.
- Scaling, selection and tuning are fit on the training part of each fold only.
- The final July test set is not touched until every modelling choice is frozen (F31).
- Logic lives in `src/intraday/`; notebooks are for looking, not for results we report.

## Summarizing the work

```bash
.venv/bin/python scripts/matrix_status.py            # counts by status and owner, commits per F-id
.venv/bin/python scripts/matrix_status.py --write    # writes docs/PROGRESS.md
```

The script reads the capability matrix and the `[F##]` tags in `git log`. Commits made before this
workflow existed are listed in the `Done in` column by hand.

## Remote and sharing

The shared remote is the private GitHub repository `TeyeHanC/intraday-vol-forecast` (owner: TeyeHanC; add teammates as collaborators).

```bash
git clone https://github.com/TeyeHanC/intraday-vol-forecast.git
cd intraday-vol-forecast
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
git config commit.template .gitmessage
```

Do not commit raw data (`data/raw/` is git-ignored); each person unzips `intraday.zip` into `data/raw/`.
Branch per F-id, open a PR into `main`, squash merge with the title `[F11] ...`.
