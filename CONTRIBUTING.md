# How we work (everyone, including Claude)

All work is driven by the capability matrix, section A of [docs/FEATURE_MATRIX.md](docs/FEATURE_MATRIX.md).
**No work starts without a row (an F-id) in that matrix.** This keeps pushes and PRs small, avoids two people
doing the same thing, and lets us summarize who did what at the end.

## Steps

1. **Pick a row** with status `OPEN`. Put your name in `Owner` and set `Status` to `WIP`.
   Claim it first (a one-line commit or PR, or tell the team) so nobody duplicates it.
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
   - add a line to the update log in [docs/GOALS.md](docs/GOALS.md) if a goal or date changed.
6. **Review**: someone else reads it before merging into `main`. Use squash merge with the title `[F11] ...` so the id stays in history.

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

This repo currently has no remote. Create the shared remote (for example on GitHub) as a team decision,
then `git remote add origin <url>` and push `main`. Do not commit raw data (`data/raw/` is git-ignored);
each person unzips `intraday.zip` into `data/raw/`.
