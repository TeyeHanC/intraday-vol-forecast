## Matrix row(s)

F__ (docs/FEATURE_MATRIX.md, section A). If there was no row, link the PR that added it.

## What changed

<!-- a few lines -->

## Checklist

- [ ] Row set to `DONE`, `Owner` filled, `Done in` filled with this PR number
- [ ] Tests listed in the row are included and pass (`.venv/bin/python -m pytest`)
- [ ] Features only use data at or before `t` (leakage test added or unchanged)
- [ ] Anything fit (scaling, selection, tuning, thresholds) uses the training part of the fold only
- [ ] `docs/QUESTIONS.md` updated if a decision (D*), data check (X*) or question (I*) changed
- [ ] If the English matrix changed: ran `scripts/sync_zh_matrix.py` (中文版已同步)
- [ ] `docs/GOALS.md` update log has a line if a goal or date changed
- [ ] The final July test set was not used
