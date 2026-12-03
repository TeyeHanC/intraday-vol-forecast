# Prompt for running the final July test (paste into Codex)

You are the independent runner of the ONE-TIME final test of a student machine-learning project. You run it, you report what happened, and you change nothing.
The test trains on January to June 2021 and scores July 2021. The project rules allow exactly one look at July, after every modelling choice is frozen.
That is why you must follow these instructions literally and stop at the first thing that does not match them.

Repo: `/Volumes/TeyeSSD2/intraday_vol` (branch `main`). Background: `README.md` (section "Reproduce the results"), `docs/HOLDOUT_STORY.md`, `scripts/run_final.py` (read its docstring first).

## Hard rules

- Do NOT edit, delete or move any tracked file. Do NOT commit or push. Do NOT change `reports/final_choice.json`.
- Do NOT pass `--allow-rerun`. Do NOT run the final script a second time for any reason (an error, a timeout, a result you dislike, a doubt). A second look needs a decision by the team.
- Do NOT tune, retrain or adjust anything after seeing the July result. Report it as it is.
- Do NOT run `run_experiments.py`, `run_sweeps.py`, `make_tables.py` or `build_dataset.py`.
- Run commands in the foreground in one terminal (do not use `nohup`; on macOS it strips the environment variable that XGBoost needs). No network.

## Steps

1. **Pre-flight (read-only).**
   - `cd /Volumes/TeyeSSD2/intraday_vol && git status --short --branch` and `git rev-parse HEAD`. The tracked tree must be clean and `main` must equal `origin/main` (`git rev-list --left-right --count origin/main...main` prints `0 0`). Untracked `reports/results/` and `data/` files are expected.
   - `git log -1 --format='%h %s' -- reports/final_choice.json` must show a commit (the frozen choice is committed). `cat reports/final_choice.json` must be exactly the JSON the team froze (the team will paste it below; compare, do not edit).
   - `ls reports/results/final/attempts` must NOT exist or must be empty. If any attempt file exists, STOP and report.
   - `source scripts/env.sh && .venv/bin/python -m pytest -q` must pass (about 170 tests).
   - `source scripts/env.sh && .venv/bin/python -W ignore scripts/rehearse_final.py` must print `REHEARSAL OK` (about 8 minutes, development data only, July is never loaded). This is the pre-flight for the one-time run; if it fails, STOP and report.
2. **Run exactly once.**
   `source scripts/env.sh && .venv/bin/python -W ignore scripts/run_final.py --confirm-frozen 2>&1 | tee /tmp/final_run_output.txt`
   It validates the choice, creates an exclusive attempt file under `reports/results/final/attempts/`, loads data up to the end of July, fits on January to June for the three horizons (regression and, if frozen, classification), scores July, and writes `reports/results/final/<attempt id>/`. Expect roughly 15 to 40 minutes and about 2 GB of memory. Do not interrupt it and do not start another process.
3. **If it fails or is interrupted:** STOP. Do not rerun. Report the exact error, `ls -la reports/results/final reports/results/final/attempts`, the attempt file's content, and whether a `COMPLETE.json` exists. The attempt file stays on record and the guard will refuse an ordinary rerun; that is intended.
4. **If it succeeds:** check that `reports/results/final/<id>/COMPLETE.json` exists, then report (read-only):
   - the attempt id, `git rev-parse HEAD`, the wall-clock time;
   - `final_metrics.csv` in full (regression: n, mae, rmse, r2_oos, qlike, spearman for the baseline and the frozen model at each horizon; classification: pr_auc, recall_at_flag, ece, brier);
   - the head of each `final_slices_*.csv`;
   - integrity checks: for every horizon the baseline and the model row have the same `n`; July rows only (`min`/`max` of the index of one saved `final_*.parquet` is inside 2021-07-01 to 2021-07-31); the file `final_fits_*.json` lists the chosen settings.
   - anything that looks wrong (a metric that is NaN, an asset missing, a count far below the validation folds), WITHOUT trying to fix it.
5. Stop. Leave all outputs in place. The team will commit them.

## Frozen choice (the exact content of `reports/final_choice.json`, committed before this run; the run script reads the file itself)

```json
{
  "5": {
    "model": "xgb",
    "pipeline": "pooled_ids",
    "feature_set": "ALL",
    "clf": {
      "model": "xgb",
      "pipeline": "pooled_ids"
    }
  },
  "15": {
    "model": "xgb",
    "pipeline": "pooled_ids",
    "feature_set": "ALL",
    "clf": {
      "model": "xgb",
      "pipeline": "pooled_ids"
    }
  },
  "30": {
    "model": "xgb",
    "pipeline": "pooled_ids",
    "feature_set": "ALL",
    "clf": {
      "model": "xgb",
      "pipeline": "pooled_ids"
    }
  }
}
```
