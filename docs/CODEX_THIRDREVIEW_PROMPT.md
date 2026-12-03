# Prompt for the third review (paste into Codex)

You reviewed this repository twice (`docs/reviews/codex_review_2026-12-02.md` at `7d2eacb`, `docs/reviews/codex_rereview_2026-12-02.md` at `246c759`).
Our written responses are in `docs/reviews/response_2026-12-02.md` (the second response is the section at the end). All findings were handled in rows F36-F49
of `docs/FEATURE_MATRIX.md`. Review the commits after `246c759` (`git log --oneline 246c759..HEAD`). Same constraints as before (`docs/CODEX_REVIEW_PROMPT.md`):
read-only, never run `scripts/run_final.py`, do not touch `reports/results/` or `data/processed/`, do not run `run_experiments.py`, `run_sweeps.py`, `make_tables.py`
or `build_dataset.py` (a long job is running), source `scripts/env.sh` before tests, no network. One allowed output: `docs/reviews/codex_third_review_2026-12-03.md`.

For each of R15-R25 say: fixed (evidence), partly fixed (what remains), not fixed, or disagree with our response (why). Then re-check R1-R14 only where our fixes touch them.
Look for NEW problems introduced by the second round. Specifically:

1. `prep.FoldPrep._historical_tod`, `transform(frame, fit_rows=...)` and `pipelines._fit_predict`: is a training row's time-of-day predictor really free of later bars, for
   the outer fit and inside the inner tuning split? Is the normalizer fit on the form the model trains on? Anything wrong with the warm-up (NaN) handling, bucket boundaries, or day keys across time zones / DST?
2. `io.read_blocks(end_before=)`: can any row at or after the cutoff still affect a counter, a duplicate decision, the grid or a diagnostic? Chronological sort before flooring: is "latest bar of the minute wins" what the data need?
3. `evaluation.common_predictions` and its use in `make_tables.py` and `run_final.score_horizon`: can two models still be scored on different rows, or different references, anywhere? Tie handling in `recall_at_flag_rate`.
4. `version.py`, `runs.py` (atomic writes, payload check), `make_tables.reset_outputs`, sweep stamp: can stale or damaged results still be loaded or shown as current? Is anything that determines a run still missing from the hash?
5. `scripts/run_final.py`: `validate_frozen_choices`, window-specific data sets, marker archiving, `STARTED.json` before July is read. Can an invalid or incomplete choice still spend the one-look marker? Can July be read twice unnoticed?
6. `features.price_vol` session mask and `targets.past_return_count` (`nret_H`): correct for a late first trade, the last day of a file, and carry-forward?
7. `scripts/run_sweeps.prepare`: does it match the pooled_ids pipeline exactly?
8. Mutation-test the new tests (examples: let training rows use the frozen baseline again; apply the cutoff after the counters; filter nonfinite rows per model instead of jointly; skip the choice validation; drop the `nret`
   reference check; ignore `in_session` in features). Report which mutants survive.
9. Anything in the docs, `README.md` or `reports/report.md` that still claims something the code does not do.

Report format as before: three-line verdict, findings table (R26, R27, ... with severity, F-id, file:line, evidence, why it matters, suggested diff), a status line per finding R15-R25,
what you checked and found fine, mutation results, questions for the team, commands run and the commit reviewed.
