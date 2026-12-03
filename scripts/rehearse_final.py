"""Rehearse the final scoring path (scripts/run_final.score_horizon) on REAL development data: validation fold 4 (June). July is never loaded.

    python scripts/rehearse_final.py            # uses reports/final_choice.json if it exists, else the proposed choice (XGBoost, pooled + ids)

Run this before the one-time final test: it proves the path works on real data without spending the single look at July. It stops with an error if any
development row is dated on or after config.DEVELOPMENT_END or if the baseline and the model are scored on different rows.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pandas as pd
from intraday import config, dataset, validation
import run_final as rf

choice_file = ROOT / "reports" / "final_choice.json"
if choice_file.exists():
    full = json.loads(choice_file.read_text())
else:
    proposal = {"model": "xgb", "pipeline": "pooled_ids", "feature_set": "ALL", "clf": {"model": "xgb", "pipeline": "pooled_ids"}}
    full = {str(h): proposal for h in config.HORIZONS}
rf.validate_frozen_choices(full)                                  # the schema the real run will use
fold = validation.make_folds(config.DATA_YEAR)[3]                  # June, never July
assert fold.val_end <= pd.Timestamp(config.DEVELOPMENT_END, tz=config.TIMEZONE)
long = dataset.stack(dataset.attach_cross(dataset.load_own(stage="dev")))
assert long.index.max() < pd.Timestamp(config.DEVELOPMENT_END, tz=config.TIMEZONE), "development data must end before July"
print("dev data ends", long.index.max(), flush=True)

# INV8 on real data without touching July: use 2021-06-16 as a pseudo-cutoff. Appending the last two weeks of June to the loaded files must not change any earlier row,
# exactly the property run_final checks (final frames against development frames) when July is appended.
from intraday import guards, io
pseudo = "2021-06-16"
early = {a: dataset.build_own_from_grid(io.load_asset(a, end_before=pseudo)[0]) for a in config.ASSETS}
guards.assert_training_rows_unchanged(dataset.attach_cross(dataset.load_own(stage="dev")), dataset.attach_cross(early), pseudo)
print(f"INV8 check on development data: rows before {pseudo} are identical with and without the later two weeks of June", flush=True)
for h in config.HORIZONS:
    t = time.time()
    choice = full[str(h)]
    rows, slices, frames, infos = rf.score_horizon(long, fold, h, choice)
    reg = {r["model"]: r for r in rows if r["task"] == "reg"}; clf = {r["model"]: r for r in rows if r["task"] == "clf"}
    assert len({r["n"] for r in reg.values()}) == 1 and len({r["n"] for r in clf.values()}) == 1, "models scored on different rows"
    assert {k[0] for k in slices} == {"asset", "tod", "regime"}
    print(f"H={h} {time.time()-t:.0f}s  reg n={list(reg.values())[0]['n']} rmse base {reg['baseline']['rmse']:.3f} model {reg[f"{choice['model']} {choice['pipeline']}"]['rmse']:.3f} r2 {reg[f"{choice['model']} {choice['pipeline']}"]['r2_oos']:.3f} | "
          f"clf n={list(clf.values())[0]['n']} pr_auc base {clf['baseline']['pr_auc']:.3f} model {clf[f"{choice['clf']['model']} {choice['clf']['pipeline']}"]['pr_auc']:.3f} | slices {len(slices)} frames {len(frames)}", flush=True)
print("REHEARSAL OK")
