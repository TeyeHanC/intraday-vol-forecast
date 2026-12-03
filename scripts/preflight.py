"""Pre-flight before a large run (CONTRIBUTING.md, "Before any large run"). Exit status 0 = GO, non-zero = NO-GO.

    python scripts/preflight.py                 # identity report, smoke run, rehearsal of the final path (about 10 minutes)
    python scripts/preflight.py --skip-rehearsal

1. prints the run identity and how many of the planned runs are already current (a run is reused only if made by the current code, libraries and raw files);
2. smoke run on real development data: baseline and Ridge, horizon 15, fold 1 (its results are valid and reused by the full run);
3. rehearsal of the final scoring path on June development data (scripts/rehearse_final.py); July is never loaded.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from intraday import config, runs, version  # noqa: E402


def plan_status(root: Path = runs.RESULTS_DIR):
    """(planned, current, to_run) lists of RunSpecs for the full validation plan."""
    import run_experiments as rx

    planned = rx.make_specs(["e1", "e2", "e5", "e6", "loao"], list(config.HORIZONS), list(rx.FOLDS))
    current = [s for s in planned if runs.exists(s, root)]
    todo = [s for s in planned if s not in set(current)]
    return planned, current, todo


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-rehearsal", action="store_true")
    a = ap.parse_args(argv)
    planned, current, todo = plan_status()
    print(f"run identity {version.run_version()} (data {version.data_version()}); planned {len(planned)} runs, current {len(current)}, to run {len(todo)}")
    if not todo:
        print("every planned run is current: no large run is needed")
    py = sys.executable
    steps = [[py, "-W", "ignore", str(ROOT / "scripts" / "run_experiments.py"), "--exp", "e1", "--horizons", "15", "--folds", "fold1", "--models", "baseline", "ridge"]]
    if not a.skip_rehearsal:
        steps.append([py, "-W", "ignore", str(ROOT / "scripts" / "rehearse_final.py")])
    for cmd in steps:
        print("running:", " ".join(Path(c).name if c.endswith(".py") else c for c in cmd), flush=True)
        if subprocess.run(cmd, cwd=ROOT).returncode != 0:
            print("NO-GO: a pre-flight step failed")
            return 1
    print("GO")
    return 0


if __name__ == "__main__":
    sys.exit(main())
