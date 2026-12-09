"""Refresh paper-only figures from saved results; never fit or score models."""
from pathlib import Path
import shutil
import pandas as pd
from plot_paper_comparison import plot_comparison

ROOT = Path(__file__).resolve().parents[1]


def main():
    tables = ROOT / 'reports/results/tables'
    dest = ROOT / 'reports/overleaf/figures'
    plot_comparison(pd.read_csv(tables / 'e1_summary.csv'), pd.read_csv(tables / 'e1_by_fold.csv'), dest)
    # S11 is archived repeat evidence, not a rerun against newly generated tables.
    shutil.copy2(ROOT / 'chart/fig11_model_gap.png', dest / 's11.png')
    print('Refreshed Figure 2 from saved tables; copied archived S11.')


if __name__ == '__main__':
    main()
