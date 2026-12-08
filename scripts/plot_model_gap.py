"""Figure S11: how far XGBoost is ahead of the best linear model, next to how much XGBoost itself moves between two runs.

    python scripts/plot_model_gap.py      # writes chart/fig11_model_gap.png

R2 differences between models are a few thousandths, so bars of R2 (Figure 2, Figure S1) look the same height, and a log axis
would not separate them either. This figure plots the differences themselves. It reads committed files only:

    reports/results/tables/e1_by_fold.csv, e1_summary.csv     the saved validation runs (four folds, common rows)
    docs/reviews/verification_2026-12-07_repeats.csv          the same XGBoost configuration refit on a second machine and with another seed
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "reports" / "results" / "tables"
REPEATS = ROOT / "docs" / "reviews" / "verification_2026-12-07_repeats.csv"
OUT = ROOT / "chart" / "fig11_model_gap.png"

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"      # the palette of make_tables.py
XGB = "#1baf7a"
MONTH = {"fold1": "Mar", "fold2": "Apr", "fold3": "May", "fold4": "Jun"}
NAME = {"ridge": "Ridge", "lasso": "Lasso", "per_asset": "per asset", "pooled": "pooled", "pooled_ids": "pooled + ids"}


def main() -> None:
    summary = pd.read_csv(TABLES / "e1_summary.csv")
    by_fold = pd.read_csv(TABLES / "e1_by_fold.csv")
    repeats = pd.read_csv(REPEATS)
    horizons = (5, 15, 30)

    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.edgecolor": GRID,
        "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.7, "legend.frameon": False, "legend.fontsize": 8,
    })
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.axhline(0.0, color=INK2, linewidth=1.0, linestyle=(0, (4, 3)))
    labels = []
    for i, h in enumerate(horizons):
        lin = summary[(summary.H == h) & summary.model.isin(["ridge", "lasso"])].sort_values("r2_oos", ascending=False).iloc[0]
        xgb = summary[(summary.H == h) & (summary.model == "xgb") & (summary.pipeline == "pooled_ids")].iloc[0]
        labels.append(f"H = {h} min\nvs {NAME[lin.model]}, {NAME[lin.pipeline]}")
        # one validation month: XGBoost minus the same linear configuration in that fold (saved runs)
        f_x = by_fold[(by_fold.H == h) & (by_fold.model == "xgb") & (by_fold.pipeline == "pooled_ids")].set_index("fold").r2_oos
        f_l = by_fold[(by_fold.H == h) & (by_fold.model == lin.model) & (by_fold.pipeline == lin.pipeline)].set_index("fold").r2_oos
        gaps = (f_x - f_l).sort_index()
        for k, (fold, g) in enumerate(gaps.items()):
            x = i - 0.38 + 0.09 * k
            ax.scatter(x, g, s=22, color=INK2, alpha=0.55, zorder=3, label="one validation month (saved runs)" if (i, k) == (0, 0) else None)
            ax.annotate(MONTH[fold], (x, g), xytext=(0, -10 if g < 0 else 5), textcoords="offset points", ha="center", fontsize=6.5, color=INK2)
        # all four folds: the saved run and the repeats of the same XGBoost configuration
        ax.scatter(i + 0.02, xgb.r2_oos - lin.r2_oos, marker="D", s=46, color=XGB, zorder=4, label="four folds, saved run" if i == 0 else None)
        ax.annotate(f"{xgb.r2_oos - lin.r2_oos:+.3f}", (i + 0.02, xgb.r2_oos - lin.r2_oos), xytext=(0, -13), textcoords="offset points", ha="center", va="center", fontsize=7.5, color=INK)
        rep = repeats[(repeats.model == "xgb") & (repeats.H == h) & (repeats.fold == "all")]
        for j, (run, marker) in enumerate((("second machine, seed 0", "D"), ("second machine, seed 1", "^"))):
            r = rep[rep.run == run]
            if len(r):
                ax.scatter(i + 0.14 + 0.1 * j, float(r.r2_repeat.iloc[0]) - lin.r2_oos, marker=marker, s=46, facecolor=SURFACE, edgecolor=XGB, linewidth=1.6, zorder=4,
                           label=("four folds, refit on a second machine" if j == 0 else "four folds, refit with another seed") if (i == 0 or (j == 1 and h == 15)) else None)
    ax.set_xticks(range(len(horizons)), labels)
    ax.set_xlim(-0.5, len(horizons) - 0.5)
    ax.set_ylabel("$R^2$ of XGBoost minus $R^2$\nof the best linear model")
    ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.005))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: (f"{v:+.3f}".replace("-", "\u2212")) if abs(v) > 1e-12 else "0"))
    ax.set_title("XGBoost (pooled + ids) against the best linear configuration, validation folds", fontsize=10, loc="left")
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=160, bbox_inches="tight")
    print("figure", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
