"""Paper Figure 2 and sweep figures, rendered from archived results (no refits).

Design rationale and references: docs/reviews/figure2_design_2026-12-08.md.
"""
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"ridge": "#426C99", "lasso": "#C58039", "xgb": "#087E80"}
HORIZONS = (5, 15, 30)


def comparison_data(summary, folds):
    """Use the same fixed linear configuration in each monthly comparison.

    It is selected by the all-fold summary, not reselected within each month.
    Aggregate R² is read from the pooled-row result, not averaged over folds.
    """
    rows = []
    for h in HORIZONS:
        sub = summary[summary.H == h]
        best = sub[sub.model.isin(["ridge", "lasso"])].sort_values("r2_oos").iloc[-1]
        xgb = sub[(sub.model == "xgb") & (sub.pipeline == "pooled_ids")].iloc[0]
        f = folds[folds.H == h]
        x = f[(f.model == "xgb") & (f.pipeline == "pooled_ids")].set_index("fold")
        linear = f[(f.model == best.model) & (f.pipeline == best.pipeline)].set_index("fold")
        keys = [f"fold{i}" for i in range(1, 5)]
        if set(x.index) != set(keys) or set(linear.index) != set(keys):
            raise ValueError("Figure 2 requires all four matched validation folds")
        rows.append({"H": h, "linear_model": best.model, "linear_pipeline": best.pipeline,
                     "aggregate_pp": 100 * (xgb.r2_oos - best.r2_oos),
                     "monthly_pp": 100 * (x.loc[keys, "r2_oos"] - linear.loc[keys, "r2_oos"]).to_numpy()})
    return rows


def relative_mse_data(summary):
    """MSE skill against fixed pooled Ridge on the same validation rows."""
    selected = summary[summary.pipeline == "pooled_ids"]
    result = {}
    for h in HORIZONS:
        group = selected[selected.H == h].set_index("model")
        reference = group.loc["ridge"]
        values = group.loc[["lasso", "xgb"]]
        if not (values.n == reference.n).all() or not np.allclose(values.base_rmse, reference.base_rmse):
            raise ValueError("Relative MSE requires a shared evaluation sample and baseline")
        denominator = 1 - reference.r2_oos
        if not np.isfinite(denominator) or denominator <= 0:
            raise ValueError("Ridge squared error must be finite and positive")
        gains = 100 * (values.r2_oos - reference.r2_oos) / denominator
        if not np.isfinite(gains).all():
            raise ValueError("Relative MSE gains must be finite")
        result[h] = gains.to_dict()
    return result


def plot_comparison(summary, folds, destination):
    rows = comparison_data(summary, folds)
    gains = relative_mse_data(summary)
    style = {"font.family": "DejaVu Sans", "font.size": 8.5, "axes.labelsize": 8.5,
             "xtick.labelsize": 8, "ytick.labelsize": 9, "axes.linewidth": .6,
             "text.color": "#24323D", "axes.labelcolor": "#24323D",
             "xtick.color": "#58636C", "ytick.color": "#24323D",
             "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white"}
    with plt.rc_context(style):
        fig, (left, right) = plt.subplots(1, 2, figsize=(7.25, 5.1), gridspec_kw={"width_ratios": [1, 1.18]})
        fig.subplots_adjust(left=.085, right=.92, bottom=.17, top=.79, wspace=.53)
        for ax in (left, right):
            ax.set_ylim(-.52, 2.52)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#BAC2C7")
            ax.tick_params(axis="y", length=0, pad=8)
            ax.tick_params(axis="x", length=3)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#E8ECEF", linewidth=.65)
            for y in ((0, 1, 2) if ax is left else ()):
                ax.axhline(y, color="#F0F2F3", linewidth=.65, zorder=0)
        for ax, letter, title in [(left, "a", "MSE reduction vs Ridge"), (right, "b", "When does XGBoost win?")]:
            ax.text(-.02, 1.20, letter, transform=ax.transAxes, fontsize=12, fontweight="bold")
            ax.text(.075, 1.20, title, transform=ax.transAxes, fontsize=9.5, fontweight="bold")
        left.set_xlim(-1.65, 3.8)
        left.set_xticks([-1, 0, 1, 2, 3])
        left.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: "0" if x == 0 else f"{x:+.0f}"))
        left.axvline(0, color="#78868F", linestyle=(0, (3, 3)), linewidth=.9)
        left.set_yticks([2, 1, 0], ["5 min", "15 min", "30 min"])
        left.set_xlabel("MSE reduction relative to Ridge (%)\nPositive = lower error than Ridge", labelpad=10)
        for model, offset in [("lasso", .13), ("xgb", -.13)]:
            for h, y in zip(HORIZONS, [2, 1, 0]):
                value = gains[h][model]
                left.barh(y + offset, value, height=.20, color=COLORS[model], edgecolor="none", zorder=3)
                left.annotate(f"{value:+.2f}%", (value, y + offset),
                              xytext=(4 if value >= 0 else -4, 0), textcoords="offset points",
                              ha="left" if value >= 0 else "right", va="center", fontsize=8,
                              color=COLORS[model], fontweight="bold")
        left.legend([Patch(facecolor=COLORS[m], edgecolor="none") for m in ("lasso", "xgb")],
                    ["Lasso", "XGBoost"], loc="lower left", bbox_to_anchor=(-.05, 1.06), ncol=2,
                    frameon=False, handletextpad=.4, columnspacing=1, fontsize=7.5)
        right.set_ylim(-.8, 20)
        right.set_xlim(-1.05, 1.85)
        right.set_xticks([-.5, 0, .5, 1, 1.5])
        right.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: "0" if x == 0 else f"{x:+.1f}"))
        right.axvline(0, color="#78868F", linestyle=(0, (3, 3)), linewidth=.9)
        right.set_xlabel("XGBoost R² − linear model R²\nDifference in percentage points", labelpad=10)
        right.text(0, 1.075, "← Linear better     XGBoost better →", transform=right.transAxes,
                   fontsize=7.5, color="#58636C")
        ticks, labels = [], []
        for row, top in zip(rows, [18, 11, 4]):
            comparator = "Lasso · per asset" if row["linear_model"] == "lasso" else "Ridge · pooled + IDs"
            right.text(-1.05, top+1.05, f'{row["H"]} min  |  vs {comparator}',
                       fontsize=7.8, fontweight="bold", va="bottom")
            values = list(row["monthly_pp"]) + [row["aggregate_pp"]]
            for i, (name, value) in enumerate(zip(["Mar", "Apr", "May", "Jun", "Overall"], values)):
                y = top-i
                color = COLORS['xgb'] if name == "Overall" else "#A7B3BD"
                right.barh(y, value, height=.57, color=color, edgecolor="none", zorder=3)
                right.annotate((f'{value:+.3f}' if name == 'Overall' else f'{value:+.2f}'), (value, y), xytext=(3 if value >= 0 else -3, 0),
                               textcoords="offset points", ha="left" if value >= 0 else "right",
                               va="center", fontsize=7, color=COLORS['xgb'] if name == "Overall" else "#58636C",
                               fontweight="bold" if name == "Overall" else "normal")
                ticks.append(y)
                labels.append(name)
        right.set_yticks(ticks, labels, fontsize=7.5)
        for label in right.get_yticklabels():
            if label.get_text() == "Overall":
                label.set_color(COLORS['xgb'])
                label.set_fontweight("bold")
        destination.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination / "benchmark.pdf", metadata={"CreationDate": None, "ModDate": None})
        fig.savefig(destination / "benchmark.png", dpi=240)
        plt.close(fig)


def main():
    dest = ROOT / "reports/overleaf/figures"
    plot_comparison(pd.read_csv(ROOT / "reports/results/tables/e1_summary.csv"),
                    pd.read_csv(ROOT / "reports/results/tables/e1_by_fold.csv"), dest)
    # Explicitly archived sweep results; no current-refit claim.
    import make_tables as mt
    mt.FIGS = dest
    mt.style()
    mt.fig_sweeps(archived=True)
    for source, target in [("fig8_regularization.png", "s08.png"), ("fig9_xgboost_sweeps.png", "s09.png")]:
        shutil.copy2(dest / source, dest / target)
        (dest / source).unlink()


if __name__ == "__main__":
    main()
