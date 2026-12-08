"""Build the result tables and figures from the saved validation runs (reports/results/).

    python scripts/make_tables.py

Reads runs written by scripts/run_experiments.py (and the sweep CSVs of scripts/run_sweeps.py when present),
writes CSV tables to reports/results/tables/, a markdown digest to reports/results/summary.md and figures to
chart/. Runs are compared on COMMON rows: for each horizon and fold only the (time, asset) rows that every
compared run predicted, so pipelines that skip an asset in a fold do not look better or worse by scoring other rows.

Colors: categorical slots 1-3 of the reference palette (validated, docs in the dataviz skill): blue = Ridge,
orange = Lasso, aqua = XGBoost; the historical-volatility baseline is neutral gray. Every figure has a table
behind it in reports/results/tables/ (the aqua slot is below 3:1 contrast on the light surface).
"""

from __future__ import annotations

import functools
import json
import sys
import shutil
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

import run_experiments as rx
from intraday import config, dataset, evaluation as ev, runs, validation, version

ROOT = Path(__file__).resolve().parents[1]
TABLES = runs.RESULTS_DIR / "tables"
FIGS = ROOT / "chart"
FOLDS = {f.name: f for f in validation.make_folds(config.DATA_YEAR)}
HORIZONS = config.HORIZONS

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
COLOR = {"ridge": "#2a78d6", "lasso": "#eb6834", "xgb": "#1baf7a", "logit": "#2a78d6", "baseline": "#52514e"}
LABEL = {"ridge": "Ridge", "lasso": "Lasso", "xgb": "XGBoost", "logit": "Logistic", "baseline": "Historical vol."}
PIPE_LABEL = {"per_asset": "per asset", "pooled": "pooled", "pooled_ids": "pooled + ids", "loao": "leave-one-out"}


# ---------------------------------------------------------------------------
# loading and common rows

def _key(df: pd.DataFrame) -> pd.MultiIndex:
    return pd.MultiIndex.from_arrays([df.index, df["asset"].astype(str)])


def load_all() -> dict[runs.RunSpec, pd.DataFrame]:
    """Runs made by the current code only (run files carry a code version)."""
    out = {}
    for spec, _ in runs.load_specs():
        if spec.fold not in FOLDS:
            raise ValueError(f"unexpected validation fold in a saved run: {spec.fold}")
        p = runs.load_preds(spec)
        p["asset"] = p["asset"].astype(str)
        out[spec] = p
    return out


def common(frames: list[pd.DataFrame]) -> list[pd.DataFrame]:
    """Shared definition of the rows every compared run predicted (evaluation.common_predictions), with the full saved schema required."""
    return ev.common_predictions(frames, require=ev.PRODUCTION_COLUMNS)


def expected_specs(select) -> set[runs.RunSpec]:
    """Every run the planned grid needs for the comparison picked by ``select`` (E1, E2, E5, LOAO)."""
    return {s for s in rx.make_specs(["e1", "e2", "e5", "e6", "loao"], list(HORIZONS), list(FOLDS)) if select(s)}


def group_common(all_runs, select, group_by=("horizon",), expected=None) -> dict[tuple, list[tuple[runs.RunSpec, pd.DataFrame]]]:
    """Runs picked by ``select``, grouped by the ``group_by`` fields.

    Within a group every fold is cut to its common rows, then the folds are concatenated per run. A group is built
    only if EVERY run the plan requires for it exists, so a partly finished job can never put different folds or
    models into one comparison (review R4). ``expected`` is the planned set (default: the runs that exist)."""
    planned = expected if expected is not None else {s for s in all_runs if select(s)}
    groups: dict[tuple, set] = {}
    for s in planned:
        if select(s):
            groups.setdefault(tuple(getattr(s, g) for g in group_by), set()).add(s)
    out = {}
    for g, required in groups.items():
        missing = [s for s in required if s not in all_runs]
        if missing:
            print(f"skipping comparison {dict(zip(group_by, g))}: {len(missing)} of {len(required)} runs missing")
            continue
        by_fold: dict[str, list] = {}
        for s in required:
            by_fold.setdefault(s.fold, []).append(s)
        per_run: dict[tuple, list] = {}
        empty = False
        for fold, ss in sorted(by_fold.items()):
            ss = sorted(ss, key=lambda r: r.name)
            aligned = common([all_runs[s] for s in ss])
            if len(aligned[0]) == 0:
                print(f"skipping comparison {dict(zip(group_by, g))}: no common rows in {fold}")
                empty = True
                break
            for s, f in zip(ss, aligned):
                per_run.setdefault((s.exp, s.task, s.model, s.pipeline, s.feature_set, s.horizon), []).append(f.assign(fold=fold))
        if empty:
            continue
        out[g] = [(runs.RunSpec(*k, "all"), pd.concat(v)) for k, v in sorted(per_run.items())]
    return out


# ---------------------------------------------------------------------------
# style

def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.7, "font.size": 9, "lines.linewidth": 2.0,
    })


def top_legend(fig, ax, ncol=3):
    """One legend above the panels, so it can never cover data (the data panels keep their full area)."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=ncol, bbox_to_anchor=(0.99, 1.0))


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("figure", name)


def table(df: pd.DataFrame, name: str, index=True):
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / name, index=index)


def md(df: pd.DataFrame, floatfmt="{:.3f}") -> str:
    d = df.reset_index() if df.index.name or isinstance(df.index, pd.MultiIndex) else df
    head = "| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * len(d.columns) + "\n"
    rows = ["| " + " | ".join(floatfmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return head + "\n".join(rows) + "\n"


# ---------------------------------------------------------------------------
# E1: models x pipelines

def e1_tables(all_runs):
    sel = lambda s: s.exp == "e1"
    exp = expected_specs(sel)
    g = group_common(all_runs, sel, expected=exp)
    rows, rows_fw, rows_strict, rows_excl = [], [], [], []
    for (h,), items in g.items():
        for spec, f in items:
            rows.append({"H": h, "model": spec.model, "pipeline": spec.pipeline, **ev.regression_metrics(f)})
            # sensitivity: only rows where the baseline really sees H returns (not a rescaled partial window at the open or after a late first trade)
            rows_fw.append({"H": h, "model": spec.model, "pipeline": spec.pipeline, **ev.regression_metrics(f[f["nret"] == h])})
            # sensitivity D8: strict windows = target windows without a no-trade minute (same target with or without carry-forward)
            rows_strict.append({"H": h, "model": spec.model, "pipeline": spec.pipeline, **ev.regression_metrics(f[f["gap"] == 0.0])})
            # sensitivity D17: the two illiquid assets removed from the scoring (models were still trained with them)
            rows_excl.append({"H": h, "model": spec.model, "pipeline": spec.pipeline, **ev.regression_metrics(f[~f["asset"].isin(["TGP", "USX"])])})
    if not rows:
        return pd.DataFrame(columns=["H", "model", "pipeline"]), g
    t = pd.DataFrame(rows).sort_values(["H", "model", "pipeline"])
    table(t, "e1_summary.csv", index=False)
    table(pd.DataFrame(rows_fw).sort_values(["H", "model", "pipeline"]), "e1_summary_fullwindow.csv", index=False)
    table(pd.DataFrame(rows_strict).sort_values(["H", "model", "pipeline"]), "e1_summary_strict.csv", index=False)
    table(pd.DataFrame(rows_excl).sort_values(["H", "model", "pipeline"]), "e1_summary_excl_illiquid.csv", index=False)

    byfold = []
    gf = group_common(all_runs, sel, group_by=("horizon", "fold"), expected=exp)
    for (h, fold), items in gf.items():
        for spec, f in items:
            m = ev.regression_metrics(f)
            byfold.append({"H": h, "fold": fold, "model": spec.model, "pipeline": spec.pipeline, "rmse": m["rmse"], "r2_oos": m["r2_oos"], "qlike": m["qlike"], "n": m["n"]})
    table(pd.DataFrame(byfold).sort_values(["H", "fold", "model", "pipeline"]), "e1_by_fold.csv", index=False)
    return t, g


def fig_r2(t: pd.DataFrame):
    pipes = ["per_asset", "pooled", "pooled_ids"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4), sharey=True)
    for ax, h in zip(axes, HORIZONS):
        d = t[(t.H == h) & (t.model != "baseline")]
        if d.empty:
            ax.set_visible(False)
            continue
        w = 0.26
        for j, m in enumerate(["ridge", "lasso", "xgb"]):
            vals = [d[(d.model == m) & (d.pipeline == p)]["r2_oos"].mean() for p in pipes]
            ax.bar(np.arange(3) + (j - 1) * (w + 0.02), vals, w, color=COLOR[m], label=LABEL[m], linewidth=0)
        best = d.loc[d["r2_oos"].idxmax()]
        ax.set_title(f"H = {h} min\nbest: {LABEL[best.model]}, {PIPE_LABEL[best.pipeline]} ({best.r2_oos:.3f})", loc="left", fontsize=9)
        ax.set_xticks(range(3), [PIPE_LABEL[p] for p in pipes])
        ax.axhline(0, color=INK2, linewidth=1.0)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("out-of-sample R² vs historical vol.")
    fig.suptitle("Gain over the historical-volatility baseline (validation folds 1-4, common rows; 0 = baseline)", x=0.01, ha="left", fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, bbox_to_anchor=(0.99, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "fig1_r2_models_pipelines.png")


# ---------------------------------------------------------------------------
# slices

def regimes(long: pd.DataFrame) -> dict[tuple, pd.Series]:
    """Regime per timestamp for each (horizon, fold); cut points from that fold's eligible training rows."""
    out = {}
    for h in HORIZONS:
        valid = dataset.valid_rows(long, h).to_numpy()
        for name, f in FOLDS.items():
            train, _ = validation.split_masks(long.index, f, config.GAP_MINUTES)
            out[(h, name)] = ev.market_regime(long, train & valid)
    return out


def slice_tables(g, regime_by_fold):
    pick = [("baseline", "none"), ("ridge", "pooled_ids"), ("lasso", "pooled_ids"), ("xgb", "pooled_ids"), ("xgb", "per_asset"), ("xgb", "pooled")]
    frames = {}
    for (h,), items in g.items():
        for spec, f in items:
            if (spec.model, spec.pipeline) in pick:
                parts = []
                for fold, ff in f.groupby("fold"):
                    parts.append(ev.add_slices(ff, regime_by_fold[(h, fold)]))
                frames[(h, spec.model, spec.pipeline)] = pd.concat(parts)
    out = {"asset": [], "tod": [], "regime": []}
    for (h, m, p), f in frames.items():
        for by in out:
            s = ev.slice_metrics(f, by)
            s.insert(0, "pipeline", p), s.insert(0, "model", m), s.insert(0, "H", h)
            out[by].append(s.reset_index())
    for by, parts in out.items():
        if parts:
            out[by] = pd.concat(parts)
            table(out[by], f"slices_{by}.csv", index=False)
        else:
            out[by] = pd.DataFrame()
    return out


def fig_tod(sl):
    d = sl["tod"]
    if d.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    for ax, h in zip(axes, HORIZONS):
        for m, p, lab, ls in (("baseline", "none", "Historical vol.", "--"), ("lasso", "pooled_ids", "Lasso (pooled + ids)", "-"), ("xgb", "pooled_ids", "XGBoost (pooled + ids)", "-")):
            x = d[(d.H == h) & (d.model == m) & (d.pipeline == p)].sort_values("tod")
            if len(x):
                ax.plot(range(len(x)), x["rmse"], color=COLOR[m], linestyle=ls, label=lab)
                labels = list(x["tod"])
        ax.set_title(f"H = {h} min", loc="left")
        if "labels" in dir():
            ax.set_xticks(range(0, len(labels), 2), labels[::2], rotation=45)
    axes[0].set_ylabel("RMSE of log volatility")
    fig.suptitle("Error through the trading day (30-minute buckets, start time)", x=0.01, ha="left", fontsize=10)
    top_legend(fig, axes[0])
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "fig2_error_by_time_of_day.png")


def fig_assets(sl):
    d = sl["asset"]
    if d.empty:
        return
    h = 15
    a = d[(d.H == h) & (d.model == "xgb") & (d.pipeline == "pooled_ids")].set_index("asset")["r2_oos"]
    b = d[(d.H == h) & (d.model == "xgb") & (d.pipeline == "per_asset")].set_index("asset")["r2_oos"]
    if a.empty:
        return
    order = a.sort_values().index
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    y = np.arange(len(order))
    ax.scatter(a[order], y, color=COLOR["xgb"], s=36, label="pooled + ids", zorder=3)
    if not b.empty:
        ax.scatter(b.reindex(order), y, color=COLOR["ridge"], s=36, label="per asset", zorder=3, marker="D")
    ax.set_yticks(y, order)
    ax.axvline(0, color=INK2, linewidth=1.0)
    ax.set_xlabel("out-of-sample R² vs historical vol.")
    ax.set_title("XGBoost by asset, H = 15 min", loc="left")
    ax.legend(loc="lower right")
    piv = d[(d.model == "xgb") & (d.pipeline == "pooled_ids")].pivot(index="asset", columns="H", values="r2_oos").reindex(order[::-1])
    im = ax2.imshow(piv.to_numpy(), cmap="Blues", aspect="auto", vmin=0, vmax=max(0.6, np.nanmax(piv.to_numpy())))
    ax2.set_xticks(range(piv.shape[1]), [f"{c} min" for c in piv.columns])
    ax2.set_yticks(range(piv.shape[0]), piv.index)
    ax2.grid(False)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iloc[i, j]
            if np.isfinite(v):
                ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color=INK if v < 0.35 else "#fcfcfb")
    ax2.set_title("XGBoost pooled + ids, R² by horizon", loc="left")
    fig.tight_layout()
    save(fig, "fig3_by_asset.png")


def fig_regime(sl):
    d = sl["regime"]
    if d.empty:
        return
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    names = {0: "calm", 1: "middle", 2: "turbulent"}
    for ax, h in zip(axes, HORIZONS):
        w = 0.26
        for j, m in enumerate(["ridge", "lasso", "xgb"]):
            x = d[(d.H == h) & (d.model == m) & (d.pipeline == "pooled_ids")].sort_values("regime")
            if len(x):
                ax.bar(x["regime"].astype(int) + (j - 1) * (w + 0.02), x["r2_oos"], w, color=COLOR[m], label=LABEL[m], linewidth=0)
        ax.set_xticks(range(3), [names[i] for i in range(3)])
        ax.set_title(f"H = {h} min", loc="left")
        ax.axhline(0, color=INK2, linewidth=1.0)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("out-of-sample R² vs historical vol.")
    fig.suptitle("By market-volatility regime (terciles of the cross-asset mean past volatility; pooled + ids)", x=0.01, ha="left", fontsize=10)
    top_legend(fig, axes[0])
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "fig4_by_regime.png")


# ---------------------------------------------------------------------------
# E2 ablation

def ablation(all_runs):
    def sel(s):
        return (s.exp == "e2") or (s.exp == "e1" and s.pipeline == "pooled_ids" and s.model in ("lasso", "xgb"))
    g = group_common(all_runs, sel, expected=expected_specs(sel))
    rows = []
    for (h,), items in g.items():
        for spec, f in items:
            m = ev.regression_metrics(f)
            rows.append({"H": h, "model": spec.model, "features": spec.feature_set, **{k: m[k] for k in ("n", "rmse", "r2_oos", "qlike", "spearman")}})
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows).sort_values(["H", "model", "features"])
    table(t, "e2_ablation.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    for ax, h in zip(axes, HORIZONS):
        w = 0.34
        for j, m in enumerate(["lasso", "xgb"]):
            x = t[(t.H == h) & (t.model == m)].set_index("features").reindex(["T", "TQ", "ALL"])
            ax.bar(np.arange(3) + (j - 0.5) * (w + 0.02), x["r2_oos"], w, color=COLOR[m], label=LABEL[m], linewidth=0)
        ax.set_xticks(range(3), ["trade only", "+ quotes", "+ cross-asset"])
        ax.set_title(f"H = {h} min", loc="left")
        ax.axhline(0, color=INK2, linewidth=1.0)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("out-of-sample R² vs historical vol.")
    fig.suptitle("Do quote and cross-asset predictors add to trade data? (pooled + ids)", x=0.01, ha="left", fontsize=10)
    top_legend(fig, axes[0], ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "fig5_ablation.png")
    return t


# ---------------------------------------------------------------------------
# E6 window sizes

def windows(all_runs):
    sel = lambda s: s.exp == "e6" or (s.exp == "e1" and s.horizon == 15 and s.pipeline == "pooled_ids" and s.model in ("lasso", "xgb"))
    g = group_common(all_runs, sel, expected=expected_specs(sel))
    rows = []
    for (h,), items in g.items():
        for spec, f in items:
            m = ev.regression_metrics(f)
            rows.append({"H": h, "model": spec.model, "windows": spec.feature_set[2:] if spec.feature_set.startswith("W_") else "base",
                         **{k: m[k] for k in ("n", "rmse", "r2_oos", "qlike", "spearman")}})
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows).sort_values(["model", "windows"])
    table(t, "e6_windows.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    w = 0.34
    for j, m in enumerate(["lasso", "xgb"]):
        x = t[t.model == m].set_index("windows").reindex(["short", "base", "long"])
        ax.bar(np.arange(3) + (j - 0.5) * (w + 0.02), x["r2_oos"], w, color=COLOR[m], label=LABEL[m], linewidth=0)
    ax.set_xticks(range(3), ["short", "base", "long"])
    ax.set_ylabel("out-of-sample R² vs historical vol.")
    ax.set_title("Rolling-window sizes, H = 15 min (pooled + ids)", loc="left", fontsize=9)
    ax.grid(axis="x", visible=False)
    for j, m in enumerate(["lasso", "xgb"]):                           # the bars are almost equal, so print the values
        x = t[t.model == m].set_index("windows").reindex(["short", "base", "long"])
        for i, v in enumerate(x["r2_oos"]):
            ax.text(i + (j - 0.5) * (w + 0.02), v + 0.006, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_ylim(0, 0.62)
    top_legend(fig, ax, ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "fig10_window_sizes.png")
    return t


# ---------------------------------------------------------------------------
# E5 classification

def classification(all_runs, regime_by_fold):
    sel = lambda s: s.exp == "e5"
    g = group_common(all_runs, sel, expected=expected_specs(sel))
    rows, curves, cal, slice_rows = [], {}, [], {"asset": [], "tod": [], "regime": []}
    for (h,), items in g.items():
        for spec, f in items:
            f = f[f["y"].notna()]
            m = ev.classification_metrics(f, probability=spec.model != "baseline")
            rows.append({"H": h, "model": spec.model, **m})
            sliced = pd.concat([ev.add_slices(ff, regime_by_fold[(h, fold)]) for fold, ff in f.groupby("fold")])
            for by in slice_rows:                                 # asset, time of day and regime slices (review R9)
                sc = ev.slice_metrics(sliced, by, task="clf", probability=spec.model != "baseline")
                slice_rows[by].append(sc.assign(H=h, model=spec.model).reset_index())
            p, r, _ = precision_recall_curve(f["y"], f["pred"])
            curves[(h, spec.model)] = (r, p)
            if spec.model != "baseline":
                c = ev.calibration_table(f["y"].to_numpy(), f["pred"].to_numpy())
                c.insert(0, "model", spec.model), c.insert(0, "H", h)
                cal.append(c)
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows).sort_values(["H", "model"])
    table(t, "e5_classification.csv", index=False)
    if cal:
        table(pd.concat(cal), "e5_calibration.csv", index=False)
    for by, parts in slice_rows.items():
        if parts:
            table(pd.concat(parts), f"e5_slices_{by}.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    h = 15
    for m in ("baseline", "logit", "xgb"):
        if (h, m) in curves:
            axes[0].plot(*curves[(h, m)], color=COLOR[m], label=LABEL[m], linestyle="--" if m == "baseline" else "-")
    pos = t[t.H == h]["pos_rate"].mean() if (t.H == h).any() else np.nan
    axes[0].axhline(pos, color=GRID, linewidth=1.2)
    axes[0].set_xlabel("recall"), axes[0].set_ylabel("precision")
    axes[0].set_title(f"Top-decile volatility, H = {h} min: precision-recall\n(gray line = share of high-volatility rows in validation: {pos:.3f})", loc="left", fontsize=9)
    axes[0].legend(loc="upper right")
    for m in ("logit", "xgb"):
        c = pd.concat(cal) if cal else pd.DataFrame()
        c = c[(c.H == h) & (c.model == m)] if len(c) else c
        if len(c):
            axes[1].plot(c["mean_pred"], c["observed"], color=COLOR[m], marker="o", markersize=5, label=LABEL[m])
    top = max([axes[1].get_xlim()[1], axes[1].get_ylim()[1]])
    axes[1].plot([0, top], [0, top], color=INK2, linewidth=1.0, linestyle=":")
    axes[1].set_xlim(0, top), axes[1].set_ylim(0, top)
    axes[1].set_xlabel("mean predicted probability"), axes[1].set_ylabel("observed frequency")
    axes[1].set_title("Calibration (up to 10 probability-quantile bins)", loc="left")
    axes[1].legend(loc="upper left")
    fig.tight_layout()
    save(fig, "fig6_classification.png")
    return t


# ---------------------------------------------------------------------------
# leave-one-asset-out

def loao(all_runs):
    loao_specs = [s for s in all_runs if s.exp == "loao"]
    if not loao_specs:
        return pd.DataFrame()
    need = [s for s in expected_specs(lambda x: x.exp == "loao" or (x.exp == "e1" and x.horizon == 15 and x.fold == "fold4" and x.model in ("lasso", "xgb")
            and x.pipeline in ("per_asset", "pooled", "pooled_ids")))]
    if any(n not in all_runs for n in need):
        print("skipping leave-one-asset-out table: the runs it is compared with are not all present")
        return pd.DataFrame()
    # every run shown in the table (both model families, leave-one-asset-out and the three comparators) is cut to ONE set of rows
    members = sorted([s_ for s_ in loao_specs] + [s_ for s_ in need if s_.exp == "e1"], key=lambda r: r.name)
    frames = common([all_runs[s_] for s_ in members])
    if len(frames[0]) == 0:
        print("skipping leave-one-asset-out table: no rows are shared by all models in it")
        return pd.DataFrame()
    rows = []
    for spec, f in zip(members, frames):
        for a, ff in f.groupby("asset"):
            m = ev.regression_metrics(ff)
            rows.append({"model": spec.model, "pipeline": spec.pipeline, "asset": a, "rmse": m["rmse"], "r2_oos": m["r2_oos"], "n": m["n"]})
    t = pd.DataFrame(rows)
    table(t, "loao.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True)
    for ax, model in zip(axes, ("lasso", "xgb")):
        d = t[t.model == model].pivot(index="asset", columns="pipeline", values="r2_oos")
        if "loao" not in d or "pooled" not in d:
            continue
        order = d["loao"].sort_values().index
        y = np.arange(len(order))
        ax.scatter(d.loc[order, "pooled"], y, color=COLOR[model], s=34, label="pooled, asset seen in training", zorder=3)
        ax.scatter(d.loc[order, "loao"], y, color=INK2, s=34, marker="D", label="leave-one-asset-out", zorder=3)
        ax.set_yticks(y, order)
        ax.axvline(0, color=INK2, linewidth=1.0)
        ax.set_title(f"{LABEL[model]}, H = 15 min, June", loc="left")
        ax.set_xlabel("out-of-sample R² vs historical vol.")
    top_legend(fig, axes[0], ncol=2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "fig7_leave_one_asset_out.png")
    return t


# ---------------------------------------------------------------------------
# fits, features, sweeps

def fits_tables():
    rows, feats = [], []
    for spec, meta in runs.load_specs():
        if spec.exp not in ("e1", "e2", "e5"):
            continue
        fits = meta["fits"]
        rows.append({"exp": spec.exp, "task": spec.task, "model": spec.model, "pipeline": spec.pipeline, "features": spec.feature_set,
                     "H": spec.horizon, "fold": spec.fold, "seconds": meta["seconds"], "n_fits": len(fits),
                     "alpha": np.mean([f["alpha"] for f in fits if "alpha" in f]) if any("alpha" in f for f in fits) else np.nan,
                     "n_nonzero": np.mean([f["n_nonzero"] for f in fits if "n_nonzero" in f]) if any("n_nonzero" in f for f in fits) else np.nan,
                     "max_depth": np.mean([f["max_depth"] for f in fits if "max_depth" in f]) if any("max_depth" in f for f in fits) else np.nan,
                     "n_trees": np.mean([f["n_estimators"] for f in fits if "n_estimators" in f]) if any("n_estimators" in f for f in fits) else np.nan})
        if spec.model == "lasso" and spec.pipeline == "pooled_ids" and spec.exp == "e1":
            for f in fits:
                for k, v in (f.get("importance") or {}).items():
                    feats.append({"H": spec.horizon, "fold": spec.fold, "feature": k, "coef": v})
    if rows:
        t = pd.DataFrame(rows).sort_values(["model", "pipeline", "H", "fold"])
        table(t, "fits.csv", index=False)
        agg = t[t.exp == "e1"].groupby(["model", "pipeline"]).agg(seconds_per_run=("seconds", "mean"), alpha=("alpha", "mean"), n_nonzero=("n_nonzero", "mean"), max_depth=("max_depth", "mean"), n_trees=("n_trees", "mean"))
        table(agg, "fits_summary.csv")
    else:
        agg = pd.DataFrame()
    if feats:
        f = pd.DataFrame(feats)
        s = f.groupby(["H", "feature"]).agg(share_nonzero=("coef", lambda x: float((x != 0).mean())), mean_abs_coef=("coef", lambda x: float(np.abs(x).mean()))).reset_index()
        table(s.sort_values(["H", "mean_abs_coef"], ascending=[True, False]), "lasso_features.csv", index=False)
    return agg


def fig_sweeps(*, archived=False):
    stamp = runs.RESULTS_DIR / "sweeps_VERSION.txt"
    if not archived and (not stamp.exists() or stamp.read_text().strip() != f"sweep_version {version.sweep_version()}"):
        print("skipping sweep figures: the sweep files were not made by the current code (run scripts/run_sweeps.py)")
        return
    lin, xg = runs.RESULTS_DIR / "sweeps_linear.csv", runs.RESULTS_DIR / "sweeps_xgb.csv"
    if lin.exists():
        d = pd.read_csv(lin)
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
        for m in ("ridge", "lasso"):
            x = d[d.model == m]
            axes[0].plot(x["alpha"], x["val_rmse"], color=COLOR[m], marker="o", markersize=4, label=LABEL[m])
        axes[0].set_xscale("log"), axes[0].set_xlabel("regularization strength (alpha)"), axes[0].set_ylabel("validation RMSE (June, H = 15)")
        axes[0].legend(loc="upper left")
        x = d[d.model == "lasso"]
        axes[1].plot(x["alpha"], x["nonzero"], color=COLOR["lasso"], marker="o", markersize=4)
        axes[1].set_xscale("log"), axes[1].set_xlabel("Lasso alpha"), axes[1].set_ylabel("predictors kept")
        fig.tight_layout()
        save(fig, "fig8_regularization.png")
    if xg.exists():
        import run_sweeps as rs                      # the base configuration the one-at-a-time sweep varies around
        d = pd.read_csv(xg)
        params = list(d["param"].unique())
        last = d.n_trees.max()
        base_row = d[d.is_base & (d.n_trees == last)].iloc[0]
        fig, axes = plt.subplots(2, 4, figsize=(11.5, 5.2), sharey=True)
        for ax, p in zip(axes.ravel(), params):
            x = d[(d.param == p) & (d.n_trees == last)][["value", "val_rmse", "is_base"]]
            x = x[~x.is_base]                        # the base setting is stored once; add it to every panel as its own point
            x = pd.concat([x, pd.DataFrame({"value": [rs.XGB_BASE[p]], "val_rmse": [base_row.val_rmse], "is_base": [True]})]).sort_values("value")
            ax.plot(x["value"], x["val_rmse"], color=COLOR["xgb"], marker="o", markersize=5)
            ib = [i for i, b in enumerate(x["is_base"]) if b]
            ax.plot(x["value"].iloc[ib], x["val_rmse"].iloc[ib], linestyle="none", marker="o", markersize=9, markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1.4)
            if p in ("min_child_weight", "learning_rate"):
                ax.set_xscale("log")
            elif p in ("reg_lambda", "reg_alpha"):
                ax.set_xscale("symlog", linthresh=1)
            ax.set_xticks(x["value"], [f"{v:g}" for v in x["value"]])
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_title(p, loc="left", fontsize=9)
        ax = axes.ravel()[len(params)]
        base = d[d.is_base].sort_values("n_trees")
        ax.plot(base["n_trees"], base["val_rmse"], color=COLOR["xgb"], marker="o", markersize=5)
        ax.set_title("number of trees (base setting)", loc="left", fontsize=9)
        for ax in axes.ravel()[len(params) + 1 :]:
            ax.set_visible(False)
        axes[0, 0].set_ylabel("validation RMSE")
        axes[1, 0].set_ylabel("validation RMSE")
        fig.suptitle("XGBoost, one setting changed at a time (pooled + ids, H = 15, June, 400 trees; circled = base setting)", x=0.01, ha="left", fontsize=10)
        fig.tight_layout()
        save(fig, "fig9_xgboost_sweeps.png")


def reset_outputs() -> None:
    """Remove every generated table, figure and the summary of an earlier generation, and the version stamp. The stamp is written
    last, after all outputs exist, so a partial or failed rebuild can never sit beside a current stamp (review R18, R30)."""
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGS.mkdir(parents=True, exist_ok=True)
    for f in list(TABLES.glob("*.csv")) + list(FIGS.glob("fig*.png")) + [TABLES / "VERSION.txt", runs.RESULTS_DIR / "summary.md"]:
        f.unlink(missing_ok=True)


def build_outputs(all_runs) -> None:
    style()
    reset_outputs()
    t, g = e1_tables(all_runs)
    if t.empty:
        raise RuntimeError("No complete E1 comparison")
    long = dataset.stack(dataset.attach_cross(dataset.load_own()))
    regime_by_fold = regimes(long)
    sl = slice_tables(g, regime_by_fold)
    fig_r2(t), fig_tod(sl), fig_assets(sl), fig_regime(sl)
    abl = ablation(all_runs)
    win = windows(all_runs)
    clf = classification(all_runs, regime_by_fold)
    lo = loao(all_runs)
    fit_agg = fits_tables()
    fig_sweeps()

    parts = ["# Validation results\n\nGenerated by `scripts/make_tables.py` from the saved runs (validation folds 1-4; the final July test is not used).\n"
             "All comparisons use common rows. OOS R² is relative to the historical-volatility baseline (0 = baseline).\n"]
    summ = t[t.model != "baseline"][["H", "model", "pipeline", "n", "mae", "rmse", "r2_oos", "qlike", "spearman"]]
    base = t[t.model == "baseline"][["H", "n", "mae", "rmse", "qlike"]].drop_duplicates("H")
    parts += ["\n## Historical-volatility baseline\n", md(base), "\n## Models x pipelines (E1)\n", md(summ)]
    if len(abl):
        parts += ["\n## Feature-set ablation (E2)\n", md(abl)]
    if len(win):
        parts += ["\n## Rolling-window sizes (E6)\n", md(win)]
    if len(clf):
        parts += ["\n## Top-decile classification (E5)\n", md(clf)]
    if len(lo):
        parts += ["\n## Leave-one-asset-out, H = 15, June\n", md(lo.groupby(["model", "pipeline"])[["rmse", "r2_oos"]].mean().reset_index())]
    if len(fit_agg):
        parts += ["\n## Fit time and chosen settings (E1, mean per run)\n", md(fit_agg.reset_index())]
    (runs.RESULTS_DIR / "summary.md").write_text("\n".join(parts))
    (TABLES / "VERSION.txt").write_text(f"run_version {version.run_version()}\n")        # written last: the generation is complete
    print("wrote summary.md")


def main() -> None:
    """Preflight all inputs; restore the previous generation after a failed build.

    VERSION is removed during generation and published last, so readers must
    require it. Concurrent publishers are unsupported.
    """
    all_runs = load_all()
    required = expected_specs(lambda spec: True)
    missing = required.difference(all_runs)
    if not all_runs or missing:
        raise RuntimeError(f"Incomplete current predictions ({len(missing)} missing); existing outputs preserved")
    outputs = list(TABLES.glob("*.csv")) + list(FIGS.glob("fig*.png")) + [TABLES / "VERSION.txt", runs.RESULTS_DIR / "summary.md"]
    with tempfile.TemporaryDirectory(prefix="intraday-publication-") as directory:
        backup = Path(directory)
        saved = {}
        for i, path in enumerate(outputs):
            if path.exists():
                target = backup / str(i)
                shutil.copy2(path, target)
                saved[path] = target
        try:
            build_outputs(all_runs)
        except BaseException:
            reset_outputs()
            # Restore the completeness marker only after every prior output.
            for path, source in sorted(saved.items(), key=lambda item: item[0].name == "VERSION.txt"):
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, path)
            raise


if __name__ == "__main__":
    main()
