"""Reference implementations of the evaluation metrics, written from the definitions with numpy only (F26, F27).

They share no code with ``intraday.evaluation`` and use neither scikit-learn nor scipy, so agreement between the two
(``tests/test_metrics_reference.py``, ``scripts/verify_evaluation.py``) is evidence that the production metrics compute
what the report says they compute (report Section 6, equations (5) to (10)).

Regression (y = log(RV + eps); pred and base on the same log scale):
    mae, rmse, r2_oos = 1 - SSE(model) / SSE(baseline), qlike, spearman
Classification (y in {0, 1}; score = a probability or any ranking score):
    average precision (PR-AUC), ROC-AUC, recall and precision when the top ``rate`` share of rows is flagged,
    expected calibration error over probability-quantile bins, Brier score
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# helpers

def average_ranks(x) -> np.ndarray:
    """Ranks 1..n; tied values share the mean of the ranks they occupy."""
    x = np.asarray(x, dtype="float64")
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    starts = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])          # first position of every group of equal values
    counts = np.diff(np.r_[starts, len(xs)])
    mean_rank = starts + (counts - 1) / 2.0 + 1.0
    ranks = np.empty(len(xs), dtype="float64")
    ranks[order] = np.repeat(mean_rank, counts)
    return ranks


def pearson(a, b) -> float:
    a = np.asarray(a, dtype="float64") - np.mean(a)
    b = np.asarray(b, dtype="float64") - np.mean(b)
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b)))


# ---------------------------------------------------------------------------
# regression

def qlike(rv, log_pred, eps: float = 1e-8, var_floor: float = 1e-12) -> float:
    """Mean of v/h - log(v/h) - 1 with realized variance v = RV^2 and forecast variance h = (exp(log_pred) - eps)^2,
    both floored at ``var_floor`` (the forecast RV is clipped at 0 before squaring)."""
    v = np.maximum(np.square(np.asarray(rv, dtype="float64")), var_floor)
    f = np.exp(np.asarray(log_pred, dtype="float64")) - eps
    f = np.where(f > 0.0, f, 0.0)
    h = np.maximum(np.square(f), var_floor)
    ratio = v / h
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def regression(y, pred, base, rv) -> dict:
    y, pred, base, rv = (np.asarray(a, dtype="float64") for a in (y, pred, base, rv))
    keep = np.isfinite(y) & np.isfinite(pred) & np.isfinite(base) & np.isfinite(rv)
    y, pred, base, rv = y[keep], pred[keep], base[keep], rv[keep]
    err_m, err_b = y - pred, y - base
    return {
        "n": int(keep.sum()),
        "mae": float(np.mean(np.abs(err_m))),
        "rmse": float(np.sqrt(np.mean(err_m ** 2))),
        "r2_oos": float(1.0 - np.sum(err_m ** 2) / np.sum(err_b ** 2)),
        "qlike": qlike(rv, pred),
        "spearman": pearson(average_ranks(pred), average_ranks(y)),
        "base_mae": float(np.mean(np.abs(err_b))),
        "base_rmse": float(np.sqrt(np.mean(err_b ** 2))),
        "base_qlike": qlike(rv, base),
    }


# ---------------------------------------------------------------------------
# classification

def average_precision(y, score) -> float:
    """Sum over the distinct score thresholds (from the highest down) of (recall gained at the threshold) x (precision at it)."""
    y = np.asarray(y, dtype="float64")
    score = np.asarray(score, dtype="float64")
    order = np.argsort(-score, kind="mergesort")
    ys, ss = y[order], score[order]
    last_of_group = np.flatnonzero(np.r_[ss[1:] != ss[:-1], True])    # last row of every group of equal scores
    tp = np.cumsum(ys)[last_of_group]
    flagged = last_of_group + 1.0
    precision = tp / flagged
    recall = tp / np.sum(ys)
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def roc_auc(y, score) -> float:
    """Probability that a random positive row has a higher score than a random negative row (ties count one half)."""
    y = np.asarray(y, dtype="float64")
    r = average_ranks(score)
    n_pos = float(np.sum(y == 1))
    n_neg = float(len(y) - n_pos)
    return float((np.sum(r[y == 1]) - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def recall_precision_at_flag(y, score, rate: float = 0.10) -> tuple[float, float]:
    """Flag the ``rate`` share of rows with the highest score; rows that tie at the cut-off are taken in their given order."""
    y = np.asarray(y, dtype="float64")
    score = np.asarray(score, dtype="float64")
    n_flag = max(1, int(round(rate * len(y))))
    cut = np.sort(score)[::-1][n_flag - 1]                             # score of the last flagged row
    above = np.flatnonzero(score > cut)
    ties = np.flatnonzero(score == cut)[: n_flag - len(above)]
    flagged = np.r_[above, ties]
    tp = float(np.sum(y[flagged]))
    return tp / float(np.sum(y)), tp / n_flag


def calibration(y, prob, bins: int = 10) -> dict:
    """Expected calibration error over probability-quantile bins (right-closed, equal probabilities stay together) and Brier score."""
    y = np.asarray(y, dtype="float64")
    p = np.asarray(prob, dtype="float64")
    edges = np.unique(np.quantile(p, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 2:
        which = np.zeros(len(p), dtype=int)
    else:
        which = np.clip(np.searchsorted(edges, p, side="left") - 1, 0, len(edges) - 2)
    ece = 0.0
    for b in np.unique(which):
        m = which == b
        ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return {"ece": float(ece), "brier": float(np.mean((p - y) ** 2))}


def classification(y, score, probability: bool = True, rate: float = 0.10) -> dict:
    y = np.asarray(y, dtype="float64")
    score = np.asarray(score, dtype="float64")
    keep = np.isfinite(y) & np.isfinite(score)
    y, score = y[keep], score[keep]
    rec, prec = recall_precision_at_flag(y, score, rate)
    out = {"n": int(keep.sum()), "pos_rate": float(np.mean(y)), "pr_auc": average_precision(y, score), "roc_auc": roc_auc(y, score),
           "recall_at_flag": rec, "precision_at_flag": prec}
    if probability:
        out.update(calibration(y, score))
    return out
