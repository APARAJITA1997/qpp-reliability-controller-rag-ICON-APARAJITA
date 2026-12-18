"""Statistical tests and summary measures (Section 4.4)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score


def mean_ci(values: Sequence[float], z: float = 1.96) -> tuple[float, float, float]:
    """Mean with a confidence interval of mean +/- 1.96 standard errors."""
    x = np.asarray([v for v in values if not np.isnan(v)], float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    m = x.mean()
    se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return float(m), float(m - z * se), float(m + z * se)


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the original order."""
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


def paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.allclose(a - b, 0):
        return 1.0
    return float(stats.wilcoxon(a, b, zero_method="wilcox").pvalue)


def mcnemar(a_correct: Sequence[float], b_correct: Sequence[float]) -> float:
    """Exact McNemar test on the discordant pairs."""
    a, b = np.asarray(a_correct, bool), np.asarray(b_correct, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    if n01 + n10 == 0:
        return 1.0
    return float(stats.binomtest(n01, n01 + n10, 0.5).pvalue)


def rank_tertiles(values: Sequence[float]) -> np.ndarray:
    """Tertile labels 0, 1, 2 from ranks (ties broken by order)."""
    ranks = pd.Series(values).rank(method="first").to_numpy()
    return np.minimum((3 * (ranks - 1) / len(ranks)).astype(int), 2)


def predictive_validity(pred: Sequence[float], target: Sequence[float], kappa_weights: str = "linear") -> dict:
    pred, target = np.asarray(pred, float), np.asarray(target, float)
    tp, tt = rank_tertiles(pred), rank_tertiles(target)
    return {
        "pearson_r": float(stats.pearsonr(pred, target)[0]),
        "spearman_rho": float(stats.spearmanr(pred, target)[0]),
        "kendall_tau_b": float(stats.kendalltau(pred, target, variant="b")[0]),
        "tertile_accuracy": float((tp == tt).mean()),
        "weighted_kappa": float(cohen_kappa_score(tt, tp, weights=kappa_weights)),
    }


def cohen_d(high: Sequence[float], low: Sequence[float]) -> float:
    """Equation (16), with the pooled standard deviation."""
    h, l = np.asarray(high, float), np.asarray(low, float)
    n1, n2 = len(h), len(l)
    pooled = np.sqrt(((n1 - 1) * h.var(ddof=1) + (n2 - 1) * l.var(ddof=1)) / (n1 + n2 - 2))
    return float((h.mean() - l.mean()) / pooled) if pooled > 0 else float("nan")


def tertile_analysis(score: Sequence[float], metric: Sequence[float]) -> dict:
    """Kruskal-Wallis over tertiles of predicted effectiveness, then Holm-adjusted Mann-Whitney U."""
    t = rank_tertiles(score)
    metric = np.asarray(metric, float)
    groups = [metric[t == i] for i in range(3)]
    h, p = stats.kruskal(*groups)
    out = {
        "means": {name: float(g.mean()) for name, g in zip(("low", "mid", "high"), groups)},
        "kruskal_H": float(h),
        "kruskal_p": float(p),
        "cohen_d_high_low": cohen_d(groups[2], groups[0]),
    }
    if p < 0.05:
        pairs = [("low", "mid", 0, 1), ("low", "high", 0, 2), ("mid", "high", 1, 2)]
        raw = [float(stats.mannwhitneyu(groups[i], groups[j]).pvalue) for _, _, i, j in pairs]
        out["pairwise_holm_p"] = {f"{a}-{b}": q for (a, b, _, _), q in zip(pairs, holm(raw))}
    return out
