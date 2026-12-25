"""Small, dependency-free (numpy only) statistics."""
from math import comb

import numpy as np


def paired_bootstrap(a, b, n_boot=5000, seed=0):
    """Mean of a-b with a 95% percentile interval, resampling items."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "n": int(len(d))}


def mcnemar_exact(a, b):
    """Two-sided exact McNemar test on paired 0/1 outcomes."""
    a, b = np.asarray(a, int), np.asarray(b, int)
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    n = n01 + n10
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(n01, n10) + 1))
    return min(1.0, (2 * tail) / (2 ** n))


def holm(pvals):
    """Holm-adjusted p-values for a dict name -> p."""
    order = sorted(pvals, key=pvals.get)
    out, running = {}, 0.0
    for i, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - i) * pvals[name]))
        out[name] = running
    return out


def _ranks(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x), dtype=float)
    for val in np.unique(x):
        m = x == val
        r[m] = r[m].mean()
    return r


def spearman(x, y):
    rx, ry = _ranks(x), _ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def auc(scores, labels):
    """ROC AUC; labels are 0/1. NaN if only one class is present."""
    labels = np.asarray(labels, bool)
    n1, n0 = labels.sum(), (~labels).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = _ranks(scores) + 1
    return float((r[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
