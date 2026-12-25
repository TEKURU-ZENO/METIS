"""Paired statistics. The trajectory is the independent unit, not the shot."""
from __future__ import annotations

import numpy as np


def ratio_ci(a, b, level: float = 0.95, resamples: int = 10_000, seed: int = 0):
    """Ratio of total failures a/b with a trajectory-bootstrap interval.

    a and b hold failures per trajectory on the same shots, so equal weights.
    Returns (ratio, low, high, two-sided p-value for ratio == 1).
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if b.sum() == 0:
        return (np.nan,) * 4
    pick = np.random.default_rng(seed).integers(len(a), size=(resamples, len(a)))
    sa, sb = a[pick].sum(1), b[pick].sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(sb > 0, sa / sb, np.inf)
    lo, hi = np.quantile(r, [(1 - level) / 2, (1 + level) / 2], method="nearest")
    tail = min((r <= 1).mean(), (r >= 1).mean())
    return a.sum() / b.sum(), float(lo), float(hi), float(min(1.0, 2 * max(tail, 1 / resamples)))


def holm(pvalues: dict) -> dict:
    """Holm-adjusted p-values."""
    out, running = {}, 0.0
    for i, (k, p) in enumerate(sorted(pvalues.items(), key=lambda kv: kv[1])):
        running = max(running, min(1.0, (len(pvalues) - i) * p))
        out[k] = running
    return out
