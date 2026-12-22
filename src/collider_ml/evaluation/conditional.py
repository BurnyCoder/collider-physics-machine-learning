"""Case-weighted, covariate-adjusted ROC AUC with fixed stratum counts.

Janes, Longton and Pepe, Eq. 1 https://pmc.ncbi.nlm.nih.gov/articles/PMC2758790/
DeLong paired covariance https://pubmed.ncbi.nlm.nih.gov/3203132/
Reference implementation https://github.com/xrobin/pROC/blob/master/R/delong.R
"""

from statistics import NormalDist

import numpy as np


def placements(y, z):
    """For each jet, estimate its concordance with the other class, giving half credit for ties."""
    if z.shape != y.shape or not np.isfinite(z).all():
        raise ValueError("Invalid scores or ordering")
    positive, negative = z[y == 1], z[y == 0]

    def below(a, reference):
        ordered = np.sort(reference)
        low = np.searchsorted(ordered, a, side="left")
        high = np.searchsorted(ordered, a, side="right")
        return (low + high) / (2 * len(ordered))

    return below(positive, negative), 1 - below(negative, positive)


def _estimate(mean, variance):
    """Pointwise normal approximation conditional on the fitted score and sampling design."""
    width = NormalDist().inv_cdf(0.975) * np.sqrt(variance)
    bounds = [float(mean - width), float(mean + width)] if variance > 0 else None
    return {"auc": float(mean), "variance": float(variance), "interval": bounds}


def compare(y, scores):
    """Estimate AUCs and the one designated contrast on the same rows.

    The variance of paired placement differences includes both covariance terms.
    There are n_pos + n_neg sampling units, never n_pos * n_neg independent pairs.
    """
    if (
        y.ndim != 1
        or not scores
        or not np.array_equal(np.unique(y), [0, 1])
        or min((y == 0).sum(), (y == 1).sum()) < 2
    ):
        raise ValueError("DeLong requires at least two observations per class")
    values = {k: placements(y, z) for k, z in scores.items()}
    if "M2v3" in values and "B2" in values:
        values["difference"] = tuple(
            a - b for a, b in zip(values["M2v3"], values["B2"], strict=True)
        )
    estimates = {}
    for key, (x, v) in values.items():
        variance = x.var(ddof=1) / len(x) + v.var(ddof=1) / len(v)
        estimates[key] = _estimate(x.mean(), variance)
    return estimates


def adjusted(y, scores, strata, minimum=50):
    """Average over eligible strata with observed positive-class weights held fixed."""
    if (
        strata.shape != y.shape
        or not np.isfinite(strata).all()
        or not np.isin(y, (0, 1)).all()
        or minimum < 2
        or any(z.shape != y.shape or not np.isfinite(z).all() for z in scores.values())
    ):
        raise ValueError("Invalid strata, scores or labels")
    y = y.astype(np.int64, copy=False)
    _, s, size = np.unique(strata, return_inverse=True, return_counts=True)
    positives = np.bincount(s[y == 1], minlength=len(size))
    keep = (positives >= minimum) & (size - positives >= minimum)
    if not keep.any():
        raise ValueError("No strata with adequate common support")
    rows = keep[s]
    pooled = compare(y[rows], {k: z[rows] for k, z in scores.items()})
    order = np.argsort(s, kind="stable")
    groups = np.split(order, size.cumsum()[:-1])
    sums = {k: np.zeros(2) for k in pooled}
    n_pos = positives[keep].sum()
    for i in np.flatnonzero(keep):
        idx = groups[i]
        weight = positives[i] / n_pos
        for key, est in compare(y[idx], {k: z[idx] for k, z in scores.items()}).items():
            sums[key] += (weight * est["auc"], weight**2 * est["variance"])
    return {
        "strata": int(keep.sum()),
        "total_strata": len(size),
        "included": np.bincount(y[rows], minlength=2).tolist(),
        "excluded": np.bincount(y[~rows], minlength=2).tolist(),
        "pooled": pooled,
        "adjusted": {k: _estimate(*pair) for k, pair in sums.items()},
    }
