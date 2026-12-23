"""Exact pooled AUC moments for fixed scores with labels reassigned within blocks.

Use global midranks and the scalar case of the linear statistic in Appendix A of
Hothorn et al., https://www.jstatsoft.org/article/view/v028i08. The derivation
and limits of the intervention are in reports/reviews/control-ranking-plan.md.
"""

import numpy as np
from scipy.stats import rankdata


def moments(labels, scores, groups):
    """Average over all assignments conditional on each bin's observed class counts."""
    if (
        labels.ndim != 1 or scores.shape != labels.shape or groups.shape != labels.shape
        or not np.isfinite(scores).all() or not np.isfinite(groups).all()
        or not np.array_equal(np.unique(labels), [0, 1])
    ):
        raise ValueError("Require one finite score, bin and binary class for each row and both classes")
    positive = labels == 1
    n1 = int(positive.sum())
    pairs = n1 * (len(labels) - n1)
    # Ties count half a pair, including when tied jets belong to different bins.
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rankdata.html
    ranks = rankdata(scores, method="average")
    minimum = n1*(n1+1)/2
    observed = (ranks[positive].sum()-minimum)/pairs
    _, groups, size = np.unique(groups, return_inverse=True, return_counts=True)
    k = np.bincount(groups[positive], minlength=len(size))
    means = np.bincount(groups, weights=ranks)/size
    reference = (np.dot(k, means)-minimum)/pairs
    # Draw k distinct ranks from each bin without replacement. Pure bins add
    # deterministic ranks to the expectation. Their variance is exactly zero.
    mixed = (0 < k) & (k < size)
    sums = np.bincount(groups, weights=np.square(ranks - means[groups]))
    n, m = size[mixed].astype(float), k[mixed]
    variance = (m*(n-m)/(n*(n-1))*sums[mixed]).sum()/pairs**2
    return {
        "observed": float(observed), "mean": float(reference),
        "sd": float(np.sqrt(variance)), "residual": float(observed-reference),
        "bins": len(size), "pure": int((~mixed).sum()), "exchangeable_rows": int(size[mixed].sum()),
    }

def analyze(y, mass, count, scores):
    """Report each of the four fixed partitions on the same panel, using every row."""
    from sklearn.metrics import roc_auc_score

    if (
        mass.shape != y.shape or count.shape != y.shape or not len(y) or not scores
        or not np.isfinite(mass).all() or mass.min() < 0
        or count.dtype.kind not in "ui" or count.min() < 1 or count.max() > 128
    ):
        raise ValueError("Invalid capped jet observables")
    mass_bin = np.floor(mass/10).astype(np.int64)
    partitions = {"global": np.zeros_like(count), "mass": mass_bin,
                  "count": count, "joint": 100*mass_bin + count//5}
    output = {"groups": {}, "states": {}}
    for model, z in scores.items():
        # sklearn integrates the ROC curve, independently of this rank-sum identity.
        # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html
        observed = float(roc_auc_score(y, z))
        row = {"observed": observed}
        for key, block in partitions.items():
            summary = moments(y, z, block)
            groups = {k: summary.pop(k) for k in ("bins", "pure", "exchangeable_rows")}
            if abs(summary.pop("observed") - observed) > 1e-14 or output["groups"].setdefault(key, groups) != groups:
                raise ValueError("AUC or bin counts changed")
            row[key] = summary
        if row["global"]["mean"] != .5:
            raise ValueError("Unrestricted permutation should recover one half")
        output["states"][model] = row
    return output
