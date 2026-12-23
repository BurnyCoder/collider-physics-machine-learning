"""Post hoc decomposition of the decisions already scored in the frozen ablation study."""

import numpy as np
from scipy.stats import rankdata

from .evidence import binary_scores


def classify(labels, logits, accuracy, auc):
    """Count all four cells and check the ranking independently by tied ranks.

    A single cutoff cannot characterize ranking across cutoffs.
    https://scikit-learn.org/stable/modules/classification_threshold.html
    https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
    """
    if (
        labels.ndim != 1 or logits.shape != (len(labels), 2)
        or set(np.unique(labels)) != {0, 1} or not np.isfinite(logits).all()
        or not np.isfinite([accuracy, auc]).all()
    ):
        raise ValueError("Invalid binary classification panel")
    z = binary_scores(logits)
    if not np.isfinite(z).all():
        raise ValueError("Invalid logit difference")
    # Keep the original inclusive threshold, including any exact equal-logit cases.
    signal, positive = labels == 1, z >= 0
    tn, fp, fn, tp = map(int, np.bincount(2*signal + positive, minlength=4))
    n, m = tp+fn, tn+fp
    # Subtract the ranks under complete separation in the wrong direction.
    rank_auc = (float(rankdata(z)[signal].sum()) - n*(n+1)/2) / (n*m)
    if abs((tp+tn)/len(labels)-accuracy) > 1e-12 or abs(rank_auc-auc) > 1e-12:
        raise ValueError("Confusion matrix or rank sum disagrees with reported values")
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp, "positive": tp+fp, "ties": int((z == 0).sum()),
        "min": float(z.min()), "median": float(np.median(z)), "max": float(z.max()),
    }
