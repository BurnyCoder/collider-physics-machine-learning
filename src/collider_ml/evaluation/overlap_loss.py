"""Decompose fixed test results and inspect assigned-label alignment on validation.

See reports/reviews/overlap-loss-plan.md. Input membership is observed.
Neither comparison identifies a causal effect of including a training example.
"""

import numpy as np


def decompose(values, y, match):
    """Standardize unmatched means to the full empirical class proportions."""
    if (y.ndim != 1 or match.dtype != bool or match.shape != y.shape or values.shape != y.shape
            or not np.isin(y, [0, 1]).all() or not np.isfinite(values).all()):
        raise ValueError("Check match mask, outcomes and labels")
    classes = []
    standardized = 0.
    for c in (0, 1):
        inside = values[(y == c) & match]
        outside = values[(y == c) & ~match]
        if not len(inside) or not len(outside):
            raise ValueError("Both classes require matched and unmatched observations")
        first, second = float(inside.mean()), float(outside.mean())
        standardized += (len(inside) + len(outside)) / len(y) * second
        classes.append({
            "matched": first, "other": second, "n_match": len(inside), "n_other": len(outside),
            "contribution": len(inside) / len(y) * (first-second),
        })
    difference = sum(v["contribution"] for v in classes)
    full = float(values.mean())
    if abs(full-standardized-difference) > 1e-12:
        raise ValueError("Class contributions do not recover the total")
    return {
        "full": full, "standardized": standardized, "difference": difference,
        "matched": float(values[match].mean()), "other": float(values[~match].mean()),
        "classes": classes,
    }


def match_ids(train, val, size, b):
    """Identify unambiguous training matches using the first global input occurrence."""
    if (np.any(train < 0) or np.any(train > np.arange(len(train)))
            or np.any(val < 0) or not 0 < size <= len(val)
            or np.any(b < size) or np.any(b >= len(val)) or np.any(val[b] < len(train))):
        raise ValueError("Invalid group assignments or contaminated assessment panel B")
    a = val[:size]
    shared = np.flatnonzero(a < len(train))
    available = np.bincount(train, minlength=len(train))
    unique = shared[available[a[shared]] == 1]
    _, first = np.unique(a[unique], return_index=True)
    ids = unique[np.sort(first)]
    return ids, a[ids], {
        "shared": len(shared), "ambiguous": len(shared)-len(unique),
        "repeated": len(unique)-len(ids), "kept": len(ids), "b_matches": 0,
    }


def strata(ids, order, n):
    """Use actual visits, respecting the fixed equal halves of the training stream."""
    if (any(v.ndim != 1 or v.dtype.kind not in "ui" or np.any(v < 0) or np.any(v >= n)
            or len(np.unique(v)) != len(v) for v in (ids, order))
            or len(order) % 2 or not len(order)):
        raise ValueError("Need distinct, valid indices and two equal training windows")
    a, b = np.split(order, 2)
    first, second = np.isin(ids, a), np.isin(ids, b)
    return {"first": first, "second": second, "used": first | second, "unused": ~(first | second)}


def slope(q, p):
    """Percentage-point slope with jet and fit indicators on a balanced panel.

    Implements the double demeaning in https://metrics.svenotto.com/section07.html
    for the two-way fixed effects regression. Subtract the row mean first and
    then subtract the column mean of those residuals, restoring the grand mean.
    """
    if (q.ndim != 2 or q.shape != p.shape or not np.isin(q, [0, 1]).all()
            or not np.isfinite(p).all() or np.any((p < 0) | (p > 1))):
        raise ValueError("Expected binary assignments and probabilities on the same panel")
    if min(q.shape) < 2:
        return None

    def residuals(x):
        rows = x.astype(float) - x.mean(axis=1, keepdims=True, dtype=float)
        return rows - rows.mean(axis=0, keepdims=True)

    z = residuals(q)
    denominator = np.sum(z*z)
    if denominator < 1e-14:
        return None
    return float(100 * np.sum(z * residuals(p)) / denominator)


def profiles(targets, probabilities, groups):
    """One fit per column. Delete whole fits, never individual model predictions."""
    if probabilities.ndim != 3 or probabilities.shape[1:] != targets.shape:
        raise ValueError("Inconsistent states, jets or label permutations")
    if not np.all(probabilities[0] == probabilities[0, :, :1]):
        raise ValueError("Training label changes affected the initial predictions")
    results = {}
    for key, keep in groups.items():
        q = targets[keep]
        states = []
        for p in probabilities[:, keep]:
            leave_one = []
            for j in range(q.shape[1]):
                others = np.arange(q.shape[1]) != j
                leave_one.append(slope(q[:, others], p[:, others]))
            states.append({"estimate": slope(q, p), "omit": leave_one})
        results[key] = {"n": len(q), "states": states}
    return results
