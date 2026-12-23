"""Group Top rows by recorded momenta. See reports/reviews/top-source-plan.md."""

import numpy as np

from .ablation import paired_loss
from .evidence import SPLITS, independent_metrics

KEYS = ("full", "truth", "three", "lead")
OBSERVATIONS = ("available", "nonzero_truth", "wrong_lead", "wrong_three")


def tuples(x):
    """Treat a whole float32 tuple as one exact key, canonicalizing signed zero."""
    raw = np.ascontiguousarray(x.reshape(len(x), -1), dtype="<f4") + np.float32(0)
    return raw.view(f"V{raw.shape[1]*raw.itemsize}").ravel()


def partial(particles, truth, labels):
    """Reorder by pT squared at double precision, independently of the conversion.

    https://zenodo.org/records/2603256
    https://numpy.org/doc/stable/reference/generated/numpy.argsort.html
    """
    if (
        particles.ndim != 3 or particles.shape[1] < 3 or particles.shape[2] != 4
        or truth.shape != (len(particles), 4) or labels.shape != (len(particles),)
        or particles.dtype != np.float32 or truth.dtype != np.float32
        or not np.isfinite(particles).all() or not np.isfinite(truth).all()
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Invalid source momenta or labels")
    keep = particles[:, :, 0] > 0
    if not keep.any(axis=1).all() or particles[~keep].any():
        raise ValueError("Unexpected empty jet or nonzero padding")
    p2 = np.square(particles[:, :, 1:3], dtype=np.float64).sum(2)
    p2[~keep] = -1.
    order = np.argsort(-p2, axis=1, stable=True)[:, :3]
    leading = np.take_along_axis(particles, order[:, :, None], axis=1)
    return {
        "three": tuples(leading), "lead": tuples(leading[:, 0]), "truth": tuples(truth),
        "available": (labels == 1) & (truth[:, 0] > 0), "nonzero_truth": (truth != 0).any(1),
        "wrong_lead": order[:, 0] != 0, "wrong_three": (order != np.arange(3)).any(1),
    }


def identities(keys, present=None):
    """Return each group's first global row, with −1 only for absent identities.

    https://numpy.org/doc/stable/reference/generated/numpy.unique.html
    """
    selected = np.arange(len(keys)) if present is None else np.flatnonzero(present)
    ids = np.full(len(keys), -1, dtype="<i4")
    _, indices, inverse = np.unique(keys[selected], return_index=True, return_inverse=True)
    ids[selected] = selected[indices][inverse]
    return ids


def masks(groups, y):
    """Never allow a deleted copy to make another copy eligible under a different key."""
    if set(groups) != set(KEYS) or y.ndim != 1 or not np.isin(y, (0, 1)).all():
        raise ValueError("Expected four partitions of the same binary data")
    row = np.arange(len(y))
    keep = np.ones(len(y), dtype=bool)
    result = {}
    for key in KEYS:
        first = groups[key]
        if (
            first.shape != row.shape or first.dtype.kind != "i" or (first > row).any()
            or (first < (-1 if key == "truth" else 0)).any()
            or (key == "truth" and (first[y == 0] >= 0).any())
        ):
            raise ValueError("Impossible group index or truth on a background row")
        valid = first[first >= 0]
        if not np.array_equal(first[valid], valid):
            raise ValueError("Expected a direct reference to the first occurrence")
        keep = keep & ((first < 0) | (first == row))
        result[key] = keep
    return result


def counts(first, y, sizes, retained):
    """Count matching later rows. Within-file repeats can also match earlier files."""
    if len(sizes) != len(SPLITS) or sum(sizes) != len(y):
        raise ValueError("Missing or repeated split")
    boundaries = np.cumsum(sizes)[:-1]
    result = {"conflicting_keys": int(np.intersect1d(
        first[(y == 0) & (first >= 0)], first[(y == 1) & (first >= 0)]
    ).size)}
    earlier = {}
    for name, ids in zip(SPLITS, np.split(np.arange(len(y)), boundaries), strict=True):
        ids = ids[first[ids] >= 0]
        keys = first[ids]
        groups = np.unique(keys)
        result[name+"_available"] = int(len(keys))
        result[name+"_repeats"] = int(len(keys)-len(groups))
        result[name+"_extra"] = int((retained[ids] & (keys != ids)).sum())
        for previous, other in earlier.items():
            result[previous+"_"+name] = int(np.isin(keys, other).sum())
        earlier[name] = groups
    return result


def score(y, logits, keep):
    """Re-score only saved raw outputs. No training or calibration uses a new mask."""
    if keep.dtype != bool or keep.shape != y.shape or any(z.shape != y.shape for z in logits.values()):
        raise ValueError("Incompatible panel or score shapes")
    labels = y[keep]
    result = {"class_counts": np.bincount(labels.astype(int), minlength=2).tolist()}
    if min(result["class_counts"]) < 2:
        return result
    values, losses = {}, {}
    for key, raw in logits.items():
        z = raw[keep]
        metrics = independent_metrics(labels, z, 1.)
        values[key] = {k: metrics[k] for k in ("accuracy", "roc_auc", "nll", "r50", "r30")}
        losses[key] = np.logaddexp(0., np.where(labels == 1, -z, z))
    paired = {k: paired_loss(losses["M2v3"]-losses[k], labels) for k in losses if k != "M2v3"}
    for k, item in paired.items():
        if abs(values["M2v3"]["nll"] - values[k]["nll"] - item["estimate"]) > 1e-12:
            raise ValueError("Loss differences disagree")
    return {**result, "values": values, "paired": paired}
