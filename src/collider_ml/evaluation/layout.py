"""Diagnose two validation passes without fitting anything or examining a new test sample.

See reports/reviews/validation-layout-plan.md. The treatment changes the row slot,
masked tensor length or locations of the three references. Physical jet inputs remain fixed.
"""

import numpy as np
import torch
from scipy.special import expit

from collider_ml.data.datasets import LengthSortedBatchSampler
from collider_ml.training.cuda_graphs import DEFAULT_EVAL_BUCKETS

from .evidence import binary_scores

BATCH = 64
CATEGORIES = ("Fixed", "References", "Length (<32)", "Length (≥32)", "Both")
INPUTS = ("fourmomenta", "scalars", "mask", "is_spurion")


def batch_layout(lengths, features):
    """Match JetCollator, evaluate_loader and BucketedCUDAGraphEvalRunner in validation order."""
    sizes = np.asarray(lengths)
    if (sizes.ndim != 1 or sizes.dtype.kind not in "ui" or not len(sizes) or len(sizes) % BATCH
            or not 0 <= features <= len(sizes) or sizes.min() < 1 or sizes.max() > 128):
        raise ValueError("Expected complete QG batches of nonempty capped jets")
    # Explicit Python stable sort also checks the production sampler's tie order.
    order = np.array(sorted(range(len(sizes)), key=sizes.__getitem__)).reshape(-1, BATCH)
    np.testing.assert_array_equal(order, list(LengthSortedBatchSampler(sizes, BATCH)))
    start = sizes[order].astype(int).max(axis=1)
    padded = ((start + 3 + 7) // 8) * 8
    graph = np.asarray(DEFAULT_EVAL_BUCKETS)
    actual = np.where((order < features).any(axis=1), padded, graph[np.searchsorted(graph, padded)])
    record = np.empty((len(sizes), 3), dtype=np.int16)
    record[order] = np.stack(np.broadcast_arrays(start[:, None], actual[:, None], np.arange(BATCH)), axis=-1)
    return record


def categories(pre, post):
    """Use the declared order. Each group can contain changes of row position."""
    ref, size = (pre[:, :2] != post[:, :2]).T
    return np.select([ref & size, ref, size & (post[:, 1] < 32), size], [4, 1, 2, 3], 0)


def select(group, delta):
    """Append the seeded draws after the largest absolute changes in each stratum."""
    if len(group) != len(delta) or not np.isfinite(delta).all() or not np.isin(group, range(len(CATEGORIES))).all():
        raise ValueError("Incomplete panel or invalid change")
    rng = np.random.default_rng(42)
    selections = []
    for i in range(len(CATEGORIES)):
        rows = np.flatnonzero(group == i)
        first = rows[np.argsort(-np.abs(delta[rows]), kind="stable")[:16]]
        others = np.setdiff1d(rows, first)
        selections += [first, rng.choice(others, min(len(others), 16), replace=False)]
    return np.concatenate(selections)


def four_shapes(pre, post):
    """Move references only after reserving enough slots for the larger batch."""
    a, left, _ = pre
    b, right, _ = post
    width = max(left, right)
    return (a, left), (a, width), (b, width), (b, right)


def repeated_batch(base, start, width, device, dtype):
    """Copy one collated input. Labels and indices are intentionally unavailable to the network."""
    start, width = int(start), int(width)
    n = int(base["mask"].sum()) - 3
    if n < 1 or base["mask"].shape[0] != 1 or start < n or width < start+3 or width > 136:
        raise ValueError("Invalid reference positions")
    if not base["is_spurion"][0, n:n+3].all() or not base["mask"][0, :n+3].all():
        raise ValueError("Unexpected original layout")
    result = {}
    for key in INPUTS:
        data = base[key]
        target = dtype if data.is_floating_point() else data.dtype
        row = torch.zeros((1, width, *data.shape[2:]), dtype=target)
        row[:, :n] = data[:, :n]
        row[:, start:start+3] = data[:, n:n+3]
        result[key] = row.to(device).expand(BATCH, *row.shape[1:]).contiguous()
    return result


def changes(a, b):
    """Report exact logit discrepancies separately from changes in probability or decision."""
    if (a.ndim != 2 or a.shape != b.shape or a.shape[1] != 2 or not a.size
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Invalid binary predictions")
    left, right = binary_scores(a), binary_scores(b)
    dp = np.abs(expit(left) - expit(right))
    return dict(n=len(a), changed=int(np.any(a != b, axis=1).sum()),
                flips=int(np.sum((left >= 0) != (right >= 0))), maximum=float(dp.max()), mean=float(dp.mean()))


def slot_contrasts(z, before, after):
    """Follow the declared single-variable path at the new slot. Retain all other slots for checks."""
    if (z.shape != (len(before), 4, BATCH, 2) or before.shape != after.shape or not np.isfinite(z).all()
            or np.min([before, after]) < 0 or np.max([before, after]) >= BATCH):
        raise ValueError("Invalid slot evidence")
    i = np.arange(len(before))
    prob = expit(z[..., 1].astype(float) - z[..., 0])
    path = [z[i, 0, before], *(z[i, j, after] for j in range(4))]
    names = ("slot", "extend", "move", "shrink")
    return {
        "slot_range": float(np.ptp(prob, axis=2).max()),
        "complete": changes(path[0], path[-1]),
        **{name: changes(path[j], path[j+1]) for j, name in enumerate(names)},
    }
