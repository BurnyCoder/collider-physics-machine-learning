"""Evidence shared by the validation-only fits, assessment and CPU reproduction.

Use the commands in docs/reproducibility.md. Reused row orders, permutations
and labels must agree elementwise before two runs can be compared.
"""

import hashlib
from pathlib import Path

import numpy as np

from collider_ml.publication.data import RESULTS, read

from .controls import SIZE, STEPS, assessment_indices, selection
from .evidence import binary_scores, digest, independent_metrics

DIRECTORY = RESULTS / "controls"


def save_arrays(path: Path, **arrays):
    """Make a new archive atomically or check all members of an existing one."""
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if set(saved.files) != set(arrays) or any(
                saved[k].dtype != v.dtype or not np.array_equal(saved[k], v)
                for k, v in arrays.items()
            ):
                raise ValueError(f"{path.name} already has different data")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as target:
        np.savez_compressed(target, **arrays)
    tmp.replace(path)


def load_arrays(path, expected):
    """Read only inert numerical arrays from a digest-bound archive."""
    if digest(path) != expected:
        raise ValueError(f"Unknown bytes in {path.name}")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def inputs():
    """Retrieve validation and training labels verified from the original raw data."""
    meta = read("controls/inputs")
    raw = load_arrays(DIRECTORY / "inputs.npz", meta["inputs_sha256"])
    ids = assessment_indices(raw["val_keep"])
    if (
        not np.array_equal(ids, raw["assessment"])
        or int(ids[-1]) != meta["assessment_last_index"]
        or int(raw["val_keep"][:SIZE].sum()) != meta["selection_retained"]
        or len(raw["val"]) != len(raw["val_keep"])
    ):
        raise ValueError("Invalid A/B boundary or validation evidence")
    return meta, raw


def trace_statistics(labels, order, perm, perm_seed, expected):
    """Check all assigned targets and separately describe the rows used by the loss."""
    if (
        order.ndim != 1
        or order.dtype.kind not in "ui"
        or len(order) != expected
        or order.min() < 0
        or order.max() >= len(labels)
        or len(np.unique(order)) != expected
        or perm.dtype.kind not in "ui"
        or not np.array_equal(perm, np.random.default_rng(perm_seed).permutation(len(labels)))
    ):
        raise ValueError("Incomplete, repeated or misassigned training trace")
    shuffled = labels[perm]

    def compare(truth, assigned):
        return {
            "n": len(truth),
            "true_positive_count": int(truth.sum()),
            "assigned_positive_count": int(assigned.sum()),
            "agreement": float(np.mean(truth == assigned)),
            "correlation": float(np.corrcoef(truth, assigned)[0, 1]),
            "assigned_sha256": hashlib.sha256(np.ascontiguousarray(assigned)).hexdigest(),
        }

    return {"full": compare(labels, shuffled), "consumed": compare(labels[order], shuffled[order])}


def selection_record(y, keep, logits):
    """Record the A decision, filtered sensitivity, and untrained prefix measured before any B decision."""
    if logits.shape != (len(STEPS), len(y), 2) or keep.shape != y.shape or keep.dtype != bool:
        raise ValueError("Incomplete selection panel")
    z = binary_scores(logits[0, :1024])
    return {
        "selected": selection(y, logits),
        "filtered_selected": selection(y[keep], logits[:, keep]),
        "positive_count": int(y.sum()),
        "prefix_auc": independent_metrics(y[:1024], z, 1.0)["roc_auc"],
        "prefix_log_odds_sd": float(z.std()),
        "states": {
            str(step): {
                "roc_auc": independent_metrics(y, a, 1.0)["roc_auc"],
                "filtered_auc": independent_metrics(y[keep], a[keep], 1.0)["roc_auc"],
            }
            for step, a in zip(STEPS, logits, strict=True)
        },
    }
