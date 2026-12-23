"""Common-subset sensitivity for the short Top fits. See reports/reviews/early-truth-plan.md."""

import hashlib

import numpy as np

from collider_ml.publication.data import ROOT, read

from .control_records import load_arrays
from .factorial import CODES, DIRECTORY, SEEDS
from .factorial_estimates import PRIMARY, contrasts
from .factorial_inputs import PARTS, verified_inputs

PLAN = ROOT / "reports/reviews/early-truth-plan.md"
ARCHIVE = DIRECTORY / "truth.npz"
RECORD = DIRECTORY / "truth.json"


def exposure(distance, rows, labels, *, seeds=SEEDS):
    """Count repeated signal groups in the sample and filter against *all* earlier rows."""
    y = np.concatenate([labels[part] for part in PARTS])
    offset = len(labels["train"])
    index = np.arange(len(y))
    if (
        distance.shape != y.shape or distance.dtype != np.dtype("<i4")
        or np.any(distance < -1) or np.any(distance > index)
        or not np.array_equal(distance >= 0, y)
    ):
        raise ValueError("Invalid signal group distances or labels")
    # Distances point directly to the earliest identical truth vector. Background lacks that key.
    first = np.where(distance >= 0, index-distance, -1)
    if np.any(distance[first[first >= 0]] != 0):
        raise ValueError("Reference must identify the first signal occurrence")
    panel = rows["panel"].astype(np.int64) + offset
    keys = first[panel]
    train = (keys >= 0) & (keys < offset)
    val = (keys >= offset) & (keys < panel)
    keep = ~(train | val)
    samples = []
    for seed, order in zip(seeds, rows["order"], strict=True):
        ids = first[:offset][order]
        signal = ids[ids >= 0]
        groups = np.unique(signal)
        shared = np.isin(keys, groups)
        if np.any(shared & keep):
            raise ValueError("Training group retained in the stricter panel")
        samples.append({
            "seed": seed, "train_repeats": len(signal)-len(groups), "shared": int(shared.sum()),
        })
    return keep, {
        "original": np.bincount(y[panel], minlength=2).tolist(),
        "kept": np.bincount(y[panel[keep]], minlength=2).tolist(),
        "removed_train": int(train.sum()), "removed_val": int(val.sum()), "seeds": samples,
    }


def sensitivity(keep, cells, *, seeds=SEEDS):
    """Report each cell on both panels. Compare directions only over matched blocks."""
    if keep.ndim != 1 or keep.dtype != bool or not keep.any():
        raise ValueError("Expected a nonempty binary validation mask")
    records, blocks = [], []
    for seed in seeds:
        full, retained = {}, {}
        for arm in CODES:
            if (seed, arm) not in cells:
                continue
            x = cells[seed, arm]
            if x.shape != keep.shape or not np.isfinite(x).all() or np.any(x < 0):
                raise ValueError("Expected a common panel of valid per-jet losses")
            full[arm] = float(x.mean(dtype=np.float64))
            retained[arm] = float(x[keep].mean(dtype=np.float64))
            records.append({"seed": seed, "arm": arm, "full": full[arm], "retained": retained[arm]})
        if len(full) == len(CODES):
            blocks.append((contrasts(full), contrasts(retained)))
    if len(records) != len(cells):
        raise ValueError("Unregistered seed or factor setting")
    effects = {}
    if blocks:
        for key in (*PRIMARY, "joint"):
            a, b = np.array([(left[key], right[key]) for left, right in blocks]).T
            effects[key] = {
                "full": a.tolist(), "retained": b.tolist(),
                "full_mean": float(a.mean()), "retained_mean": float(b.mean()),
                "changes": int((np.sign(a) != np.sign(b)).sum()),
                "changed_mean": bool(np.sign(a.mean()) != np.sign(b.mean())),
            }
    return {"cells": records, "contrasts": effects}


def provenance(meta):
    """Bind the plan and the same two source identities and permutations as the primary design."""
    known = read("_split_audit")["top"]["source_md5"]
    return {
        "plan_sha256": hashlib.sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "input_sha256": meta["arrays"]["inputs"],
        "source_md5": {k+".h5": known[k+".h5"] for k in PARTS},
    }


def verified(inputs=None):
    """Replay the common subset and per-seed exposure before reading model outcomes."""
    meta, rows, labels = inputs if inputs is not None else verified_inputs()
    record = read("early_top/truth")
    raw = load_arrays(ARCHIVE, record["sha256"])
    keep, result = exposure(raw["distance"], rows, labels)
    if (
        raw["keep"].dtype != bool or not np.array_equal(raw["keep"], keep)
        or record["source"] != provenance(meta) or record["exposure"] != result
    ):
        raise ValueError("Common validation subset does not reproduce")
    return keep, result
