"""Verify the frozen development panel without opening the test split or its predictions."""

import hashlib

import numpy as np

from collider_ml.publication.data import read

from .control_records import inputs, load_arrays
from .evidence import digest, exclusion_masks
from .factorial import DIRECTORY, PLAN, SEEDS, SIZE, START, TEMPLATE, VISITS
from .generator_inputs import CHECKS

PARTS = ("train", "val")


def lock_rows(keys, val_keep, *, start=START, size=SIZE):
    """Define membership on rounded jets and check that all alternative keys agree."""
    if set(keys) != set(CHECKS) or val_keep.dtype != bool or val_keep.ndim != 1:
        raise ValueError("Need all four sets of jet keys and a binary validation mask")
    if size <= 0 or start < 0:
        raise ValueError("Invalid panel size or starting index")
    rows = np.flatnonzero(val_keep)
    panel = rows[rows >= start][:size]
    if len(panel) != size:
        raise ValueError("Insufficient independent validation rows")
    eligible, info = None, {}
    for mode in ("rounded", "exact", "capped_rounded", "capped_exact"):
        (train, val), info[mode] = exclusion_masks(keys[mode], splits=PARTS)
        if eligible is None:
            eligible = np.flatnonzero(train)
        if (
            not np.array_equal(eligible, np.flatnonzero(train)) or not np.array_equal(val, val_keep)
            or not val[panel].all()
        ):
            raise ValueError("Ambiguous training copies or validation matches")
    return eligible, panel, info


def order_for(eligible, seed, *, size=VISITS):
    """Draw once without replacement and use the exact same order in every arm.

    https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.permutation.html
    """
    if (
        eligible.dtype.kind not in "ui" or eligible.ndim != 1 or len(eligible) < size or size <= 0
        or eligible[0] < 0 or eligible[-1] > np.iinfo(np.uint32).max
        or np.any(eligible[1:] <= eligible[:-1])
    ):
        raise ValueError("Expected distinct ascending source indices")
    return np.random.default_rng(seed).permutation(eligible)[:size].astype(np.uint32)


def source_ids():
    """Bind the plan, YAML, panel verification and implementation-independent row rules."""
    return {
        "plan_sha256": digest(PLAN),
        # Git may have changed the line endings of YAML when checking it out.
        "template_sha256": hashlib.sha256(TEMPLATE.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "control_inputs": read("controls/inputs")["inputs_sha256"],
        "start": START, "size": SIZE, "seeds": list(SEEDS), "visits": VISITS,
    }


def restore(uncapped, changes, labels):
    """Require the original order of every jet and allow cap changes only at recorded rows."""
    keys = {k: [] for k in CHECKS}
    prior = read("_split_audit")["top"]["splits"]
    for part in PARTS:
        size = len(labels[part])
        over = changes[part+"_over"]
        if (
            over.dtype.kind not in "ui" or not np.array_equal(np.unique(over), over)
            or (len(over) and (over[0] < 0 or over[-1] >= size))
        ):
            raise ValueError("Invalid truncated rows")
        for mode in ("exact", "rounded"):
            x = uncapped[mode][part]
            if x.shape != (size,) or x.dtype != "V16":
                raise ValueError("Missing or invalid jet keys")
            if mode == "exact" and hashlib.sha256(x).hexdigest() != prior[part]["ordered_p4_sha256"]:
                raise ValueError("Top jet order changed")
            capped = x.copy()
            patch = changes[part+"_capped_"+mode]
            if patch.shape != over.shape or patch.dtype != x.dtype:
                raise ValueError("Invalid post-cap fingerprints")
            capped[over] = patch
            keys[mode].append(x)
            keys["capped_"+mode].append(capped)
    return keys


def selection(uncapped, changes, labels):
    """Audit the shared panel and all requested training permutations."""
    keys = restore(uncapped, changes, labels)
    eligible, panel, counts = lock_rows(keys, labels["val_keep"])
    if (
        np.intersect1d(panel, labels["assessment"]).size or panel.min() < START
        or not set(np.unique(labels["val"][panel])) == {0, 1}
    ):
        raise ValueError("Overlapping, incomplete or single-class assessment")
    orders = np.stack([order_for(eligible, seed) for seed in SEEDS])
    return {"panel": panel, "eligible": eligible, "order": orders}, counts


def verified_inputs(*, recheck_keys=False):
    """Validate metadata and scores' support. Full replay recomputes all overlap joins."""
    meta, labels = inputs()
    record = read("early_top/inputs")
    if record["source"] != source_ids() or record["panels"] != meta["panel"]:
        raise ValueError("Changed source or preregistered grid")
    files = record["arrays"]
    rows = load_arrays(DIRECTORY/"inputs.npz", files["inputs"])
    panel = np.flatnonzero(labels["val_keep"][START:])[:SIZE]+START
    eligible = rows["eligible"]
    if (
        len(panel) != SIZE or not np.array_equal(rows["panel"], panel)
        or eligible.dtype.kind not in "iu" or len(eligible) != record["eligible"]
        or eligible.min() < 0 or eligible.max() >= len(labels["train"])
        or rows["order"].dtype != np.uint32 or rows["order"].shape != (len(SEEDS), VISITS)
        or record["class_counts"] != np.bincount(labels["val"][panel]).tolist()
        or record["training_counts"] != np.bincount(labels["train"][eligible]).tolist()
        or int(panel[-1]) != record["last"]
    ):
        raise ValueError("Invalid development panel or training order")
    for seed, order in zip(SEEDS, rows["order"], strict=True):
        np.testing.assert_array_equal(order, order_for(eligible, seed))
    if recheck_keys:
        uncapped = {k: load_arrays(DIRECTORY/(k+".npz"), files[k]) for k in ("exact", "rounded")}
        resolved, counts = selection(uncapped, rows, labels)
        if counts != record["overlap"]:
            raise ValueError("Validation identities do not reproduce")
        for k, v in resolved.items():
            np.testing.assert_array_equal(v, rows[k])
    return record, rows, labels
