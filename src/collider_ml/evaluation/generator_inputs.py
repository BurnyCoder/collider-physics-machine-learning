"""Membership checks for the external QG sample. See reports/reviews/generator-plan.md."""

import hashlib

import numpy as np

from collider_ml.publication.data import RESULTS, read

from .control_records import load_arrays
from .evidence import SPLITS, exclusion_masks, fingerprints
from .qg_followup import DIRECTORY
from .qg_records import input_record

DOMAINS = (*SPLITS, "herwig")
CHECKS = ("exact", "rounded", "capped_exact", "capped_rounded")
# https://zenodo.org/records/3066475, version 1. No 'withbc' files.
FILES = {
    "QG_jets_herwig_18.npz": (100725770, "6339009c2f5e06ac3c7b2ddade3b3e68"),
    "QG_jets_herwig_19.npz": (100986663, "efdec3aa9194e835f2773be6fb424054"),
}


def exclusion_union(groups):
    """Exclude any Herwig repeat or match to training, validation or test under any definition."""
    if set(groups) != set(CHECKS):
        raise ValueError("Check both precisions before and after the cap")
    sizes = [len(k) for k in groups["exact"]]
    report = {}
    keep = np.ones(sizes[-1], dtype=bool)
    for name in CHECKS:
        keys = groups[name]
        if len(keys) != len(DOMAINS) or [len(k) for k in keys] != sizes:
            raise ValueError("Inconsistent QG panels")
        masks, report[name] = exclusion_masks(keys, DOMAINS)
        if not all(m.all() for m in masks[:-1]):
            raise ValueError("Pythia sample changed or has additional overlap")
        keep &= masks[-1]
    return keep, report


def membership(data):
    """Hash unordered momentum tuples on the actual pre-cap and post-cap input sets."""
    rows = len(data)
    if data.p4_flat is None or data.max_constituents != 128 or data.feature_perm is not None:
        raise ValueError("Use the original inputs and cap")
    exact, rounded = [], []
    for lo in range(0, rows, 10_000):
        offsets = data.offsets[lo:lo+10_001]
        x = data.p4_flat[offsets[0]:offsets[-1]]
        a, b = fingerprints(x, offsets-offsets[0])
        exact.append(a)
        rounded.append(b)
    names = dict(exact=np.concatenate(exact), rounded=np.concatenate(rounded))
    over = np.flatnonzero(np.diff(data.offsets) > data.max_constituents)
    sparse = {"over": over}
    for key in ("exact", "rounded"):
        sparse["capped_"+key] = np.empty(len(over), dtype="V16")
    for j, i in enumerate(over):
        p4 = data.get_p4_slice(i)
        a, b = fingerprints(p4, np.array([0, len(p4)]))
        sparse["capped_exact"][j], sparse["capped_rounded"][j] = a[0], b[0]
    return names, sparse


def restore_keys(uncapped, changes):
    """Store only changed entries for capped inputs. No label or PID contributes to a key."""
    tables = {name: [] for name in CHECKS}
    audit = read("_split_audit")["qg_exp"]["splits"]
    for part in DOMAINS:
        idx = changes[part+"_over"]
        for name in ("exact", "rounded"):
            original = uncapped[name][part]
            expected = sum(audit[part]["class_counts"]) if part != "herwig" else 200_000
            if (
                original.shape != (expected,) or original.dtype != "V16"
                or idx.dtype.kind not in "iu" or not np.array_equal(idx, np.unique(idx))
                or (len(idx) and (idx.min() < 0 or idx.max() >= expected))
            ):
                raise ValueError("Unexpected rows for comparison")
            if part != "herwig" and name == "exact":
                if hashlib.sha256(original.tobytes()).hexdigest() != audit[part]["ordered_p4_sha256"]:
                    raise ValueError("Different Pythia jet order")
            capped = original.copy()
            patch = changes[part+"_capped_"+name]
            if patch.shape != idx.shape or patch.dtype != original.dtype:
                raise ValueError("Invalid cap adjustment")
            capped[idx] = patch
            tables[name].append(original)
            tables["capped_"+name].append(capped)
    return tables


def verified_inputs(*, recheck_keys=False):
    """Check all saved sources. Full CPU recomputation also redoes every overlap join."""
    report = read("qg_followup/herwig_inputs")
    if (
        report["pythia"] != input_record() or report["record"] != 3066475
        or report["source"] != {name: list(v) for name, v in FILES.items()}
    ):
        raise ValueError("Unknown input origin for Herwig")
    arrays = report["arrays"]
    sample = load_arrays(DIRECTORY/"herwig_inputs.npz", arrays["herwig_inputs"])
    pythia = load_arrays(RESULTS / "frozen/qg_exp.npz", read("_split_audit")["qg_exp"]["panel_sha256"])
    if (
        sample["keep"].shape != (200_000,) or sample["keep"].dtype != bool
        or sample["labels"].shape != (200_000,) or sample["length"].shape != (200_000,)
        or sample["length"].min() < 1 or not pythia["test_keep"].all()
        or not np.array_equal(sample["herwig_over"], np.flatnonzero(sample["length"] > 128))
    ):
        raise ValueError("Incompatible panel")
    for y in np.split(sample["labels"], 2):
        if np.bincount(y).tolist() != [50_000, 50_000]:
            raise ValueError("Unexpected class balance")
    counts = np.bincount(sample["labels"][sample["keep"]], minlength=2)
    if counts.tolist() != report["class_counts"] or counts.min() < 2:
        raise ValueError("Insufficient or inconsistent support")
    if recheck_keys:
        keys = {k: load_arrays(DIRECTORY/f"generator_{k}.npz", arrays[k]) for k in ("exact", "rounded")}
        keep, counts = exclusion_union(restore_keys(keys, sample))
        if counts != report["overlap"] or not np.array_equal(keep, sample["keep"]):
            raise ValueError("Unreproducible exclusions")
    return report, sample
