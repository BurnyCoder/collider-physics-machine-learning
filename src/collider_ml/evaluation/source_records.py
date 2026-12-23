"""Reproduce the Top partial-overlap sensitivity from public group indices alone."""

import numpy as np

from collider_ml.publication.data import COHORT, RESULTS, read

from .control_records import check_numbers, inputs, load_arrays
from .direct import sources
from .evidence import SPLITS
from .source_momenta import KEYS, OBSERVATIONS, counts, masks, score

ARCHIVE = RESULTS / "frozen/top_source_groups.npz"
RECORD = RESULTS / "_source_overlap.json"


def references():
    """Recover every label without distributing generator truth momenta."""
    meta, control = inputs()
    test, logits, hashes = sources()
    np.testing.assert_array_equal(control["val"], test["val_y"])
    np.testing.assert_array_equal(control["val_keep"], test["val_keep"])
    return [control["train"], control["val"], test["test_y"]], test, logits, {
        **hashes, "training_labels": meta["inputs_sha256"], "raw": read("_split_audit")["top"]["source_md5"],
    }


def restore(data, y):
    """Distances from first occurrence compress sparse repeats. Missing truth stays −1."""
    if set(data) != {*KEYS, *OBSERVATIONS, "ttv"} or any(v.shape != y.shape for v in data.values()):
        raise ValueError("Unexpected group archive or missing source rows")
    if (
        any(data[k].dtype != np.int32 for k in KEYS)
        or any(data[k].dtype != bool for k in OBSERVATIONS)
        or data["ttv"].dtype.kind != "i"
        or not np.array_equal(data["truth"] >= 0, data["available"])
        or np.any(data["available"] & ~data["nonzero_truth"])
        or np.any(data["wrong_lead"] & ~data["wrong_three"])
    ):
        raise ValueError("Group storage or observation flags changed")
    row = np.arange(len(y))
    groups = {}
    for key in KEYS:
        distance = data[key]
        if (distance < (-1 if key == "truth" else 0)).any() or (distance > row).any():
            raise ValueError("Invalid distance to the earliest matching row")
        groups[key] = np.where(distance >= 0, row-distance, -1)
    return groups


def summarize(data):
    """Require the original order, full-input groups and exact validation/test masks."""
    panels, test, logits, hashes = references()
    sizes = list(map(len, panels))
    y = np.concatenate(panels)
    groups = restore(data, y)
    keep = masks(groups, y)
    stats = {k: counts(g, y, sizes, keep["full"]) for k, g in groups.items()}
    blocks = np.split(np.arange(len(y)), np.cumsum(sizes)[:-1])
    raw = {}
    for k, ids in zip(SPLITS, blocks, strict=True):
        ttv, n = np.unique(data["ttv"][ids], return_counts=True)
        raw[k] = {"ttv": {str(i): int(j) for i, j in zip(ttv, n, strict=True)},
                  "n": int(len(ids)), "classes": np.bincount(y[ids], minlength=2).tolist()}
        for name in OBSERVATIONS:
            raw[k][name] = np.bincount(y[ids][data[name][ids]], minlength=2).tolist()
        stats["full"][k+"_retained"] = int(keep["full"][ids].sum())
        if k != "train":
            np.testing.assert_array_equal(keep["full"][ids], test[k+"_keep"])
    check_numbers(read("_split_audit")["top"]["exact"], stats["full"])
    np.testing.assert_array_equal(groups["full"][blocks[-1]] < sizes[0], test["test_train"])
    # Rescore a mask once when several policies keep exactly the same rows.
    cache = {}
    scores, excluded = {}, {}
    for name, mask in keep.items():
        subset = mask[blocks[-1]]
        identity = subset.tobytes()
        if identity not in cache:
            cache[identity] = score(panels[-1], logits, subset)
        scores[name] = cache[identity]
        excluded[name] = {
            k: int((keep["full"][ids] & ~mask[ids]).sum())
            for k, ids in zip(SPLITS, blocks, strict=True)
        }
    # Reconciliation with the earlier filtered report includes every raw endpoint.
    saved = read("_score_audit")["runs"]
    for key, values in scores["full"]["values"].items():
        check_numbers(values, saved[COHORT[key][0]]["filtered"])
    return {"inputs": hashes, "coverage": raw, "groups": stats, "additional": excluded, "panels": scores}


def first_seen(full, truth, sizes):
    """Partition newly detected matches by first occurrence, disjointly across files."""
    i = np.arange(len(truth))
    first = i-truth
    available = truth >= 0
    frequencies = np.bincount(first[available])
    boundaries = np.cumsum(sizes)[:-1]
    origins = {}
    for k, ids in zip(SPLITS, np.split(i, boundaries), strict=True):
        extra = ids[(full[ids] == 0) & (truth[ids] > 0)]
        counts = np.bincount(np.searchsorted(boundaries, first[extra], side="right"), minlength=len(SPLITS))
        origins[k] = dict(zip(SPLITS, counts.tolist(), strict=True))
    return {"origins": origins, "distinct": int(np.count_nonzero(frequencies)),
            "max_group": int(frequencies.max(initial=0))}


def verified():
    """Check all memberships and metrics. Do not copy point estimates into the publication."""
    saved = read("_source_overlap")
    data = load_arrays(ARCHIVE, saved["sha256"])
    report = summarize(data)
    if saved["inputs"] != report["inputs"]:
        raise ValueError("Underlying momentum groups or source files differ")
    for key in ("coverage", "groups", "additional", "panels"):
        check_numbers(report[key], saved[key])
        check_numbers(saved[key], report[key])
    sizes = [report["coverage"][s]["n"] for s in SPLITS]
    extra = first_seen(data["full"], data["truth"], sizes)
    if any(sum(extra["origins"][s].values()) != report["additional"]["truth"][s] for s in SPLITS):
        raise ValueError("Inconsistent matches to signal truth")
    extra["same_groups"] = all(np.array_equal(data["full"], data[k]) for k in ("lead", "three"))
    return {**report, **extra}
