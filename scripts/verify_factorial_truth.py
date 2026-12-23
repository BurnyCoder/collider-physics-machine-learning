"""Lock one stricter subset of the early Top validation rows, or replay it from public arrays."""

import argparse
import logging
from pathlib import Path

import numpy as np

from collider_ml.evaluation.control_records import save_arrays
from collider_ml.evaluation.evidence import digest
from collider_ml.evaluation.factorial_inputs import PARTS, verified_inputs
from collider_ml.evaluation.factorial_truth import ARCHIVE, RECORD, exposure, provenance, verified
from collider_ml.evaluation.source_momenta import identities
from collider_ml.publication.data import read
from collider_ml.utils import atomic_write_json


def prepare(folder, locked):
    """Reuse the schema and MD5 checks, limiting the source scan to training and validation."""
    from audit_source_overlap import source

    meta, rows, labels = locked
    known = read("_split_audit")["top"]
    parts = []
    for split in PARTS:
        logging.info("Checking the original %s file", split)
        parts.append(source(folder/(split+".h5"), labels[split], known))
    available = np.concatenate([p["available"] for p in parts])
    if not np.array_equal(available, np.concatenate([p["nonzero_truth"] for p in parts])):
        raise ValueError("Unexpected truth data on a jet without a signal key")
    first = identities(np.concatenate([p["truth"] for p in parts]), available)
    distance = np.where(first < 0, -1, np.arange(len(first))-first).astype("<i4")
    keep, result = exposure(distance, rows, labels)
    save_arrays(ARCHIVE, distance=distance, keep=keep)
    if not RECORD.exists():
        atomic_write_json(RECORD, {"sha256": digest(ARCHIVE), "source": provenance(meta), "exposure": result})


def cross_check(folder, locked, keep, result):
    """Reconstruct each match from Python tuples, including membership in the actual order."""
    from verify_truth_groups import lookup

    meta, rows, labels = locked
    distance = lookup(folder, provenance(meta)["source_md5"], PARTS)
    with np.load(ARCHIVE, allow_pickle=False) as data:
        np.testing.assert_array_equal(distance, data["distance"])
    pos = rows["panel"].astype(int) + len(labels["train"])
    np.testing.assert_array_equal(keep, distance[pos] <= 0)
    earlier = [int(i-distance[i]) for i in pos if distance[i] > 0]
    matches = sum(i < len(labels["train"]) for i in earlier)
    if matches != result["removed_train"] or len(earlier)-matches != result["removed_val"]:
        raise ValueError("Wrong validation exclusion reason")
    for order, record in zip(rows["order"], result["seeds"], strict=True):
        ids = [i-int(distance[i]) for i in order.tolist() if distance[i] >= 0]
        groups = set(ids)
        if (
            len(ids)-len(groups) != record["train_repeats"]
            or sum(i in groups for i in earlier) != record["shared"]
        ):
            raise ValueError("Training sample exposure differs")
    logging.info("Independent dictionary grouping and all seed intersections agree")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Directory holding the original train.h5 and val.h5")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    locked = verified_inputs()
    if args.source:
        prepare(args.source, locked)
    keep, result = verified(locked)
    if args.source:
        cross_check(args.source, locked, keep, result)
    logging.info("Verified %d of %d rows on the common subset, %s", keep.sum(), len(keep), result)


if __name__ == "__main__":
    main()
