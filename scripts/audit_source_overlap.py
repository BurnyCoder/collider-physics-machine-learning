"""Derive additional Top momentum groups once, then reanalyze archived predictions offline."""

import argparse
import hashlib
import logging
import re
from pathlib import Path

import numpy as np

from collider_ml.evaluation.control_records import save_arrays
from collider_ml.evaluation.evidence import SPLITS, digest, fingerprints
from collider_ml.evaluation.source_momenta import KEYS, OBSERVATIONS, identities, partial
from collider_ml.evaluation.source_records import ARCHIVE, RECORD, references, summarize, verified
from collider_ml.publication.data import read
from collider_ml.utils import atomic_write_json


def source(path, classes, known):
    """Read the original HDF5 schema directly. The table index is never an event ID."""
    import h5py
    import hdf5plugin  # noqa: F401  # registers the original compression codecs

    if digest(path, "md5") != known["source_md5"][path.name]:
        raise ValueError(f"{path.name} differs from the original Zenodo record")
    expected = [f"{axis}_{i}" for i in range(200) for axis in ("E", "PX", "PY", "PZ")]
    expected += ["truthE", "truthPX", "truthPY", "truthPZ"]
    audit = known["splits"][path.stem]
    pieces = []
    with h5py.File(path, "r") as f:
        table = f["table/table"]
        if (
            re.findall(r"S'([^']+)'", table.attrs["values_block_0_kind"].decode()) != expected
            or re.findall(r"S'([^']+)'", table.attrs["values_block_1_kind"].decode()) != ["ttv", "is_signal_new"]
            or len(table) != len(classes)
        ):
            raise ValueError(f"Unexpected columns or size for {path.name}")
        for i in range(0, len(table), 8192):
            rows = table[i:i+8192]
            fields, meta = rows["values_block_0"], rows["values_block_1"]
            y = meta[:, 1]
            np.testing.assert_array_equal(classes[i:i+len(rows)], y)
            x = fields[:, :800].reshape(-1, 200, 4)
            valid = x[:, :, 0] > 0
            counts = valid.sum(1)
            offsets = np.concatenate(([0], np.cumsum(counts)))
            full, _ = fingerprints(x[valid], offsets)
            pieces.append({"full": full, "ttv": meta[:, 0].copy(), **partial(x, fields[:, 800:], y)})
    data = {k: np.concatenate([r[k] for r in pieces]) for k in pieces[0]}
    if hashlib.sha256(data["full"]).hexdigest() != audit["ordered_p4_sha256"]:
        raise ValueError("Original jet order changed")
    return data


def prepare(folder):
    """Keep scalar coverage and distances only. Drop the momenta after exact grouping."""
    panels, _, _, _ = references()
    known = read("_split_audit")["top"]
    parts = []
    for split, y in zip(SPLITS, panels, strict=True):
        logging.info("Checking the original %s file", split)
        parts.append(source(folder/(split+".h5"), y, known))
    data = {k: np.concatenate([p[k] for p in parts]) for k in (*OBSERVATIONS, "ttv")}
    position = np.arange(len(data["ttv"]))
    for key in KEYS:
        groups = identities(np.concatenate([p[key] for p in parts]), data["available"] if key == "truth" else None)
        data[key] = np.where(groups < 0, -1, position-groups).astype("<i4")
    report = summarize(data)
    save_arrays(ARCHIVE, **data)
    if not RECORD.exists():
        atomic_write_json(RECORD, {"sha256": digest(ARCHIVE), **report})


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Folder containing the original train.h5, val.h5 and test.h5")
    args = parser.parse_args()
    if args.source:
        prepare(args.source)
    result = verified()
    logging.info("Verified groups and fixed-panel comparisons. Extra exclusions %s", result["additional"])
