"""Verify the control inputs against Zenodo and derive the frozen validation panels.

Run once before the fits. Read only the original train and validation files. The
full source scan is in scripts/audit_splits.py. NumPy's lazy NpzFile reads only
the two named validation members of the earlier evidence archive.
"""

import hashlib
import logging
from pathlib import Path

import numpy as np
from audit_splits import verify_split

from collider_ml.data.datasets import CSRJetDataset
from collider_ml.evaluation.control_records import DIRECTORY, save_arrays
from collider_ml.evaluation.controls import SIZE, assessment_indices
from collider_ml.evaluation.evidence import digest, exclusion_masks
from collider_ml.pipeline import _panel_digest
from collider_ml.publication.data import RESULTS, read
from collider_ml.utils import atomic_write_json, load_project_env


def verify():
    """Recreate the mask, bind the converted inputs and save source truth separately."""
    root = Path(load_project_env()["DATA_DIR"]) / "top"
    prior = read("_split_audit")["top"]
    keys, labels, out = [], {}, {"panel": {}}
    for split in ("train", "val"):
        logging.info("Checking the original Top %s rows against the converted data", split)
        exact, rounded, _, y, _, _ = verify_split(
            root, split, [split + ".h5"], prior["source_md5"], None
        )
        if hashlib.sha256(exact).hexdigest() != prior["splits"][split]["ordered_p4_sha256"]:
            raise ValueError(f"{split} differs from the original audit")
        labels[split] = y.astype("u1")
        keys.append(rounded)
        # Bind ordered arrays, not HDF5 metadata or the choice of compression.
        data = CSRJetDataset.from_csr_h5(root / "csr" / f"{split}.csr.h5")
        if data.extra_flat is not None:
            raise ValueError("The Top control has no extra input channels")
        out["panel"][split] = _panel_digest(data)
        del data

    selection = CSRJetDataset.from_csr_h5(root / "csr" / "val.csr.h5", max_jets=SIZE)
    out["panel"]["selection"] = _panel_digest(selection)
    keep = exclusion_masks(keys, splits=("train", "val"))[0][1]
    ids = assessment_indices(keep)
    frozen = RESULTS / "frozen" / "top.npz"
    if digest(frozen) != prior["panel_sha256"]:
        raise ValueError("Unrecognized mask archive")
    with np.load(frozen, allow_pickle=False) as archive:
        np.testing.assert_array_equal(labels["val"], archive["val_y"])
        np.testing.assert_array_equal(keep, archive["val_keep"])
    if (
        np.isin(keys[1][ids], keys[0]).any()
        or np.isin(keys[1][ids], keys[1][:SIZE]).any()
        or len(np.unique(keys[1][ids])) != SIZE
    ):
        raise ValueError("Assessment overlaps training, A or itself")
    path = DIRECTORY / "inputs.npz"
    save_arrays(path, **labels, val_keep=keep, assessment=ids)
    out.update(
        inputs_sha256=digest(path),
        size=SIZE,
        selection_retained=int(keep[:SIZE].sum()),
        assessment_last_index=int(ids[-1]),
    )
    target = DIRECTORY / "inputs.json"
    if target.exists() and read("controls/inputs") != out:
        raise ValueError("Different input definition. Preserve the published record.")
    atomic_write_json(target, out)
    logging.info("Bound %s and verified the assessment row identities", path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    verify()
