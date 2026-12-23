"""Recheck the source and converted arrays for the fixed-width QG follow-up.

The test data are used here only for split and identity checks. No predictions,
classifiers or selection. The fit itself loads only training and validation.
"""

import argparse
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from audit_splits import RECORDS, audit

from collider_ml.data.datasets import CSRJetDataset
from collider_ml.evaluation.evidence import SPLITS, digest
from collider_ml.evaluation.qg_order import columns
from collider_ml.pipeline import _panel_digest
from collider_ml.publication.data import RESULTS, read
from collider_ml.utils import atomic_write_json, load_project_env


def training_columns(root):
    """Lock the training labels and lengths to the full input identity verified earlier."""
    data = CSRJetDataset.from_csr_h5(root / "csr/train.csr.h5", max_constituents=128)
    if _panel_digest(data) != read("qg_followup/inputs")["panels"]["train"]:
        raise ValueError("Unverified QG training source")
    locked = columns(data.labels, data.jet_lengths())
    target = RESULTS / "qg_followup/training_columns.json"
    if target.exists() and read("qg_followup/training_columns") != locked:
        raise ValueError("Keep the original row-level targets and counts")
    atomic_write_json(target, locked)
    logging.info("Verified %d ordered labels and capped lengths", locked["size"])


def main():
    """Verify every file, PID, charge, momentum and class before binding the fit."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-only", action="store_true", help="Repeat the ordered training column check")
    parser.add_argument("--raw-dir", type=Path, help="Override the raw directory when the CSR cache is separate")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    root = Path(load_project_env()["DATA_DIR"]) / "qg_exp"
    if args.training_only:
        training_columns(root)
        return
    history = read("_split_audit")["qg_exp"]
    prior = RESULTS / "frozen/qg_exp.npz"
    if digest(prior) != history["panel_sha256"]:
        raise ValueError("Archived QG membership does not match the split audit")
    with TemporaryDirectory() as work:
        observed = audit(root, RECORDS["qg_exp"], raw_dir=args.raw_dir, output=Path(work))
        # Compare arrays separately from ZIP metadata and compression choices.
        with np.load(Path(work) / "qg_exp.npz") as fresh, np.load(prior) as original:
            if set(fresh.files) != set(original.files):
                raise ValueError("Missing or unexpected membership columns")
            for name in fresh.files:
                np.testing.assert_array_equal(fresh[name], original[name])
            if not fresh["test_keep"].all() or not fresh["val_keep"].all():
                raise ValueError("The plan assumes no identified overlaps or repeats in QG evaluation")
        observed["panel_sha256"] = digest(prior)
        if observed != history:
            raise ValueError("Input source or split scan differs from the original audit")

    panels = {}
    replay = read("replay/M4a")
    for split in SPLITS:
        data = CSRJetDataset.from_csr_h5(root / "csr" / (split + ".csr.h5"), max_constituents=128)
        panels[split] = _panel_digest(data)
        if data.extra_scalar_dim != 6 or (split != "train" and panels[split] != replay[split]["panel_sha256"]):
            raise ValueError(f"{split} does not match the QG design")
        logging.info("Bound %d ordered %s jets", len(data), split)
        del data
    result = {"split_audit_sha256": digest(RESULTS / "_split_audit.json"), "panels": panels}
    path = RESULTS / "qg_followup/inputs.json"
    if path.exists() and read("qg_followup/inputs") != result:
        raise ValueError("Preserve the published source identities")
    atomic_write_json(path, result)
    training_columns(root)


if __name__ == "__main__":
    main()
