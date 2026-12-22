"""Verify the rest-frame calculation on the six source splits, without model inference.

The archived prediction rows are never filtered by the physical-domain diagnostics.
See reports/reviews/input-sensitivity-plan.md for the fixed panels and definitions.
"""

import hashlib
import logging
from pathlib import Path

import h5py
import numpy as np
import torch

from collider_ml.evaluation.evidence import SPLITS, digest, fingerprints
from collider_ml.evaluation.input_domain import inspect_chunk, pair_errors
from collider_ml.publication.data import RESULTS, read
from collider_ml.utils import atomic_write_json, load_project_env


def scan(path, meta, panel=None):
    """Check split identity and aggregate raw counts, minima and test mass discrepancies."""
    seen, sample = {}, []
    ordered = hashlib.sha256()
    max_diff = 0.0
    with h5py.File(path) as f:
        offsets = f["offsets"][:]
        n = len(offsets) - 1
        if (
            n != sum(meta["class_counts"])
            or offsets[0] != 0
            or offsets[-1] != len(f["p4"])
            or np.bincount(f["labels"][:]).tolist() != meta["class_counts"]
        ):
            raise ValueError(f"{path.name} metadata mismatch")
        if panel is not None:
            np.testing.assert_array_equal(np.diff(offsets), panel["test_length"])
            np.testing.assert_array_equal(f["labels"][:], panel["test_y"])
            expected_mass = panel["test_mass"]
        for start in range(0, n, 10_000):
            stop = min(start + 10_000, n)
            block = f["p4"][offsets[start] : offsets[stop]]
            local = offsets[start : stop + 1] - offsets[start]
            ordered.update(fingerprints(block, local)[0].tobytes())
            prefix = max(0, 1024 - start) if panel is not None else 0
            stats, mass, jets = inspect_chunk(block, local, prefix=prefix)
            for k, v in stats.items():
                seen[k] = min(seen.get(k, v), v) if k.startswith("min_") else seen.get(k, 0) + v
            if panel is not None:
                diff = float(np.max(np.abs(mass - expected_mass[start:stop])))
                np.testing.assert_allclose(mass, expected_mass[start:stop], rtol=0, atol=1e-8)
                max_diff = max(max_diff, diff)
                sample.extend(jets)
    if ordered.hexdigest() != meta["ordered_p4_sha256"] or seen["capped"] != meta["over_128"]:
        raise ValueError(f"{path.name} differs from the original split check")
    seen["ordered_p4_sha256"] = ordered.hexdigest()
    if panel is not None:
        seen["max_test_mass_error_gev"] = max_diff
        seen["pairs"] = pair_errors(sample)
    return seen


def main():
    """Stream actual source arrays with the CPU pair-feature implementation."""
    torch.set_num_threads(2)
    logging.basicConfig(format="%(asctime)s | %(message)s", level=logging.INFO)
    base = Path(load_project_env()["DATA_DIR"])
    data = {}
    for task, result in read("_split_audit").items():
        frozen = RESULTS / "frozen" / f"{task}.npz"
        if digest(frozen) != result["panel_sha256"]:
            raise ValueError("Invalid panel digest")
        data[task] = {}
        with np.load(frozen, allow_pickle=False) as panel:
            for name in SPLITS:
                path = base / task / "csr" / f"{name}.csr.h5"
                record = scan(path, result["splits"][name], panel if name == "test" else None)
                data[task][name] = record
                logging.info("Checked %s %s %s", task, name, record)
    atomic_write_json(RESULTS / "_input_domain.json", data)


if __name__ == "__main__":
    main()
