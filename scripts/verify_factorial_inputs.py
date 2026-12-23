"""Freeze or recheck the early Top factorial panel. The test split is never opened."""

import argparse
import logging
from pathlib import Path

import numpy as np

from collider_ml.evaluation.control_records import inputs, save_arrays
from collider_ml.evaluation.evidence import digest
from collider_ml.evaluation.factorial import DIRECTORY, SEEDS
from collider_ml.evaluation.factorial_inputs import PARTS, selection, source_ids, verified_inputs
from collider_ml.evaluation.generator_inputs import membership
from collider_ml.publication.data import read


def prepare():
    """Rebuild exact and rounded rows for the previously source-verified train and validation files."""
    from collider_ml.data.datasets import CSRJetDataset
    from collider_ml.pipeline import _panel_digest
    from collider_ml.utils import atomic_write_json, load_project_env

    root = Path(load_project_env()["DATA_DIR"]) / "top/csr"
    meta, labels = inputs()
    changes, original = {}, {"exact": {}, "rounded": {}}
    for part in PARTS:
        ds = CSRJetDataset.from_csr_h5(root / f"{part}.csr.h5", max_constituents=128)
        if (
            _panel_digest(ds) != meta["panel"][part] or ds.extra_flat is not None
            or not np.array_equal(ds.labels, labels[part])
        ):
            raise ValueError(f"{part} no longer matches the complete raw source check")
        logging.info("Checking %d source-verified %s rows", len(ds), part)
        full, sparse = membership(ds)
        for key in original:
            original[key][part] = full[key]
        changes.update({f"{part}_{key}": values for key, values in sparse.items()})
        del ds
    retained, counts = selection(original, changes, labels)
    files = {}
    for key, arrays in {**original, "inputs": {**retained, **changes}}.items():
        path = DIRECTORY/(key+".npz")
        save_arrays(path, **arrays)
        files[key] = digest(path)
    panel = retained["panel"]
    eligible = retained["eligible"]
    record = {
        "source": source_ids(), "panels": meta["panel"], "overlap": counts,
        "eligible": len(eligible), "last": int(panel[-1]),
        "class_counts": np.bincount(labels["val"][panel]).tolist(),
        "training_counts": np.bincount(labels["train"][eligible]).tolist(),
        "arrays": files,
    }
    target = DIRECTORY / "inputs.json"
    if target.exists() and read("early_top/inputs") != record:
        raise ValueError("Keep the original design. Input record changed")
    atomic_write_json(target, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="Check the local train and validation CSR arrays")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    if parser.parse_args().prepare:
        prepare()
    record, rows, _ = verified_inputs(recheck_keys=True)
    logging.info("Eligible training jets %d, verified permutations %d", record["eligible"], len(SEEDS))
    logging.info("Validation class counts %s, original rows %d to %d",
                 record["class_counts"], rows["panel"][0], record["last"])


if __name__ == "__main__":
    main()
