"""Conditional permutation moments for existing validation panel B predictions."""

import argparse
import csv
import logging
from pathlib import Path

import numpy as np

from collider_ml.evaluation.control_records import DIRECTORY, inputs, save_arrays
from collider_ml.evaluation.evidence import digest
from collider_ml.evaluation.rank_records import evaluate
from collider_ml.publication.control_reports import verified_controls
from collider_ml.utils import atomic_write_json, load_project_env


def source():
    """Reconstruct the physical observables from the verified validation CSR archive."""
    from audit_controls import panel

    from collider_ml.data.datasets import CSRJetDataset
    from collider_ml.pipeline import _panel_digest

    meta, raw = inputs()
    ds = CSRJetDataset.from_csr_h5(Path(load_project_env()["DATA_DIR"])/"top/csr/val.csr.h5",
                                  max_constituents=128)
    if _panel_digest(ds) != meta["panel"]["val"] or not np.array_equal(ds.labels, raw["val"]):
        raise ValueError("The original validation panel is required")
    ids = raw["assessment"]
    data, mass = panel(ds, ids)
    count = data.jet_lengths()
    np.testing.assert_array_equal(count, ds.jet_lengths()[ids])
    out = DIRECTORY/"rank_inputs.npz"
    save_arrays(out, indices=ids, labels=data.labels, mass=mass, count=count)
    atomic_write_json(out.with_suffix(".json"), {
        "val": meta["panel"]["val"], "labels_sha256": meta["inputs_sha256"], "sha256": digest(out),
    })


def export(folder, report, data):
    """Export round-trip TSVs for the independent R check with coin and pROC."""
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder/"scores.tsv", np.column_stack(list(data.values())),
               fmt="%.17g", delimiter="\t", header="\t".join(data), comments="")
    with (folder/"expected.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["model", "scheme", "observed", "mean", "sd"])
        for name, row in report["states"].items():
            for scheme in report["groups"]:
                writer.writerow([name, scheme, row["observed"], row[scheme]["mean"], row[scheme]["sd"]])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true", help="verify the original Top validation archive")
    parser.add_argument("--reference-dir", type=Path)
    args = parser.parse_args()
    if args.prepare:
        source()
    result, values = evaluate(verified_controls()["records"])
    if args.reference_dir:
        export(args.reference_dir, result, values)
    atomic_write_json(DIRECTORY/"ranks.json", result)
    logging.info("Verified %d B scores over %d partitions", len(result["states"]), len(result["groups"]))
