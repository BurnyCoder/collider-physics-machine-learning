"""Measure conditional ranking using the existing filtered predictions, without retraining.

An optional directory receives the TSV files used for a cross-check with pROC.
See reports/reviews/input-sensitivity-plan.md for the fixed bins, contrasts and limitations.
"""

import argparse
import csv
import logging
from pathlib import Path

import numpy as np

from collider_ml.evaluation.conditional import adjusted, compare
from collider_ml.evaluation.evidence import binary_scores, digest
from collider_ml.publication.data import COHORT, RESULTS, read
from collider_ml.utils import atomic_write_json

MODELS = {"top": ("M2v3", "B2", "B1", "M2v2", "C2", "C1a"), "qg_exp": ("M4a",)}


def checked_data(task):
    """Bind the physical covariates to the same verified feature order as the test scores."""
    split = read("_split_audit")[task]
    physical = read("_input_domain")[task]["test"]
    frozen = RESULTS / "frozen"
    panel = frozen / f"{task}.npz"
    if (
        digest(panel) != split["panel_sha256"]
        or physical["ordered_p4_sha256"] != split["splits"]["test"]["ordered_p4_sha256"]
        or physical["max_test_mass_error_gev"] > 1e-8
        or physical["different_at_cut"]
    ):
        raise ValueError(f"{task} has inconsistent physical inputs")
    with np.load(panel, allow_pickle=False) as arrays:
        keep = arrays["test_keep"]
        y = arrays["test_y"]
        mass = arrays["test_mass"][keep]
        n = np.minimum(arrays["test_length"][keep], 128)
    manifest = read("frozen/manifest")
    scores = {}
    for model in MODELS[task]:
        name = COHORT[model][0]
        record = manifest[name]
        path = frozen / f"{name}.npz"
        if digest(path) != record["sha256"] or record["dataset"] != task:
            raise ValueError(f"{name} has unverified predictions")
        with np.load(path, allow_pickle=False) as arrays:
            np.testing.assert_array_equal(y, arrays["test_targets"])
            scores[model] = binary_scores(arrays["test_logits"])[keep]
    # The reference directions and nominal mass are fixed, including for weak scores.
    if task == "top":
        scores.update(mass=mass, proximity=-np.abs(mass - 172.5), count=n)
    else:
        scores.update(negative_mass=-mass, negative_count=-n)
    return y[keep], mass, n, scores


def analyze(task, reference_dir=None):
    """Check pooled AUC independently, then condition on each observed support."""
    y, mass, n, scores = checked_data(task)
    by_mass = np.floor(mass / 10).astype(int)
    # The count is capped at 128, so each joint code is unique by construction.
    bins = {"mass": by_mass, "multiplicity": n, "joint": by_mass * 100 + n // 5}
    panels = {k: adjusted(y, scores, s) for k, s in bins.items()}
    full = compare(y, scores)
    audits = read("_score_audit")["runs"]
    for key in MODELS[task]:
        expected = audits[COHORT[key][0]]["filtered"]["roc_auc"]
        np.testing.assert_allclose(full[key]["auc"], expected, atol=1e-12, rtol=0)
    if reference_dir is not None:
        export(reference_dir, task, y, mass, n, scores, full, panels)
    return {"class_counts": np.bincount(y.astype(np.int64)).tolist(), "full": full, **panels}


def export(folder, task, y, mass, count, scores, full, panels):
    """Provide round-trip numerical inputs and estimates for scripts/verify_auc.R."""
    folder.mkdir(exist_ok=True, parents=True)
    data = {"target": y, "jet_mass": mass, "particles": count, **scores}
    np.savetxt(
        folder / f"{task}.tsv",
        np.column_stack(list(data.values())),
        fmt="%.17g",
        delimiter="\t",
        header="\t".join(data),
        comments="",
    )
    with (folder / f"{task}-expected.tsv").open("w", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["panel", "type", "key", "auc", "variance"])
        for panel, row in {"all": {"pooled": full}, **panels}.items():
            for kind in ("pooled", "adjusted"):
                for key, stats in row.get(kind, {}).items():
                    writer.writerow([panel, kind, key, stats["auc"], stats["variance"]])


def main():
    """Reproduce the full diagnostic and optionally export files for the independent check."""
    logging.basicConfig(format="%(asctime)s | %(message)s", level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path)
    folder = parser.parse_args().reference_dir
    report = {}
    for task in MODELS:
        report[task] = analyze(task, folder)
        logging.info("Checked %s with %s rows per class", task, report[task]["class_counts"])
    atomic_write_json(RESULTS / "_conditional_auc.json", report)


if __name__ == "__main__":
    main()
