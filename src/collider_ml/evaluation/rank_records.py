"""Bind the label-permutation diagnostic to the existing shuffled-control assessment."""

import numpy as np

from collider_ml.publication.data import COHORT, RESULTS, read

from .control_ranks import analyze
from .control_records import DIRECTORY, inputs, load_arrays
from .controls import CELLS, SIZE, STEPS, identity
from .evidence import binary_scores, digest


def scores(sample, records):
    """Recover every unscaled score on B and independently identify the two context rows."""
    y, ids, mass = (sample[k] for k in ("labels", "indices", "mass"))
    if len(records) != len(CELLS):
        raise ValueError("Keep the full control schedule")
    output = {}
    for i, record in enumerate(records, 1):
        run = identity(i)
        file = f"{run}-assessment.npz"
        data = load_arrays(DIRECTORY/file, record["arrays"][file])
        if (
            record["cell"] != i or record["run_id"] != run
            or not np.array_equal(data["targets"], y) or not np.array_equal(data["indices"], ids)
            or data["logits"].shape != (len(STEPS), SIZE, 2)
            or not np.allclose(data["mass"], mass, atol=1e-8, rtol=0)
            or not np.array_equal(np.floor(data["mass"]/10), np.floor(mass/10))
        ):
            raise ValueError(f"Different B panel or bin membership for {run}")
        for step, logits in zip(STEPS, data["logits"], strict=True):
            output[f"cell{i}_{step}"] = binary_scores(logits)
    manifest = read("frozen/manifest")
    for key in ("C1a", "M2v3"):
        name = COHORT[key][0]
        path = RESULTS/"frozen"/(name+".npz")
        if digest(path) != manifest[name]["sha256"]:
            raise ValueError(f"Unknown validation archive for {name}")
        # Lazy NPZ access, excluding both test members.
        with np.load(path, allow_pickle=False) as archive:
            np.testing.assert_array_equal(archive["val_targets"][ids], y)
            output[key] = binary_scores(archive["val_logits"][ids])
    return output


def evaluate(records):
    """Compute each allocation exactly once per score vector and check the published AUC."""
    meta, data = inputs()
    source = read("controls/rank_inputs")
    if source["val"] != meta["panel"]["val"] or source["labels_sha256"] != meta["inputs_sha256"]:
        raise ValueError("Unrecognized input archive")
    sample = load_arrays(DIRECTORY/"rank_inputs.npz", source["sha256"])
    ids = data["assessment"]
    if not np.array_equal(sample["indices"], ids) or not np.array_equal(sample["labels"], data["val"][ids]):
        raise ValueError("B row identity or class changed")
    columns = scores(sample, records)
    y = sample["labels"]
    report = analyze(y, sample["mass"], sample["count"], columns)
    for record in records:
        for step in STEPS:
            row = report["states"][f"cell{record['cell']}_{step}"]
            if abs(row["observed"] - record["assessment"][str(step)]["roc_auc"]) > 1e-12:
                raise ValueError("Archived and reconstructed B AUC disagree")
    report.update(class_counts=np.bincount(y).tolist(), source=source)
    return report, {**sample, **columns}
