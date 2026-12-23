"""Independent dictionary check of Top truth reuse and the resulting score comparison."""

import argparse
import logging
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  # decode the original compressed source
import numpy as np
from scipy.special import log_softmax
from scipy.stats import norm, sem
from sklearn.metrics import roc_auc_score

from collider_ml.evaluation.evidence import digest
from collider_ml.evaluation.metrics import background_rejection_at_tpr
from collider_ml.publication.data import COHORT, RESULTS, read


def lookup(folder, hashes, parts=("train", "val", "test")):
    """Use Python tuple equality and a single pass in source order.

    This path reads the exact Zenodo files but does not sort, hash raw float
    buffers with NumPy, or import the group-generation implementation.
    https://docs.python.org/3/library/stdtypes.html#dict.setdefault
    """
    seen = {}
    distances = []
    for split in parts:
        path = folder / (split+".h5")
        if digest(path, "md5") != hashes[path.name]:
            raise ValueError(f"{path.name} checksum differs")
        with h5py.File(path, "r") as f:
            table = f["table/table"]
            for start in range(0, len(table), 8192):
                block = table[start:start+8192]
                truth = block["values_block_0"][:, -4:].tolist()
                classes = block["values_block_1"][:, -1].tolist()
                for momentum, label in zip(truth, classes, strict=True):
                    i = len(distances)
                    if label == 1 and momentum[0] > 0:
                        first = seen.setdefault(tuple(momentum), i)
                        distances.append(i-first)
                    else:
                        distances.append(-1)
        logging.info("Checked through %s, %d rows", split, len(distances))
    return np.asarray(distances, dtype=np.int32)


def compare(raw, keep, labels):
    """Reconstruct log loss from both logits and AUC and operating points from sklearn.

    https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_softmax.html
    https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html
    """
    y = labels[keep]
    np.testing.assert_array_equal(np.bincount(y), raw["class_counts"])
    losses = {}
    for key, record in raw["values"].items():
        archive = RESULTS/"frozen"/(COHORT[key][0]+".npz")
        with np.load(archive, allow_pickle=False) as scores:
            np.testing.assert_array_equal(scores["test_targets"], labels)
            x = scores["test_logits"][keep].astype(float)
        z = x[:, 1]-x[:, 0]
        losses[key] = -log_softmax(x, axis=1)[np.arange(len(y)), y]
        values = {
            "nll": np.mean(losses[key]), "accuracy": np.mean((x[:, 1] >= x[:, 0]) == y),
            "roc_auc": roc_auc_score(y, z),
            "r50": background_rejection_at_tpr(y, z, .5),
            "r30": background_rejection_at_tpr(y, z, .3),
        }
        for k, point in values.items():
            np.testing.assert_allclose(point, record[k], atol=1e-12, rtol=1e-12)
    for k, record in raw["paired"].items():
        delta = losses["M2v3"] - losses[k]
        error = np.hypot(*(sem(delta[y == c])*np.mean(y == c) for c in (0, 1)))
        bounds = delta.mean()+norm.ppf([.025, .975])*error
        np.testing.assert_allclose([delta.mean(), error, *bounds],
                                   [record["estimate"], record["se"], *record["ci95"]], atol=1e-12, rtol=1e-12)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Independently verify all eligible truth groups")
    args = parser.parse_args()
    saved = read("_source_overlap")
    path = RESULTS/"frozen/top_source_groups.npz"
    if digest(path) != saved["sha256"]:
        raise ValueError("Mismatched groups")
    with np.load(path, allow_pickle=False) as data:
        truth = lookup(args.source, saved["inputs"]["raw"]) if args.source else data["truth"]
        np.testing.assert_array_equal(data["truth"], truth)
        with np.load(RESULTS/"frozen/top.npz", allow_pickle=False) as original:
            keep = original["test_keep"].copy()
            labels = original["test_y"]
        # Apply the recorded policy in source order, preserving background rows.
        for key in ("full", "truth", "three", "lead"):
            distance = truth if key == "truth" else data[key]
            if key == "full":
                np.testing.assert_array_equal(keep, distance[-len(labels):] == 0)
            keep &= distance[-len(labels):] <= 0
            compare(saved["panels"][key], keep, labels)
            logging.info("Verified %s policy on %d test rows", key, keep.sum())
