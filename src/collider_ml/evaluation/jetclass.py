"""Independent ROOT-to-cache validation. This module never fits or evaluates a tagger.

The branch order below is explicit to catch column exchanges in the converter.
https://github.com/jet-universe/particle_transformer/blob/2925bdb249e8ef78560cc2b9b651eda3615da8c7/data/JetClass/JetClass_full.yaml
"""

import tarfile
from collections import Counter

import h5py
import numpy as np
import uproot

from collider_ml.evaluation.evidence import fingerprints

CLASSES = "QCD Hbb Hcc Hgg H4q Hqql Zqq Wqq Tbqq Tbl".split()
CHANNELS = (
    "energy px py pz charge isChargedHadron isNeutralHadron isPhoton isElectron "
    "isMuon d0val d0err dzval dzerr"
).split()


def _compare(tree, labels, offsets, columns, seen, entries, take):
    """Use raw NumPy arrays and scatter indices, independently of Awkward batch construction."""
    truth = tree.arrays(filter_name="label_*", library="np")
    truth = np.stack([truth["label_" + name] for name in CLASSES], axis=-1)
    k = int(truth[0].argmax())
    if truth.shape != (entries, len(CLASSES)) or not np.all(truth == np.eye(len(CLASSES))[k]):
        raise ValueError("Mixed or missing one-hot class rows")
    # For rank j in file i of class k, the target jet index is 10 * (i * take + j) + k.
    jets = len(CLASSES) * (seen[k] * take + np.arange(take)) + k
    seen[k] += 1
    lengths = offsets[jets + 1] - offsets[jets]
    names = ["part_" + channel for channel in CHANNELS]
    source = tree.arrays(["jet_nparticles", *names], entry_stop=take, library="np")
    if np.any(labels[jets] != k) or not np.array_equal(source["jet_nparticles"], lengths):
        raise ValueError("Inconsistent labels or offsets")
    # Scatter flattened source particles back to their interleaved positions in the cache.
    starts = np.cumsum(lengths) - lengths
    gather = np.repeat(offsets[jets] - starts, lengths) + np.arange(lengths.sum())
    worst = 0.0
    for j, name in enumerate(names):
        rows = source[name]
        if not np.array_equal(np.fromiter(map(len, rows), dtype=int), lengths):
            raise ValueError(f"{name} has inconsistent particle counts")
        expected = np.concatenate(rows).astype(np.float32)
        observed = columns[j][gather]
        if name.endswith(("d0val", "dzval")):
            # Compare float32 tanh to a float64 calculation. Only these columns use a tolerance.
            error = float(np.max(np.abs(np.tanh(expected.astype(float)) - observed)))
            if not np.isfinite(error) or error > 2e-7:
                raise ValueError(f"{name} transform differs by {error}")
            worst = max(worst, error)
            continue
        if name.endswith(("d0err", "dzerr")):
            expected = np.minimum(np.maximum(expected, 0), 1)
        if not np.array_equal(expected, observed):
            raise ValueError(f"Incorrect cached feature {name}")
    return worst


def verify_conversion(source, cache, files_per_class=5, rows=100_000, take=10_000):
    """Check all labels and each retained particle in a validation cache."""
    with h5py.File(cache) as f:
        labels = f["labels"][:]
        offsets = f["offsets"][:]
        p4, extra = f["p4"][:], f["extra_scalars"][:]
    total = files_per_class * len(CLASSES) * take
    if (
        labels.shape != (total,)
        or offsets.shape != (total + 1,)
        or np.any(np.diff(offsets) <= 0)
        or p4.shape != (offsets[-1], 4)
        or extra.shape != (offsets[-1], 10)
        or not np.isfinite(extra).all()
    ):
        raise ValueError("Invalid cached validation layout or particle attributes")
    columns = [*p4.T, *extra.T]
    seen = Counter()
    worst = 0.0
    with tarfile.open(source, "r:") as archive:
        files = sorted(m.name for m in archive if m.isfile() and m.name.endswith(".root"))
        if len(set(files)) != len(files) or len(files) != len(CLASSES) * files_per_class:
            raise ValueError("Unexpected validation file list")
        for name in files:
            with archive.extractfile(name) as stream, uproot.open(stream) as f:
                error = _compare(f["tree"], labels, offsets, columns, seen, rows, take)
                worst = max(worst, error)
    if any(seen[i] != files_per_class for i in range(len(CLASSES))):
        raise ValueError("Incomplete source coverage")
    # These are within-panel repeats under the Top and QG definitions, with no PID comparison.
    exact, rounded = fingerprints(p4, offsets)
    return {
        "files": len(files),
        "source_rows": rows * len(files),
        "take_per_file": take,
        "n_jets": total,
        "n_particles": len(p4),
        "class_counts": dict(zip(CLASSES, np.bincount(labels).tolist(), strict=True)),
        "channels": CHANNELS,
        "max_tanh_error": worst,
        "exact_repeated_rows": total - len(np.unique(exact)),
        "rounded_repeated_rows": total - len(np.unique(rounded)),
    }
