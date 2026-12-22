"""Fit and verify the predefined auxiliary readouts. No classifier, early stopping or model selection."""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from collider_ml.evaluation.control_records import load_arrays, save_arrays
from collider_ml.evaluation.evidence import digest
from collider_ml.evaluation.probe_check import (
    MODELS,
    REPEATS,
    RESAMPLE,
    SEED,
    predictions,
    scoring,
)
from collider_ml.publication.data import COHORT, RESULTS, read, write

FOLDER = RESULTS / "probes"


def archive(key, out, receipt_dir):
    """Match the original parameters, all validation and test logits and feature settings."""
    name = COHORT[key][0]
    raw = read(name)
    if not raw["linear_probes"] or (
        raw["linear_probes_scalar_only"] and raw["linear_probes_scalar_only"] != raw["linear_probes"]
    ):
        raise ValueError(f"{key} does not match the predeclared representation aliases")
    source = read(f"replay/{key}")
    if receipt_dir:
        receipt = json.loads((receipt_dir / f"{key}.json").read_bytes())
        if out.resolve() == receipt_dir.resolve():
            raise ValueError("Keep the full replay receipt separate from readout estimates")
    else:
        receipt = read(f"probes/{key}")["receipt"]
    for field in ("run_id", "release", "original_file_sha256", "batch_size"):
        if source[field] != receipt[field]:
            raise ValueError(f"{key} {field} differs from the original replay")
    for split in ("val", "test"):
        check = receipt[split]
        if check["panel_sha256"] != source[split]["panel_sha256"] or check["n"] != source[split]["n"]:
            raise ValueError(f"Unknown input order for {key} {split}")
        if check["n"] != check["same_rows"] or check["replay_sha256"] != source[split]["replay_sha256"]:
            raise ValueError(f"Inspect the saved logit discrepancy for {key} {split} before refitting")
    matrices = load_arrays(out / f"{key}.npz", receipt["feature_sha256"])
    return raw, receipt, matrices


def check(key, out, receipt_dir):
    """Store the held-out prediction vectors, conditional intervals and exact input digests."""
    started = perf_counter()
    raw, receipt, matrices = archive(key, out, receipt_dir)
    task = raw["config"]["dataset"]
    obs_info = read("probes/observables")
    observations = load_arrays(FOLDER / "observables.npz", obs_info["arrays_sha256"])
    for split in ("val", "test"):
        panel = obs_info["panels"][f"{task}-{split}"]
        if panel["panel_sha256"] != receipt[split]["panel_sha256"]:
            raise ValueError(f"{key} uses different input jets for its {split} measurements")
    sha = read("_split_audit")[task]["panel_sha256"]
    masks = load_arrays(RESULTS / f"frozen/{task}.npz", sha)
    with threadpool_limits(limits=1):
        estimates, historical = predictions(matrices, task, observations, masks, raw["linear_probes"])
        summary = scoring(task, observations, masks, estimates)
    logging.info("%s recomputed %d original probes and %d target definitions", key, len(historical), len(summary))
    if not receipt_dir:
        # Validate a clean rebuild against the immutable public estimates and all predictions.
        record = read(f"probes/{key}")
        saved = load_arrays(FOLDER / f"{key}-predictions.npz", record["predictions_sha256"])
        if set(estimates) != set(saved) or set(record["scores"]) != set(summary):
            raise ValueError("Incomplete readout coverage")
        for field in estimates:
            np.testing.assert_allclose(estimates[field], saved[field], atol=1e-8, rtol=1e-8)
        for k, row in summary.items():
            for mode in ("fixed", "permuted", "constant"):
                for value in ("estimate", "ci95"):
                    np.testing.assert_allclose(
                        row[mode][value], record["scores"][k][mode][value], atol=1e-8, rtol=0
                    )
            if "full" in row:
                np.testing.assert_allclose(row["full"], record["scores"][k]["full"], atol=1e-8, rtol=0)
        logging.info("Matched the complete release for %s", key)
        return
    path = out / f"{key}-predictions.npz"
    save_arrays(path, **estimates)
    result = {
        "receipt": {k: v for k, v in receipt.items() if k not in ("cpu_example", "boosts", "arrays_sha256")},
        "observables_sha256": obs_info["arrays_sha256"],
        "masks_sha256": sha,
        "predictions_sha256": digest(path),
        "repeats": REPEATS, "seed": RESAMPLE, "permutation_seed": SEED,
        "task": task, "width": matrices["val"].shape[1], "replay": historical, "scores": summary,
        "analysis_seconds": round(perf_counter() - started, 3),
    }
    write(out / f"{key}.json", json.dumps(result, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keys", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--receipts", type=Path, help="Directory with the feature export replay records")
    parser.add_argument("--out", type=Path, default=FOLDER, help="Folder of exported probe matrices")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    for key in args.keys:
        check(key, args.out, args.receipts)


if __name__ == "__main__":
    main()
