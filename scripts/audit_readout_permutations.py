"""Reproduce the repeated validation-target regression check without any classifier or dataset.

See reports/reviews/readout-permutations-plan.md. Retain the original draws and
record each additional R². Results are descriptive, with no tail probability test.
"""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from collider_ml.evaluation.control_records import load_arrays, save_arrays
from collider_ml.evaluation.evidence import digest
from collider_ml.evaluation.probe_check import MODELS, SEED
from collider_ml.evaluation.probe_permutations import (
    PERMUTATIONS,
    SECOND_SEED,
    distribution,
    repeat,
)
from collider_ml.publication.data import RESULTS, read, write
from collider_ml.publication.probes import FOLDER, checked_probes


def run(out):
    """Use one frozen validation row set per target length for all participating models."""
    info = checked_probes()
    if tuple(info["records"]) != MODELS:
        raise ValueError("This calculation requires the full archived probe cohort")
    timings, summaries, arrays = {}, {}, {}
    streams = {}
    meta = read("probes/observables")
    observables = load_arrays(FOLDER/"observables.npz", meta["arrays_sha256"])
    for model, record in info["records"].items():
        started = perf_counter()
        task = record["task"]
        features = load_arrays(FOLDER/f"{model}.npz", record["receipt"]["feature_sha256"])
        vectors = load_arrays(FOLDER/f"{model}-predictions.npz", record["predictions_sha256"])
        masks = load_arrays(RESULTS/f"frozen/{task}.npz", record["masks_sha256"])
        with threadpool_limits(limits=1):
            values, checks = repeat(task, features, masks, observables, vectors)
        for group, details in checks.items():
            stream = details["orders_sha256"]
            if streams.setdefault((task, group), stream) != stream:
                raise ValueError("Missing common permutation order")
        results = {}
        for target, scores in values.items():
            arrays[f"{model}-{target}"] = scores
            results[target] = distribution(scores, record["scores"][target]["permuted"]["estimate"])
        summaries[model] = {
            "checks": checks, "scores": results, "source_sha256": digest(FOLDER/f"{model}.json"),
        }
        timings[model] = round(perf_counter()-started, 3)
        logging.info("Verified %d draws per target for %s in %.1f s", PERMUTATIONS, model, timings[model])
    common = {"seed": SECOND_SEED, "first_seed": SEED, "repeats": PERMUTATIONS, "runs": summaries}
    if out is None:
        record = read("probes/randomization")
        saved = load_arrays(FOLDER/"randomization.npz", record["draws_sha256"])
        if set(saved) != set(arrays):
            raise ValueError("Missing or unexpected draw vectors")
        for key, scores in arrays.items():
            np.testing.assert_allclose(scores, saved[key], atol=1e-8, rtol=0)
        logging.info("Matched every conditional reference score")
    else:
        path = out/"randomization.npz"
        save_arrays(path, **arrays)
        record = dict(common, draws_sha256=digest(path), seconds=timings)
        write(out/"randomization.json", json.dumps(record, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write a new analysis to this folder instead of verifying")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    run(parser.parse_args().out)
