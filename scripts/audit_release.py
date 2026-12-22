"""Reproduce the two uncalibrated logits per archived row with pinned parameters.

Run at the repository root. See reports/reviews/validation-control-protocol.md.
The public model sees neither class labels nor row numbers. Output files include
both logits for every changed row, boost stacks and all linear readout checks.
"""

import argparse
import hashlib
import json
import logging
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from torch.utils.data import DataLoader, Subset

from collider_ml.data.datasets import (
    CSRJetDataset,
    LengthSortedBatchSampler,
    ThreadedPrefetchLoader,
)
from collider_ml.evaluation.control_records import save_arrays
from collider_ml.evaluation.diagnostics import probe_targets, run_linear_probes
from collider_ml.evaluation.evidence import digest, fingerprints
from collider_ml.evaluation.reproduction import compare, ordered_outputs, replay_boosts
from collider_ml.pipeline import _panel_digest
from collider_ml.publication.data import COHORT, RESULTS, read, write
from collider_ml.release import load_release, release_inputs, validation_example
from collider_ml.training.cuda_graphs import BucketedCUDAGraphEvalRunner, model_supports_cuda_graphs
from collider_ml.utils import get_hardware_telemetry, load_project_env

# Validate the raw order once per immutable input hash in a run of this script.
verified = set()


def inputs(root, cfg, split, meta, labels):
    """Match the CSR inputs against the independent source scan before any permutations."""
    task = cfg["dataset"]
    ds = CSRJetDataset.from_csr_h5(
        root / task / "csr" / f"{split}.csr.h5",
        max_constituents=cfg["data"]["max_constituents"],
    )
    if not np.array_equal(ds.labels, labels):
        raise ValueError(f"{split} label or order mismatch")
    identity = _panel_digest(ds)
    if split == "test" and identity != meta["test_panel_sha256"]:
        raise ValueError("Wrong test inputs, auxiliary data or cap")
    if identity not in verified:
        keys, _ = fingerprints(ds.p4_flat, ds.offsets)
        expected = read("_split_audit")[task]["splits"][split]["ordered_p4_sha256"]
        if hashlib.sha256(keys.tobytes()).hexdigest() != expected:
            raise ValueError(f"Unverified {split} momenta")
        verified.add(identity)
    if split == "test" and cfg["data"].get("shuffle_test_features"):
        seed = cfg["data"]["control_seed"]
        ds.feature_perm = np.random.default_rng(seed).permutation(len(ds))
    return ds


def sweep(key, model, ds, collate, device, original, arrays):
    """Retain the ordered numerical outputs and compare every historical drift field."""
    batches = list(DataLoader(Subset(ds, range(1024)), batch_size=64, collate_fn=collate))
    out = {}
    for kind, dtype, joint in (
        ("joint_spurions", torch.float32, True),
        ("fixed_lab_spurions", torch.float32, False),
        ("joint_double", torch.float64, True),
    ):
        stack, details = replay_boosts(model, batches, device, dtype, joint)
        arrays[kind] = stack
        if kind in original:
            differences = {}
            for gamma, obs in details["gammas"].items():
                saved = original[kind][gamma]
                differences[gamma] = {
                    metric: abs(saved[metric] - v)
                    for metric, v in obs.items()
                    if metric in saved and metric != "flip_rows"
                }
            details["historical_absolute_error"] = differences
        logging.info("%s %s changed decisions on %d distinct jets", key, kind, details["any_flips"])
        out[kind] = details
    return out


def reproduce(key, archive, out, device, feature_dir=None):
    """Audit one original row, preserving discrepancies instead of replacing its scores."""
    started = time.monotonic()
    run_id = COHORT[key][0]
    source = "M2v2" if key == "C1b" else key
    raw, manifest = read(run_id), read("frozen/manifest")
    meta = manifest[COHORT[source][0]]
    frozen = RESULTS / f"frozen/{run_id}.npz"
    if digest(frozen) != manifest[run_id]["sha256"]:
        raise ValueError("Frozen comparison panel changed")
    entry = read("_provenance")[COHORT[source][0]]["release"]
    logging.info("Restoring %s for %s", entry["repo"], key)
    model, cfg = load_release(source, archive)
    if key == "C1b":
        cfg = raw["config"]
    spec, collate = release_inputs(cfg)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.to(device).eval()
    bs = cfg["training"]["eval_batch_size"]
    graph = None
    if (
        device.type == "cuda"
        and model_supports_cuda_graphs(model)
        and cfg["training"].get("use_cuda_graphs", True)
    ):
        graph = BucketedCUDAGraphEvalRunner(model, bs, spec["in_s_channels"], device)
    limit = cfg["evaluation"].get("max_probe_jets", 10000) if raw["linear_probes"] else 0
    root = Path(load_project_env()["DATA_DIR"])
    report = {
        "run_id": run_id,
        "release": entry,
        "original_file_sha256": digest(frozen),
        "system": platform.platform(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "device": str(device),
        "batch_size": bs,
        "graph_enabled": graph is not None,
        "probes": {},
        "boosts": {},
    }
    outputs, observables, arrays = {}, {}, {}
    with np.load(frozen, allow_pickle=False) as history:
        for split in ("val", "test"):
            ds = inputs(root, cfg, split, meta, history[f"{split}_targets"])
            sampler = LengthSortedBatchSampler(ds.jet_lengths(), bs)
            loader = DataLoader(
                ds, batch_sampler=sampler, pin_memory=device.type == "cuda", collate_fn=collate
            )
            result = ordered_outputs(
                model, ThreadedPrefetchLoader(loader), len(ds), device, graph, limit
            )
            previous, observed = history[f"{split}_logits"], result.pop("logits")
            stats = compare(previous, observed)
            stats["panel_sha256"] = _panel_digest(ds)
            different = np.flatnonzero((observed != previous).any(axis=1))
            arrays[f"{split}_rows"] = different
            arrays[f"{split}_logits"] = observed[different]
            report[split] = stats
            logging.info(
                "%s %s exact %d/%d, sign changes %d, max probability change %.8g",
                key,
                split,
                stats["same_rows"],
                stats["n"],
                stats["changed_decisions"],
                stats["probability"]["max"],
            )
            if split == "val" and key != "C1b":
                example = validation_example(key, archive)
                if example["target"] != ds.labels[0]:
                    raise ValueError("Wrong example label")
                example["max_probability_error"] = float(
                    np.max(np.abs(softmax(previous[0].astype(float)) - example["probabilities"]))
                )
                report["cpu_example"] = example
            if limit:
                observables[split] = probe_targets(
                    ds, limit, 0.4 if cfg["dataset"] == "qg_exp" else 0.8
                )
                outputs[split] = result
    if graph is not None:
        graph.clear()
    # Readouts reproduce the historical validation-only fit, without fitted classifiers.
    for field, name in (
        ("probes", "linear_probes"),
        ("scalar_probes", "linear_probes_scalar_only"),
    ):
        if raw[name]:
            with threadpool_limits(limits=1):
                values = run_linear_probes(
                    outputs["val"][field],
                    observables["val"],
                    outputs["test"][field],
                    observables["test"],
                )
            if set(values) != set(raw[name]):
                raise ValueError(f"Missing probe targets in {name}")
            for target, v in values.items():
                ref = raw[name][target]
                if (v["n_val"], v["n_test"]) != (ref["n_val"], ref["n_test"]):
                    raise ValueError("Wrong probe row count")
                v["delta_r2"] = v["r2"] - ref["r2"]
                v["same_alpha"] = bool(np.isclose(v["best_alpha"], ref["best_alpha"]))
            report["probes"][field] = values
    if feature_dir is not None and report["probes"]:
        # This cohort has one design matrix per tagger. In the global-token models
        # the two named readouts are aliases. Check both split arrays before sharing.
        fields = {}
        for split in ("val", "test"):
            z = outputs[split]["probes"]
            if "scalar_probes" in report["probes"]:
                np.testing.assert_array_equal(outputs[split]["scalar_probes"], z)
            if z.ndim != 2 or not np.isfinite(z).all() or len(z) != limit:
                raise ValueError(f"Incorrect {key} probe matrix on {split}")
            fields[split] = z
        features = feature_dir / f"{key}.npz"
        save_arrays(features, **fields)
        report["feature_sha256"] = digest(features)
    if raw["boost_sweep"].get("joint_spurions"):
        report["boosts"] = sweep(key, model, ds, collate, device, raw["boost_sweep"], arrays)
    report["hardware"] = get_hardware_telemetry(device)
    report["elapsed_sec"] = time.monotonic() - started
    data_path = out / f"{key}.npz"
    np.savez_compressed(data_path, **arrays)
    report["arrays_sha256"] = digest(data_path)
    write(out / f"{key}.json", json.dumps(report, allow_nan=False, indent=2))
    logging.info("Saved %s after %.1f seconds", key, report["elapsed_sec"])


def main():
    """Replay the declared cohort, optionally from a directory of pinned Hub files."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, help="Local mirror containing one directory per run ID")
    p.add_argument("--keys", nargs="+", choices=list(COHORT), default=list(COHORT))
    p.add_argument("--out", type=Path, default=RESULTS / "replay")
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--feature-dir", type=Path, help="Also retain frozen probe matrices in a separate folder")
    args = p.parse_args()
    if args.feature_dir is not None and (
        args.out.resolve() == args.feature_dir.resolve() or args.out.resolve() == (RESULTS / "replay").resolve()
    ):
        p.error("Export to separate feature and report directories outside the original replay")
    args.out.mkdir(exist_ok=True, parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    for key in args.keys:
        reproduce(key, args.archive, args.out, torch.device(args.device), args.feature_dir)


if __name__ == "__main__":
    main()
