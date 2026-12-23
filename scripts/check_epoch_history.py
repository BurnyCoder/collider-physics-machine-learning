"""Verify the historical Top iterator reconstruction, optionally from trusted originals."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from collider_ml.data.datasets import WithinMacroBatchLengthSampler
from collider_ml.evaluation.evidence import digest
from collider_ml.evaluation.legacy_exposure import initial_state, reconstruction, state_digest
from collider_ml.publication.data import COHORT, RESULTS, read
from collider_ml.utils import atomic_write_json

MODELS = ("M2v3", "B2", "B1")


def extract(run, logs, folder, checkpoints):
    """Only deserialize the project's own selected files after checking both digests."""
    metrics = folder / f"{run}_metrics.jsonl"
    selected = checkpoints / run / "best.pt"
    binding = {"telemetry_sha256": digest(metrics), "best_checkpoint_sha256": digest(selected)}
    if any(v != logs[k] for k, v in binding.items()):
        raise ValueError(f"{run} has changed since the provenance check")
    records = [json.loads(row) for row in metrics.read_bytes().splitlines() if row.strip()]
    train = [r for r in records if "loss_total" in r]
    val = [r for r in records if "val_roc_auc" in r]
    if (len(train) + len(val) != len(records)
            or [[r["step"], r["loss_total"], r["lr"]] for r in train] != logs["training"]
            or [{k: v for k, v in r.items() if k.startswith("val_") or k == "step"}
                for r in val] != logs["validation"]):
        raise ValueError(f"Inconsistent event stream for {run}")
    # As in audit_provenance.py, optimizer checkpoints contain Python RNG objects.
    ckpt = torch.load(selected, map_location="cpu", weights_only=False)
    row = next(r for r in val if r["step"] == logs["best_step"])
    if (ckpt["run_id"], ckpt["global_step"], ckpt["epoch"]) != (run, row["step"], row["epoch"]):
        raise ValueError(f"Incorrect selected checkpoint for {run}")
    return {
        **binding, "end_state_sha256": state_digest(ckpt["rng_states"]["torch_cpu"]),
        "epochs": {"training": [r["epoch"] for r in train], "validation": [r["epoch"] for r in val]},
    }


def verify_loader(cfg, logs, outcome):
    """Cross-check the arithmetic against real loader iteration over integer row IDs.

    Artificial lengths vary within optimizer batches to exercise the stable sort.
    No permutation within such a batch can change the total visit counts.
    """
    t = cfg["config"]["training"]
    n = outcome["rows"]
    batch = WithinMacroBatchLengthSampler(
        1 + np.arange(n) % 128, t["batch_size"], t["grad_accum_steps"]
    )
    train = DataLoader(range(n), batch_sampler=batch, collate_fn=list)
    val = DataLoader(range(1))
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(initial_state(cfg))
        done = 0
        visits = np.zeros(n, dtype=np.int32)
        while done < logs["best_step"]:
            for i, ids in enumerate(train, 1):
                visits[ids] += 1
                if i % t["grad_accum_steps"] != 0:
                    continue
                done += 1
                if done % t["val_interval_steps"] == 0:
                    next(iter(val))
                if done == logs["best_step"] or done in logs["resumed_at"]:
                    break
        if (state_digest(torch.get_rng_state()) != outcome["reconstructed_sha256"]
                or (outcome["agrees"] and np.bincount(visits).tolist() != outcome["visits"])):
            raise ValueError("Loader disagrees with reconstruction")
        print(f"Loader verified {int(visits.sum()):,} visits.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--check-loader", action="store_true")
    args = parser.parse_args()
    if bool(args.logs) != bool(args.checkpoints):
        parser.error("Supply both original paths or neither.")
    path = RESULTS / "_top_epochs.json"
    archive = json.loads(path.read_bytes()) if path.exists() else None
    if archive is None and not args.logs:
        parser.error("Need original logs and checkpoints to prepare the archive.")
    n = sum(read("_split_audit")["top"]["splits"]["train"]["class_counts"])
    records, computed = read("_provenance"), {}
    for key in MODELS:
        run = COHORT[key][0]
        record = records[run]
        source = (extract(run, record, args.logs, args.checkpoints)
                  if args.logs else archive[key]["source"])
        cfg = read(run)
        result = reconstruction(cfg, record, source, n)
        if args.check_loader:
            verify_loader(cfg, record, result)
        computed[key] = {"source": source, "reconstruction": result}
        print(key, result, flush=True)
    if archive is None:
        atomic_write_json(path, computed)
    elif archive != computed:
        raise ValueError("Inconsistent historical Top reconstruction")


if __name__ == "__main__":
    main()
