"""Replay all validation controls from one public revision, following control-replay-plan.md.

Read the sealed training and validation panels only. Do not select, optimize or
save any fitted parameter. Use the same FP32 validation batches as the release.
"""

import argparse
import json
import re
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from collider_ml.data.datasets import CSRJetDataset, LengthSortedBatchSampler
from collider_ml.evaluation.control_records import DIRECTORY, inputs, load_arrays, save_arrays
from collider_ml.evaluation.control_replay import compare_step, eager_step, prepare_batch
from collider_ml.evaluation.controls import CELLS, SIZE, STEPS
from collider_ml.evaluation.evidence import binary_scores, digest
from collider_ml.evaluation.reproduction import compare, ordered_outputs
from collider_ml.pipeline import _panel_digest, build_model_phase
from collider_ml.publication.control_reports import MODEL, verified_controls
from collider_ml.release import release_inputs
from collider_ml.training.control_fit import state_hash
from collider_ml.training.cuda_graphs import BucketedCUDAGraphEvalRunner
from collider_ml.utils import atomic_write_json, load_project_env, setup_logger


def panel(ds, ids):
    """Select exactly the original rows. Rebuild the mass from float64 sums on the capped jets."""
    particles = [ds.get_p4_slice(int(i)) for i in ids]
    offsets = np.cumsum([0, *map(len, particles)])
    p = np.concatenate(particles)
    total = np.add.reduceat(p.astype(float), offsets[:-1], axis=0)
    m2 = total[:, 0] ** 2 - np.square(total[:, 1:]).sum(axis=1)
    data = CSRJetDataset(offsets, p, ds.labels[ids], max_constituents=ds.max_constituents)
    return data, np.sqrt(np.maximum(m2, 0))


def sealed_inputs(folder, cap):
    """Validate training, all validation jets and the exact A prefix against the published hashes."""
    meta, raw = inputs()
    train, val = [
        CSRJetDataset.from_csr_h5(folder / f"{key}.csr.h5", max_constituents=cap)
        for key in ("train", "val")
    ]
    # The sealed A digest covers the uncapped archive, even for long jets. Its loader
    # applies the cap. The B masses, by contrast, use the actual retained particles.
    a = CSRJetDataset.from_csr_h5(folder / "val.csr.h5", max_constituents=cap, max_jets=SIZE)
    panels = {"selection": (a, None), "assessment": panel(val, raw["assessment"])}
    for key, data in (("train", train), ("val", val), ("selection", a)):
        if _panel_digest(data) != meta["panel"][key]:
            raise ValueError(f"{key} input mismatch")
    np.testing.assert_array_equal(raw["train"], train.labels)
    np.testing.assert_array_equal(raw["val"], val.labels)
    return train, panels


def first_step(model, r, train, collate, device):
    """Reconstruct the first logged update from pristine features and the sampled row IDs."""
    c = r["config"]
    size = c["training"]["batch_size"]
    count = size * c["training"]["grad_accum_steps"]
    name = f"order-{c['seed']}.npz"
    used = load_arrays(DIRECTORY / name, r["arrays"][name])["order"][:count]
    perm = np.random.default_rng(c["data"]["control_seed"]).permutation(len(train))
    target = train.labels[perm[used]]
    truth = train.labels[used]
    batches = []
    for i in range(0, count, size):
        block = slice(i, i + size)
        batch = collate([train[int(j)] for j in used[block]])
        np.testing.assert_array_equal(batch["indices"].numpy(), used[block])
        np.testing.assert_array_equal(batch["labels"].numpy(), truth[block])
        batches.append((
            prepare_batch(batch, device), torch.from_numpy(target[block]), torch.from_numpy(truth[block])
        ))
    event = next(e for e in r["events"] if e["step"] == 1 and "loss_ce" in e)
    if event["loss_total"] != event["loss_ce"]:
        raise ValueError("Unexpected additional training objective")
    # Same non-stochastic model mode as graph training, but differentiate eagerly.
    model.train()
    if getattr(model, "pair_encoder", None) is not None:
        model.pair_encoder.checkpoint_mlp = False
    values = eager_step(model, batches)
    if state_hash(model) != r["initial_state_sha256"]:
        raise ValueError("Loss computation changed the initial state")
    return {
        "n": int(len(used)), "different_targets": int(np.count_nonzero(truth != target)),
        "logged": {k: event[k] for k in ("loss_ce", "grad_norm")},
        **compare_step(event, values),
    }


def replay_panel(model, ds, reference, bs, collate, device):
    """Keep row order explicit and compare the logit, probability, AUC and decision scales."""
    loader = DataLoader(
        ds, batch_sampler=LengthSortedBatchSampler(ds.jet_lengths(), bs),
        pin_memory=device.type == "cuda", collate_fn=collate,
    )
    model.eval()
    graph = None
    if device.type == "cuda":
        graph = BucketedCUDAGraphEvalRunner(model, bs, 4, device)
    try:
        observed = ordered_outputs(model, loader, len(ds), device, graph)["logits"]
    finally:
        if graph is not None:
            graph.clear()
    check = compare(reference, observed)
    for key, raw in (("saved_auc", reference), ("replayed_auc", observed)):
        check[key] = float(roc_auc_score(ds.labels, binary_scores(raw)))
    # Retain exact changed logits so a public reconstruction can verify every
    # summary, including small changes below the investigation thresholds.
    rows = np.flatnonzero((reference != observed).any(axis=1))
    return check, rows, observed[rows]


def verify_cell(r, source, train, panels, device, logger, deltas):
    """Consume only verified tensor states. Subject all trained and untrained states to both checks."""
    run, cfg = r["run_id"], r["config"]
    if json.loads(source(f"{run}/record.json").read_bytes()) != r:
        raise ValueError(f"{run} public record differs from the checked local copy")
    spec, collate = release_inputs(cfg)
    model = build_model_phase(cfg, spec, {}, logger).to(device)
    summary = {"panels": {}, "weights_sha256": r["weights_sha256"]}
    cached = {}
    for key, (ds, mass) in panels.items():
        name = f"{run}-{key}.npz"
        data = load_arrays(DIRECTORY / name, r["arrays"][name])
        np.testing.assert_array_equal(ds.labels, data["targets"])
        if mass is not None:
            summary["max_mass_error_gev"] = float(np.max(np.abs(mass - data["mass"])))
        cached[key] = data["logits"]
        summary["panels"][key] = {}
    for i, step in enumerate(STEPS):
        weights = source(f"{run}/step-{step}.pt")
        if digest(weights) != r["weights_sha256"][str(step)]:
            raise ValueError(f"{run} public weight digest mismatch at step {step}")
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        if not step:
            if state_hash(model) != r["initial_state_sha256"]:
                raise ValueError("Initial state differs from the training record")
            summary["first"] = first_step(model, r, train, collate, device)
            logger.info("%s first-step comparisons %s", run, summary["first"])
        for key, (ds, _) in panels.items():
            check, rows, logits = replay_panel(
                model, ds, cached[key][i], cfg["training"]["eval_batch_size"], collate, device
            )
            prefix = f"{run}-{key}-{step}"
            deltas[f"{prefix}-rows"] = rows
            deltas[f"{prefix}-logits"] = logits
            summary["panels"][key][str(step)] = check
            logger.info(
                "%s step %d %s, %d/%d exact, %d decisions changed, max probability error %.6g",
                run, step, key, check["same_rows"], check["n"],
                check["changed_decisions"], check["probability"]["max"],
            )
    return summary


def main():
    """Require one immutable Hub revision for the entire sweep. Save partial progress separately."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", required=True, help="Control Hub commit, all 40 hex digits")
    parser.add_argument("--out", type=Path, default=Path("tmp/control-replay"))
    args = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}", args.revision):
        parser.error("Use an immutable Hub revision")
    env = load_project_env()
    logger, _ = setup_logger("control-replay", env["LOGS_DIR"], "verify-controls")
    records = verified_controls()["records"]
    if len(records) != len(CELLS) or not all("assessment" in r for r in records):
        raise ValueError("Complete all registered cells before this verification")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Match the diagnostic run settings explicitly on both matrix multiplication backends.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    root = Path(env["DATA_DIR"]) / "top" / "csr"
    cap = records[0]["config"]["data"]["max_constituents"]
    train, panels = sealed_inputs(root, cap)
    args.out.mkdir(parents=True, exist_ok=True)
    logger.info("Checking %s at %s on %s", MODEL, args.revision, device)
    result = {
        "repo": MODEL, "revision": args.revision, "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "runs": {},
    }

    def source(name):
        return Path(hf_hub_download(MODEL, name, revision=args.revision))

    deltas = {}
    for r in records:
        started = perf_counter()
        summary = verify_cell(r, source, train, panels, device, logger, deltas)
        summary["wall_seconds"] = round(perf_counter() - started, 2)
        result["runs"][r["run_id"]] = summary
        atomic_write_json(args.out / f"{r['run_id']}.json", summary)
    delta_file = args.out / "replay.npz"
    save_arrays(delta_file, **deltas)
    result["deltas_sha256"] = digest(delta_file)
    atomic_write_json(args.out / "replay.json", result)
    logger.info("Saved all comparisons in %s", args.out)


if __name__ == "__main__":
    main()
