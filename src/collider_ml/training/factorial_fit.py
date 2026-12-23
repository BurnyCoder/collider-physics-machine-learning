"""Train one prespecified early Top cell using only training and validation sources."""

import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from collider_ml.data.datasets import CSRJetDataset
from collider_ml.evaluation.control_records import save_arrays
from collider_ml.evaluation.evidence import check_indices, digest
from collider_ml.evaluation.factorial import CODES, DIRECTORY, SEEDS, SIZE, UPDATES, config
from collider_ml.evaluation.factorial_inputs import verified_inputs
from collider_ml.evaluation.factorial_records import (
    check_new_block,
    check_panel,
    compare_initial,
    name,
    trace,
    verify_cell,
)
from collider_ml.pipeline import (
    _panel_digest,
    build_model_phase,
    check_frozen_selection,
    train_phase,
    training_identity,
)
from collider_ml.publication.data import ROOT
from collider_ml.release import release_inputs
from collider_ml.utils import atomic_write_json, seed_everything

from .control_fit import (
    VerifiedBatches,
    assessment_subset,
    code_version,
    loader,
    snapshot,
    state_hash,
    tensor_hash,
    val_loader,
)
from .trainer import forward_model_batch


def prepare(cfg, data_root, locked):
    """Use exactly two sources. Order the training batches once, before prefetch."""
    meta, rows, labels = locked
    spec, collate = release_inputs(cfg)
    root = Path(data_root) / "top" / "csr"

    def source(split):
        data = CSRJetDataset.from_csr_h5(
            root / (split+".csr.h5"), max_constituents=cfg["data"]["max_constituents"]
        )
        if _panel_digest(data) != meta["panels"][split] or not np.array_equal(data.labels, labels[split]):
            raise ValueError(f"{split} source changed")
        return data

    train = source("train")
    val = assessment_subset(source("val"), rows["panel"])
    order = rows["order"][SEEDS.index(cfg["seed"])]
    # DataLoader accepts an explicit sequence of index batches. Do not sort within
    # updates or let the sampler draw a second permutation.
    # https://docs.pytorch.org/docs/2.11/data.html#loading-batched-and-non-batched-data
    sampler = order.reshape(-1, cfg["training"]["batch_size"]).tolist()
    batches = VerifiedBatches(loader(train, sampler, collate), labels["train"])
    return {
        **spec, "class_names": ("QCD", "Top"), "train_ds": train, "val_ds": val,
        "train_loader": batches, "val_loader": val_loader(val, cfg, collate),
    }, collate


@torch.no_grad()
def initial_logits(model, batch, device):
    """Measure the first training inputs before any update or dropout draw."""
    model.to(device).eval()
    try:
        # forward_model_batch passes only the four named tensors. Leave out targets explicitly.
        inputs = {k: batch[k].to(device) for k in ("fourmomenta", "scalars", "mask", "is_spurion")}
        return forward_model_batch(model, inputs).cpu().numpy()
    finally:
        model.train()


def norms(model):
    """Euclidean size of each group of additional zero-initialized weights, including biases."""
    def measure(params):
        return sum(float(p.detach().double().square().sum()) for p in params)**.5

    return {
        "sv": measure(b.mlp.s_to_v_gate.weight for b in model.blocks),
        "vs": measure(b.mlp.v_to_s_out.weight for b in model.blocks),
        "pair": measure(model.pair_encoder.fc_out.parameters()),
    }


def software_hash():
    """Compare training sources across commits that change only results or publications."""
    src = ROOT/"src"/"collider_ml"
    paths = [ROOT/"uv.lock", ROOT/"pyproject.toml", ROOT/"scripts"/"audit_factorial.py"]
    paths.extend(p for p in src.rglob("*.py") if not {"publication", "dashboard"}.intersection(p.parts))
    h = hashlib.sha256()
    for path in sorted(paths):
        body = path.read_bytes().replace(b"\r\n", b"\n")
        h.update(path.relative_to(ROOT).as_posix().encode() + b"\0" + hashlib.sha256(body).digest())
    return h.hexdigest()


def required_device():
    """Prevent silent CPU fallback for the actual study."""
    if not torch.cuda.is_available():
        raise ValueError("This experiment requires CUDA")
    return torch.device("cuda")


def start_record(cell, cfg, model, batch, data, locked, device):
    """Match the first block member before training, including the actual CUDA start."""
    meta, rows, labels = locked
    if tuple(cfg["factorial"].values()) != model.training_factors or any(norms(model).values()):
        raise ValueError("Unexpected implementation or nonzero added paths at initialization")
    start = initial_logits(model, batch, device)
    rng = hashlib.sha256(torch.get_rng_state().numpy())
    if device.type == "cuda":
        rng.update(torch.cuda.get_rng_state().cpu().numpy())
    info = {
        "cell": cell, "config": cfg, "code": code_version(), "software_sha256": software_hash(),
        "initial_state": state_hash(model), "rng_sha256": rng.hexdigest(),
        "inputs_sha256": meta["arrays"]["inputs"], "recipe_sha256": training_identity(cfg, data),
        "params": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "trace": trace(rows["order"][SEEDS.index(cfg["seed"])], labels["train"]),
        "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "numpy": str(np.__version__), "system": platform.platform(),
    }
    return info, start


def bind_source(root, info, log):
    """Retain interrupted logs and require the identical source on any restart."""
    root.mkdir(exist_ok=True, parents=True)
    source = root/"source.json"
    if source.exists():
        if json.loads(source.read_bytes()) != info:
            raise ValueError("Resume must use identical inputs, initial state and code")
    elif log.exists() or any(root.iterdir()):
        raise FileExistsError("Previous run has no verified source")
    else:
        atomic_write_json(source, info)
    # This short experiment has exactly one checkpoint. Interrupted optimization
    # before it starts over at the same seed. Never erase the previous history.
    if log.exists() and not (root/"endpoint.json").exists():
        if (root/"latest.pt").exists() or (root/"endpoint.npz").exists():
            raise ValueError("Inspect incomplete endpoint and preserve its original responses")
        log.rename(log.with_name(f"{log.stem}.interrupted-{log.stat().st_mtime_ns}.jsonl"))


def fit(cell, env, logger, out=DIRECTORY):
    """Run one cell or finalize its saved endpoint. Earlier parts stay immutable."""
    cfg = config(cell)
    run = cfg["run_id"]
    path = out/(name(cell)+".json")
    if path.exists():
        raise ValueError("Cell already finalized")
    device = required_device()
    if sorted(p.stem for p in out.glob("cell-*.json")) != [name(i) for i in range(1, cell)]:
        raise ValueError("Cannot skip or repeat a cell")
    start = perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed_everything(cfg["seed"])
    locked = verified_inputs()
    data, collate = prepare(cfg, env["DATA_DIR"], locked)
    model = build_model_phase(cfg, data, env, logger)
    _, rows, labels = locked
    order = rows["order"][SEEDS.index(cfg["seed"])]
    first_batch = collate([data["train_ds"][int(i)] for i in order[:cfg["training"]["batch_size"]]])
    info, init = start_record(cell, cfg, model, first_batch, data, locked, device)
    first = cell - (cell-1) % len(CODES)
    if first != cell:
        prior, z0, _ = verify_cell(first, locked, out)
        compare_initial(prior, z0, info, init)
    else:
        # All previous blocks must use the same implementation and different random starts.
        check_new_block((verify_cell(i, locked, out)[0] for i in range(1, first, len(CODES))), info)
    root = Path(env["CHECKPOINT_DIR"])/run
    log = Path(env["LOGS_DIR"])/(run+"_metrics.jsonl")
    bind_source(root, info, log)
    saved, meta = root/"endpoint.npz", root/"endpoint.json"
    weights, latest = root/"model_weights.pt", root/"latest.pt"
    ids, y = rows["panel"], labels["val"][rows["panel"]]

    def capture(step, module, result):
        # The trainer writes only a validation event at the fixed endpoint.
        if step != UPDATES or saved.exists() or meta.exists():
            raise ValueError("Unexpected validation event")
        check_indices(result["indices"], SIZE)
        np.testing.assert_array_equal(result["targets"], y)
        consumed = np.concatenate(data["train_loader"].rows)
        np.testing.assert_array_equal(consumed, order)
        if trace(consumed, labels["train"]) != info["trace"]:
            raise ValueError("A training index or label changed")
        snapshot(module, weights)
        save_arrays(saved, logits=result["logits"], indices=ids, targets=y, initial_logits=init)
        atomic_write_json(meta, {
            "step": step, "samples": result["samples"], "final_state": state_hash(module),
            "arrays_sha256": digest(saved), "norms": norms(module), "weights_sha256": digest(weights),
            "history": [json.loads(row) for row in log.read_text(encoding="utf-8").splitlines()],
            "seconds_to_capture": round(perf_counter()-start, 3),
        })

    if not meta.exists():
        logger.info("Starting %s. Fixed order SHA-256 %s", run, info["trace"]["order_sha256"])
        train_phase(cfg, data, model, env, logger, resume=False, on_validation=capture)
    else:
        logger.info("Finalizing existing endpoint for %s without training or validation", run)

    endpoint = json.loads(meta.read_bytes())
    if digest(saved) != endpoint["arrays_sha256"] or digest(weights) != endpoint["weights_sha256"]:
        raise ValueError("Endpoint or weights changed after training")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if tensor_hash(state) != endpoint["final_state"]:
        raise ValueError("Exported tensors differ from validation state")
    if latest.exists():
        checkpoint = torch.load(latest, map_location="cpu", weights_only=False)
        check_frozen_selection(checkpoint, cfg, data, digest(latest))
        if checkpoint["global_step"] != UPDATES or tensor_hash(checkpoint["model_state"]) != endpoint["final_state"]:
            raise ValueError("Unexpected final step or weights")
    with np.load(saved, allow_pickle=False) as arrays:
        values, _ = check_panel(arrays, y, ids)
        np.testing.assert_array_equal(init, arrays["initial_logits"])
        destination = path.with_suffix(".npz")
        save_arrays(destination, **arrays)
    if digest(destination) != endpoint["arrays_sha256"]:
        raise ValueError("Public and private endpoint archives differ")
    interrupted = sorted(log.parent.glob(log.stem+".interrupted-*.jsonl"))
    record = {
        **info, **endpoint, "values": values, "checkpoint_saved": latest.exists(),
        "interruptions": [[json.loads(s) for s in p.read_text().splitlines()] for p in interrupted],
    }
    atomic_write_json(path, record)
    verify_cell(cell, locked, out)
    logger.info("Frozen %s at the specified endpoint. %s", run, values)
    return record
