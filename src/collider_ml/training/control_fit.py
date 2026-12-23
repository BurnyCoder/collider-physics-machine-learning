"""Validation-only intervention using the original C1a recipe.

Separate the update and assessment paths. No test split, fitted temperature or
benchmark selection enters this module. See reports/reviews/validation-control-protocol.md.
"""

import hashlib
import json
import platform
import subprocess
from copy import copy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from collider_ml.data.datasets import (
    CSRJetDataset,
    LengthSortedBatchSampler,
    ThreadedPrefetchLoader,
    WithinMacroBatchLengthSampler,
)
from collider_ml.evaluation.control_records import (
    check_record,
    inputs,
    save_arrays,
    selection_record,
    trace_statistics,
)
from collider_ml.evaluation.controls import (
    CELLS,
    SIZE,
    STEPS,
    identity,
    summarize,
    validate_batches,
)
from collider_ml.evaluation.evidence import check_indices, digest
from collider_ml.evaluation.reproduction import ordered_outputs
from collider_ml.pipeline import (
    _extract_jet_mass_array,
    _panel_digest,
    build_model_phase,
    load_yaml_config,
    training_identity,
)
from collider_ml.publication.data import ROOT
from collider_ml.release import release_inputs
from collider_ml.utils import atomic_write_json, get_hardware_telemetry, seed_everything

from .cuda_graphs import BucketedCUDAGraphEvalRunner
from .losses import CompositeJetLoss
from .optimizers import build_optimizer
from .trainer import (
    TrainConfig,
    _save_checkpoint_atomic,
    extract_sample_jet_predictions,
    train_model,
)

RECIPE = ROOT / "configs" / "t1_c1a_top.yaml"
DEVICE = torch.device("cuda")


def configuration(cell):
    """Change only the registered seed pair and identity. The benchmark phase is omitted."""
    run_id = identity(cell)
    cfg = load_yaml_config(RECIPE)
    cfg["run_id"] = run_id
    cfg["seed"], cfg["data"]["control_seed"] = CELLS[cell - 1]
    cfg.pop("evaluation")
    t = cfg["training"]
    if (
        cfg["dataset"] != "top"
        or not cfg["data"]["shuffle_labels"]
        or t["max_steps"] != STEPS[-1]
        or t["val_interval_steps"] != STEPS[1]
        or t["max_val_batches"] * t["eval_batch_size"] != SIZE
    ):
        raise ValueError("Recipe does not match the fixed protocol")
    return cfg


def code_version():
    """Identify the implementation even when replaying an exported source tree."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


class VerifiedBatches:
    """Check assigned labels on the consumer side of the queue, excluding unused prefetch."""

    def __init__(self, loader, expected):
        self.loader = loader
        self.expected = expected
        self.rows = []

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for batch in self.loader:
            self.rows.append(validate_batches(batch, self.expected).astype(np.uint32))
            # The loss needs labels. The model receives only the four explicit inputs
            # in trainer.forward_model_batch or the equivalent graph capture.
            yield {k: v for k, v in batch.items() if k != "indices"}


def loader(ds, sampler, collate):
    """Use the same pinned-memory and prefetch settings as the original GPU run."""
    return ThreadedPrefetchLoader(
        DataLoader(
            ds, batch_sampler=sampler, pin_memory=DEVICE.type == "cuda" and torch.cuda.is_available(),
            collate_fn=collate,
        )
    )


def val_loader(ds, cfg, collate):
    """Sort only within the chosen panel and batch by constituent count."""
    batch_size = cfg["training"]["eval_batch_size"]
    return loader(ds, LengthSortedBatchSampler(ds.jet_lengths(), batch_size), collate)


def state_hash(model):
    """Hash tensor content, independent of PyTorch archive metadata."""
    return tensor_hash(model.state_dict())


def tensor_hash(state):
    """Use the same ordered names, dimensions, data types and bytes for exported weights."""
    h = hashlib.sha256()
    for name, tensor in state.items():
        h.update(str((name, tensor.shape, tensor.dtype)).encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def snapshot(model, path):
    """Store inference tensors only. Full trainer state remains private on the workstation."""
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    if path.exists():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        torch.testing.assert_close(saved, state, rtol=0, atol=0)
    else:
        _save_checkpoint_atomic(path, state)


def predict(model, ds, cfg, collate, directory, step, expected_hash):
    """Run the pinned evaluation state on one panel, excluding labels and indices."""
    path = directory / f"step-{step}.pt"
    if digest(path) != expected_hash:
        raise ValueError("Wrong validation weights")
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    model.to(DEVICE).eval()
    graph = None
    if DEVICE.type == "cuda" and cfg["training"]["use_cuda_graphs"]:
        graph = BucketedCUDAGraphEvalRunner(model, cfg["training"]["eval_batch_size"], 4, DEVICE)
    try:
        return ordered_outputs(model, val_loader(ds, cfg, collate), len(ds), DEVICE, graph)[
            "logits"
        ]
    finally:
        if graph is not None:
            graph.clear()


def examples(ds, collate, rows, logits):
    """Keep the first four jets and every state's response to the same inputs."""
    batch = collate([ds[int(i)] for i in rows[:4]])
    return {
        str(step): extract_sample_jet_predictions(batch, torch.from_numpy(pair[:4]), ("QCD", "Top"))
        for step, pair in zip(STEPS, logits, strict=True)
    }


def fit(cell, env, out, logger):
    """Fit the fixed schedule, freeze all A predictions and bind each optimizer input."""
    cfg = configuration(cell)
    run_id, seed, perm_seed = cfg["run_id"], cfg["seed"], cfg["data"]["control_seed"]
    record = out / f"{run_id}.json"
    if record.exists():
        raise FileExistsError(f"Refusing to overwrite {record}")
    start = perf_counter()
    meta, raw = inputs()
    seed_everything(seed)
    spec, collate = release_inputs(cfg)
    root = Path(env["DATA_DIR"]) / "top" / "csr"
    cap = cfg["data"]["max_constituents"]
    train = CSRJetDataset.from_csr_h5(
        root / "train.csr.h5", max_constituents=cap, shuffle_labels=True, control_seed=perm_seed
    )
    panel = CSRJetDataset.from_csr_h5(root / "val.csr.h5", max_constituents=cap, max_jets=SIZE)
    # Check the data loader's shuffle independently by permuting row IDs.
    perm = np.random.default_rng(perm_seed).permutation(len(train)).astype(np.uint32)
    expected = raw["train"][perm]
    np.testing.assert_array_equal(expected, train.labels)
    original = copy(train)
    original.labels = raw["train"].astype(np.int64)
    if (
        _panel_digest(original) != meta["panel"]["train"]
        or _panel_digest(panel) != meta["panel"]["selection"]
    ):
        raise ValueError("Training data or selection prefix changed")
    del original
    np.testing.assert_array_equal(panel.labels, raw["val"][:SIZE])
    perm_file = out / f"perm-{perm_seed}.npz"
    save_arrays(perm_file, perm=perm)
    recipe = training_identity(cfg, {"train_ds": train, "val_ds": panel})
    t = TrainConfig(
        run_id=run_id,
        checkpoint_dir=env["CHECKPOINT_DIR"],
        logs_dir=env["LOGS_DIR"],
        recipe_sha256=recipe,
        **cfg["training"],
    )
    sampler = WithinMacroBatchLengthSampler(
        train.jet_lengths(), t.batch_size, t.grad_accum_steps, drop_last=True
    )
    batches = VerifiedBatches(loader(train, sampler, collate), expected)
    directory = Path(t.checkpoint_dir) / run_id
    latest = directory / "latest.pt"
    log = Path(t.logs_dir) / f"{run_id}_metrics.jsonl"
    model = build_model_phase(cfg, spec, {}, logger)
    if getattr(model, "expects_batch_dict", False):
        raise ValueError("C1a must take explicitly named model inputs")
    initial = state_hash(model)
    snapshot(model, directory / "step-0.pt")
    if cell in range(2, 6):
        first = json.loads((out / f"{identity(1)}.json").read_bytes())
        if initial != first["initial_state_sha256"]:
            raise ValueError("A change of targets also changed initialization")
    start_step = 0
    if latest.exists():
        # Trusted local resume state only. The public artifacts contain tensors only.
        start_step = int(torch.load(latest, weights_only=False, map_location="cpu")["global_step"])
    elif log.exists():
        # Keep the interrupted log while resuming from the unchanged initialization.
        log.rename(log.with_name(f"{log.stem}.interrupted-{log.stat().st_mtime_ns}.jsonl"))
    logger.info("Starting cell %s at step %s with recipe %s", cell, start_step, recipe)

    def capture(step, module, batch):
        check_indices(batch["indices"], SIZE)
        np.testing.assert_array_equal(batch["targets"], panel.labels)
        # Keep a complete trace at both recoverable checkpoints, including a replayed prefix.
        rows = np.concatenate(batches.rows)
        if len(rows) != step * t.grad_accum_steps * t.batch_size:
            raise ValueError("Missing or repeated optimizer input batches")
        snapshot(module, directory / f"step-{step}.pt")
        save_arrays(directory / f"selection-{step}.npz", logits=batch["logits"], rows=rows)

    summary = train_model(
        model,
        batches,
        val_loader(panel, cfg, collate),
        build_optimizer(model, **cfg["optimizer"]),
        CompositeJetLoss(num_classes=2, **cfg["loss"]),
        t,
        logger,
        on_validation=capture,
    )
    weights = {str(s): digest(directory / f"step-{s}.pt") for s in STEPS}
    parts = [predict(model, panel, cfg, collate, directory, 0, weights["0"])]
    rows = np.array([], dtype=np.uint32)
    for step in STEPS[1:]:
        with np.load(directory / f"selection-{step}.npz", allow_pickle=False) as history:
            parts.append(history["logits"])
            np.testing.assert_array_equal(rows, history["rows"][: len(rows)])
            rows = history["rows"]
    order_file = out / f"order-{seed}.npz"
    save_arrays(order_file, order=rows)
    trace = trace_statistics(
        raw["train"], rows, perm, perm_seed, t.max_steps * t.grad_accum_steps * t.batch_size
    )
    logits = np.stack(parts)
    a = selection_record(panel.labels, raw["val_keep"][:SIZE], logits)
    local = torch.load(latest, weights_only=False, map_location="cpu")
    if local["best_step"] != a["selected"] or local["global_step"] != t.max_steps:
        raise ValueError("Independent A selection disagrees with trainer")
    path = out / f"{run_id}-selection.npz"
    save_arrays(path, logits=logits, indices=np.arange(SIZE), targets=panel.labels)
    events = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    result = {
        "cell": cell,
        "run_id": run_id,
        "config": cfg,
        "code_revision": code_version(),
        "versions": {
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "inputs_sha256": meta["inputs_sha256"],
        "recipe_sha256": recipe,
        "initial_state_sha256": initial,
        "weights_sha256": weights,
        "arrays": {p.name: digest(p) for p in (perm_file, order_file, path)},
        "training": {
            k: summary[k]
            for k in ("elapsed_sec", "n_params", "n_trainable_params", "best_val_score", "hardware")
        },
        "start_step": start_step,
        "events": events,
        "trace": trace,
        "selection": a,
        "selection_examples": examples(panel, collate, range(SIZE), logits),
        "fit_wall_seconds": round(perf_counter() - start, 2),
    }
    atomic_write_json(record, result)
    logger.info("Froze panel A selection and three weight states for %s. %s", run_id, a)


def assessment_subset(ds, ids):
    """Provide consecutive panel-local positions to the order-restoring evaluator."""
    p4 = [ds.get_p4_slice(i) for i in ids]
    offsets = np.cumsum([0, *map(len, p4)])
    return CSRJetDataset(
        offsets, np.concatenate(p4), ds.labels[ids], max_constituents=ds.max_constituents
    )


def assess(cell, env, out, logger):
    """Evaluate every frozen state on the same retained B rows without further training."""
    start = perf_counter()
    result = check_record(cell, out)
    if "assessment" in result:
        raise FileExistsError("Assessment already exists. Use --recompute to check it.")
    cfg = configuration(cell)
    if cfg != result["config"]:
        raise ValueError("Configuration changed after A selection")
    run_id = result["run_id"]
    selected = result["selection"]["selected"]
    meta, raw = inputs()
    ds = CSRJetDataset.from_csr_h5(
        Path(env["DATA_DIR"]) / "top" / "csr" / "val.csr.h5",
        max_constituents=cfg["data"]["max_constituents"],
    )
    if _panel_digest(ds) != meta["panel"]["val"]:
        raise ValueError("Validation inputs changed")
    ids = raw["assessment"]
    b = assessment_subset(ds, ids)
    np.testing.assert_array_equal(b.labels, raw["val"][ids])
    directory = Path(env["CHECKPOINT_DIR"]) / run_id
    spec, collate = release_inputs(cfg)
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = build_model_phase(cfg, spec, {}, logger)
    parts = []
    for step in STEPS:
        logger.info("Evaluating panel B for %s at fixed step %d", run_id, step)
        parts.append(
            predict(model, b, cfg, collate, directory, step, result["weights_sha256"][str(step)])
        )
    logits = np.stack(parts)
    mass = _extract_jet_mass_array(b)
    path = out / f"{run_id}-assessment.npz"
    save_arrays(path, logits=logits, indices=ids, targets=b.labels, mass=mass)
    result["arrays"][path.name] = digest(path)
    result["assessment_examples"] = examples(ds, collate, ids, logits)
    result["assessment_hardware"] = get_hardware_telemetry(DEVICE)
    result["assessment_revision"] = code_version()
    logger.info("Recomputing shared bootstrap draws and fixed-score label randomizations")
    result["assessment"] = summarize(b.labels, logits, mass, selected)
    result["assessment_positive"] = int(b.labels.sum())
    result["assessment_wall_seconds"] = round(perf_counter() - start, 2)
    atomic_write_json(out / f"{run_id}.json", result)
    check_record(cell, out)
    logger.info("B at the fixed endpoint %s", result["assessment"][str(STEPS[-1])])
