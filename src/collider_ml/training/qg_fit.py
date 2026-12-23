"""Train only the specified QG baseline with a complete row and selection record."""

import json
import platform
from pathlib import Path

import numpy as np
import torch

from collider_ml.evaluation.control_records import save_arrays
from collider_ml.evaluation.evidence import check_indices, digest
from collider_ml.evaluation.qg_followup import (
    DIRECTORY,
    PREFIX,
    RUN,
    STEPS,
    check_epochs,
    choose_winner,
    configuration,
    verify_inputs,
)
from collider_ml.evaluation.qg_order import check_columns, replay_order
from collider_ml.evaluation.qg_records import input_record, verify_fit
from collider_ml.pipeline import (
    build_model_phase,
    check_frozen_selection,
    prepare_data_phase,
    train_phase,
)
from collider_ml.utils import atomic_write_json, seed_everything

from .control_fit import VerifiedBatches, code_version, snapshot, state_hash


class EpochBatches(VerifiedBatches):
    """Keep the CPU random state from before the prefetch thread starts each epoch."""

    def __init__(self, loader, expected, directory, completed):
        super().__init__(loader, expected)
        self.directory = directory
        self.completed = completed

    def __iter__(self):
        # A resumed partial epoch must begin with the exact same sampler state.
        path = self.directory / f"epoch-{self.completed+1}.npz"
        save_arrays(path, state=torch.get_rng_state().numpy())
        self.completed += 1
        yield from super().__iter__()


def load_states(directory, epochs):
    """Use the original states even when a run restarted within an epoch."""
    data = []
    for i in range(1, epochs+1):
        with np.load(directory / f"epoch-{i}.npz", allow_pickle=False) as record:
            data.append(record["state"])
    return np.stack(data)


def new_rows(rows, n, history):
    """Recognize the sampler prefix skipped by the trainer when resuming an epoch."""
    skipped = len(rows) - n
    if n < 1 or skipped < 0 or skipped > len(history) or (
        skipped and not np.array_equal(rows[:skipped], history[-skipped:])
    ):
        raise ValueError("Inconsistent row order across restart")
    return rows[skipped:]


def device_name():
    """Make any silent CPU substitution fail before constructing the real data loaders."""
    if not torch.cuda.is_available():
        raise ValueError("This fit requires the designated CUDA device")
    return torch.cuda.get_device_name()


def fit(env, logger, out=DIRECTORY):
    """Run the standard training phase on training and validation only, then freeze."""
    if (out / "fit.json").exists():
        raise ValueError("Use a new fit directory")
    device = device_name()
    cfg = configuration()
    seed_everything(cfg["seed"])
    data = prepare_data_phase(cfg, env, logger, fit_only=True)
    inputs = input_record()
    verify_inputs(data, inputs, fit_only=True)
    model = build_model_phase(cfg, data, env, logger)
    initial = state_hash(model)
    train_y, val_y = data["train_ds"].labels, data["val_ds"].labels[:PREFIX]
    lengths = data["train_ds"].jet_lengths()
    check_columns(train_y, lengths)
    root = Path(env["CHECKPOINT_DIR"]) / RUN
    latest, best = root / "latest.pt", root / "best.pt"
    log = Path(env["LOGS_DIR"]) / (RUN + "_metrics.jsonl")
    directory = root / "trace"
    directory.mkdir(parents=True, exist_ok=True)
    train = cfg["training"]
    visits = train["batch_size"] * train["grad_accum_steps"]
    period = visits * train["val_interval_steps"]
    source = {
        "config": cfg, "code": code_version(), "inputs": inputs, "initial_state": initial,
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "numpy": str(np.__version__),
        "system": platform.platform(), "gpu": device,
    }
    # Keep one record per validation event. A restart may replay only the current
    # sampler prefix. It must match the order already supplied to the earlier loss.
    bound = directory / "source.json"
    if bound.exists():
        if json.loads(bound.read_bytes()) != source:
            raise ValueError("Implementation, device, recipe, initialization or data changed on resume")
    elif latest.exists() or best.exists() or log.exists():
        raise ValueError("Pre-existing state without a matching source record")
    else:
        atomic_write_json(bound, source)
    resumed = directory / "restarts.json"
    restarts = json.loads(resumed.read_bytes()) if resumed.exists() else []
    if latest.exists():
        prior = torch.load(latest, map_location="cpu", weights_only=False)
        start = prior["global_step"]
        if prior["run_id"] != RUN or start not in STEPS or not log.exists():
            raise ValueError("Invalid local restart state")
        restarts.append(start)
        atomic_write_json(resumed, restarts)
        del prior
    elif log.exists():
        raise ValueError("Inspect interruptions before the first checkpoint before restarting")

    completed = (restarts[-1] * visits // len(train_y)) if latest.exists() else 0
    batches = EpochBatches(data["train_loader"], train_y, directory, completed)
    data["train_loader"] = batches

    def read_at(step):
        with np.load(directory / (str(step)+".npz"), allow_pickle=False) as d:
            return dict(d)

    def capture(step, fitted, result):
        check_indices(result["indices"], PREFIX)
        np.testing.assert_array_equal(result["targets"], val_y)
        rows = np.concatenate(batches.rows)
        batches.rows.clear()
        if len(rows) > period:
            history = np.concatenate([read_at(s)["rows"] for s in STEPS if s < step])
        else:
            history = np.empty(0)
        rows = new_rows(rows, period, history)
        save_arrays(
            directory / (str(step)+".npz"), rows=rows,
            state=np.array(state_hash(fitted)), logits=result["logits"],
        )
        atomic_write_json(directory / (str(step)+".json"), result["samples"])

    summary = train_phase(cfg, data, model, env, logger, resume=True, on_validation=capture)
    snapshots = [read_at(step) for step in STEPS]
    order = np.concatenate([d["rows"] for d in snapshots])
    epochs = check_epochs(order, len(train_y), STEPS[-1] * visits)
    rng = load_states(directory, epochs)
    replay_order(order, lengths, rng, visits)
    validation = np.stack([d["logits"] for d in snapshots])
    chosen, aucs = choose_winner(val_y, validation, STEPS)
    state = torch.load(best, map_location="cpu", weights_only=False)
    check_frozen_selection(state, cfg, data, digest(best))
    model.load_state_dict(state["model_state"], strict=True)
    if chosen != state["global_step"] or max(aucs) != state["best_val_score"]:
        raise ValueError("Validation selection does not reproduce")
    weights = root / "model_weights.pt"
    snapshot(model, weights)
    history = [json.loads(row) for row in log.read_text(encoding="utf-8").splitlines()]
    path = out / "trajectory.npz"
    save_arrays(path, order=order, train_y=train_y.astype("u1"), val_y=val_y, logits=validation,
                epoch_states=rng, train_length=lengths.astype("u1"))
    record = {
        **source, "total_steps": summary["total_steps"], "epochs": epochs, "restarts": restarts,
        "elapsed_sec": summary["elapsed_sec"], "hardware": summary["hardware"], "history": history,
        "params": summary["n_params"], "trainable": summary["n_trainable_params"],
        "best_step": chosen, "validation_aucs": aucs, "states": [d["state"].item() for d in snapshots],
        "samples": json.loads((directory / (str(chosen)+".json")).read_bytes()),
        "selected_state": state_hash(model), "best_metrics": state["best_val_metrics"],
        "weights_sha256": digest(weights), "checkpoint_sha256": digest(best),
        "trajectory_sha256": digest(path), "recipe_sha256": state["recipe_sha256"],
    }
    atomic_write_json(out / "fit.json", record)
    return verify_fit(out)
