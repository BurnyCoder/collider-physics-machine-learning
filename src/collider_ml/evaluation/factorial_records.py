"""Bind every fixed endpoint to the prescribed order, source rows and common start."""

import hashlib
import json
from math import isclose

import numpy as np

from .control_records import load_arrays
from .evidence import independent_metrics, optimizer_rate
from .factorial import CODES, DIRECTORY, SEEDS, SIZE, UPDATES, cell_spec, config, schedule
from .factorial_estimates import aggregate, losses
from .factorial_inputs import verified_inputs
from .factorial_truth import sensitivity
from .factorial_truth import verified as truth_subset
from .qg_records import check_examples

# Result-only Git commits advance between fits. Compare the training source digest
# and environment recorded by training.factorial_fit.start_record instead.
COMMON = (
    "inputs_sha256", "software_sha256", "gpu", "torch", "cuda", "numpy", "system", "params", "trainable",
)


def trace(order, y):
    """Digest the actual optimizer input sequence with the full verified assignment."""
    if (
        order.ndim != 1 or order.dtype.kind not in "ui" or len(order) == 0
        or order.min() < 0 or order.max() >= len(y) or len(np.unique(order)) != len(order)
        or y.ndim != 1 or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Invalid training rows")
    assigned = y[order].astype("u1")
    return {
        "n": len(order), "class_counts": np.bincount(assigned, minlength=2).tolist(),
        "order_sha256": hashlib.sha256(order.astype("<u4")).hexdigest(),
        "targets_sha256": hashlib.sha256(assigned).hexdigest(),
    }


def compare_initial(first, initial, record, logits):
    """Reject different starting weights, responses, inputs, software or devices within a seed."""
    keys = (*COMMON, "initial_state", "trace", "rng_sha256")
    if any(first[k] != record[k] for k in keys) or not np.array_equal(initial, logits):
        raise ValueError("Mismatch within a matched initialization")


def check_new_block(previous, record):
    """Detect reuse across seeds before counting signs. Distinct states alone cannot prove independence."""
    for prior in previous:
        if any(prior[k] != record[k] for k in COMMON):
            raise ValueError("Implementation or environment changed between seed blocks")
        if (
            prior["initial_state"] == record["initial_state"]
            or prior["rng_sha256"] == record["rng_sha256"]
            or prior["trace"]["order_sha256"] == record["trace"]["order_sha256"]
        ):
            raise ValueError("Repeated start or order across seed blocks")


def check_panel(data, y, ids):
    """Recover the independent metrics on all and only the recorded development rows."""
    z = data["logits"]
    if (
        not np.array_equal(data["targets"], y) or not np.array_equal(data["indices"], ids)
        or z.dtype != np.float32
    ):
        raise ValueError("Validation responses, row identities or classes differ")
    nll = losses(y, z)
    values = independent_metrics(y, z, 1.)
    if values["nll"] != nll.mean():
        raise ValueError("Per-jet losses differ from the independent aggregate")
    return {k: values[k] for k in ("accuracy", "roc_auc", "nll", "r50", "r30", "ece_raw")}, nll


def check_history(log, cfg, values):
    """Check all logged rates against the original warm-up and decay, before the next step.

    PyTorch starts LambdaLR at index zero and trainer.step advances it after each update.
    https://docs.pytorch.org/docs/2.11/generated/torch.optim.lr_scheduler.LambdaLR.html
    """
    t = cfg["training"]
    period = t["log_interval_steps"]
    expected = sorted({1, *range(period, UPDATES, period), UPDATES})
    if len(log) != len(expected)+1:
        raise ValueError("Incomplete history or more than one assessment")
    for step, row in zip(expected, log[:-1], strict=True):
        if (
            row["step"] != step or "val_roc_auc" in row or row["epoch"] != 1
            or not isclose(row["lr"], optimizer_rate(cfg, step), rel_tol=1e-12)
            or not np.isfinite([row[k] for k in ("loss_total", "loss_ce", "grad_norm")]).all()
            or row["loss_ce"] != row["loss_total"]
        ):
            raise ValueError("Training log inconsistent with the early schedule")
    val = log[-1]
    if val["step"] != UPDATES or val["val_n"] != SIZE or not abs(val["val_loss"]-values["nll"]) <= 6e-6:
        raise ValueError("Validation loss, endpoint or sample size changed")
    for key, digits in (("accuracy", 5), ("roc_auc", 6), ("r50", 2), ("r30", 2), ("ece_raw", 5)):
        if not abs(val["val_"+key]-values[key]) <= .50001 * 10**(-digits):
            raise ValueError(f"{key} differs from trainer telemetry")


def name(cell):
    """Separate numerical cell order from run IDs that include long seed values."""
    cell_spec(cell)
    return f"cell-{cell:02d}"


def verify_cell(cell, locked, directory=DIRECTORY):
    """Reconstruct a single fixed endpoint using public arrays alone."""
    meta, rows, labels = locked
    seed, code = cell_spec(cell)
    cfg = config(cell)
    item = json.loads((directory / (name(cell)+".json")).read_bytes())
    data = load_arrays(directory / (name(cell)+".npz"), item["arrays_sha256"])
    ids = rows["panel"]
    y = labels["val"][ids]
    values, nll = check_panel(data, y, ids)
    init = data["initial_logits"]
    if (
        item["cell"] != cell or item["config"] != cfg or item["step"] != UPDATES
        or item["inputs_sha256"] != meta["arrays"]["inputs"]
        or item["trace"] != trace(rows["order"][SEEDS.index(seed)], labels["train"])
        or init.shape != (cfg["training"]["batch_size"], 2)
        or init.dtype != np.float32 or not np.isfinite(init).all()
        or item["values"].keys() != values.keys()
        or any(not isclose(v, item["values"][k], rel_tol=1e-12, abs_tol=1e-13) for k, v in values.items())
        or item["initial_state"] == item["final_state"]
        or any(len(item[k]) != 64 for k in ("initial_state", "final_state", "recipe_sha256", "weights_sha256"))
        or len(item["code"]) != 40
    ):
        raise ValueError("Endpoint does not match the announced cell")
    for key, enabled in zip(("sv", "vs", "pair"), (code[0], code[0], code[1]), strict=True):
        norm = item["norms"][key]
        if not (np.isfinite(norm) and norm >= 0) or (enabled == "0" and norm != 0):
            raise ValueError("A disabled zero-initialized projection changed")
    check_history(item["history"], cfg, values)
    check_examples(item["samples"], y, data["logits"])
    return item, init, nll


def verify(directory=DIRECTORY, *, recheck_keys=False):
    """Only complete seed blocks enter contrasts. A partial matrix never produces tests."""
    locked = verified_inputs(recheck_keys=recheck_keys)
    meta, rows, labels = locked
    y = labels["val"][rows["panel"]]
    keep, exposure = truth_subset(locked)
    cells, blocks, per_jet = [], [], {}
    files = sorted(directory.glob("cell-*.json"))
    if {p.stem for p in directory.glob("cell-*.npz")} != {p.stem for p in files}:
        raise ValueError("Unpaired cell artifacts")
    if len(files) > len(schedule()):
        raise ValueError("Additional unplanned training cells")
    for cell, file in enumerate(files, 1):
        if file.stem != name(cell):
            raise ValueError("Missing or out-of-order factorial cells")
        seed, code = cell_spec(cell)
        item, init, nll = verify_cell(cell, locked, directory)
        if (cell-1) % len(CODES) == 0:
            check_new_block(cells[::len(CODES)], item)
            first, start, block = item, init, {}
        else:
            compare_initial(first, start, item, init)
        cells.append(item)
        block[code] = nll
        per_jet[seed, code] = nll
        if len(block) == len(CODES):
            blocks.append(block)
    analysis = aggregate(y, blocks)
    extra = {"exposure": exposure, "cells": [], "contrasts": {}}
    if min(exposure["kept"]) >= 2:
        extra.update(sensitivity(keep, per_jet))
        for key, row in extra["contrasts"].items():
            if row["full"] != analysis["contrasts"][key]["values"]:
                raise ValueError("The sensitivity check changed the primary contrast")
    return {"panel": meta, "cells": cells, "analysis": analysis, "sensitivity": extra}
