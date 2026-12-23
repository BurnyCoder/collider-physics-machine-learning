"""Verify the frozen QG training evidence without reading test responses."""

import json
from math import isclose
from pathlib import Path

import numpy as np
from scipy.special import expit

from collider_ml.publication.data import RESULTS

from .control_records import load_arrays
from .evidence import binary_scores, digest, independent_metrics, optimizer_rate
from .qg_followup import DIRECTORY, PREFIX, STEPS, check_epochs, choose_winner, configuration
from .qg_order import check_columns, replay_order


def check_examples(examples, labels, logits, panel=None):
    """Validate the deterministic class-interleaved examples and all selected predictions."""
    ids = np.column_stack([np.flatnonzero(labels == c)[:4] for c in (0, 1)]).ravel()
    if len(examples) != 8 or not np.array_equal([r["index"] for r in examples], ids):
        raise ValueError("Unexpected example selection")
    for row, i, z in zip(examples, ids, binary_scores(logits[ids]), strict=True):
        p = expit(np.array([-z, z]))
        if (
            row["true_label"] != labels[i] or row["pred_label"] != int(z >= 0)
            or not np.allclose(row["probabilities"], p, rtol=0, atol=5.1e-6)
            or not np.isclose(row["pred_prob"], p.max(), rtol=0, atol=5.1e-6)
        ):
            raise ValueError("Example label or prediction differs from its logit row")
        if panel is not None and (
            row["multiplicity"] != min(panel["test_length"][i], 128)
            or not np.isclose(row["jet_mass"], panel["test_mass"][i], rtol=0, atol=.006)
        ):
            raise ValueError("Example kinematics differ from the input panel")


def reconcile(logs, size, steps, values, states, best_step, selected):
    """Match the selected parameters to the first unrounded maximum."""
    if len(logs) != len(steps) or len(states) != len(steps) or len(values) != len(steps):
        raise ValueError("Incomplete validation history")
    for row, step, auc in zip(logs, steps, values, strict=True):
        if row["step"] != step or row["val_n"] != size or row["val_roc_auc"] != round(auc, 6):
            raise ValueError("Validation telemetry differs from the saved scores")
    idx = int(np.argmax(values))
    if best_step != steps[idx] or selected != states[idx]:
        raise ValueError("Wrong validation step or model state")


def input_record():
    """Compare the pre-fit manifest to the audited dataset identifiers."""
    data = json.loads((DIRECTORY / "inputs.json").read_bytes())
    if data["split_audit_sha256"] != digest(RESULTS / "_split_audit.json"):
        raise ValueError("Unknown source audit")
    return data["panels"]


def verify_fit(directory: Path = DIRECTORY, *, replay_sampler=False):
    """Reconstruct epoch coverage, telemetry, each AUC and the winning state."""
    cfg = configuration()
    fit = json.loads((directory / "fit.json").read_bytes())
    if fit["config"] != cfg or fit["inputs"] != input_record():
        raise ValueError("Unannounced fit or split")
    sample = load_arrays(directory / "trajectory.npz", fit["trajectory_sha256"])
    source = RESULTS / "frozen/qg_exp.npz"
    audit = json.loads((RESULTS / "_split_audit.json").read_bytes())["qg_exp"]
    if digest(source) != audit["panel_sha256"]:
        raise ValueError("Unknown validation reference")
    # NumPy opens individual NPZ members lazily. Test labels are never read here.
    with np.load(source, allow_pickle=False) as data:
        labels = data["val_y"][:PREFIX]
        np.testing.assert_array_equal(labels, sample["val_y"])
    train = cfg["training"]
    visits = STEPS[-1] * train["batch_size"] * train["grad_accum_steps"]
    size = sum(audit["splits"]["train"]["class_counts"])
    epochs = check_epochs(sample["order"], size, visits)
    labels_train = sample["train_y"]
    check_columns(labels_train, sample["train_length"])
    if replay_sampler:
        replay_order(
            sample["order"], sample["train_length"], sample["epoch_states"],
            train["batch_size"] * train["grad_accum_steps"],
        )
    if (
        labels_train.shape != (size,) or labels_train.dtype != np.uint8
        or np.bincount(labels_train).tolist() != audit["splits"]["train"]["class_counts"]
        or fit["epochs"] != epochs or fit["total_steps"] != STEPS[-1]
    ):
        raise ValueError("Wrong classes, sample size or training length")
    choice, aucs = choose_winner(labels, sample["logits"], STEPS)
    if choice != fit["best_step"] or not np.allclose(aucs, fit["validation_aucs"], rtol=0, atol=1e-12):
        raise ValueError("Invalid reported selection")
    train_log = [r for r in fit["history"] if "loss_total" in r]
    val_log = [r for r in fit["history"] if "val_roc_auc" in r]
    expected = [1, *range(train["log_interval_steps"], STEPS[-1]+1, train["log_interval_steps"])]
    if [r["step"] for r in train_log] != expected or len(train_log) + len(val_log) != len(fit["history"]):
        raise ValueError("Incomplete or repeated training log")
    per_epoch = size // (train["batch_size"] * train["grad_accum_steps"])
    if any(row["epoch"] != 1+(row["step"]-1)//per_epoch for row in fit["history"]):
        raise ValueError("Wrong epoch for an optimizer update")
    for row in train_log:
        # This experiment has just one objective. The rate was recorded before stepping.
        if (
            not np.isfinite([row[k] for k in ("loss_total", "loss_ce", "grad_norm", "lr")]).all()
            or min(row["loss_total"], row["grad_norm"]) < 0 or row["loss_ce"] != row["loss_total"]
            or not isclose(row["lr"], optimizer_rate(cfg, row["step"]), rel_tol=1e-12)
        ):
            raise ValueError("Training telemetry differs from the prescribed schedule or objective")
    reconcile(val_log, PREFIX, STEPS, aucs, fit["states"], choice, fit["selected_state"])
    check_examples(fit["samples"], labels, sample["logits"][STEPS.index(choice)])
    for row, logits in zip(val_log, sample["logits"], strict=True):
        v = independent_metrics(labels, logits, 1.)
        for metric, digits in (("accuracy", 5), ("r50", 2), ("r30", 2), ("ece_raw", 5)):
            if not abs(row["val_"+metric] - v[metric]) <= .50001 * 10**(-digits):
                raise ValueError(f"{metric} differs from validation telemetry")
        # The logged loss averages batch reductions in FP32, not exact individual losses.
        if not abs(row["val_loss"] - v["nll"]) <= 6e-6:
            raise ValueError("Validation losses do not reproduce")
        if row["step"] == choice:
            best = fit["best_metrics"]
            fields = ("accuracy", "roc_auc", "nll", "brier", "ece_raw", "r30", "r50")
            if (
                best["primary_val_score"] != max(aucs)
                or not abs(best["loss"] - v["nll"]) <= 1e-6
                or any(not isclose(best[k], v[k], rel_tol=1e-11, abs_tol=1e-12) for k in fields)
            ):
                raise ValueError("Selected validation metrics differ from the raw predictions")
    return fit
