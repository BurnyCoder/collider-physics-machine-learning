"""Evidence shared by the validation-only fits, assessment and CPU reproduction.

Use the commands in docs/reproducibility.md. Reused row orders, permutations
and labels must agree elementwise before two runs can be compared.
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import expit

from collider_ml.publication.data import RESULTS, read

from .controls import CELLS, SIZE, STEPS, assessment_indices, identity, point, selection, summarize
from .evidence import binary_scores, digest, independent_metrics

DIRECTORY = RESULTS / "controls"


def save_arrays(path: Path, **arrays):
    """Make a new archive atomically or check all members of an existing one."""
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if set(saved.files) != set(arrays) or any(
                saved[k].dtype != v.dtype or not np.array_equal(saved[k], v)
                for k, v in arrays.items()
            ):
                raise ValueError(f"{path.name} already has different data")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as target:
        np.savez_compressed(target, **arrays)
    tmp.replace(path)


def load_arrays(path, expected):
    """Read only inert numerical arrays from a digest-bound archive."""
    if digest(path) != expected:
        raise ValueError(f"Unknown bytes in {path.name}")
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def inputs():
    """Retrieve validation and training labels verified from the original raw data."""
    meta = read("controls/inputs")
    raw = load_arrays(DIRECTORY / "inputs.npz", meta["inputs_sha256"])
    ids = assessment_indices(raw["val_keep"])
    if (
        not np.array_equal(ids, raw["assessment"])
        or int(ids[-1]) != meta["assessment_last_index"]
        or int(raw["val_keep"][:SIZE].sum()) != meta["selection_retained"]
        or len(raw["val"]) != len(raw["val_keep"])
    ):
        raise ValueError("Invalid A/B boundary or validation evidence")
    return meta, raw


def trace_statistics(labels, order, perm, perm_seed, expected):
    """Check all assigned targets and separately describe the rows used by the loss."""
    if (
        order.ndim != 1
        or order.dtype.kind not in "ui"
        or len(order) != expected
        or order.min() < 0
        or order.max() >= len(labels)
        or len(np.unique(order)) != expected
        or perm.dtype.kind not in "ui"
        or not np.array_equal(perm, np.random.default_rng(perm_seed).permutation(len(labels)))
    ):
        raise ValueError("Incomplete, repeated or misassigned training trace")
    shuffled = labels[perm]

    def compare(truth, assigned):
        return {
            "n": len(truth),
            "true_positive_count": int(truth.sum()),
            "assigned_positive_count": int(assigned.sum()),
            "agreement": float(np.mean(truth == assigned)),
            "correlation": float(np.corrcoef(truth, assigned)[0, 1]),
            "assigned_sha256": hashlib.sha256(np.ascontiguousarray(assigned)).hexdigest(),
        }

    return {"full": compare(labels, shuffled), "consumed": compare(labels[order], shuffled[order])}


def selection_record(y, keep, logits):
    """Record the A decision, filtered sensitivity, and untrained prefix measured before any B decision."""
    if logits.shape != (len(STEPS), len(y), 2) or keep.shape != y.shape or keep.dtype != bool:
        raise ValueError("Incomplete selection panel")
    z = binary_scores(logits[0, :1024])
    return {
        "selected": selection(y, logits),
        "filtered_selected": selection(y[keep], logits[:, keep]),
        "positive_count": int(y.sum()),
        "prefix_auc": independent_metrics(y[:1024], z, 1.0)["roc_auc"],
        "prefix_log_odds_sd": float(z.std()),
        "states": {
            str(step): {
                "roc_auc": independent_metrics(y, a, 1.0)["roc_auc"],
                "filtered_auc": independent_metrics(y[keep], a[keep], 1.0)["roc_auc"],
            }
            for step, a in zip(STEPS, logits, strict=True)
        },
    }


def check_examples(examples, indices, y, logits):
    """Match both the displayed probability and class for each of the first four jets."""
    for step, pairs in zip(STEPS, logits, strict=True):
        for i, example in enumerate(examples[str(step)]):
            z = binary_scores(pairs[i : i + 1])[0]
            if (
                example["index"] != indices[i]
                or example["true_label"] != y[i]
                or example["pred_label"] != int(z >= 0)
                or not np.allclose(
                    example["probabilities"], [expit(-z), expit(z)], rtol=0, atol=5.1e-6
                )
            ):
                raise ValueError(f"Example differs from stored evidence at step {step}")
        if len(examples[str(step)]) != 4:
            raise ValueError("Missing validation examples")


def check_record(cell, out=DIRECTORY, *, resample=False):
    """Rebuild the assignment and all point estimates, optionally repeating all draws."""
    run_id = identity(cell)
    seed, perm_seed = CELLS[cell - 1]
    result = json.loads((out / f"{run_id}.json").read_bytes())
    cfg = result["config"]
    t = cfg["training"]
    meta, raw = inputs()
    if (
        result["run_id"] != run_id
        or cfg["run_id"] != run_id
        or result["cell"] != cell
        or (cfg["seed"], cfg["data"]["control_seed"]) != (seed, perm_seed)
        or result["inputs_sha256"] != meta["inputs_sha256"]
        or set(result["weights_sha256"]) != set(map(str, STEPS))
        or t["max_steps"] != STEPS[-1]
    ):
        raise ValueError("Mismatched control identity, recipe, weights or inputs")

    def get(name):
        return load_arrays(out / name, result["arrays"][name])

    order = get(f"order-{seed}.npz")["order"]
    perm = get(f"perm-{perm_seed}.npz")["perm"]
    expected = t["batch_size"] * t["grad_accum_steps"] * t["max_steps"]
    trace = trace_statistics(raw["train"], order, perm, perm_seed, expected)
    for group, stats in trace.items():
        for key, value in stats.items():
            saved = result["trace"][group][key]
            if isinstance(value, float):
                if not math.isclose(value, saved, rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError("Training assignment statistic mismatch")
            elif value != saved:
                raise ValueError("Training assignment mismatch")
    a = get(f"{run_id}-selection.npz")
    np.testing.assert_array_equal(a["indices"], np.arange(SIZE))
    np.testing.assert_array_equal(a["targets"], raw["val"][:SIZE])
    calculated = selection_record(a["targets"], raw["val_keep"][:SIZE], a["logits"])
    check_numbers(calculated, result["selection"])
    check_examples(result["selection_examples"], a["indices"], a["targets"], a["logits"])
    selected = calculated["selected"]
    if not math.isclose(
        calculated["states"][str(selected)]["roc_auc"],
        result["training"]["best_val_score"],
        abs_tol=1e-12,
    ):
        raise ValueError("Selection score disagrees with trainer")
    val = [e for e in result["events"] if "val_roc_auc" in e]
    if [v["step"] for v in val] != list(STEPS[1:]) or any(
        v["val_n"] != SIZE
        or abs(v["val_roc_auc"] - calculated["states"][str(v["step"])]["roc_auc"]) > 5.01e-7
        for v in val
    ):
        raise ValueError("Validation telemetry disagrees with raw logits")

    if "assessment" in result:
        b = get(f"{run_id}-assessment.npz")
        np.testing.assert_array_equal(b["indices"], raw["assessment"])
        y, scores, mass = b["targets"], b["logits"], b["mass"]
        np.testing.assert_array_equal(y, raw["val"][b["indices"]])
        check_examples(result["assessment_examples"], b["indices"], y, scores)
        if (
            scores.shape != (len(STEPS), SIZE, 2)
            or not np.all(np.isfinite(mass))
            or mass.shape != (SIZE,)
            or result["assessment_positive"] != int(y.sum())
        ):
            raise ValueError("Invalid assessment outputs")
        if resample:
            check_numbers(summarize(y, scores, mass, selected), result["assessment"])
        else:
            for step, pair in zip(STEPS, scores, strict=True):
                measure = point(y, binary_scores(pair), mass, binary_scores(scores[0]))
                check_numbers(measure, result["assessment"][str(step)])
            states = result["assessment"]
            delta = states[str(selected)]["roc_auc"] - states[str(STEPS[-1])]["roc_auc"]
            check_numbers({"estimate": delta}, states["selected_minus_final"])
    return result


def check_numbers(expected, saved):
    """Compare nested results with exact provenance strings and numerical roundoff tolerance."""
    for key, value in expected.items():
        if isinstance(value, dict):
            check_numbers(value, saved[key])
        elif isinstance(value, str):
            if value != saved[key]:
                raise ValueError(f"Different identifier for {key}")
        elif value is None:
            if saved[key] is not None:
                raise ValueError(f"Undefined statistic reported for {key}")
        else:
            np.testing.assert_allclose(saved[key], value, atol=1e-12, rtol=1e-10, err_msg=key)
