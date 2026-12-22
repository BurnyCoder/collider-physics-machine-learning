"""Verify the control replay against the immutable selection and assessment records."""

import math
import re

import numpy as np
from sklearn.metrics import roc_auc_score

from collider_ml.evaluation.control_records import DIRECTORY, load_arrays
from collider_ml.evaluation.control_replay import compare_step
from collider_ml.evaluation.controls import CELLS, STEPS
from collider_ml.evaluation.evidence import binary_scores
from collider_ml.evaluation.reproduction import restore

from .data import read


def validate_cell(r, result, deltas, labels, folder, steps):
    """Reconstruct every changed prediction and repeat the two first-batch comparisons."""
    run = r["run_id"]

    def arrays(name):
        return load_arrays(folder / name, r["arrays"][name])

    if result["weights_sha256"] != r["weights_sha256"]:
        raise ValueError(f"{run} weights differ from the diagnostic run")
    c = r["config"]
    first = result["first"]
    t = c["training"]
    n = t["batch_size"] * t["grad_accum_steps"]
    ids = arrays(f"order-{c['seed']}.npz")["order"][:n]
    perm = arrays(f"perm-{c['data']['control_seed']}.npz")["perm"]
    log = next(e for e in r["events"] if e["step"] == 1 and "loss_ce" in e)
    keys = ("assigned", "original")
    compared = compare_step(log, {
        k: {j: first[k][j] for j in ("loss_ce", "grad_norm", "identity_error")} for k in keys
    })
    if (
        len(ids) != n or first["n"] != n
        or first["different_targets"] != np.count_nonzero(labels[ids] != labels[perm[ids]])
        or first["logged"] != {k: log[k] for k in ("loss_ce", "grad_norm")}
        or any(first[k] != expected for k, expected in compared.items())
    ):
        raise ValueError(f"Inconsistent first step for {run}")

    panels = result["panels"]
    if set(panels) != {"assessment", "selection"} or not 0 <= result["max_mass_error_gev"] < math.inf:
        raise ValueError("Both panels and their mass comparison are required")
    for name, states in panels.items():
        data = arrays(f"{run}-{name}.npz")
        if set(states) != set(map(str, steps)):
            raise ValueError(f"Missing control state for {run} on {name}")
        for i, step in enumerate(steps):
            raw = data["logits"][i]
            check = states[str(step)]
            prefix = f"{run}-{name}-{step}"
            replay = restore(raw, deltas.pop(f"{prefix}-rows"), deltas.pop(f"{prefix}-logits"), check)
            for key, scores in (("saved_auc", raw), ("replayed_auc", replay)):
                auc = roc_auc_score(data["targets"], binary_scores(scores))
                if not math.isclose(auc, check[key], rel_tol=0, abs_tol=1e-14):
                    raise ValueError(f"Incorrect {key} for {prefix}")


def verified_replay(records, labels, repo):
    """Permit unfinished verification, reject a partial or inconsistent published analysis."""
    if not (DIRECTORY / "replay.json").exists():
        return None
    data = read("controls/replay")
    if (
        data["repo"] != repo or not re.fullmatch(r"[a-f0-9]{40}", data["revision"])
        or len(records) != len(CELLS) or set(data["runs"]) != {r["run_id"] for r in records}
    ):
        raise ValueError("Missing or incomplete source of control verification")
    deltas = load_arrays(DIRECTORY / "replay.npz", data["deltas_sha256"])
    for r in records:
        validate_cell(r, data["runs"][r["run_id"]], deltas, labels, DIRECTORY, STEPS)
    if deltas:
        raise ValueError("Unexpected control replay files")
    return data
