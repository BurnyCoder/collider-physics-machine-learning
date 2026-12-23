"""Use only digest-bound archives for the two overlap analyses."""

import math

import numpy as np
from scipy.special import expit

from collider_ml.publication.data import RESULTS, read

from .ablation import paired_loss
from .control_records import DIRECTORY, inputs, load_arrays, trace_statistics
from .controls import CELLS, SIZE, STEPS, identity
from .direct import sources
from .overlap_loss import decompose, match_ids, profiles, strata
from .source_records import ARCHIVE, restore

RECORD = RESULTS / "_overlap_loss.json"


def contribution(y, scores, matched):
    """Use the original test rows including validation-only matches and internal repeats."""
    losses = {k: np.logaddexp(0., np.where(y == 1, -z, z)) for k, z in scores.items()}
    correct = {k: ((z >= 0) == y).astype(float) for k, z in scores.items()}
    values = {}
    for key in scores:
        values[key] = {"loss": decompose(losses[key], y, matched),
                       "accuracy": decompose(correct[key], y, matched)}
    paired = {}
    for key in ("B1", "B2"):
        delta = losses["M2v3"] - losses[key]
        item = {
            "loss": decompose(delta, y, matched),
            "accuracy": decompose(correct["M2v3"]-correct[key], y, matched),
            "matched": paired_loss(delta[matched], y[matched]),
            "other": paired_loss(delta[~matched], y[~matched]),
        }
        for metric in ("loss", "accuracy"):
            for name in ("full", "standardized", "matched", "other", "difference"):
                ref = values["M2v3"][metric][name] - values[key][metric][name]
                if not math.isclose(item[metric][name], ref, abs_tol=1e-12):
                    raise ValueError(f"{key} paired contribution does not reconcile")
        paired[key] = item
    return {"values": values, "paired": paired}


def alignment(train, val, raw, inputs_hash):
    """Link the first validation copies to the shuffled classes at their actual training indices."""
    ids, rows, counts = match_ids(train, val, SIZE, raw["assessment"])
    order, assignments, probabilities, seeds, bindings = None, [], [], [], {}
    for cell, (seed, perm_seed) in enumerate(CELLS, 1):
        if seed != CELLS[0][0]:
            continue
        name = identity(cell)
        log = read(f"controls/{name}")
        cfg = log["config"]
        if (log["inputs_sha256"] != inputs_hash or cfg["seed"] != seed or log["run_id"] != name
                or cfg["data"]["control_seed"] != perm_seed or log["cell"] != cell):
            raise ValueError("Unexpected control identity")
        files = log["arrays"]

        def get(path, files=files):
            if path in bindings and bindings[path] != files[path]:
                raise ValueError("Input file changed across fits")
            bindings[path] = files[path]
            return load_arrays(DIRECTORY/path, files[path])

        batch, t = get(f"order-{seed}.npz")["order"], cfg["training"]
        perm = get(f"perm-{perm_seed}.npz")["perm"]
        size = t["batch_size"] * t["grad_accum_steps"] * t["max_steps"]
        stats = trace_statistics(raw["train"], batch, perm, perm_seed, size)["consumed"]
        if (STEPS != (0, t["val_interval_steps"], t["max_steps"]) or STEPS[-1] != 2*STEPS[1]
                or stats["assigned_sha256"] != log["trace"]["consumed"]["assigned_sha256"]):
            raise ValueError("Invalid training windows or assignment")
        if order is not None:
            np.testing.assert_array_equal(batch, order)
        order = batch
        a = get(f"{name}-selection.npz")
        np.testing.assert_array_equal(a["indices"], np.arange(SIZE))
        np.testing.assert_array_equal(a["targets"], raw["val"][:SIZE])
        z = a["logits"].astype(float)
        if z.shape != (len(STEPS), SIZE, 2) or not np.isfinite(z).all():
            raise ValueError("Unexpected validation scores")
        probabilities.append(expit(z[:, ids, 1] - z[:, ids, 0]))
        assignments.append(raw["train"][perm[rows]])
        seeds.append(perm_seed)
    if len(seeds) != len(set(seeds)) or order is None:
        raise ValueError("Need distinct label assignments")
    q = np.stack(assignments, axis=1)
    p = np.stack(probabilities, axis=-1)
    groups = strata(rows, order, len(train))
    results = profiles(q, p, groups)
    return {
        "size": SIZE, "seed": CELLS[0][0], "seeds": seeds, "steps": list(STEPS),
        "matching": counts, "groups": results, "bindings": bindings,
    }


def compute():
    """Rebuild exact train membership and require internal label and split consistency."""
    meta, raw = inputs()
    test, logits, hashes = sources()
    np.testing.assert_array_equal(raw["val"], test["val_y"])
    y = np.concatenate((raw["train"], raw["val"], test["test_y"]))
    index_hash = read("_source_overlap")["sha256"]
    first = restore(load_arrays(ARCHIVE, index_hash), y)["full"]
    np.testing.assert_array_equal(first[first], first)
    np.testing.assert_array_equal(y[first], y)
    n = len(raw["train"])
    train, val, held = np.split(first, [n, n+len(raw["val"])])
    matched = held < n
    np.testing.assert_array_equal(matched, test["test_train"])
    if np.any(matched & test["test_keep"]):
        raise ValueError("Published retained panel contains a training match")
    return {
        "inputs": {**hashes, "training": meta["inputs_sha256"], "groups": index_hash},
        "test": contribution(test["test_y"], logits, matched),
        "validation": alignment(train, val, raw, meta["inputs_sha256"]),
    }


def check(a, b):
    """Keep row counts, missing values, lists, and input hashes exact in the frozen record."""
    if type(a) is type(b):
        if isinstance(a, dict) and a.keys() == b.keys():
            for k, v in a.items():
                check(v, b[k])
            return
        if isinstance(a, list) and len(a) == len(b):
            for x, y in zip(a, b, strict=True):
                check(x, y)
            return
        if isinstance(a, float) and math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-10):
            return
        if a == b:
            return
    raise ValueError("Overlap contributions or matched validation contrasts changed")


def verified():
    """Expose the frozen results only after reconstructing the evidence."""
    stored = read("_overlap_loss")
    check(compute(), stored)
    return stored
