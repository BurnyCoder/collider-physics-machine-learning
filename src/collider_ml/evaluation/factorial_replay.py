"""Verify every early Top inference comparison without raw particles or a model."""

import json
import re
from math import isclose

import numpy as np
from sklearn.metrics import roc_auc_score

from .control_records import load_arrays
from .evidence import binary_scores
from .factorial import DIRECTORY, WEIGHTS
from .factorial_records import name
from .reproduction import restore


def verified_replay(cells, folder=DIRECTORY, *, original=None):
    """Bind the saved changes to every original response and released tensor state."""
    path = folder / "replay.json"
    archive = folder / "replay.npz"
    if not path.exists() and not archive.exists():
        return None
    data = json.loads(path.read_bytes())
    keys = [r["config"]["run_id"] for r in cells]
    if (
        data["repo"] != WEIGHTS or not re.fullmatch(r"[a-f0-9]{40}", data["revision"])
        or not keys or len(set(keys)) != len(keys) or set(data["runs"]) != set(keys)
    ):
        raise ValueError("Check the revision and the full set of released cells")
    deltas = load_arrays(archive, data["deltas_sha256"])
    for run, row in zip(keys, cells, strict=True):
        check = data["runs"][run]
        if any(check[k] != row[k] for k in ("arrays_sha256", "weights_sha256", "final_state")):
            raise ValueError("The reference panel or tensor file changed")
        base = (original or folder) / (name(row["cell"])+".npz")
        raw = load_arrays(base, row["arrays_sha256"])
        new = deltas.pop(run+"-logits")
        if new.dtype != np.float32:
            raise ValueError("Expected FP32 logits")
        replay = restore(raw["logits"], deltas.pop(run+"-rows"), new, check)
        for key, value in (("saved_auc", raw["logits"]), ("replayed_auc", replay)):
            auc = roc_auc_score(raw["targets"], binary_scores(value))
            if not isclose(auc, check[key], abs_tol=1e-14, rel_tol=0):
                raise ValueError(f"{run} has an inconsistent {key} AUC")
    if deltas:
        raise ValueError("Unexpected rows in the validation replay")
    return data
