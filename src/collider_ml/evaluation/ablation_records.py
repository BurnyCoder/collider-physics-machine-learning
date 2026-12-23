"""Bind the ablation outputs to the original validation order and immutable parameters."""

import hashlib
import json
from pathlib import Path

import numpy as np

from collider_ml.publication.data import RESULTS, read

from .ablation import CONDITIONS, FACTORS, MODELS, NEGATIVE, UNMODIFIED, compare_states
from .control_records import load_arrays, save_arrays
from .evidence import digest

DIRECTORY = RESULTS / "ablations"


def logit_hash(scores):
    """Bind all validation outputs, including rows later excluded from summaries."""
    if scores.dtype != np.float32 or scores.ndim != 2 or scores.shape[1] != 2:
        raise ValueError("Expected the two original FP32 columns")
    return hashlib.sha256(np.ascontiguousarray(scores)).hexdigest()


def cached_state(work, context):
    """Resume a completed condition only after checking its origin and complete arrays."""
    key = context["step"]
    if key not in CONDITIONS:
        raise ValueError("Unknown intervention")
    receipt = work / (key+".json")
    if not receipt.exists():
        return None
    r = json.loads(receipt.read_bytes())
    if r["context"] != context:
        raise ValueError("Use a new work directory for a different source or intervention")
    logits = load_arrays(work / (key+".npz"), r["sha256"])["logits"]
    if r["details"]["logits_sha256"] != logit_hash(logits):
        raise ValueError("Cached outputs disagree with their receipt")
    return logits, r["details"]


def store_state(work, context, scores, details):
    """Seal the full validation pass before checking finiteness or interpreting it."""
    from collider_ml.utils import atomic_write_json

    key = context["step"]
    if key not in CONDITIONS:
        raise ValueError("Unknown intervention")
    path = work / (key+".npz")
    save_arrays(path, logits=scores)
    if path.with_suffix(".json").exists():
        raise ValueError("Existing validation receipt cannot be replaced")
    record = dict(details, logits_sha256=logit_hash(scores))
    atomic_write_json(path.with_suffix(".json"), {
        "context": context, "details": record, "sha256": digest(path),
    })
    return record


def reference(key):
    """Read only validation targets, masks and logits from checked numerical archives."""
    if key not in MODELS:
        raise ValueError(f"No intervention specified for {key}")
    replay = read("replay/"+key)
    run = replay["run_id"]
    original = read("frozen/manifest")[run]
    task = original["dataset"]
    mask_sha = read("_split_audit")[task]["panel_sha256"]
    source = RESULTS / "frozen" / (run+".npz")
    mask = RESULTS / "frozen" / (task+".npz")
    if (
        digest(source) != original["sha256"] or original["sha256"] != replay["original_file_sha256"]
        or digest(mask) != mask_sha or replay["val"]["same_rows"] != replay["val"]["n"]
        or replay["release"] != read("_provenance")[run]["release"]
    ):
        raise ValueError("Unverified source of validation predictions")
    with np.load(source, allow_pickle=False) as data, np.load(mask, allow_pickle=False) as flags:
        y, raw, keep = data["val_targets"], data["val_logits"], flags["val_keep"]
    if (
        y.shape != (replay["val"]["n"],) or y.shape != keep.shape or raw.shape != (len(y), 2)
        or logit_hash(raw) != replay["val"]["replay_sha256"]
    ):
        raise ValueError("Incompatible validation panels")
    source_info = {
        "task": task, "run_id": run, "release": replay["release"],
        "logits_sha256": original["sha256"], "panel_sha256": replay["val"]["panel_sha256"],
        "mask_sha256": mask_sha, "batch_size": replay["batch_size"], "graph": replay["graph_enabled"],
        "n_raw": len(y), "factors": {k: list(v) for k, v in FACTORS.items()},
        "structural_checks": list(NEGATIVE),
    }
    return source_info, raw, y, keep


def verify(key, folder: Path = DIRECTORY, *, include_decisions=False):
    """Check all paired measurements from raw predictions without running any classifier."""
    record = json.loads((folder / f"{key}.json").read_bytes())
    source, raw, y, keep = reference(key)
    if record["source"] != source or set(record["steps"]) != set(CONDITIONS):
        raise ValueError("Missing or mismatched ablation metadata")
    path = folder / f"{key}.npz"
    arrays = load_arrays(path, record["predictions_sha256"])
    if set(arrays) != set(CONDITIONS) or not np.array_equal(arrays[UNMODIFIED], raw):
        raise ValueError("Check the original logits on every validation row")
    for k, x in arrays.items():
        state = record["steps"][k]
        if (
            logit_hash(x) != state["logits_sha256"]
            or not np.isfinite(state["seconds"]) or state["seconds"] <= 0
        ):
            raise ValueError(f"Unverified pass for {k}")
    check = compare_states(arrays, y, keep)

    def equivalent(saved, measured):
        # The exact input digests make this reproducible even on systems whose
        # floating-point libraries differ in the last few bits.
        if isinstance(measured, dict):
            if set(saved) != set(measured):
                raise ValueError("Missing or extra statistics")
            for k, item in measured.items():
                equivalent(saved[k], item)
        else:
            np.testing.assert_allclose(saved, measured, atol=1e-12, rtol=1e-12)

    equivalent(record["scores"], check)
    if include_decisions:
        # Post hoc count decomposition. Preserve the recorded pre-specified outcomes as written.
        from .ablation_cuts import classify

        record["decisions"] = {
            k: classify(y[keep], arrays[k][keep], row["accuracy"], row["roc_auc"])
            for k, row in check["states"].items()
        }
    return record
