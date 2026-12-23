"""Verify the frozen layouts and all counterfactual logits, including unfavorable cases."""

from pathlib import Path

import numpy as np
import torch
from scipy.special import expit

from collider_ml.publication.data import RESULTS, read

from .control_records import check_numbers, load_arrays
from .evidence import binary_scores, digest
from .generator import MODELS
from .layout import (
    BATCH,
    CATEGORIES,
    batch_layout,
    categories,
    changes,
    four_shapes,
    repeated_batch,
    select,
    slot_contrasts,
)
from .qg_followup import DIRECTORY, PREFIX, REFERENCE, STEPS, WEIGHTS
from .qg_records import input_record


def validation_logits():
    """Open only the validation arrays after verifying file digests and model identities."""
    fit = read("qg_followup/fit")
    assessment = read("qg_followup/assessment")
    manifest = read("frozen/manifest")[REFERENCE]
    panel = input_record()["val"]
    files = {
        "selection": (DIRECTORY / "trajectory.npz", fit["trajectory_sha256"]),
        "slim": (DIRECTORY / "predictions.npz", assessment["provenance"]["predictions_sha256"]),
        "m4a": (RESULTS / f"frozen/{REFERENCE}.npz", manifest["sha256"]),
    }
    replay = read("replay/M4a")
    if (fit["inputs"]["val"] != panel or replay["val"]["panel_sha256"] != panel
            or replay["original_file_sha256"] != manifest["sha256"]
            or replay["val"]["n"] != replay["val"]["same_rows"]
            or replay["release"] != read("_provenance")[REFERENCE]["release"]
            or assessment["provenance"]["val_panel_sha256"] != panel
            or assessment["best_step"] != fit["best_step"]
            or fit["checkpoint_sha256"] != assessment["provenance"]["checkpoint_sha256"]):
        raise ValueError("Validation identities disagree")
    scores, labels = {}, {}
    for key, (path, expected) in files.items():
        if digest(path) != expected:
            raise ValueError(f"{key} arrays changed")
        with np.load(path, allow_pickle=False) as data:
            if key == "selection":
                scores[key] = data["logits"][STEPS.index(fit["best_step"])]
                labels[key] = data["val_y"]
            else:
                scores[key] = data["val_logits"]
                labels[key] = data["val_targets"]
        if scores[key].shape != (len(labels[key]), 2) or not np.isfinite(scores[key]).all():
            raise ValueError("Invalid validation logits")
    np.testing.assert_array_equal(labels["slim"], labels["m4a"])
    np.testing.assert_array_equal(labels["selection"], labels["slim"][:PREFIX])
    return fit, labels["slim"], scores


def layout_inputs(lengths, fit, logits):
    """Match the two production paths, including the 3 references and 8-token alignment."""
    cfg = fit["config"]
    evaluation = cfg["evaluation"]
    if (cfg["training"]["eval_batch_size"] != BATCH or not cfg["training"]["use_cuda_graphs"]
            or not evaluation["run_linear_probes"] or lengths.shape != logits["slim"].shape[:1]):
        raise ValueError("Unexpected validation recipe")
    pre = batch_layout(lengths[:PREFIX], 0)
    post = batch_layout(lengths, evaluation["max_probe_jets"])[:PREFIX]
    kind = categories(pre, post)
    a, b = logits["selection"], logits["slim"][:PREFIX]
    delta = expit(binary_scores(b)) - expit(binary_scores(a))
    chosen = select(kind, delta)
    by_group = {}
    for i, name in enumerate(CATEGORIES):
        group = kind == i
        by_group[name] = {**changes(a[group], b[group]), "selected": int(group[chosen].sum())}
    return dict(pre=pre, post=post, chosen=chosen, lengths=lengths), {
        "groups": by_group, "n": len(chosen), "full": changes(a, b), "panel": fit["inputs"]["val"],
        "best_step": fit["best_step"], "width": BATCH,
    }


@torch.no_grad()
def counterfactuals(model, base, left, right, device, dtype):
    """Keep the original slot, the destination slot and every other slot without pooling."""
    cache = {}
    shapes = four_shapes(left, right)
    for start, width in dict.fromkeys(shapes):
        batch = repeated_batch(base, start, width, device, dtype)
        raw = model(**batch)
        if raw.shape != (BATCH, 2) or raw.dtype != dtype or not torch.isfinite(raw).all():
            raise ValueError("Unexpected output, precision or nonfinite value")
        cache[start, width] = raw.cpu().numpy()
    return np.stack([cache[key] for key in shapes])


def check_outputs(z, before, after, dtype):
    """Require one complete finite matrix per slot and exact equality for deduplicated shapes."""
    if (z.dtype != dtype or z.shape != (len(before), 4, BATCH, 2) or not np.isfinite(z).all()):
        raise ValueError("Invalid output matrix")
    for row, left, right in zip(z, before, after, strict=True):
        shapes = four_shapes(left, right)
        for j, shape in enumerate(shapes):
            if not np.array_equal(row[j], row[shapes.index(shape)]):
                raise ValueError("Identical counterfactual has different scores")


def model_summary(name, record, outputs, arrays, logits, fit):
    """Match each prediction to its original validation jet and corresponding archived slot."""
    selected = arrays["chosen"]
    pre, post = (arrays[k][selected] for k in ("pre", "post"))
    expected = read("_provenance")[REFERENCE]["release"] if name == "m4a" else {
        "repo": WEIGHTS, "state": fit["selected_state"], "weights_sha256": fit["weights_sha256"],
    }
    check_numbers(expected, record["release"])
    if (record["model"] != name or record["panel"] != fit["inputs"]["val"]
            or set(outputs) != {"fp32", "fp64", "chosen"} or outputs["chosen"].dtype != selected.dtype):
        raise ValueError("Mismatched model, inputs or prediction schema")
    np.testing.assert_array_equal(outputs["chosen"], selected)
    slots = np.arange(len(selected))
    result = {}
    for precision, dtype in (("fp32", np.float32), ("fp64", np.float64)):
        z = outputs[precision]
        check_outputs(z, pre, post, dtype)
        result[precision] = slot_contrasts(z, pre[:, 2], post[:, 2])
    z = outputs["fp32"]
    result["archive"] = {"full": changes(logits[name][selected], z[slots, 3, post[:, 2]])}
    if name == "slim":
        result["archive"]["prefix"] = changes(logits["selection"][selected], z[slots, 0, pre[:, 2]])
    return result


def verified():
    """Reject missing arms, changed evidence files and summaries inconsistent with the raw arrays."""
    folder = Path(DIRECTORY)
    fit, _, logits = validation_logits()
    record = read("qg_followup/layout")
    data = load_arrays(folder/"layout.npz", record["sha256"])
    arrays, summary = layout_inputs(data["lengths"], fit, logits)
    if set(data) != set(arrays):
        raise ValueError("Incomplete layout metadata")
    for key, expected in arrays.items():
        np.testing.assert_array_equal(data[key], expected, strict=True)
    check_numbers(summary, record["scores"])
    check_numbers({
        "max_probability_error": summary["full"]["maximum"], "changed_decisions": summary["full"]["flips"],
    }, read("qg_followup/comparison")["scores"]["validation"])
    models = {}
    for name in MODELS:
        path = folder / f"layout_{name}.npz"
        if not path.exists() and not path.with_suffix(".json").exists():
            continue
        if not path.exists() or not path.with_suffix(".json").exists() or (name == "slim" and "m4a" not in models):
            raise ValueError("Incomplete or out-of-order layout evidence")
        receipt = read(f"qg_followup/layout_{name}")
        if receipt["inputs_sha256"] != record["sha256"]:
            raise ValueError("Unrecognized input layout")
        raw = load_arrays(path, receipt["sha256"])
        models[name] = model_summary(name, receipt, raw, arrays, logits, fit)
        check_numbers(models[name], receipt["scores"])
    return {**summary, "models": models}
