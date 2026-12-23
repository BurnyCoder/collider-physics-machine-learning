"""Independent scoring of the frozen QG comparison. No network evaluation here."""

import json
from pathlib import Path

import numpy as np
from scipy.special import expit

from collider_ml.publication.data import RESULTS, read
from collider_ml.utils import atomic_write_json

from .control_records import check_numbers, load_arrays, save_arrays
from .evidence import binary_scores, check_indices, digest, fitted_temperature, independent_metrics
from .qg_diagnostics import diagnostics
from .qg_followup import DIRECTORY, PREFIX, REFERENCE, RUN, STEPS, pair_scores
from .qg_records import check_examples, verify_fit


def verify_identity(fit, result, arrays):
    """Refuse to compare another checkpoint, row order, recipe or overlapping test panel."""
    meta = result["provenance"]
    if (
        result["run_id"] != RUN or result["best_step"] != fit["best_step"]
        or result["config"] != fit["config"] or meta["source_run_id"] != RUN
        or meta["checkpoint_sha256"] != fit["checkpoint_sha256"]
        or meta["source_recipe_sha256"] != fit["recipe_sha256"]
        or meta["val_panel_sha256"] != fit["inputs"]["val"]
        or arrays["val_panel_sha256"].item() != meta["val_panel_sha256"]
        or arrays["checkpoint_sha256"].item() != meta["checkpoint_sha256"]
        or arrays["val_temperature"].item() != result["test_metrics"]["val_temperature"]
        or meta["test_panel_sha256"] != fit["inputs"]["test"]
        or arrays["test_panel_sha256"].item() != meta["test_panel_sha256"]
        or arrays["run_id"].item() != RUN or result["overlap_audit_full"] != 0
        or result["n_params"] != fit["params"] or result["n_trainable_params"] != fit["trainable"]
    ):
        raise ValueError("Selected QG model or test panel mismatch")
    old = read("frozen/manifest")[REFERENCE]
    if old["test_panel_sha256"] != meta["test_panel_sha256"]:
        raise ValueError("Reference model saw different inputs")
    baseline = load_arrays(RESULTS / f"frozen/{REFERENCE}.npz", old["sha256"])
    panel = load_arrays(RESULTS / "frozen/qg_exp.npz", read("_split_audit")["qg_exp"]["panel_sha256"])
    for split in ("val", "test"):
        y = panel[split+"_y"]
        check_indices(arrays[split+"_indices"], len(y))
        if not panel[split+"_keep"].all():
            raise ValueError("Overlap detected")
        for model in (baseline, arrays):
            np.testing.assert_array_equal(model[split+"_targets"], y)
            z = model[split+"_logits"]
            if z.shape != (len(y), 2) or not np.isfinite(z).all():
                raise ValueError("Missing or nonfinite QG predictions")
    check_examples(result["samples"], panel["test_y"], arrays["test_logits"], panel)
    return baseline


def assess(directory: Path = DIRECTORY, *, write=False, recompute=False, fit=None):
    """Reconstruct each reported difference. In full replay also reproduce every draw."""
    fit = fit if fit is not None else verify_fit(directory)
    source = directory / "assessment.json"
    report = directory / "comparison.json"
    drawfile = directory / "draws.npz"
    if write and report.exists():
        raise FileExistsError(report)
    raw = json.loads(source.read_bytes())
    arrays = load_arrays(directory / "predictions.npz", raw["provenance"]["predictions_sha256"])
    main = verify_identity(fit, raw, arrays)
    yv, yt = arrays["val_targets"], arrays["test_targets"]
    v = binary_scores(arrays["val_logits"])
    val = independent_metrics(yv, v, 1.)
    for key in ("roc_auc", "accuracy", "nll", "brier", "ece_raw", "r30", "r50"):
        np.testing.assert_allclose(raw["val_metrics"][key], val[key], atol=1e-10, rtol=1e-10)

    receipt = {"assessment_sha256": digest(source), "selection_sha256": digest(directory / "fit.json")}
    saved = None if write else json.loads(report.read_bytes())
    if not write and any(saved[k] != value for k, value in receipt.items()):
        raise ValueError("Comparison no longer refers to these files")
    draws = None if write else load_arrays(drawfile, saved["draws_sha256"])
    original = read(REFERENCE)["test_metrics"]
    temperature = raw["test_metrics"]["val_temperature"]
    scores, new = pair_scores(
        yt, main["test_logits"], arrays["test_logits"], original["val_temperature"], temperature,
        stored=None if recompute or write else draws,
        marginals=(read(REFERENCE)["bootstrap"], raw["bootstrap"]),
    )
    scores["diagnostics"] = diagnostics(directory, raw, arrays, recompute or write)
    for source_metrics, key in ((original, "m4a"), (raw["test_metrics"], "slim")):
        check_numbers(scores[key], source_metrics)
    # The full assessment groups validation jets by length across a larger set.
    # Measure any finite-precision drift relative to training-time prefix batches.
    with np.load(directory / "trajectory.npz", allow_pickle=False) as history:
        first = binary_scores(history["logits"][STEPS.index(fit["best_step"])])
    prefix = v[:PREFIX]
    scores["validation"] = {
        "prefix_auc": independent_metrics(yv[:PREFIX], prefix, 1.)["roc_auc"],
        "changed_decisions": int(((first >= 0) != (prefix >= 0)).sum()),
        "max_probability_error": float(np.abs(expit(first) - expit(prefix)).max()),
        "refit_temperature": fitted_temperature(yv, v),
    }
    if write:
        save_arrays(drawfile, **new)
        atomic_write_json(report, {**receipt, "draws_sha256": digest(drawfile), "scores": scores})
    else:
        check_numbers(scores, saved["scores"])
        if recompute:
            check_numbers(new, draws)
    return scores, raw
