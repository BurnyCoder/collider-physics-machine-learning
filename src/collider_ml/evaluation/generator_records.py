"""Verify every link between a frozen assessment, its replay and the external sample."""

import json
import re

import numpy as np
from scipy.special import expit

from collider_ml.publication.data import RESULTS, read
from collider_ml.utils import atomic_write_json

from .control_records import check_numbers, load_arrays, save_arrays
from .evidence import binary_scores, check_indices, digest
from .generator import FIELDS, MODELS, evaluate
from .generator_inputs import verified_inputs
from .metrics import compute_binary_metrics
from .qg_followup import DIRECTORY, REFERENCE, WEIGHTS
from .qg_records import input_record
from .reproduction import compare


def check_replay(record, arrays, panels):
    """Stop for any non-identical output, including shifts invisible to probabilities."""
    for split in ("val", "test"):
        original = arrays[split+"_logits"]
        expected = compare(original, original.astype(np.float32))
        if (
            record[split]["panel_sha256"] != panels[split]
            or expected["same_rows"] != len(original)
            or any(record[split][k] != v for k, v in expected.items())
        ):
            raise ValueError(f"{split} does not reproduce the Pythia outputs")


def reference_replay():
    """Use M4a's earlier complete, archived Pythia replay of both splits."""
    record = read("replay/M4a")
    entry = read("frozen/manifest")[REFERENCE]
    if (
        record["run_id"] != REFERENCE or record["original_file_sha256"] != entry["sha256"]
        or record["release"] != read("_provenance")[REFERENCE]["release"]
    ):
        raise ValueError("M4a checkpoint or score reference changed")
    raw = load_arrays(RESULTS / f"frozen/{REFERENCE}.npz", entry["sha256"])
    check_replay(record, raw, input_record())
    return record, raw


def verify_external(archive, sample):
    """Require all predictions, including any subsequently excluded duplicate."""
    y, z, ids = archive["labels"], archive["logits"], archive["indices"]
    if (
        not np.array_equal(y, sample["labels"]) or y.dtype.kind not in "ui"
        or not np.array_equal(archive["keep"], sample["keep"]) or archive["keep"].dtype != bool
        or z.shape != (len(y), 2) or not np.isfinite(z).all() or z.dtype != np.float32
        or ids.dtype.kind not in "ui"
    ):
        raise ValueError("Invalid Herwig predictions, label order or inclusion rule")
    check_indices(ids, len(y))


def verify_receipt(name, receipt, raw, inputs, fit):
    """Bind the Herwig logits to source weights, Pythia replay and ordered inputs."""
    release = receipt["release"]
    if name == "m4a":
        expected = read("_provenance")[REFERENCE]["release"]
        if release != expected:
            raise ValueError("Changed M4a release")
    elif name != "slim" or (
        release["repo"] != WEIGHTS or not re.fullmatch("[0-9a-f]{40}", release["revision"])
        or release["weights_sha256"] != fit["weights_sha256"]
        or release["state"] != fit["selected_state"]
    ):
        raise ValueError("Changed slim release")
    if (
        receipt["name"] != name or receipt["panel_sha256"] != inputs["herwig"]
        or receipt["comparison_sha256"] != digest(DIRECTORY / "comparison.json")
        or receipt["input_sha256"] != digest(DIRECTORY / "herwig_inputs.json")
        or receipt["batch_size"] != 64 or receipt["feature_prefix"] != 10_000
        or not receipt["graph_enabled"] or receipt["seconds"] <= 0
    ):
        raise ValueError("External input, inference or assessment changed")
    check_replay(receipt["pythia"], raw, inputs["pythia"])


def examples(y, external, sample):
    """Show the first four retained examples in each class, before calibration."""
    chosen = [np.flatnonzero((y == k) & sample["keep"])[:4] for k in (0, 1)]
    ids = np.sort(np.concatenate(chosen))
    probabilities = {k: expit(binary_scores(z[ids])) for k, z in external.items()}
    return [
        {
            "row": int(i), "label": int(y[i]), "n": int(sample["length"][i]),
            "mass": float(sample["mass"][i]),
            "quark": {k: float(values[j]) for k, values in probabilities.items()},
        }
        for j, i in enumerate(ids)
    ]


def crosscheck(scores, draws, panels, comparison, temperatures):
    """Match both implementations and Pythia's original bootstrap, draw for draw."""
    for domain, (y, _, models) in panels.items():
        for name, logits in models.items():
            source = compute_binary_metrics(y, logits, temperatures[name])
            check_numbers(scores[domain][name]["values"], source)
            if domain == "pythia":
                check_numbers(scores[domain][name]["values"], comparison[name])
    if len(temperatures) == 2:
        expected = load_arrays(DIRECTORY / "draws.npz", read("qg_followup/comparison")["draws_sha256"])
        actual = {k: draws["pythia_m4a_"+k] - draws["pythia_slim_"+k] for k in FIELDS}
        check_numbers(expected, actual)
        check_numbers(comparison["paired"], scores["pythia"]["paired"]["intervals"])
        check_numbers(comparison["loss"], scores["pythia"]["paired"]["loss"])


def analyze(last, fit, comparison, assessment, *, write=False, recompute=False, directory=DIRECTORY):
    """Rescore the first model alone, then both. Keep each release independently verifiable."""
    names = MODELS[:MODELS.index(last)+1]
    report = directory / f"generator_{last}.json"
    drawfile = directory / f"generator_{last}_draws.npz"
    if write and report.exists():
        raise FileExistsError(report)
    inputs, sample = verified_inputs()
    _, original = reference_replay()
    predictions = {"m4a": original}
    if last == "slim":
        predictions[last] = load_arrays(
            DIRECTORY/"predictions.npz", assessment["provenance"]["predictions_sha256"],
        )
    temperatures = {k: comparison[k]["val_temperature"] for k in names}
    external, receipts = {}, {}
    for name in names:
        source = directory / f"herwig_{name}.json"
        receipt = json.loads(source.read_bytes())
        receipts[name] = digest(source)
        verify_receipt(name, receipt, predictions[name], inputs, fit)
        arrays = load_arrays(directory / f"herwig_{name}.npz", receipt["logits_sha256"])
        verify_external(arrays, sample)
        external[name] = arrays["logits"]

    p = load_arrays(RESULTS/"frozen/qg_exp.npz", read("_split_audit")["qg_exp"]["panel_sha256"])
    mask = sample["keep"]
    validation = (p["val_y"], {k: v["val_logits"] for k, v in predictions.items()})
    panels = {
        "pythia": (p["test_y"], p["test_length"], {k: v["test_logits"] for k, v in predictions.items()}),
        "herwig": (sample["labels"][mask], sample["length"][mask], {k: v[mask] for k, v in external.items()}),
    }
    saved = None if write else json.loads(report.read_bytes())
    if not write and receipts != saved["receipts"]:
        raise ValueError("Wrong set of receipts")
    stored = None if write else load_arrays(drawfile, saved["draws_sha256"])
    scores, new = evaluate(validation, panels, temperatures, stored=None if recompute else stored)
    crosscheck(scores, new, panels, comparison, temperatures)
    scores["examples"] = examples(sample["labels"], external, sample)
    if last == "slim":
        prior = json.loads((directory / "generator_m4a.json").read_bytes())
        if receipts["m4a"] != prior["receipts"]["m4a"]:
            raise ValueError("M4a results changed between releases")
        check_numbers(load_arrays(directory / "generator_m4a_draws.npz", prior["draws_sha256"]), new)
        for group in ("pythia", "herwig", "changes", "cuts"):
            check_numbers(prior["scores"][group]["m4a"], scores[group]["m4a"])
    if write:
        save_arrays(drawfile, **new)
        atomic_write_json(report, {"receipts": receipts, "draws_sha256": digest(drawfile), "scores": scores})
    else:
        if scores["examples"] != saved["scores"]["examples"]:
            raise ValueError("Wrong Herwig example")
        check_numbers({k: v for k, v in scores.items() if k != "examples"}, saved["scores"])
        if recompute:
            check_numbers(new, stored)
    return scores
