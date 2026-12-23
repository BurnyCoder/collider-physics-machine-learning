"""Reproduce the two QG validation layouts and run the fixed repeated-jet checks.

Default mode uses the public archive only. Both other modes open validation only.
See reports/reviews/validation-layout-plan.md for the predefined sequence of interventions.
"""

import argparse
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from collider_ml.data.datasets import CSRJetDataset
from collider_ml.evaluation.control_records import save_arrays
from collider_ml.evaluation.evidence import digest
from collider_ml.evaluation.generator import MODELS
from collider_ml.evaluation.layout_records import (
    counterfactuals,
    layout_inputs,
    model_summary,
    validation_logits,
    verified,
)
from collider_ml.evaluation.qg_followup import DIRECTORY, REFERENCE
from collider_ml.pipeline import _panel_digest
from collider_ml.publication.data import read
from collider_ml.release import load_release, release_inputs, slim_model
from collider_ml.training.control_fit import code_version, state_hash
from collider_ml.utils import (
    atomic_write_json,
    get_hardware_telemetry,
    load_project_env,
    seed_everything,
)


def validation():
    """Match the source identity including every particle, charge, type, label and offset."""
    fit, labels, logits = validation_logits()
    src = Path(load_project_env()["DATA_DIR"]) / "qg_exp/csr/val.csr.h5"
    ds = CSRJetDataset.from_csr_h5(src, max_constituents=fit["config"]["data"]["max_constituents"])
    if _panel_digest(ds) != fit["inputs"]["val"] or not np.array_equal(ds.labels, labels):
        raise ValueError("Wrong validation source or order")
    arrays, summary = layout_inputs(ds.jet_lengths(), fit, logits)
    return ds, arrays, summary, fit, logits


def ensure_unused(name):
    """Retain incomplete runs for investigation. Never silently replace evidence."""
    path = DIRECTORY / f"{name}.npz"
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    return path


def infer(args):
    """Observe direct FP32 and FP64 replay of the same inputs without changing a fitted state."""
    name = args.infer
    path = ensure_unused("layout_"+name)
    done = verified()["models"]
    if tuple(done) != MODELS[:MODELS.index(name)] or not torch.cuda.is_available():
        raise ValueError("Use the original CUDA setup and the declared model order")
    ds, arrays, _, fit, logits = validation()
    original = read("qg_followup/layout")
    # Compare every source-derived member even if an attacker substituted another length vector.
    with np.load(DIRECTORY / "layout.npz", allow_pickle=False) as archived:
        for k, v in arrays.items():
            np.testing.assert_array_equal(archived[k], v, strict=True)
    seed_everything(42)
    if name == "m4a":
        model, cfg = load_release("M4a", args.archive)
        release = read("_provenance")[REFERENCE]["release"]
    else:
        model, cfg, release = slim_model(fit, args.slim_revision)
    _, collate = release_inputs(cfg)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats(device)
    model.to(device).eval()
    original_state = state_hash(model)
    outputs = {"chosen": arrays["chosen"]}
    start = perf_counter()
    for precision, dtype in (("fp32", torch.float32), ("fp64", torch.float64)):
        model.to(dtype=dtype)
        state = state_hash(model)
        rows = []
        for i, index in enumerate(arrays["chosen"], 1):
            base = collate([ds[int(index)]])
            left, right = arrays["pre"][index], arrays["post"][index]
            rows.append(counterfactuals(model, base, left, right, device, dtype))
            if i % 16 == 0:
                logging.info("%s %s validation cases %d / %d", name, precision, i, len(arrays["chosen"]))
        if state_hash(model) != state:
            raise ValueError("A model state changed in direct evaluation")
        outputs[precision] = np.stack(rows)
    if state_hash(model.float()) != original_state:
        raise ValueError("Precision conversion changed the original parameters")
    record = dict(model=name, release=release, panel=fit["inputs"]["val"], inputs_sha256=original["sha256"],
                  elapsed_sec=perf_counter()-start, end=get_hardware_telemetry(device), code=code_version(),
                  torch=str(torch.__version__), cuda=torch.version.cuda)
    save_arrays(path, **outputs)
    report = model_summary(name, record, outputs, arrays, logits, fit)
    atomic_write_json(path.with_suffix(".json"), {**record, "sha256": digest(path), "scores": report})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="derive layouts from validation inputs before inference")
    mode.add_argument("--infer", choices=MODELS, help="perform one validation-only diagnostic")
    parser.add_argument("--archive", type=Path, help="optional pinned M4a release")
    parser.add_argument("--slim-revision", help="full frozen Hugging Face model revision")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    if args.prepare:
        path = ensure_unused("layout")
        _, arrays, summary, _, _ = validation()
        save_arrays(path, **arrays)
        atomic_write_json(path.with_suffix(".json"), {"sha256": digest(path), "scores": summary})
    if args.infer:
        infer(args)
    check = verified()
    logging.info("Verified %d selection rows and %d targeted jets. Models %s",
                 check["full"]["n"], check["n"], list(check["models"]))


if __name__ == "__main__":
    main()
