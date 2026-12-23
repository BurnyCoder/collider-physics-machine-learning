"""Verify the frozen Herwig evaluation, or predict with one pinned Pythia model.

No calibration, training, threshold search or selection takes place on Herwig.
See reports/reviews/generator-plan.md. The default reanalysis only needs Git.
"""

import argparse
import logging
import platform
import re
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import yaml
from huggingface_hub import hf_hub_download
from torch.utils.data import DataLoader

from collider_ml.data.datasets import (
    CSRJetDataset,
    LengthSortedBatchSampler,
    ThreadedPrefetchLoader,
)
from collider_ml.evaluation.control_records import load_arrays, save_arrays
from collider_ml.evaluation.evidence import digest
from collider_ml.evaluation.generator import MODELS
from collider_ml.evaluation.generator_inputs import verified_inputs
from collider_ml.evaluation.generator_records import (
    analyze,
    check_replay,
    reference_replay,
    verify_external,
)
from collider_ml.evaluation.qg_assessment import assess
from collider_ml.evaluation.qg_followup import DIRECTORY, WEIGHTS
from collider_ml.evaluation.qg_records import verify_fit
from collider_ml.evaluation.reproduction import compare, ordered_outputs
from collider_ml.pipeline import _panel_digest, build_model_phase
from collider_ml.release import load_release, release_inputs
from collider_ml.training.control_fit import code_version, state_hash
from collider_ml.training.cuda_graphs import BucketedCUDAGraphEvalRunner, model_supports_cuda_graphs
from collider_ml.utils import (
    atomic_write_json,
    get_hardware_telemetry,
    load_project_env,
    seed_everything,
)


def slim_model(fit, revision):
    """Match the Hub release to both the selected tensor bytes and the local recipe."""
    if not revision or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Supply the full immutable slim Hub revision")
    # https://huggingface.co/docs/huggingface_hub/guides/download
    weights = Path(hf_hub_download(WEIGHTS, "model_weights.pt", revision=revision))
    recipe = Path(hf_hub_download(WEIGHTS, "config.yaml", revision=revision))
    cfg = yaml.safe_load(recipe.read_bytes())
    if cfg != fit["config"] or digest(weights) != fit["weights_sha256"]:
        raise ValueError("Hub bytes do not match selection")
    spec, _ = release_inputs(cfg)
    model = build_model_phase(cfg, spec, {}, logging.getLogger(__name__))
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    identity = state_hash(model)
    if identity != fit["selected_state"]:
        raise ValueError("Different model state")
    entry = dict(repo=WEIGHTS, revision=revision, state=identity, weights_sha256=digest(weights))
    return model.eval(), cfg, entry


def predict(args, fit, result):
    """Verify the Pythia scores first and preserve raw external logits before analysis."""
    name, directory = args.infer, args.out
    path = directory / f"herwig_{name}.npz"
    started = directory / f"herwig_{name}_started.json"
    if any(p.exists() for p in (path, started, path.with_suffix(".json"))):
        raise FileExistsError("Keep the first external evaluation. Use --score to analyze its saved predictions")
    if not torch.cuda.is_available():
        raise ValueError("Use the original CUDA setup for the registered evaluation")
    device = torch.device("cuda")
    env = load_project_env()
    inputs, sample = verified_inputs(recheck_keys=True)
    seed_everything(42)
    if name == "m4a":
        replay, reference = reference_replay()
        entry = replay["release"]
        match = {k: replay[k] for k in ("val", "test")}
        model, cfg = load_release("M4a", args.archive)
    else:
        model, cfg, entry = slim_model(fit, args.slim_revision)
        reference = load_arrays(DIRECTORY/"predictions.npz", result["provenance"]["predictions_sha256"])
        match = {}
    spec, collate = release_inputs(cfg)
    size = cfg["training"]["eval_batch_size"]
    limit = cfg["evaluation"]["max_probe_jets"]
    if (
        size != 64 or limit != 10_000 or cfg["training"]["use_amp"]
        or not cfg["training"]["use_cuda_graphs"] or not model_supports_cuda_graphs(model)
    ):
        raise ValueError("Batch settings differ from Pythia")
    before = state_hash(model)
    torch.cuda.reset_peak_memory_stats(device)
    model.to(device).eval()
    graph = BucketedCUDAGraphEvalRunner(model, size, spec["in_s_channels"], device)

    def inputs_and_scores(task, split, y, expected):
        """Check all momenta, labels and features. Only model inputs reach forward()."""
        dataset = CSRJetDataset.from_csr_h5(
            Path(env["DATA_DIR"]) / task / "csr" / f"{split}.csr.h5",
            max_constituents=cfg["data"]["max_constituents"],
        )
        if _panel_digest(dataset) != expected or not np.array_equal(dataset.labels, y):
            raise ValueError(f"{split} source changed in {task}")
        sampler = LengthSortedBatchSampler(dataset.jet_lengths(), size)
        loader = DataLoader(dataset, batch_sampler=sampler, pin_memory=True, collate_fn=collate)
        logging.info("Restored %s %s, predicting %d jets with %s", task, split, len(y), name)
        return ordered_outputs(model, ThreadedPrefetchLoader(loader), len(y), device, graph, limit)["logits"]

    receipt = {
        "name": name, "release": entry, "panel_sha256": inputs["herwig"],
        "comparison_sha256": digest(DIRECTORY / "comparison.json"),
        "input_sha256": digest(DIRECTORY / "herwig_inputs.json"),
        "code": code_version(), "system": platform.platform(),
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device),
        "batch_size": size, "feature_prefix": limit, "graph_enabled": graph is not None,
        "pythia": match, "start": get_hardware_telemetry(device),
    }
    start = perf_counter()
    if name == "slim":
        for split in ("val", "test"):
            orig = reference[split+"_logits"]
            panel = inputs["pythia"][split]
            pred = inputs_and_scores("qg_exp", split, reference[split+"_targets"], panel)
            match[split] = {**compare(orig, pred), "panel_sha256": panel}
            if not np.array_equal(orig, pred):
                save_arrays(directory/f"failed_pythia_{split}.npz", original=orig, replay=pred)
                atomic_write_json(directory/"failed_pythia.json", receipt)
                raise ValueError("Non-identical reproduction. Inspect differences before external testing.")
    check_replay(match, reference, inputs["pythia"])
    receipt["replay_seconds"] = perf_counter() - start
    if state_hash(model) != before:
        raise ValueError("Evaluation changed the fitted parameters")
    atomic_write_json(started, receipt)
    start = perf_counter()
    y = sample["labels"]
    logits = inputs_and_scores("qg_herwig", "test", y, inputs["herwig"])
    receipt.update(seconds=perf_counter()-start, end=get_hardware_telemetry(device))
    arrays = dict(labels=y, indices=np.arange(len(y)), keep=sample["keep"], logits=logits)
    save_arrays(path, **arrays)
    if state_hash(model) != before:
        raise ValueError("External evaluation changed the fitted parameters")
    verify_external(arrays, sample)
    receipt["logits_sha256"] = digest(path)
    atomic_write_json(path.with_suffix(".json"), receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--infer", choices=MODELS, help="restore and evaluate one frozen model")
    action.add_argument("--score", choices=MODELS, help="analyze already recorded external logits")
    parser.add_argument("--out", type=Path, default=DIRECTORY)
    parser.add_argument("--archive", type=Path, help="optional verified M4a snapshot")
    parser.add_argument("--slim-revision", help="40-character Hub commit for the selected slim baseline")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    requested = args.infer or args.score
    available = [k for k in MODELS if (args.out / f"generator_{k}.json").exists()]
    if not requested and not available:
        verified_inputs(recheck_keys=True)
        reference_replay()
        logging.info("Inputs and M4a reference verified. No external evaluation reported.")
        return
    fit = verify_fit()
    comparison, assessment = assess(fit=fit)
    if requested and available != list(MODELS[:MODELS.index(requested)]):
        raise ValueError("Preserve earlier results and follow M4a then slim")
    if args.infer:
        predict(args, fit, assessment)
    for name in ([requested] if requested else available):
        scores = analyze(
            name, fit, comparison, assessment, write=bool(requested), recompute=True, directory=args.out,
        )
        logging.info("Herwig minus Pythia log loss for %s %s", name, scores["changes"][name]["intervals"]["nll"])


if __name__ == "__main__":
    main()
