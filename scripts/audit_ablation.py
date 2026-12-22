"""Replay fixed validation interventions or verify their archived predictions on CPU.

See reports/reviews/ablation-plan.md. Inference is opt-in. The default neither
loads checkpoints nor reads the original datasets. Never train or select here.
"""

import argparse
import hashlib
import logging
from pathlib import Path
from time import perf_counter

import numpy as np

from collider_ml.evaluation.ablation import (
    CONDITIONS,
    MODELS,
    NEGATIVE,
    UNMODIFIED,
    compare_states,
    intervention,
)
from collider_ml.evaluation.ablation_records import (
    DIRECTORY,
    cached_state,
    reference,
    store_state,
    verify,
)
from collider_ml.evaluation.control_records import save_arrays
from collider_ml.evaluation.evidence import digest
from collider_ml.publication.data import ROOT, read


def recipe_digest():
    """Invalidate cached passes on source changes, allowing platform newline differences."""
    h = hashlib.sha256()
    package = ROOT / "src/collider_ml"
    for path in [
        Path(__file__), ROOT / "uv.lock", package / "pipeline.py", package / "release.py",
        package / "utils.py", package / "evaluation/ablation.py", package / "evaluation/ablation_records.py",
        package / "evaluation/reproduction.py", package / "evaluation/evidence.py",
        *(p for name in ("data", "models", "training") for p in sorted((package/name).glob("*.py"))),
    ]:
        h.update(path.name.encode())
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def infer(key, archive, out, work):
    """Use matched batching and checked labels. The model receives neither labels nor row numbers."""
    import torch
    from torch.utils.data import DataLoader

    from collider_ml.data.datasets import (
        CSRJetDataset,
        LengthSortedBatchSampler,
        ThreadedPrefetchLoader,
    )
    from collider_ml.evaluation.reproduction import ordered_outputs
    from collider_ml.pipeline import _panel_digest
    from collider_ml.release import load_release, release_inputs
    from collider_ml.training.control_fit import state_hash
    from collider_ml.training.cuda_graphs import BucketedCUDAGraphEvalRunner
    from collider_ml.utils import atomic_write_json, get_hardware_telemetry, load_project_env

    json_path, path = out / (key+".json"), out / (key+".npz")
    if json_path.exists() or out.resolve() == work.resolve():
        raise ValueError("Use separate locations and a new output directory for each reproduction")
    if not torch.cuda.is_available():
        raise ValueError("Original FP32 CUDA batching required for --infer. CPU score verification is the default")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats(device)
    model, cfg = load_release(key, archive)
    source, raw, labels, keep = reference(key)
    run = source["run_id"]
    bs = cfg["training"]["eval_batch_size"]
    if (
        cfg["run_id"] != run or not source["graph"] or bs != source["batch_size"]
        or cfg["dataset"] != source["task"] or not cfg["training"].get("use_cuda_graphs", True)
    ):
        raise ValueError("This runner expects the original global-token configurations and batching")
    root = Path(load_project_env()["DATA_DIR"]) / cfg["dataset"] / "csr"
    data = CSRJetDataset.from_csr_h5(root/"val.csr.h5", max_constituents=cfg["data"]["max_constituents"])
    if not np.array_equal(data.labels, labels) or _panel_digest(data) != source["panel_sha256"]:
        raise ValueError("Validation input, auxiliary features, labels, cap or order changed")
    spec, collate = release_inputs(cfg)
    loader = DataLoader(
        data, batch_sampler=LengthSortedBatchSampler(data.jet_lengths(), bs),
        pin_memory=True, collate_fn=collate,
    )
    # Batches containing a historical probe row use the corresponding eager feature path.
    limit = cfg["evaluation"].get("max_probe_jets", 10000) if read(run)["linear_probes"] else 0
    model.to(device).eval()
    graph = BucketedCUDAGraphEvalRunner(model, bs, spec["in_s_channels"], device)
    identity = {
        "source": source, "start": state_hash(model), "recipe": recipe_digest(),
        "device": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "numpy": np.__version__, "probe_prefix": limit,
    }
    get_hardware_telemetry(device)  # prime the process-local CPU sampling interval
    steps, outputs = {}, {}
    for index, name in enumerate(CONDITIONS, start=1):
        logging.info("%s intervention %d of %d, %s", key, index, len(CONDITIONS), name)
        with intervention(model, name):
            context = dict(identity, step=name, edit=state_hash(model))
            if (context["edit"] == identity["start"]) != (name == UNMODIFIED):
                raise ValueError("Unexpected parameter identity")
            saved = cached_state(work, context)
            if saved is None:
                start = perf_counter()
                result = ordered_outputs(
                    model, ThreadedPrefetchLoader(loader), len(labels), device, graph, limit,
                )
                logits = result["logits"]
                torch.cuda.synchronize(device)
                details = {
                    "seconds": round(perf_counter()-start, 3), "hardware": get_hardware_telemetry(device),
                    "parameter_sha256": context["edit"],
                }
                steps[name] = store_state(work, context, logits, details)
            else:
                logits, steps[name] = saved
                logging.info("Restored completed pass from %s", work)
        if state_hash(model) != identity["start"]:
            raise ValueError(f"{name} did not restore the full model state")
        outputs[name] = logits
        same = int(np.all(logits == raw, axis=1).sum())
        logging.info("%s %s matches both original logits on %d/%d rows", key, name, same, len(labels))
        if not np.isfinite(logits).all() or (name in (UNMODIFIED, *NEGATIVE) and same != len(labels)):
            raise ValueError(f"Inspect the saved discrepancy in {work} before interpreting {key}")
    graph.clear()
    record = dict(identity, steps=steps, scores=compare_states(outputs, labels, keep))
    save_arrays(path, **outputs)
    record["predictions_sha256"] = digest(path)
    atomic_write_json(json_path, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keys", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--out", type=Path, default=DIRECTORY, help="Directory of complete result files")
    parser.add_argument("--infer", action="store_true", help="Run the fixed models on validation before scoring")
    parser.add_argument("--archive", type=Path, help="Local copy of pinned weight and config files")
    parser.add_argument("--work", type=Path, default=ROOT/"tmp/ablation-cache", help="Per-condition resume files")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    for key in args.keys:
        if args.infer:
            infer(key, args.archive, args.out, args.work/key)
        record = verify(key, args.out)
        logging.info("%s verified %d conditions on %d retained validation rows", key,
                     len(record["steps"]), record["scores"]["n"])


if __name__ == "__main__":
    main()
