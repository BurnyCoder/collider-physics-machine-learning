"""Reconstruct the early Top validation logits from one pinned Hub revision.

With no arguments, check archived differences on CPU. See reports/reviews/early-replay-plan.md.
"""

import argparse
import json
import logging
import re
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from huggingface_hub import hf_hub_download

from collider_ml.data.datasets import CSRJetDataset
from collider_ml.evaluation.control_records import load_arrays, save_arrays
from collider_ml.evaluation.evidence import digest
from collider_ml.evaluation.factorial import DIRECTORY, WEIGHTS
from collider_ml.evaluation.factorial_inputs import verified_inputs
from collider_ml.evaluation.factorial_records import name, verify
from collider_ml.evaluation.factorial_replay import verified_replay
from collider_ml.evaluation.reproduction import replay_panel
from collider_ml.pipeline import _panel_digest, build_model_phase
from collider_ml.release import release_inputs
from collider_ml.training.control_fit import assessment_subset, state_hash
from collider_ml.training.factorial_fit import norms
from collider_ml.utils import atomic_write_json, load_project_env, setup_logger


def restore_model(cell, source, device, logger):
    """Check all four published files, including factors absent from the tensor dictionary."""
    cfg = cell["config"]
    run = cfg["run_id"]
    for file, value in (("config", cfg), ("fit", cell), ("examples", cell["samples"])):
        if json.loads(source(f"{run}/{file}.json").read_bytes()) != value:
            raise ValueError(f"{run} has a different {file} file")
    weights = source(f"{run}/model_weights.pt")
    if digest(weights) != cell["weights_sha256"]:
        raise ValueError("Wrong tensor file")
    spec, collate = release_inputs(cfg)
    model = build_model_phase(cfg, spec, {}, logger)
    # https://docs.pytorch.org/docs/2.11/generated/torch.nn.Module.html#torch.nn.Module.load_state_dict
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    factors = cfg["factorial"]
    c, p = factors["coupling"], factors["pair"]
    sizes = norms(model)
    if (
        state_hash(model) != cell["final_state"] or model.training_factors != (c, p)
        or (not c and (sizes["sv"] or sizes["vs"])) or (not p and sizes["pair"])
    ):
        raise ValueError("Inconsistent state, multipliers or inactive projections")
    return model.to(device).eval(), collate


def replay(cells, locked, source, revision, root, out, device, original=DIRECTORY, *, logger=None):
    """Evaluate every archived run on exactly the same ordered validation panel."""
    if not cells or not re.fullmatch(r"[a-f0-9]{40}", revision):
        raise ValueError("Need the published fits and an immutable Hub revision")
    logger = logger or logging.getLogger(__name__)
    target = out/"replay.json"
    if target.exists():
        raise FileExistsError(target)
    meta, ids, labels = locked
    cap = cells[0]["config"]["data"]["max_constituents"]
    full = CSRJetDataset.from_csr_h5(root/"top/csr/val.csr.h5", max_constituents=cap)
    if _panel_digest(full) != meta["panels"]["val"] or not np.array_equal(full.labels, labels["val"]):
        raise ValueError("Validation input changed")
    ds = assessment_subset(full, ids["panel"])
    del full
    out.mkdir(parents=True, exist_ok=True)
    runs, deltas = {}, {}
    for cell in cells:
        start = perf_counter()
        cfg = cell["config"]
        run = cfg["run_id"]
        raw = load_arrays(original/(name(cell["cell"])+".npz"), cell["arrays_sha256"])
        np.testing.assert_array_equal(raw["indices"], ids["panel"])
        np.testing.assert_array_equal(raw["targets"], ds.labels)
        logger.info("Checking %s at %s on %s", run, revision, device)
        model, collate = restore_model(cell, source, device, logger)
        check, rows, new = replay_panel(
            model, ds, raw["logits"], cfg["training"]["eval_batch_size"], collate, device
        )
        del model
        deltas[run+"-rows"] = rows
        deltas[run+"-logits"] = new
        runs[run] = {
            **check, "seconds": perf_counter()-start,
            **{k: cell[k] for k in ("arrays_sha256", "weights_sha256", "final_state")},
        }
        logger.info("%s exact logits %d/%d, changes in decision %d", run, check["same_rows"],
                    check["n"], check["changed_decisions"])
    archive = out/"replay.npz"
    save_arrays(archive, **deltas)
    atomic_write_json(target, {
        "runs": runs, "revision": revision, "repo": WEIGHTS, "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "deltas_sha256": digest(archive),
    })
    return verified_replay(cells, out, original=original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", help="Run inference with this complete 40-digit Hub commit")
    parser.add_argument("--out", type=Path, help="Location for the differences and comparison log")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    logger = logging.getLogger(__name__)
    cells = verify()["cells"]
    if args.revision:
        env = load_project_env()
        logger, _ = setup_logger("collider_ml", env["LOGS_DIR"], "verify-early-top")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        def source(key):
            return Path(hf_hub_download(WEIGHTS, key, revision=args.revision))

        result = replay(cells, verified_inputs(), source, args.revision, Path(env["DATA_DIR"]),
                        args.out or Path("tmp/early-replay"), device, logger=logger)
    else:
        result = verified_replay(cells, args.out or DIRECTORY)
    if result is None:
        logger.info("No validation replay is archived")
        return
    runs = list(result["runs"].values())
    logger.info("Verified %d fits, exact rows %d/%d, changed decisions %d", len(runs),
                sum(r["same_rows"] for r in runs), sum(r["n"] for r in runs),
                sum(r["changed_decisions"] for r in runs))


if __name__ == "__main__":
    main()
