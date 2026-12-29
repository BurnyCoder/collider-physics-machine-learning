"""Reproduce the fixed validation examples in reports/reviews/validation-sample-plan.md."""

import argparse
import logging
import os
import platform
from pathlib import Path

import numpy as np
from scipy.special import expit

from collider_ml.evaluation.evidence import check_indices, digest
from collider_ml.publication.data import COHORT, RESULTS, read

ATOL, RTOL = 1e-5, 1.3e-6
GROUPS = {"top": ("M2v3", "B2", "B1", "M2v2", "C2", "C1a"), "qg_exp": ("M4a", "QG slim")}


def sample_indices(size):
    """Space the fixed eight examples across the original ordering, with both endpoints."""
    if size < 8:
        raise ValueError("Too few validation rows")
    return np.arange(8) * (size - 1) // 7


def compare(reference, observed):
    """Apply the FP32 tolerances at https://docs.pytorch.org/docs/2.11/testing.html."""
    a, b = np.asarray(reference, dtype=float), np.asarray(observed, dtype=float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 2 or not np.isfinite([a, b]).all():
        raise ValueError("Expected matched finite two-logit matrices")
    x, y = a[:, 1] - a[:, 0], b[:, 1] - b[:, 0]
    return {
        "archived_logits": a.tolist(),
        "cpu_logits": b.tolist(),
        "exact_rows": int((a == b).all(axis=1).sum()),
        "outside_tolerance": (~np.isclose(b, a, atol=ATOL, rtol=RTOL).all(axis=1)).tolist(),
        "changed_decision": ((x >= 0) != (y >= 0)).tolist(),
        "max_abs_logit": float(np.max(np.abs(b - a))),
        "max_abs_margin": float(np.max(np.abs(y - x))),
        "max_abs_probability": float(np.max(np.abs(expit(y) - expit(x)))),
    }


def validation_scores(path, expected, labels, ids, *, followup=None):
    """Hash the full file but open only validation and identity members of the NPZ."""
    if digest(path) != expected:
        raise ValueError(f"Unknown prediction archive {path.name}")
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["val_targets"], labels):
            raise ValueError("Wrong validation targets or order")
        if followup is not None:
            check_indices(data["val_indices"], len(labels))
            if any(data[field].item() != value for field, value in followup.items()):
                raise ValueError("Wrong follow-up input or checkpoint identity")
        logits = data["val_logits"]
        if logits.shape != (len(labels), 2):
            raise ValueError("Incomplete validation predictions")
        return logits[ids]


def slim_release(weights, panel, labels, ids):
    """The newer QG baseline records a panel and checkpoint digest in its predictions."""
    import torch
    from huggingface_hub import hf_hub_download

    from collider_ml.evaluation.qg_followup import RUN, WEIGHTS, configuration
    from collider_ml.pipeline import build_model_phase
    from collider_ml.release import release_inputs
    from collider_ml.training.control_fit import state_hash

    fit, assessment = read("qg_followup/fit"), read("qg_followup/assessment")
    entry = read("qg_followup/herwig_slim_started")["release"]
    cfg, meta = configuration(), assessment["provenance"]
    if weights is None:
        weights = Path(hf_hub_download(WEIGHTS, "model_weights.pt", revision=entry["revision"]))
    if (
        entry["repo"] != WEIGHTS or digest(weights) != fit["weights_sha256"]
        or entry["weights_sha256"] != fit["weights_sha256"]
        or fit["config"] != cfg or assessment["config"] != cfg
        or assessment["best_step"] != fit["best_step"] or fit["inputs"]["val"] != panel
        or meta["checkpoint_sha256"] != fit["checkpoint_sha256"]
    ):
        raise ValueError("Unmatched QG slim release")
    spec, _ = release_inputs(cfg)
    model = build_model_phase(cfg, spec, {}, logging.getLogger(__name__))
    model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"), strict=True)
    if state_hash(model) != fit["selected_state"] or entry["state"] != fit["selected_state"]:
        raise ValueError("Wrong QG slim model parameters")
    expected = meta["predictions_sha256"]
    logits = validation_scores(
        RESULTS / "qg_followup/predictions.npz", expected, labels, ids,
        followup=dict(run_id=RUN, val_panel_sha256=panel, checkpoint_sha256=fit["checkpoint_sha256"]),
    )
    return model.eval(), cfg, entry, expected, logits


def original_release(key, archive, labels, ids):
    """The older releases have positional alignment only, with no row IDs in the archive."""
    from collider_ml.release import load_release

    run = COHORT[key][0]
    src = read("frozen/manifest")[run]
    if src["source_checkpoint"] != run or src["best_step"] != read(run)["best_step"]:
        raise ValueError("Unexpected checkpoint selection")
    model, cfg = load_release(key, archive)
    scores = validation_scores(RESULTS / f"frozen/{run}.npz", src["sha256"], labels, ids)
    return model, cfg, read("_provenance")[run]["release"], src["sha256"], scores


def replay(dataset, root, args):
    """Verify every ordered input once per task, then pass only the fixed examples to each model."""
    from collider_ml.data.datasets import CSRJetDataset
    from collider_ml.pipeline import _panel_digest
    from collider_ml.release import release_inputs
    from collider_ml.training.trainer import forward_model_batch

    ds = CSRJetDataset.from_csr_h5(root / dataset / "csr/val.csr.h5", max_constituents=128)
    panel = _panel_digest(ds)
    expected = (
        read("controls/inputs")["panel"] if dataset == "top" else read("qg_followup/inputs")["panels"]
    )
    if panel != expected["val"]:
        raise ValueError(f"Unknown {dataset} validation inputs")
    ids, models = sample_indices(len(ds)), {}
    for key in GROUPS[dataset]:
        logging.info("Checking %s on validation rows %s", key, ids.tolist())
        model, cfg, release, sha, ref = (
            slim_release(args.slim_weights, panel, ds.labels, ids) if key == "QG slim"
            else original_release(key, args.archive, ds.labels, ids)
        )
        if cfg["dataset"] != dataset or cfg["data"]["max_constituents"] != ds.max_constituents:
            raise ValueError("Incompatible validation inputs")
        _, collate = release_inputs(cfg)
        batch = collate([ds[i] for i in ids])
        np.testing.assert_array_equal(batch.pop("indices").numpy(), ids)
        np.testing.assert_array_equal(batch.pop("labels").numpy(), ds.labels[ids])
        predictions = forward_model_batch(model, batch)
        if predictions.device.type != "cpu" or str(predictions.dtype) != "torch.float32":
            raise ValueError("Expected FP32 CPU predictions")
        models[key] = dict(
            run_id=cfg["run_id"], release=release, predictions_sha256=sha,
            **compare(ref, predictions.numpy()),
        )
    return dict(validation_size=len(ds), val_panel_sha256=panel, indices=ids.tolist(),
                labels=ds.labels[ids].tolist(), models=models)


def main():
    """Use CPU only. Write a new evidence file only after all inputs and outputs check out."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Local mirror of the original model releases")
    parser.add_argument("--slim-weights", type=Path, help="Local tensor file for the QG follow-up")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES=-1 before launching Python")

    import torch
    from dotenv import load_dotenv

    from collider_ml.utils import atomic_write_json

    load_dotenv()
    torch.set_num_threads(1)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    record = dict(device="cpu", python=platform.python_version(), torch=torch.__version__,
                  numpy=np.__version__, atol=ATOL, rtol=RTOL)
    with torch.inference_mode():
        for dataset in GROUPS:
            record[dataset] = replay(dataset, Path(os.environ["DATA_DIR"]), args)
    atomic_write_json(args.out, record)
    logging.info("Wrote %s", args.out)


if __name__ == "__main__":
    main()
