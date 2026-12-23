"""Load the immutable model releases or validate a new local training result.

Hub downloads are pinned, checked and deserialized as tensor state dictionaries.
Only a locally trained, trusted full checkpoint may be supplied for a new upload.
"""

import logging
import math
import re
from pathlib import Path

import numpy as np
import torch
import yaml
from huggingface_hub import hf_hub_download
from scipy.special import expit

from .data.datasets import CSRJetDataset, JetCollator
from .evaluation.evidence import binary_scores, check_indices, digest, independent_metrics
from .publication.data import COHORT, read
from .utils import load_project_env


def release_inputs(cfg):
    """Match the two archived binary tasks and the detector-feature PFN in pipeline.py."""
    data = cfg["data"]
    pfn = cfg["model"]["type"] == "pfn"
    extra = 6 if cfg["dataset"] == "qg_exp" else 0
    references = data["include_spurions"]
    if cfg["dataset"] not in ("top", "qg_exp") or data["auxiliary_scalars"] != "none":
        raise ValueError("No archived input specification for this recipe")
    spec = {
        "num_classes": 2,
        "in_s_channels": (4 if references else 1) + extra,
        "det_in_dim": 7 + extra,
    }
    return spec, JetCollator(
        include_spurions=references,
        include_detector_features=pfn,
        pad_to_multiple_of=data.get("pad_to_multiple_of", 1 if pfn else 8),
    )


def slim_model(fit, revision):
    """Match the Hub release to both the selected tensor bytes and the local recipe."""
    from .evaluation.evidence import digest
    from .evaluation.qg_followup import WEIGHTS
    from .pipeline import build_model_phase
    from .training.control_fit import state_hash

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


def load_release(key: str, archive: Path | None = None):
    """Return a strictly restored CPU model and recipe. No dataset access here."""
    if key == "C1b":
        raise ValueError("C1b reused the M2v2 weights, with a different input order")
    run_id = COHORT[key][0]
    entry = read("_provenance")[run_id]["release"]

    def file(name):
        # https://huggingface.co/docs/huggingface_hub/guides/download
        if archive is not None:
            return Path(archive) / run_id / name
        return Path(hf_hub_download(entry["repo"], name, revision=entry["revision"]))

    weights = file("model_weights.pt")
    if digest(weights) != entry["weights_sha256"]:
        raise ValueError(f"{run_id} weight digest mismatch")
    cfg = yaml.safe_load(file("config.yaml").read_bytes())
    if cfg != read(run_id)["config"] or cfg["run_id"] != run_id:
        raise ValueError(f"{run_id} configuration mismatch")
    from .pipeline import build_model_phase

    spec, _ = release_inputs(cfg)
    model = build_model_phase(cfg, spec, {}, logging.getLogger(__name__))
    # https://docs.pytorch.org/docs/stable/notes/serialization.html
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.eval(), cfg


@torch.inference_mode()
def validation_example(key: str, archive: Path | None = None):
    """Run the first local validation jet with raw logits, without using any test data."""
    from .training.trainer import forward_model_batch

    model, cfg = load_release(key, archive)
    _, collate = release_inputs(cfg)
    ds = CSRJetDataset.from_csr_h5(
        Path(load_project_env()["DATA_DIR"]) / cfg["dataset"] / "csr/val.csr.h5",
        max_jets=1,
        max_constituents=cfg["data"]["max_constituents"],
    )
    batch = collate([ds[0]])
    logits = forward_model_batch(model, batch)
    return {"target": int(batch["labels"][0]), "probabilities": logits.softmax(-1)[0].tolist()}


def validate_candidate(run_id: str, checkpoint: Path, result: dict):
    """Refuse missing, mixed or unscored new releases before contacting the Hub."""
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    cfg = result["config"]
    if (
        run_id != result["run_id"]
        or run_id != cfg["run_id"]
        or cfg["seed"] != result["seed"]
        or cfg["dataset"] != result["dataset"]
        or cfg["dataset"] not in ("top", "qg_exp")
        or not result.get("samples")
        or "roc_auc" not in result.get("test_metrics", {})
    ):
        raise ValueError("Invalid run identity, dataset, examples or scores")
    source = result.get("provenance", {})
    if source.get("checkpoint_sha256") != digest(checkpoint):
        raise ValueError("Checkpoint digest differs from the evaluated artifact")
    # The full *local* resume state includes optimizer and NumPy RNG objects.
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if (
        ckpt["run_id"] != run_id
        or ckpt["global_step"] != result["best_step"]
        or (ckpt.get("best_step") != result["best_step"])
    ):
        raise ValueError("The checkpoint is not the selected run and step")
    preds = checkpoint.with_name("predictions.npz")
    if not preds.exists() or source.get("predictions_sha256") != digest(preds):
        raise ValueError("Saved prediction digest differs from the evaluated artifact")
    with np.load(preds, allow_pickle=False) as p:
        if str(p["run_id"]) != run_id or str(p["test_panel_sha256"]) != source["test_panel_sha256"]:
            raise ValueError("Wrong saved test panel or run")
        check_indices(p["test_indices"], len(p["test_targets"]))
        scores = result["test_metrics"]
        ref = independent_metrics(p["test_targets"], p["test_logits"], scores["val_temperature"])
        for name, value in ref.items():
            if not math.isclose(value, scores[name], abs_tol=1e-8, rel_tol=1e-7):
                raise ValueError(f"Test predictions disagree with {name}")
        y, z = p["test_targets"], binary_scores(p["test_logits"])
        for sample in result["samples"]:
            i = sample["index"]
            if (
                not 0 <= i < len(y)
                or sample["true_label"] != y[i]
                or sample["pred_label"] != int(z[i] >= 0)
                or not np.allclose(
                    sample["probabilities"], [expit(-z[i]), expit(z[i])], atol=5.1e-6, rtol=0
                )
            ):
                raise ValueError("Archived example does not correspond to its test row")
    return ckpt["model_state"]
