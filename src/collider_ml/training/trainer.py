"""Atomic resumable trainer with FP32/BF16 precision control, gradient accumulation, and live telemetry.

Global context:
    Shared trainer for Track 1 and the proposed Track 2 recipes, with:
      - Atomic state checkpoints (rename of model, optimizer, scheduler,
        step counter, best metric, and Python/NumPy/PyTorch/CUDA RNG states).
      - Strict FP32 default for Track-1 Lorentz-equivariant models (arXiv:2608.02735 §2.2),
        optional BF16 autocast for Track-2 foundation models.
      - Validation-only selection of best.pt. Split overlap requires a separate check.
      - Real-time JSONL telemetry + live sample jet predictions streamed to the FastAPI dashboard.
"""

from __future__ import annotations

import io
import json
import logging
import math
import os
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from collider_ml.data.datasets import compute_detector_frame_features
from collider_ml.evaluation.metrics import (
    JETCLASS_CLASSES,
    compute_binary_metrics,
    compute_multiclass_metrics,
    logits_to_log_odds_np,
    logits_to_probs_np,
)
from collider_ml.training.cuda_graphs import (
    BucketedCUDAGraphEvalRunner,
    BucketedCUDAGraphTrainRunner,
    model_supports_cuda_graphs,
)
from collider_ml.training.losses import CompositeJetLoss
from collider_ml.training.optimizers import compute_irrep_spectral_ratio
from collider_ml.utils import append_jsonl, atomic_write_json, get_hardware_telemetry


@dataclass
class TrainConfig:
    """Typed training loop configuration loaded from YAML."""

    run_id: str
    num_classes: int = 2
    batch_size: int = 32
    eval_batch_size: int = 64
    in_s_channels: int = 4
    max_steps: int = 200_000
    warmup_steps: int = 5_000
    grad_accum_steps: int = 4
    grad_clip_norm: float = 1.0
    use_amp: bool = False  # Strictly False (FP32) for Track 1 Lorentz-equivariant models
    amp_dtype: str = "bfloat16"
    use_cuda_graphs: bool = False
    val_interval_steps: int = 2_000
    log_interval_steps: int = 100
    max_val_batches: int | None = None
    min_lr_ratio: float = 0.01
    class_names: tuple[str, ...] = ("QCD", "Top")
    checkpoint_dir: str = "D:/AI/collider-physics-machine-learning/checkpoints"
    logs_dir: str = "logs"
    device: str = "cuda"
    recipe_sha256: str | None = None
    # An early endpoint can share a longer recipe's initial learning-rate trajectory.
    schedule_steps: int | None = None


def build_warmup_cosine_scheduler(
    optimizer: Optimizer,
    warmup_steps: int,
    max_steps: int,
    min_lr_ratio: float = 0.01,
) -> LambdaLR:
    """Linear warmup followed by cosine decay to `min_lr_ratio * base_lr`."""
    eff_warmup = max(0, min(warmup_steps, max_steps))

    def lr_lambda(step: int) -> float:
        if eff_warmup > 0 and step < eff_warmup:
            return float(step + 1) / float(eff_warmup)
        if max_steps <= eff_warmup:
            return 1.0
        progress = min(1.0, float(step - eff_warmup) / float(max(1, max_steps - eff_warmup)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    """Move all tensor fields in a collated batch to `device` asynchronously."""
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def forward_model_batch(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    return_features: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Dispatch a unified collated batch to either Track-1 or Track-2 model interfaces cleanly."""
    if getattr(model, "expects_batch_dict", False):
        return model(batch, return_features=return_features)
    return model(
        fourmomenta=batch["fourmomenta"],
        scalars=batch["scalars"],
        mask=batch["mask"],
        is_spurion=batch["is_spurion"],
        return_features=return_features,
    )


def extract_sample_jet_predictions(
    batch: dict[str, torch.Tensor],
    logits: torch.Tensor,
    class_names: tuple[str, ...],
    max_samples: int = 8,
) -> list[dict[str, Any]]:
    """Serialize concrete jet constituent inputs + model predictions vs. ground truth.

    Global context:
        Powers the real-time monitoring dashboard, README side-by-side examples, paper figures,
        and Hugging Face model-card example outputs.
    """
    p4 = batch["part_p4"].detach().cpu()
    pmask = batch["part_mask"].detach().cpu()
    labels = batch["labels"].detach().cpu().numpy()
    indices = batch["indices"].detach().cpu().numpy()
    raw = logits.detach().cpu().numpy()
    probs = logits_to_probs_np(raw)
    # Match the scorer before rounding probabilities. Even a negative margin can
    # map to exactly 0.5. For multiple classes use the first maximum of the logits.
    # https://numpy.org/doc/stable/reference/generated/numpy.argmax.html
    decisions = (
        logits_to_log_odds_np(raw) >= 0
        if raw.ndim == 1 or raw.shape[1] <= 2 else np.argmax(raw, axis=1)
    )

    det_part, det_jet = compute_detector_frame_features(p4, pmask)
    det_part_np = det_part.numpy()
    det_jet_np = det_jet.numpy()
    pmask_np = pmask.numpy()

    samples: list[dict[str, Any]] = []
    n_take = min(max_samples, len(labels))
    for i in range(n_take):
        y_true = int(labels[i])
        pred_label = int(decisions[i])
        if probs.ndim == 1:
            p_sig = float(probs[i])
            pred_prob = p_sig if pred_label == 1 else (1.0 - p_sig)
            prob_vec = [1.0 - p_sig, p_sig]
        else:
            pred_prob = float(probs[i, pred_label])
            prob_vec = [float(x) for x in probs[i]]

        valid_idx = np.flatnonzero(pmask_np[i])[:40]
        constituents = [
            {
                "deta": round(float(det_part_np[i, j, 0]), 4),
                "dphi": round(float(det_part_np[i, j, 1]), 4),
                "pt": round(float(math.exp(det_part_np[i, j, 2])), 3),
            }
            for j in valid_idx
        ]
        samples.append(
            {
                "index": int(indices[i]),
                "true_label": y_true,
                "true_name": class_names[y_true] if y_true < len(class_names) else str(y_true),
                "pred_label": pred_label,
                "pred_name": class_names[pred_label] if pred_label < len(class_names) else str(pred_label),
                "pred_prob": round(pred_prob, 5),
                "probabilities": [round(x, 5) for x in prob_vec],
                "jet_pt": round(float(det_jet_np[i, 0]), 2),
                "jet_eta": round(float(det_jet_np[i, 1]), 3),
                "jet_mass": round(float(det_jet_np[i, 2]), 2),
                "multiplicity": int(det_jet_np[i, 3]),
                "constituents": constituents,
            }
        )
    return samples


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader | Any,
    loss_fn: CompositeJetLoss,
    device: torch.device,
    num_classes: int = 2,
    use_amp: bool = False,
    amp_dtype: torch.dtype = torch.bfloat16,
    max_batches: int | None = None,
    class_names: tuple[str, ...] = ("QCD", "Top"),
    collect_features: bool = False,
    max_feature_samples: int | None = None,
    eval_graph_runner: BucketedCUDAGraphEvalRunner | None = None,
) -> dict[str, Any]:
    """Run inference over `loader`, restore canonical dataset index order, and return metrics/samples.

    Global context:
        Supports sequential loaders, length-sorted evaluation loaders (`LengthSortedBatchSampler`),
        and forward-only CUDA Graph replay (`BucketedCUDAGraphEvalRunner`). Always sorts collected
        logits, targets, and linear-probe features back into ascending canonical `indices` order,
        and selects up to eight low-index examples, cycling through classes. For a binary panel
        with enough examples this gives four per class. A feature permutation can change the
        input at a common index, and a ten-class panel cannot show all classes in eight slots.
    """
    was_training = model.training
    model.eval()
    all_logits: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_indices: list[np.ndarray] = []
    all_features: list[np.ndarray] = []
    all_scalar_features: list[np.ndarray] = []
    all_feat_indices: list[np.ndarray] = []
    total_loss = 0.0
    n_seen = 0
    max_canonical_samples = 8
    per_class_quota = max(1, max_canonical_samples // max(num_classes, 1))
    # Map class_id -> list of `(canonical_index, sample_dict)` keeping lowest indices per class
    samples_by_class: dict[int, list[tuple[int, dict[str, Any]]]] = {}

    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp and device.type == "cuda")
    for b_idx, batch in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        batch_idx_np = batch["indices"].detach().cpu().numpy()
        batch_lbl_np = batch["labels"].detach().cpu().numpy()
        batch_dev = _move_batch(batch, device)

        # Collect linear-probe features strictly on canonical indices `[0, max_feature_samples)`
        # so length-sorted evaluation never biases probes toward short-multiplicity jets.
        if collect_features:
            if max_feature_samples is None:
                feat_keep = np.ones(len(batch_idx_np), dtype=bool)
            else:
                feat_keep = batch_idx_np < max_feature_samples
            want_feats = bool(np.any(feat_keep))
        else:
            feat_keep = None
            want_feats = False

        with amp_ctx:
            if want_feats:
                logits, feats = forward_model_batch(model, batch_dev, return_features=True)
                f_np = feats.detach().float().cpu().numpy()
                assert feat_keep is not None
                all_features.append(f_np[feat_keep])
                all_feat_indices.append(batch_idx_np[feat_keep])
                if hasattr(model, "last_scalar_features") and model.last_scalar_features is not None:
                    s_np = model.last_scalar_features.detach().float().cpu().numpy()
                    all_scalar_features.append(s_np[feat_keep])
            else:
                g_logits = eval_graph_runner.forward(batch_dev) if eval_graph_runner is not None else None
                logits = g_logits if g_logits is not None else forward_model_batch(model, batch_dev, return_features=False)
            loss_val, _ = loss_fn.compute_tensors(logits, batch_dev["labels"])

        bs = int(batch_dev["labels"].shape[0])
        total_loss += float(loss_val.detach().item()) * bs
        n_seen += bs
        all_logits.append(logits.detach().float().cpu().numpy())
        all_targets.append(batch_lbl_np)
        all_indices.append(batch_idx_np)

        # Maintain deterministic class-balanced lowest-index canonical sample jets (e.g. 4 QCD + 4 Top)
        candidate_pos: list[int] = []
        for pos in range(bs):
            cls = int(batch_lbl_np[pos])
            idx_val = int(batch_idx_np[pos])
            bucket = samples_by_class.get(cls)
            if bucket is None or len(bucket) < per_class_quota or idx_val < bucket[-1][0]:
                candidate_pos.append(pos)
        if candidate_pos:
            pos_arr = np.asarray(candidate_pos, dtype=np.int64)
            sub_batch = {
                k: (v[pos_arr] if isinstance(v, torch.Tensor) and v.shape[0] == bs else v)
                for k, v in batch.items()
            }
            sub_logits = logits[torch.as_tensor(pos_arr, device=logits.device)]
            for s_rec in extract_sample_jet_predictions(
                sub_batch, sub_logits, class_names=class_names, max_samples=len(candidate_pos)
            ):
                cls = int(s_rec["true_label"])
                idx_val = int(s_rec["index"])
                bucket = samples_by_class.setdefault(cls, [])
                if any(existing_idx == idx_val for existing_idx, _ in bucket):
                    continue
                bucket.append((idx_val, s_rec))
                bucket.sort(key=lambda pair: pair[0])
                if len(bucket) > per_class_quota:
                    del bucket[per_class_quota:]

    if was_training:
        model.train()

    logits_np = np.concatenate(all_logits, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    indices_np = np.concatenate(all_indices, axis=0)

    # Restore exact ascending canonical dataset index order (no-op if already sequential)
    if len(indices_np) > 1 and not np.all(indices_np[:-1] <= indices_np[1:]):
        order = np.argsort(indices_np, kind="stable")
        logits_np = logits_np[order]
        targets_np = targets_np[order]
        indices_np = indices_np[order]

    # Interleave classes cleanly (e.g., QCD, Top, QCD, Top, ...) sorted by canonical index within class
    sample_jets: list[dict[str, Any]] = []
    sorted_classes = sorted(samples_by_class.keys())
    for slot in range(per_class_quota):
        for cls in sorted_classes:
            bucket = samples_by_class[cls]
            if slot < len(bucket):
                sample_jets.append(bucket[slot][1])
            if len(sample_jets) >= max_canonical_samples:
                break
        if len(sample_jets) >= max_canonical_samples:
            break
    mean_loss = total_loss / max(1, n_seen)

    if num_classes == 2:
        metrics = compute_binary_metrics(targets_np, logits_np)
        primary_score = metrics["roc_auc"]
    else:
        cnames = class_names if len(class_names) == num_classes else JETCLASS_CLASSES
        metrics = compute_multiclass_metrics(targets_np, logits_np, class_names=cnames)
        primary_score = metrics["macro_ovo_auc"]

    metrics["loss"] = float(mean_loss)
    # Missing classes can make macro AUC undefined. Refuse checkpoint selection
    # on this panel instead of silently changing the endpoint to negative loss.
    metrics["primary_val_score"] = float(primary_score)
    out: dict[str, Any] = {
        "metrics": metrics,
        "logits": logits_np,
        "targets": targets_np,
        "indices": indices_np,
        "samples": sample_jets,
    }
    if collect_features and all_features:
        cat_f = np.concatenate(all_features, axis=0)
        cat_fi = np.concatenate(all_feat_indices, axis=0)
        f_order = np.argsort(cat_fi, kind="stable")
        cat_f = cat_f[f_order]
        out["features"] = cat_f[:max_feature_samples] if max_feature_samples is not None else cat_f
        if all_scalar_features:
            cat_s = np.concatenate(all_scalar_features, axis=0)[f_order]
            out["scalar_features"] = cat_s[:max_feature_samples] if max_feature_samples is not None else cat_s
    return out


def _save_checkpoint_atomic(path: Path, payload: dict[str, Any], max_retries: int = 4) -> None:
    """Write PyTorch checkpoint via in-memory serialization + retry-safe atomic rename.

    Global context:
        Serializing to `io.BytesIO()` first prevents PyTorch's C++ zipfile writer from failing
        with `ios_base::badbit` on transient external-drive (D:\\) I/O glitches or antivirus scans,
        and writes a single contiguous flushed byte block with bounded retry + atomic `.tmp` swap.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    torch.save(payload, buf)
    raw_bytes = buf.getvalue()
    del buf

    tmp = path.with_suffix(".pt.tmp")
    last_exc: BaseException | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with tmp.open("wb") as f:
                f.write(raw_bytes)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
            return
        except OSError as exc:
            last_exc = exc
            tmp.unlink(missing_ok=True)
            if attempt < max_retries:
                time.sleep(2.0 * attempt)
    assert last_exc is not None
    raise last_exc


def _capture_rng_states() -> dict[str, Any]:
    """Capture random number states. They alone cannot restore the position in an epoch."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_states(state: dict[str, Any]) -> None:
    """Restore saved Python, NumPy, CPU Torch, and CUDA RNG states (always on CPU ByteTensors)."""
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        # `torch.load(..., map_location="cuda")` moves saved ByteTensors to GPU; move back to CPU
        torch.set_rng_state(state["torch_cpu"].detach().to(device="cpu", dtype=torch.uint8))
    if "torch_cuda" in state and torch.cuda.is_available():
        cuda_states = [s.detach().to(device="cpu", dtype=torch.uint8) for s in state["torch_cuda"]]
        torch.cuda.set_rng_state_all(cuda_states)


def _resume_iterator(loader, cursor):
    """Recreate this project's deterministic data iterator without advancing dropout RNG.

    The PyTorch loader and our two samplers draw their epoch seeds on CPU. Restore
    the CPU state *from before iterator construction*, then consume the already
    trained batches without forwarding the model. The number consumed by the
    trainer can be smaller than the number supplied to the prefetch queue.
    https://docs.pytorch.org/docs/stable/random.html#torch.random.fork_rng
    https://docs.pytorch.org/docs/stable/data.html#randomness-in-multi-process-data-loading
    """
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(cursor["epoch_cpu_rng"].cpu())
        iterator = iter(loader)
        for _ in range(cursor["consumed"]):
            next(iterator)
    return iterator


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: Optimizer,
    loss_fn: CompositeJetLoss,
    cfg: TrainConfig,
    logger: logging.Logger,
    resume: bool = True,
    on_validation: Callable[[int, nn.Module, dict], None] | None = None,
) -> dict[str, Any]:
    """Execute full resumable training loop with validation checkpointing and live telemetry.

    Returns summary dict containing `best_checkpoint`, `latest_checkpoint`, `best_val_metrics`,
    `total_steps`, `elapsed_sec`, and peak hardware stats.
    """
    device = torch.device(cfg.device if torch.cuda.is_available() or cfg.device == "cpu" else "cpu")
    if device.type == "cuda" and not cfg.use_amp:
        # Disable TF32 for the local FP32 recipe. Finite-precision errors remain.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model.to(device)
    amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bfloat16" else torch.float16

    horizon = cfg.max_steps if cfg.schedule_steps is None else cfg.schedule_steps
    if type(horizon) is not int or horizon < cfg.max_steps:
        raise ValueError("Learning-rate horizon must cover every requested update")
    scheduler = build_warmup_cosine_scheduler(
        optimizer,
        warmup_steps=cfg.warmup_steps,
        max_steps=horizon,
        min_lr_ratio=cfg.min_lr_ratio,
    )

    ckpt_dir = Path(cfg.checkpoint_dir) / cfg.run_id
    latest_path = ckpt_dir / "latest.pt"
    best_path = ckpt_dir / "best.pt"
    metrics_jsonl = Path(cfg.logs_dir) / f"{cfg.run_id}_metrics.jsonl"
    samples_json = Path(cfg.logs_dir) / f"{cfg.run_id}_samples.json"

    global_step = 0
    epoch = 0
    best_val_score = -float("inf")
    best_val_metrics: dict[str, Any] = {}

    if not len(train_loader):
        raise ValueError("The training loader must provide at least one batch")
    cursor = None
    best_step = None
    prior_elapsed_sec = 0.0
    if resume and latest_path.exists():
        logger.info("Resuming run '%s' from atomic checkpoint: %s", cfg.run_id, latest_path)
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        if ckpt["run_id"] != cfg.run_id:
            raise ValueError("Cannot resume a different run")
        if ckpt.get("recipe_sha256") and cfg.recipe_sha256 != ckpt["recipe_sha256"]:
            raise ValueError("Training recipe or inputs changed. Use a new run ID.")
        cursor = ckpt.get("epoch_cursor")
        if cursor is None:
            logger.warning("Legacy checkpoint lacks a sampler position. Starting a new permutation.")
        elif cursor["length"] != len(train_loader) or not 0 < cursor["consumed"] <= len(train_loader):
            raise ValueError("Checkpoint does not match the current training loader")
        elif cursor["consumed"] == len(train_loader):
            cursor = None
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        global_step = int(ckpt["global_step"])
        epoch = int(ckpt["epoch"])
        best_step = ckpt.get("best_step")
        # A crash can land after the atomic latest.pt rename but before best.pt.
        if best_step == global_step:
            _save_checkpoint_atomic(best_path, ckpt)
        elif not best_path.exists():
            raise FileNotFoundError("Cannot reconstruct a missing earlier best.pt from latest.pt")
        prior_elapsed_sec = float(ckpt.get("elapsed_sec", 0.0))
        best_val_score = float(ckpt.get("best_val_score", -float("inf")))
        best_val_metrics = dict(ckpt.get("best_val_metrics", {}))
        if "rng_states" in ckpt:
            _restore_rng_states(ckpt["rng_states"])
        # Truncate any post-checkpoint JSONL telemetry so resumed steps never duplicate (Review Pass 3 M4)
        if metrics_jsonl.exists():
            kept_lines: list[str] = []
            for raw_line in metrics_jsonl.read_text(encoding="utf-8").splitlines():
                if not raw_line.strip():
                    continue
                try:
                    if int(json.loads(raw_line).get("step", 0)) <= global_step:
                        kept_lines.append(raw_line)
                except ValueError:
                    continue
            metrics_jsonl.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")
        logger.info("Resumed cleanly at step=%d, epoch=%d, best_val_score=%.6f", global_step, epoch, best_val_score)
        del ckpt

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Pure CE loss for mid-training validation so length-sorted val batches never contaminate val_loss with pAUC (Review Pass 6 C3)
    val_loss_fn = CompositeJetLoss(num_classes=cfg.num_classes, pauc_weight=0.0)

    # Optional CUDA Graphs. Serial replays consume their outputs before the next bucket.
    train_graph_runner: BucketedCUDAGraphTrainRunner | None = None
    eval_graph_runner: BucketedCUDAGraphEvalRunner | None = None
    if cfg.use_cuda_graphs and device.type == "cuda":
        if model_supports_cuda_graphs(model, loss_fn):
            train_graph_runner = BucketedCUDAGraphTrainRunner(
                model=model,
                loss_fn=loss_fn,
                batch_size=cfg.batch_size,
                grad_accum_steps=cfg.grad_accum_steps,
                in_s_channels=cfg.in_s_channels,
                device=device,
                use_amp=cfg.use_amp,
                amp_dtype=amp_dtype,
                logger=logger,
            )
        if model_supports_cuda_graphs(model):
            eval_graph_runner = BucketedCUDAGraphEvalRunner(
                model=model,
                batch_size=cfg.eval_batch_size,
                in_s_channels=cfg.in_s_channels,
                device=device,
                use_amp=cfg.use_amp,
                amp_dtype=amp_dtype,
            )

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Starting run '%s' on %s | params=%d (trainable=%d) | max_steps=%d | accum=%d | amp=%s | cudagraph=%s",
        cfg.run_id,
        device,
        n_params,
        n_trainable,
        cfg.max_steps,
        cfg.grad_accum_steps,
        cfg.use_amp,
        train_graph_runner is not None,
    )

    start_time = time.time()
    model.train()
    # CRITICAL: `set_to_none=False` preserves fixed `p.grad` addresses required by CUDA Graph replay
    zero_set_none = train_graph_runner is None
    optimizer.zero_grad(set_to_none=zero_set_none)
    accum_counter = 0
    accum_loss_parts: dict[str, float] = {}
    accum_total_gpu = torch.zeros((), device=device, dtype=torch.float32)
    accum_ce_gpu = torch.zeros((), device=device, dtype=torch.float32)
    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=cfg.use_amp and device.type == "cuda")

    while global_step < cfg.max_steps:
        if cursor is not None:
            epoch_cpu_rng = cursor["epoch_cpu_rng"].cpu()
            consumed = cursor["consumed"]
            iterator = _resume_iterator(train_loader, cursor)
            cursor = None
        else:
            epoch += 1
            epoch_cpu_rng = torch.get_rng_state()
            consumed = 0
            iterator = iter(train_loader)
        for batch in iterator:
            consumed += 1
            batch_dev = _move_batch(batch, device)
            graph_out = train_graph_runner.step_microbatch(batch_dev) if train_graph_runner is not None else None
            if graph_out is not None:
                tot_t, ce_t = graph_out
                accum_total_gpu.add_(tot_t.detach())
                accum_ce_gpu.add_(ce_t.detach())
            else:
                with amp_ctx:
                    logits = forward_model_batch(model, batch_dev, return_features=False)
                    loss, parts = loss_fn(logits, batch_dev["labels"])
                    scaled_loss = loss / float(cfg.grad_accum_steps)
                scaled_loss.backward()
                for k, v in parts.items():
                    accum_loss_parts[k] = accum_loss_parts.get(k, 0.0) + v / float(cfg.grad_accum_steps)
            accum_counter += 1

            if accum_counter < cfg.grad_accum_steps:
                continue

            # Clip gradients, measure optional irrep ratio, step optimizer & scheduler
            will_log = (global_step + 1) % cfg.log_interval_steps == 0 or global_step == 0 or (global_step + 1) == cfg.max_steps
            # A finite loss does not guarantee a finite derivative (or conversely).
            # Synchronize once per accumulated loss check, before optimizer state can change.
            if not all(map(math.isfinite, accum_loss_parts.values())) or (
                train_graph_runner is not None
                and not (torch.isfinite(accum_total_gpu) & torch.isfinite(accum_ce_gpu)).item()
            ):
                raise FloatingPointError(f"nonfinite loss before update {global_step + 1}")
            # https://github.com/pytorch/pytorch/blob/main/torch/nn/utils/clip_grad.py
            gnorm_tensor = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.grad_clip_norm, error_if_nonfinite=True
            )
            irrep_stats = compute_irrep_spectral_ratio(model) if will_log else {}

            # Report the rate applied on this step, before advancing the scheduler.
            cur_lr = float(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=zero_set_none)
            global_step += 1

            # Publish scalar training telemetry only at the specified steps.
            if will_log:
                grad_norm = float(gnorm_tensor.item())
                if train_graph_runner is not None:
                    inv_acc = 1.0 / float(cfg.grad_accum_steps)
                    # A final partial batch can use eager mode in the same step.
                    for k, tensor in (("loss_ce", accum_ce_gpu), ("loss_total", accum_total_gpu)):
                        accum_loss_parts[k] = accum_loss_parts.get(k, 0.0) + float(tensor.item()) * inv_acc
                elapsed = max(time.time() - start_time, 1e-6)
                hw = get_hardware_telemetry(device)
                rec: dict[str, Any] = {
                    "step": global_step,
                    "epoch": epoch,
                    "lr": cur_lr,
                    "grad_norm": round(grad_norm, 4),
                    "elapsed_sec": round(elapsed, 2),
                    **{k: round(v, 5) for k, v in accum_loss_parts.items()},
                    **irrep_stats,
                    **hw,
                }
                append_jsonl(metrics_jsonl, rec)
                logger.info(
                    "step %d/%d (ep %d) | loss=%.4f | lr=%.2e | gnorm=%.2f | vram_peak=%.2f GiB | R=%s",
                    global_step,
                    cfg.max_steps,
                    epoch,
                    accum_loss_parts.get("loss_total", 0.0),
                    cur_lr,
                    grad_norm,
                    hw["vram_peak_gb"],
                    f"{irrep_stats['irrep_spectral_ratio']:.3g}" if "irrep_spectral_ratio" in irrep_stats else "N/A",
                )

            accum_counter = 0
            accum_loss_parts = {}
            accum_total_gpu.zero_()
            accum_ce_gpu.zero_()

            # Periodic validation + atomic checkpointing
            if global_step % cfg.val_interval_steps == 0 or global_step == cfg.max_steps:
                val_out = evaluate_loader(
                    model=model,
                    loader=val_loader,
                    loss_fn=val_loss_fn,
                    device=device,
                    num_classes=cfg.num_classes,
                    use_amp=cfg.use_amp,
                    amp_dtype=amp_dtype,
                    max_batches=cfg.max_val_batches,
                    class_names=cfg.class_names,
                    eval_graph_runner=eval_graph_runner,
                )
                vm = val_out["metrics"]
                val_score = float(vm["primary_val_score"])
                if not math.isfinite(val_score):
                    raise ValueError("Non-finite validation score. No checkpoint selected.")
                hw = get_hardware_telemetry(device)

                val_rec: dict[str, Any] = {
                    "step": global_step,
                    "epoch": epoch,
                    "val_loss": round(float(vm["loss"]), 5),
                    "val_accuracy": round(float(vm["accuracy"]), 5),
                    "val_roc_auc": round(val_score, 6),
                    "auc_definition": "binary" if cfg.num_classes == 2 else "macro OvO",
                    "val_n": len(val_out["targets"]),
                    **{f"val_{k}": round(float(vm[k]), 2) for k in ("r50", "r30") if k in vm},
                    "val_ece_raw": round(float(vm["ece_raw"]), 5),
                    **hw,
                }
                append_jsonl(metrics_jsonl, val_rec)
                atomic_write_json(samples_json, val_out["samples"])

                logger.info(
                    "[VAL] step %d | loss=%.4f | acc=%.4f | auc=%.5f | R50=%s | R30=%s | ece=%.4f",
                    global_step,
                    vm["loss"],
                    vm["accuracy"],
                    val_score,
                    val_rec.get("val_r50", "N/A"),
                    val_rec.get("val_r30", "N/A"),
                    vm["ece_raw"],
                )

                # Optional evidence capture for predeclared intermediate states.
                # Save before latest.pt so an interrupted run cannot skip a state.
                if on_validation is not None:
                    on_validation(global_step, model, val_out)
                if val_score > best_val_score:
                    best_step = global_step
                ckpt_payload = {
                    "run_id": cfg.run_id,
                    "recipe_sha256": cfg.recipe_sha256,
                    "best_step": best_step,
                    "epoch_cursor": {
                        "epoch_cpu_rng": epoch_cpu_rng,
                        "consumed": consumed,
                        "length": len(train_loader),
                    },
                    "global_step": global_step,
                    "epoch": epoch,
                    "elapsed_sec": round(prior_elapsed_sec + (time.time() - start_time), 2),
                    "hardware": hw,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "best_val_score": max(best_val_score, val_score),
                    "best_val_metrics": vm if val_score > best_val_score else best_val_metrics,
                    "rng_states": _capture_rng_states(),
                }
                _save_checkpoint_atomic(latest_path, ckpt_payload)
                if val_score > best_val_score:
                    best_val_score = val_score
                    best_val_metrics = vm
                    _save_checkpoint_atomic(best_path, ckpt_payload)
                    logger.info("Saved new best checkpoint (%s) with val score=%.6f", best_path.name, best_val_score)

            if global_step >= cfg.max_steps:
                break

    total_elapsed = prior_elapsed_sec + (time.time() - start_time)
    final_hw = get_hardware_telemetry(device)
    if train_graph_runner is not None:
        train_graph_runner.clear()
    if eval_graph_runner is not None:
        eval_graph_runner.clear()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "run_id": cfg.run_id,
        "total_steps": global_step,
        # Historical key counts passes entered, including a partial final pass.
        "epochs_completed": epoch,
        "elapsed_sec": round(total_elapsed, 2),
        "n_params": n_params,
        "n_trainable_params": n_trainable,
        "best_val_score": best_val_score,
        "best_val_metrics": best_val_metrics,
        "best_checkpoint": str(best_path),
        "latest_checkpoint": str(latest_path),
        "hardware": final_hw,
    }
