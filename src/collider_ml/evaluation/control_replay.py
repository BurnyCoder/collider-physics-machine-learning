"""Independent loss and gradient checks, without an optimizer or a test split.

See reports/reviews/control-replay-plan.md. The graph runner is intentionally
excluded from the first-step calculation. It supplies only the bucket sizes.
"""

import math

import numpy as np
import torch
from torch.nn import functional as F

from collider_ml.training.cuda_graphs import DEFAULT_TRAIN_BUCKETS


def prepare_batch(batch, device):
    """Match the historical length bucket using explicit zero padding and a feature allowlist."""
    length = batch["fourmomenta"].shape[1]
    width = next((b for b in DEFAULT_TRAIN_BUCKETS if b >= length), length)
    features = {}
    for key in ("fourmomenta", "scalars", "mask", "is_spurion"):
        values = batch[key]
        # torch.nn.functional.pad specifies axes starting at the last dimension.
        # https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.pad.html
        pad = (0, 0) * (values.ndim - 2) + (0, width - length)
        features[key] = F.pad(values, pad).to(device)
    return features


def eager_step(model, batches):
    """Differentiate the same logits twice, accumulating per-parameter gradients explicitly."""
    params = [p for p in model.parameters() if p.requires_grad]
    tags = ("assigned", "original")
    grads = {k: [torch.zeros_like(p) for p in params] for k in tags}
    loss_sum = dict.fromkeys(tags, 0.0)
    errors = dict.fromkeys(tags, 0.0)
    total = sum(len(y) for _, y, _ in batches)
    if not total:
        raise ValueError("Empty optimizer batch")
    for x, assigned, original in batches:
        logits = model(**x)
        if logits.shape != (len(assigned), 2) or original.shape != assigned.shape:
            raise ValueError("Misaligned binary microbatch")
        z = logits.detach().double().cpu().numpy()
        for key, y in zip(tags, (assigned, original), strict=True):
            labels = y.detach().long().cpu().numpy()
            # Stable, independent float64 identity for the same binary cross-entropy.
            direct = np.logaddexp(0.0, (1 - 2 * labels) * (z[:, 1] - z[:, 0])).mean()
            loss = F.cross_entropy(logits, y.to(logits.device))
            errors[key] = max(errors[key], abs(direct - loss.item()))
            part = loss * (len(y) / total)
            loss_sum[key] += part.item()
            # https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad.html
            grad = torch.autograd.grad(
                part, params, retain_graph=key == "assigned", allow_unused=True
            )
            for dest, g in zip(grads[key], grad, strict=True):
                if g is not None:
                    dest.add_(g)
    out = {}
    for key in tags:
        # L2 norm over all trainable gradients before the optimizer's clipping operation.
        # Accumulate squared coordinates in float64, independently of clip_grad_norm_.
        norm = sum(g.double().square().sum() for g in grads[key]).sqrt().item()
        out[key] = {"loss_ce": loss_sum[key], "grad_norm": norm, "identity_error": float(errors[key])}
    return out


def compare_step(event, values):
    """Preserve both hypotheses even when neither or both are consistent with the training log."""
    checks = {}
    for key in ("assigned", "original"):
        value = values[key]
        if not all(math.isfinite(x) for x in (event["loss_ce"], event["grad_norm"], *value.values())):
            raise ValueError("Nonfinite first-step record")
        dloss = abs(value["loss_ce"] - event["loss_ce"])
        dnorm = abs(value["grad_norm"] - event["grad_norm"])
        checks[key] = {
            **value,
            "loss_error": dloss,
            "norm_error": dnorm,
            "matches": dloss <= 1e-5 and dnorm <= 1e-4 + 1e-5 * value["grad_norm"],
        }
    status = "inspect"
    if checks["assigned"]["matches"]:
        status = "ambiguous" if checks["original"]["matches"] else "assigned only"
    return {"status": status, **checks}
