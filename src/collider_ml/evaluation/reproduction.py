"""Label-blind comparisons of fixed model outputs and numerical boost checks.

Use the protocol in reports/reviews/validation-control-protocol.md. No loss,
temperature, class cut or learned model is optimized by the replay.
"""

import hashlib
import logging

import numpy as np
import torch
from scipy.special import expit

from collider_ml.data.lorentz import apply_lorentz_transform, random_lorentz_transform
from collider_ml.evaluation.evidence import binary_scores, check_indices
from collider_ml.training.trainer import forward_model_batch

GAMMAS = (1.0, 1.5, 2.0, 3.0, 5.0)


def summary(x):
    """Summarize absolute numerical errors including tails."""
    return {"mean": float(x.mean()), "p99": float(np.percentile(x, 99)), "max": float(x.max())}


def compare(reference, observed):
    """Keep distinct common-mode shifts, probability differences and changed decisions."""
    if (
        reference.shape != observed.shape
        or reference.ndim != 2
        or reference.shape[1] != 2
        or not len(observed)
        or not np.isfinite(reference).all()
        or not np.isfinite(observed).all()
    ):
        raise ValueError("Expected matched, finite two-output predictions")
    z, z_new = map(binary_scores, (reference, observed))
    change = (z >= 0) != (z_new >= 0)
    error = np.abs(expit(z) - expit(z_new))
    return {
        "n": len(z),
        "same_rows": int(np.all(reference == observed, axis=1).sum()),
        "replay_sha256": hashlib.sha256(np.ascontiguousarray(observed)).hexdigest(),
        "logits": summary(np.abs(reference.astype(float) - observed.astype(float))),
        "log_odds": summary(np.abs(z - z_new)),
        "probability": summary(error),
        "changed_decisions": int(change.sum()),
        "inspect_rows": np.flatnonzero(change | (error > 1e-4)).tolist(),
    }


def restore(reference, rows, logits, stats):
    """Reconstruct the archived replay from its changed rows and check all summaries."""
    if (
        rows.ndim != 1
        or rows.dtype.kind not in "iu"
        or len(rows) != len(reference) - stats["same_rows"]
        or not np.array_equal(rows, np.unique(rows))
        or np.any((rows < 0) | (rows >= len(reference)))
        or logits.shape != (len(rows), 2)
    ):
        raise ValueError("Invalid replacement rows")
    reconstructed = reference.astype(logits.dtype, copy=True)
    reconstructed[rows] = logits
    expected = compare(reference, reconstructed)
    for k, v in expected.items():
        if isinstance(v, dict):
            for name, value in v.items():
                if not np.isclose(value, stats[k][name], atol=1e-14, rtol=1e-10):
                    raise ValueError(f"Inconsistent replay summary {k}/{name}")
        elif v != stats[k]:
            raise ValueError(f"Inconsistent replay result for {k}")
    return reconstructed


def drift(stack):
    """Aggregate a fixed series of boosts without treating repeated jets as independent."""
    if stack.shape[0] != len(GAMMAS) or not np.isfinite(stack).all():
        raise ValueError("Incomplete or non-finite sweep")
    ref = stack[0]
    by_gamma = {}
    changed = np.zeros(len(ref), dtype=bool)
    for gamma, value in zip(GAMMAS, stack, strict=True):
        rel = np.abs(value - ref) / (np.abs(ref) + 1e-8)
        out = compare(ref, value)
        flips = (binary_scores(value) >= 0) != (binary_scores(ref) >= 0)
        changed |= flips
        by_gamma[f"gamma_{gamma:.1f}"] = {
            "decision_flips": int(flips.sum()),
            "flip_rows": np.flatnonzero(flips).tolist(),
            "rel_logit_err_mean": float(rel.mean()),
            "rel_logit_err_max": float(rel.max()),
            "abs_logit_err_max": out["logits"]["max"],
            "abs_log_odds_err_mean": out["log_odds"]["mean"],
            "abs_log_odds_err_max": out["log_odds"]["max"],
            "abs_log_odds_err_p99": out["log_odds"]["p99"],
            "abs_prob_err_mean": out["probability"]["mean"],
            "abs_prob_err_max": out["probability"]["max"],
        }
    return {"n": len(ref), "any_flips": int(changed.sum()), "gammas": by_gamma}


@torch.no_grad()
def ordered_outputs(model, loader, n, device, graph=None, probe_limit=0):
    """Recreate evaluation batching but deny the classifier both targets and row numbers."""
    from collections import defaultdict

    rows = []
    collected = defaultdict(list)
    for batch in loader:
        ids = batch["indices"].numpy()
        selected = ids < probe_limit
        inputs = {
            k: v.to(device, non_blocking=True)
            for k, v in batch.items()
            if k not in ("indices", "labels")
        }
        if selected.any():
            logits, feats = forward_model_batch(model, inputs, return_features=True)
            collected["probe_ids"].append(ids[selected])
            collected["probes"].append(feats.float().cpu().numpy()[selected])
            scalars = getattr(model, "last_scalar_features", None)
            if scalars is not None:
                collected["scalar_probes"].append(scalars.float().cpu().numpy()[selected])
        else:
            logits = graph.forward(inputs) if graph is not None else None
            if logits is None:
                logits = forward_model_batch(model, inputs)
        collected["logits"].append(logits.float().cpu().numpy())
        rows.append(ids)
        if len(rows) % 1000 == 0:
            logging.info("Replayed %s of %s rows", sum(map(len, rows)), n)
    row_ids = np.concatenate(rows)
    order = np.argsort(row_ids, kind="stable")
    check_indices(row_ids[order], n)
    result = {"logits": np.concatenate(collected.pop("logits"))[order]}
    if probe_limit:
        probe_ids = np.concatenate(collected.pop("probe_ids"))
        order = np.argsort(probe_ids)
        check_indices(probe_ids[order], min(probe_limit, n))
        for kind, tensors in collected.items():
            result[kind] = np.concatenate(tensors)[order]
    return result


def replay_panel(model, ds, reference, bs, collate, device):
    """Keep row order explicit and compare the logit, probability, AUC and decision scales."""
    from sklearn.metrics import roc_auc_score
    from torch.utils.data import DataLoader

    from collider_ml.data.datasets import LengthSortedBatchSampler
    from collider_ml.training.cuda_graphs import BucketedCUDAGraphEvalRunner

    loader = DataLoader(
        ds, batch_sampler=LengthSortedBatchSampler(ds.jet_lengths(), bs),
        pin_memory=device.type == "cuda", collate_fn=collate,
    )
    model.eval()
    graph = None
    if device.type == "cuda":
        graph = BucketedCUDAGraphEvalRunner(model, bs, 4, device)
    try:
        observed = ordered_outputs(model, loader, len(ds), device, graph)["logits"]
    finally:
        if graph is not None:
            graph.clear()
    check = compare(reference, observed)
    for key, raw in (("saved_auc", reference), ("replayed_auc", observed)):
        check[key] = float(roc_auc_score(ds.labels, binary_scores(raw)))
    # Retain exact changed logits so a public reconstruction can verify every
    # summary, including small changes below the investigation thresholds.
    rows = np.flatnonzero((reference != observed).any(axis=1))
    return check, rows, observed[rows]


@torch.no_grad()
def replay_boosts(model, batches, device, dtype, joint):
    """Match the original pure boosts and retain both logits at their evaluation precision.

    The metric check tests the transform itself. Timelike totals are a separate
    requirement for defining the jet rest frame. See docs/architecture.md.
    """
    model.to(dtype=dtype, device=device).eval()
    metric = torch.diag(torch.tensor([1, -1, -1, -1], dtype=torch.float64))
    by_gamma = []
    max_metric_error = 0.0
    invalid_counts = []
    for gamma in GAMMAS:
        gen = torch.Generator(device="cpu").manual_seed(int(1000 + round(gamma * 100)))
        outputs = []
        invalid = 0
        for batch in batches:
            v = batch["fourmomenta"].to(dtype)
            if gamma > 1:
                lam = random_lorentz_transform(
                    (len(v),),
                    gamma=gamma,
                    include_rotation=False,
                    generator=gen,
                    dtype=torch.float64,
                )
                delta = (lam.mT @ metric @ lam - metric).abs().max()
                max_metric_error = max(max_metric_error, float(delta))
                boosted = apply_lorentz_transform(v, lam)
                v = boosted if joint else torch.where(batch["is_spurion"][..., None], v, boosted)
            real = batch["mask"] & ~batch["is_spurion"]
            total = (v.double() * real[..., None]).sum(dim=1)
            m2 = total[:, 0].square() - total[:, 1:].square().sum(dim=-1)
            invalid += int(((total[:, 0] <= 1e-5) | (m2 <= 1e-10)).sum())
            scores = model(
                fourmomenta=v.to(device),
                scalars=batch["scalars"].to(device, dtype),
                mask=batch["mask"].to(device),
                is_spurion=batch["is_spurion"].to(device),
            )
            if scores.dtype != dtype:
                raise ValueError("Unexpected precision for the output logits")
            outputs.append(scores.cpu().numpy())
        invalid_counts.append(invalid)
        by_gamma.append(np.concatenate(outputs))
    stack = np.stack(by_gamma)
    return stack, {
        **drift(stack),
        "max_metric_error": max_metric_error,
        "invalid_rest_frames": invalid_counts,
    }
