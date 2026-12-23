"""Reconstruct legacy iterator boundaries without treating generator states as row logs."""

import hashlib
import logging

import numpy as np
import torch


def passes(n, macro, last, restarts):
    """Emit inclusive first and last steps with the epoch the legacy trainer recorded.

    The first partial epoch after a restart retains the prior epoch label.
    https://github.com/BurnyCoder/collider-physics-machine-learning/blob/97d7d6f/src/collider_ml/training/trainer.py#L532-L537
    """
    if not 0 < macro <= n or last < 1:
        raise ValueError("Invalid training dimensions")
    start, epoch = 1, 1
    result = []
    for stop in [*restarts, last]:
        if not start <= stop <= last:
            raise ValueError("Expected strictly ordered restarts before the final update")
        while start <= stop:
            end = min(start + n // macro - 1, stop)
            result.append((start, end, epoch))
            start = end + 1
            if end < stop:
                epoch += 1
    return result


def history(n, macro, logs, labels):
    """Check all event epochs and return the training observations shifted by a restart."""
    last = logs["training"][-1][0]
    plan = passes(n, macro, last, logs["resumed_at"])
    changed = []
    for stream in ("training", "validation"):
        for obs, actual in zip(logs[stream], labels[stream], strict=True):
            step = obs[0] if stream == "training" else obs["step"]
            if not any(a <= step <= b and epoch == actual for a, b, epoch in plan):
                raise ValueError(f"Unexplained {stream} epoch at step {step}")
            if stream == "training" and actual != 1 + (step-1)//(n//macro):
                changed.append(step)
    return changed


def simulate(n, macro, last, restarts, validations, initial, shift=False):
    """Count row visits. Stable sorting within one optimizer batch preserves membership.

    One CPU int64 per loader iterator, including validation with zero workers.
    https://github.com/pytorch/pytorch/blob/v2.11.0/torch/utils/data/dataloader.py#L651-L660
    """
    rng = torch.Generator(device="cpu").set_state(initial)
    sizes, visits = [], np.zeros(n, dtype=np.int32)
    for start, end, _ in passes(n, macro, last, restarts):
        torch.empty((), dtype=torch.int64).random_(generator=rng)
        draw = torch.randperm(n, generator=rng).numpy()
        size = (end - start + 1) * macro
        sizes.append(size)
        # Negative control. A one-place rotation preserves all draws, but changes the
        # prefix used in a truncated pass and can change which rows repeat.
        kept = np.roll(draw, 1)[:size] if shift else draw[:size]
        visits[kept] += 1  # Every permutation contains distinct indices.
        for step in validations:
            if start <= step <= end:
                torch.empty((), dtype=torch.int64).random_(generator=rng)
    return sizes, visits, rng.get_state()


def state_digest(state):
    """Compare every byte, including the generator position, with the checkpoint."""
    return hashlib.sha256(state.cpu().numpy().tobytes()).hexdigest()


def initial_state(result):
    """Repeat the CPU constructor only. No inputs, forward pass or optimizer are used."""
    from collider_ml.pipeline import build_model_phase

    cfg = result["config"]
    if cfg["dataset"] != "top" or cfg["data"]["auxiliary_scalars"] != "none":
        raise ValueError("The fixed input dimensions apply only to the Top comparison")
    bundle = {"num_classes": 2, "in_s_channels": 4, "det_in_dim": 7}
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(cfg["seed"])
        model = build_model_phase(cfg, bundle, {}, logging.getLogger(__name__))
        if sum(p.numel() for p in model.parameters()) != result["n_params"]:
            raise ValueError("The number of initialized parameters changed")
        return torch.get_rng_state()


def reconstruction(result, logs, source, n):
    """Follow the frozen recipe and report discrepancies without searching for draws."""
    cfg = result["config"]
    train = cfg["training"]
    if (cfg["loss"]["pauc_weight"] or not cfg["data"].get("within_macrobatch_sort", True)
            or cfg["data"]["num_workers"] or train["grad_accum_steps"] <= 1):
        raise ValueError("Not a legacy Top macro-batch sampler")
    macro = train["batch_size"] * train["grad_accum_steps"]
    last = logs["best_step"]
    if (last != result["best_step"] or source["telemetry_sha256"] != logs["telemetry_sha256"]
            or source["best_checkpoint_sha256"] != logs["best_checkpoint_sha256"]):
        raise ValueError("Unmatched telemetry, checkpoint or endpoint")
    changed = history(n, macro, logs, source["epochs"])
    restarts = [s for s in logs["resumed_at"] if s < last]
    checks = [r["step"] for r in logs["validation"] if r["step"] <= last]
    if checks != list(range(train["val_interval_steps"], last+1, train["val_interval_steps"])):
        raise ValueError("Irregular validation sequence")
    init = initial_state(result)
    args = (n, macro, last, restarts, checks, init)
    sizes, visits, final = simulate(*args)
    _, shifted, control = simulate(*args, shift=True)
    _, _, continuous = simulate(n, macro, last, [], checks, init)
    if not torch.equal(control, final) or int(visits.sum()) != last*macro:
        raise ValueError("Random-state control or exposure arithmetic failed")
    full = n // macro * macro
    partial = [s for s in sizes if s != full]
    agree = state_digest(final) == source["end_state_sha256"]
    return {
        "batch": macro, "steps_per_pass": n//macro, "dropped": n-full, "rows": n,
        "epoch_disagreements_if_continuous": changed,
        "complete": sizes.count(full), "partial": partial,
        "expected_intersection": partial[0] * partial[1] / n if len(partial) == 2 else None,
        "start_sha256": state_digest(init), "reconstructed_sha256": state_digest(final),
        "agrees": agree, "continuous_agrees": state_digest(continuous) == source["end_state_sha256"],
        "rotation_changed_visits": int(np.count_nonzero(shifted != visits)),
        "visits": np.bincount(visits).tolist() if agree else None,
    }
