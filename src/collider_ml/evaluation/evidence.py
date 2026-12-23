"""Independent checks for archived binary scores and split membership.

No training modules or production metric code. The policy is documented in
reports/reviews/independent-protocol.md. Keys omit labels and PID on purpose.
"""

from __future__ import annotations

import hashlib
from math import cos, pi
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import rankdata

SPLITS = ("train", "val", "test")


def scheduler_rate(cfg, index):
    """Reconstruct the first group rate at a zero-based LambdaLR index.

    Index zero applies before the first update. The historical logger recorded
    the rate after scheduler.step(), including the unused final floor.
    https://docs.pytorch.org/docs/2.11/generated/torch.optim.lr_scheduler.LambdaLR.html
    """
    t = cfg["training"]
    warm, floor = t["warmup_steps"], t.get("min_lr_ratio", .01)
    horizon = t.get("schedule_steps", t["max_steps"])
    if not 0 <= warm < horizon or not 0 <= index <= horizon:
        raise ValueError("Invalid warm-up, horizon or schedule index")
    phase = (index - warm) / (horizon - warm)
    scale = (index+1)/warm if index < warm else floor + (1.-floor)*(1.+cos(pi*phase))/2
    return cfg["optimizer"]["lr"] * scale


def optimizer_rate(cfg, step):
    """Return the applied rate, even for an early prefix of the longer schedule."""
    if not 1 <= step <= cfg["training"]["max_steps"]:
        raise ValueError("Invalid optimizer update")
    return scheduler_rate(cfg, step-1)


def check_indices(rows: np.ndarray, size: int) -> None:
    """Require one restored prediction per original row for a full evaluation."""
    if not np.array_equal(rows, np.arange(size)):
        raise ValueError("Missing, reordered or duplicated prediction rows")


def digest(path: Path, algorithm: str = "sha256") -> str:
    """Stream a file without loading entire raw datasets."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, algorithm).hexdigest()


def fingerprints(p4: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hash unordered float32 tuples and unordered 0.0001 GeV integer bins separately."""
    if not np.isfinite(p4).all() or offsets[0] != 0 or offsets[-1] != len(p4):
        raise ValueError("Invalid CSR data")
    exact, rounded = np.empty((2, len(offsets) - 1), dtype="V16")
    raw = np.asarray(p4, dtype="<f4") + np.float32(0)  # canonicalize negative zero
    quantized = np.rint(raw.astype(np.float64) * 10_000).astype("<i4")
    for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
        for data, dst in ((raw, exact), (quantized, rounded)):
            jet = data[start:end]
            ordered = jet[np.lexsort(jet.T[::-1])]
            dst[i] = hashlib.sha256(ordered.tobytes()).digest()[:16]
    return exact, rounded


def exclusion_masks(
    keys: list[np.ndarray], splits: tuple[str, ...] = SPLITS
) -> tuple[list[np.ndarray], dict[str, int]]:
    """Retain the first copy in train, then val, then test. Count right-side matches."""
    counts = {}
    keep = []
    for i, (split, rows) in enumerate(zip(splits, keys, strict=True)):
        mask = np.zeros(len(rows), dtype=bool)
        mask[np.unique(rows, return_index=True)[1]] = True
        counts[f"{split}_repeats"] = int((~mask).sum())
        for earlier in range(i):
            match = np.isin(rows, keys[earlier])
            counts[f"{splits[earlier]}_{split}"] = int(match.sum())
            mask &= ~match
        counts[f"{split}_retained"] = int(mask.sum())
        keep.append(mask)
    return keep, counts


def binary_scores(logits: np.ndarray) -> np.ndarray:
    """Subtract in double precision for the archived two-column classifiers."""
    a = np.asarray(logits, dtype=np.float64)
    if a.ndim == 2 and a.shape[1] == 2:
        return a[:, 1] - a[:, 0]
    if a.ndim != 1:
        raise ValueError("Expected one score or two logits per event")
    return a


def fitted_temperature(y, z):
    """Independently optimize inverse temperature on validation. Bound T to the local range.

    https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize_scalar.html
    """
    signed = np.where(y, -z, z)
    opt = minimize_scalar(
        lambda t: np.logaddexp(0, signed * t).mean(),
        method="bounded",
        bounds=(0.001, 1000),
        options={"xatol": 1e-10},
    )
    if not opt.success:
        raise RuntimeError(opt.message)
    return float(1 / opt.x)


def independent_metrics(y: np.ndarray, z: np.ndarray, temperature: float) -> dict[str, float]:
    """Use Mann-Whitney ranks and signal order statistics, independent of sklearn ROC.

    Ties are traversed fractionally to attain the specified efficiency. The historical
    half-count floor is retained here solely for reproducibility.
    """
    z = binary_scores(z)
    if (
        y.shape != z.shape
        or not np.isfinite(z).all()
        or set(np.unique(y)) != {0, 1}
        or not np.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError("Malformed labels, scores or temperature")
    signal = y == 1
    pos = np.sort(z[signal])[::-1]
    neg = z[~signal]
    n, m = len(pos), len(neg)
    correct = (z >= 0) == signal

    def rejection(eff: float) -> float:
        threshold = pos[int(np.ceil(eff * n)) - 1]
        fraction = (eff * n - (pos > threshold).sum()) / (pos == threshold).sum()
        fp = (neg > threshold).sum() + fraction * (neg == threshold).sum()
        return float(m / max(fp, 0.5))

    def ece(t: float) -> float:
        confidence = expit(np.abs(z) / t)
        bins = np.searchsorted(np.linspace(0, 1, 16)[1:-1], confidence, side="right")
        return float(np.abs(np.bincount(bins, weights=correct - confidence)).sum() / len(y))

    loss_arg = np.where(signal, -z, z)
    return {
        "accuracy": float(correct.mean()),
        "roc_auc": float((rankdata(z)[signal].sum() - n * (n + 1) / 2) / (n * m)),
        "r50": rejection(0.5),
        "r30": rejection(0.3),
        "nll": float(np.logaddexp(0, loss_arg).mean()),
        "brier": float(np.square(expit(z) - y).mean()),
        "ece_raw": ece(1),
        "val_temperature": float(temperature),
        "nll_temp_scaled": float(np.logaddexp(0, loss_arg / temperature).mean()),
        "ece_temp_scaled": ece(temperature),
    }


def bootstrap(y, z, temperature, repeats, seed=42, *, calibration=False):
    """Stratified resampling using score groups and half credit for tied pairs.

    Each call starts the same random stream. Identical event order and labels
    therefore give paired replicates. No validation temperature is re-fitted.
    """
    z = binary_scores(z)
    positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n, m = len(positive), len(negative)
    _, group = np.unique(-z, return_inverse=True)
    size = int(group.max()) + 1
    signed = np.where(y, -z, z)
    fields = {
        "accuracy": ((z >= 0) == y).astype(float),
        "nll": np.logaddexp(0, signed),
        "nll_temp_scaled": np.logaddexp(0, signed / temperature),
    }
    # Optional calibration summaries reuse exactly the same rows. Only the
    # multiplicities vary across draws. Bin boundaries follow independent_metrics.
    # Guo et al. section 3: https://proceedings.mlr.press/v70/guo17a.html
    gaps = {}
    if calibration:
        fields["brier"] = np.square(expit(z)-y)
        for key, t in (("ece_raw", 1.), ("ece_temp_scaled", temperature)):
            confidence = expit(np.abs(z)/t)
            bins = np.searchsorted(np.linspace(0, 1, 16)[1:-1], confidence, side="right")
            gaps[key] = bins, fields["accuracy"]-confidence
    out = {k: np.empty(repeats) for k in (*fields, *gaps, "roc_auc", "r30", "r50")}
    rng = np.random.default_rng(seed)
    for b in range(repeats):
        ids = np.concatenate((rng.choice(positive, n), rng.choice(negative, m)))
        weights = np.bincount(ids, minlength=n + m)
        for k, values in fields.items():
            out[k][b] = (weights * values).sum() / (n + m)
        for k, (bins, residual) in gaps.items():
            out[k][b] = np.abs(np.bincount(bins, weights * residual)).sum() / (n + m)
        signal = np.bincount(group[ids[:n]], minlength=size)
        background = np.bincount(group[ids[n:]], minlength=size)
        tp = signal.cumsum()
        fp = background.cumsum()
        out["roc_auc"][b] = 1 - (signal * (fp - 0.5 * background)).sum() / (n * m)
        for k, level in (("r30", 0.3), ("r50", 0.5)):
            i = np.searchsorted(tp, n * level)
            # Linearly interpolate within a tied score group, never across a plateau.
            fp_eff = fp[i] - background[i] * ((tp[i] - n * level) / signal[i])
            out[k][b] = m / max(0.5, fp_eff)
    return out


def interval(estimate, values):
    """Keep the original statistic separate from the bootstrap mean."""
    lo, hi = np.quantile(values, [0.025, 0.975])
    return {
        "estimate": float(estimate),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }
