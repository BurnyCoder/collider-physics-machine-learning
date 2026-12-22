"""Validation-only intervention definitions and paired estimators. See reports/reviews/ablation-plan.md."""

from contextlib import contextmanager
from itertools import combinations
from math import sqrt

import numpy as np
from scipy.special import expit, log_softmax
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from .evidence import binary_scores

MODELS = ("M2v3", "M2v2", "C1a", "M4a")
DIRECTIONS = ("pair", "sv", "vs")
NEGATIVE = ("last_pair", "last_sv")
UNMODIFIED = "intact"


def subsets(group, start=1):
    """List each unordered intervention set once, with singles first."""
    return [s for size in range(start, len(group)+1) for s in combinations(group, size)]


# The keys describe what is *removed*. The numbers are multipliers on what remains.
FACTORS = {UNMODIFIED: (1, 1, 1)}
FACTORS.update({
    "+".join(s): tuple(int(k not in s) for k in DIRECTIONS) for s in subsets(DIRECTIONS)
})
FACTORS.update({
    "half_"+key: tuple(.5 if k == key else 1 for k in DIRECTIONS) for key in DIRECTIONS
})
CONDITIONS = (UNMODIFIED, *NEGATIVE, *tuple(FACTORS)[1:])


@contextmanager
def intervention(model, name):
    """Temporarily change only the requested contributions in an evaluation model.

    Each directional projection is linear with no intercept. Scaling the weights
    scales just the added term. The pair gate multiplies the extra bias in SDPA.
    In-place updates retain the addresses read by a captured CUDA graph.
    https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs
    """
    import torch

    if name not in CONDITIONS or model.training or model.use_class_attn or len(model.blocks) < 2:
        raise ValueError("Expected a predefined edit on a fixed global-token transformer")
    edits = []
    for i, block in enumerate(model.blocks):
        pair, sv, vs = block.attention.bias_gate, block.mlp.s_to_v_gate, block.mlp.v_to_s_out
        if (
            pair is None or sv is None or vs is None or sv.bias is not None or vs.bias is not None
            or not block.mlp.coupled or not block.attention.use_pair_bias or model.pair_encoder is None
        ):
            raise ValueError("All three additive paths must be present in each block")
        if name in FACTORS:
            for p, multiplier in zip((pair, sv.weight, vs.weight), FACTORS[name], strict=True):
                if multiplier != 1:
                    edits.append((p, p.detach() * multiplier))
        elif i == len(model.blocks)-1:
            if name == "last_pair":
                edits.append((pair, torch.zeros_like(pair)))
            elif name == "last_sv":
                w = sv.weight
                edits.append((w, torch.eye(*w.shape, device=w.device, dtype=w.dtype)))
    if name != UNMODIFIED and all(torch.equal(p, new) for p, new in edits):
        raise ValueError(f"No parameters changed for {name}")
    saved = [(p, p.detach().clone()) for p, _ in edits]
    try:
        with torch.no_grad():
            for p, new in edits:
                p.copy_(new)
            yield
    finally:
        with torch.no_grad():
            for p, original in saved:
                p.copy_(original)


def paired_loss(changes, labels):
    """Condition on class counts. Differences are formed per jet before aggregation."""
    if (
        changes.ndim != 1 or changes.shape != labels.shape or not len(labels)
        or not np.isfinite(changes).all() or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Expected finite paired losses on a binary sample")
    total = 0.
    for c in (0, 1):
        part = changes[labels == c]
        if len(part) < 2:
            raise ValueError("Each class needs at least two jets for the variance estimate")
        # (n_c/n)^2 Var(d_c)/n_c, summed over the independent classes.
        total += len(part) * float(np.var(part, ddof=1))
    mean, se = float(changes.mean()), sqrt(total) / len(labels)
    margin = float(norm.ppf(.975)) * se
    return {"estimate": mean, "se": se, "ci95": [mean - margin, mean + margin]}


def compare_states(logits, labels, keep):
    """Check all logits, then evaluate the predeclared rows on the frozen class labels."""
    if (
        set(logits) != set(CONDITIONS) or labels.ndim != 1 or labels.shape != keep.shape
        or keep.dtype != bool or labels.dtype.kind not in "biu" or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError("Incomplete matrix, invalid mask or non-binary target")
    raw = logits[UNMODIFIED]
    for name in CONDITIONS:
        x = logits[name]
        if x.shape != (len(labels), 2) or not np.isfinite(x).all():
            raise ValueError(f"Invalid logit rows in {name}")
        # A softmax comparison could conceal a change to both logits by the same constant.
        if name in NEGATIVE and not np.array_equal(x, raw):
            raise ValueError(f"Inspect the structural negative control {name}")
    y = labels[keep].astype(np.int64)
    intact = raw[keep]
    ref = binary_scores(intact)
    correct = (ref >= 0) == y
    states, losses = {}, {}
    for name in CONDITIONS:
        x = logits[name][keep].astype(np.float64)
        z = binary_scores(x)
        delta = np.abs(expit(z) - expit(ref))
        # logaddexp avoids overflow on highly confident errors. Verify with a two-column loss.
        losses[name] = np.logaddexp(0., (1 - 2*y) * z)
        expected = -log_softmax(x, axis=1)[np.arange(len(y)), y]
        np.testing.assert_allclose(losses[name], expected, atol=1e-12, rtol=1e-12)
        right = (z >= 0) == y
        states[name] = {
            "difference": paired_loss(losses[name] - losses[UNMODIFIED], y),
            "nll": float(losses[name].mean()),
            "roc_auc": float(roc_auc_score(y, z)),
            "accuracy": float(right.mean()),
            "same_rows": int(np.all(intact == x, axis=1).sum()),
            "changed_decisions": int((correct != right).sum()),
            "improved": int((~correct & right).sum()),
            "harmed": int((correct & ~right).sum()),
            "mean_probability_error": float(delta.mean()),
            "max_probability_error": float(delta.max()),
            "above_threshold": int((delta > 1e-4).sum()),
        }
    # Inclusion-exclusion evaluates all lower-order removals with other paths intact.
    interactions = {}
    for s in subsets(DIRECTIONS, 2):
        terms = [
            (-1)**(len(s) - len(t)) * losses["+".join(t) or UNMODIFIED]
            for t in subsets(s, 0)
        ]
        interactions["+".join(s)] = paired_loss(np.sum(terms, axis=0), y)
    # Display the first retained validation row of each class, independent of all scores.
    # These are examples only and have no role in the paired comparisons.
    examples = {}
    for c in (0, 1):
        i = int(np.flatnonzero(keep & (labels == c))[0])
        examples[str(c)] = {
            "row": i,
            "probabilities": {k: float(expit(binary_scores(logits[k][i:i+1])[0])) for k in CONDITIONS},
        }
    return {
        "n": len(y), "class_counts": np.bincount(y).tolist(),
        "states": states, "interactions": interactions, "examples": examples,
    }
