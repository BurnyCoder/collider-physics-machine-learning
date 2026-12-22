"""Repeated shuffled validation responses on fixed representations and fixed test targets.

See reports/reviews/readout-permutations-plan.md for the conditional interpretation.
"""

import hashlib

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from .probe_check import BASIC, SEED, TARGETS, design_matrices

PERMUTATIONS = 2000
SECOND_SEED = 20261223


def distribution(scores, first):
    """Report all draws with a fixed denominator. These counts are not significance tests."""
    if (
        scores.ndim != 1 or not scores.size or not np.isfinite(scores).all()
        or not np.isfinite(first) or first > 1 or scores.max() > 1
    ):
        raise ValueError("Invalid permutation scores")
    q025, median, q975 = np.quantile(scores, [.025, .5, .975])
    return {
        "q025": float(q025), "q50": float(median), "q975": float(q975), "max": float(scores.max()),
        "positive": int((scores > 0).sum()), "at_least_first": int((scores >= first).sum()),
    }


def randomized(x, z, y, actual, archived, repeats, first_seed, new_seed, batch=32):
    """Solve centered ridge equations for many responses at once, checking scalar SVD refits.

    x and z are kept validation and test representations. y and actual contain
    target columns of the same length within each split. No test outcome enters
    the solve. https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html
    """
    if (
        repeats < 2 or batch <= 0 or first_seed == new_seed or y.ndim != 2 or actual.ndim != 2
        or y.shape[1] != actual.shape[1] or len(x) != len(y) or len(z) != len(actual)
        or archived.shape != actual.shape or not np.isfinite(y).all() or not np.isfinite(actual).all()
    ):
        raise ValueError("Incomplete paired targets or identical randomization streams")
    test_mean = actual.mean(0)
    centered = actual - test_mean
    denominator = np.square(centered).sum(0)
    if np.any(denominator <= 0):
        raise ValueError("Cannot score a constant test target")
    # StandardScaler uses only the supplied retained validation features. A second
    # centering matches the unpenalized intercept to floating-point resolution.
    scaler = StandardScaler().fit(x)
    a, b = scaler.transform(x), scaler.transform(z)
    shift = a.mean(0)
    design = a - shift
    mapping = np.linalg.solve(design.T @ design + np.eye(a.shape[1]), design.T)
    mean = y.mean(0)

    def predict(indices):
        # Flatten the independent draw and response columns into right-hand sides.
        responses = (y[indices] - mean).reshape(len(y), -1)
        predictions = (b - shift) @ (mapping @ responses)
        return predictions.reshape(len(z), indices.shape[1], y.shape[1]) + mean

    first = np.random.default_rng(first_seed).permutation(len(y))
    first_error = float(np.max(np.abs(predict(first[:, None])[:, 0] - archived)))
    if first_error > 1e-8:
        raise ValueError("Original single-permutation predictions differ")
    rng = np.random.default_rng(new_seed)
    h = hashlib.sha256()
    scores = np.empty((repeats, y.shape[1]))
    score_error, algebra_error = 0., 0.
    for start in range(0, repeats, batch):
        block = scores[start:start+batch]
        # Share the row order within each draw and reset the stream for every
        # model. Hash the resulting complete sequence, independent of batch size.
        orders = np.stack([rng.permutation(len(y)) for _ in block])
        h.update(orders.astype("<i8", copy=False).tobytes())
        predicted = predict(orders.T)
        block[:] = 1 - np.square(actual[:, None] - predicted).sum(0) / denominator
        residual = predicted - test_mean
        alternative = ((2*centered[:, None] - residual)*residual).sum(0) / denominator
        algebra_error = max(algebra_error, float(np.max(np.abs(block-alternative))))
        # Check both endpoints of the randomization stream with sklearn's SVD solver.
        for index in (0, repeats-1):
            offset = index - start
            if 0 <= offset < len(block):
                for i in range(y.shape[1]):
                    model = Ridge(alpha=1, solver="svd").fit(a, y[orders[offset], i])
                    ref = r2_score(actual[:, i], model.predict(b), force_finite=False)
                    score_error = max(score_error, abs(float(ref - block[offset, i])))
    if max(algebra_error, score_error) > 1e-8 or not np.isfinite(scores).all():
        raise ValueError("Inconsistent independent calculation of the test scores")
    return scores, {
        "orders_sha256": h.hexdigest(), "first_error": first_error,
        "score_error": score_error, "algebra_error": algebra_error,
        "n_val": len(y), "n_test": len(actual),
    }


def repeat(task, matrices, masks, obs, archived):
    """Evaluate every local and reference target for one classifier."""
    val, test = design_matrices(matrices)
    draws, checks = {}, {}
    for kind, targets in (("basic", BASIC), ("structure", TARGETS[len(BASIC):])):
        train_y, test_y = [
            np.column_stack([obs[f"{task}-{split}-{k}"] for k in targets])
            for split in ("val", "test")
        ]
        use = masks["val_keep"][:len(train_y)]
        held = masks["test_keep"][:len(test_y)]
        earlier = np.column_stack([archived[k+"-permuted"] for k in targets])
        score, checks[kind] = randomized(
            val[:len(use)][use], test[:len(held)][held], train_y[use], test_y[held], earlier,
            PERMUTATIONS, SEED, SECOND_SEED,
        )
        draws.update(zip(targets, score.T, strict=True))
    return draws, checks
