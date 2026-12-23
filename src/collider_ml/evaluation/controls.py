"""Analysis fixed in reports/reviews/validation-control-protocol.md.

Panel A selects one checkpoint. A separate set of validation jets B measures
the starting, fixed and selected states. No classifier fit uses these functions.
"""

import numpy as np
from scipy.stats import rankdata, spearmanr

from .evidence import binary_scores, bootstrap, independent_metrics, interval

CELLS = [(42, s) for s in range(1337, 1342)] + [(s, 1337) for s in range(4)]
STEPS = (0, 1000, 2000)
SIZE = 32_000
REPEATS = 2000
PERM_SEED = 20261222
RESAMPLE_SEED = 42


def identity(cell):
    """Use new identifiers that cannot replace the original shuffled-label run."""
    if not 1 <= cell <= len(CELLS):
        raise ValueError("Invalid protocol cell")
    seed, perm = CELLS[cell - 1]
    return f"validation_c1a_s{seed}_p{perm}"


def assessment_indices(keep, size=SIZE):
    """Take the first retained validation rows *after* the unfiltered A prefix."""
    if keep.dtype != bool or keep.ndim != 1 or size < 1:
        raise ValueError("Expected the frozen Boolean validation mask")
    ids = size + np.flatnonzero(keep[size:])[:size]
    if len(ids) != size:
        raise ValueError("Incomplete assessment panel")
    return ids


def validate_batches(batch, expected):
    """Compare every supplied target to the expected assignment at the training boundary."""
    indices = batch["indices"].numpy()
    targets = batch["labels"].numpy()
    # A Boolean mask indexes an array differently from a list of row IDs.
    # https://numpy.org/doc/stable/user/basics.indexing.html#boolean-array-indexing
    if (
        expected.ndim != 1 or indices.ndim != 1 or indices.dtype.kind not in "iu" or not len(indices)
        or targets.shape != indices.shape or targets.dtype.kind not in "iu"
    ):
        raise ValueError("Require one integer source index and target per training jet")
    if (
        np.any(indices < 0)
        or np.any(indices >= len(expected))
        or not np.array_equal(expected[indices], targets)
    ):
        raise ValueError("Training batch does not use the expected target order")
    return indices


def selection(y, a):
    """Choose by AUC on A only, with the same strict improvement tie rule as training."""
    if len(a) != len(STEPS):
        raise ValueError("Missing validation state")
    auc = [independent_metrics(y, x, 1.0)["roc_auc"] for x in a[1:]]
    return STEPS[1 + int(np.argmax(auc))]


def fixed_label_reference(y, z, repeats=REPEATS):
    """Mann–Whitney rank statistic on permuted B labels with fixed scores and tie credits."""
    ranks = rankdata(z, method="average")
    n = int(y.sum())
    m = len(y) - n
    if n == 0 or m == 0 or ranks.shape != y.shape or not np.isfinite(ranks).all():
        raise ValueError("Invalid conditional randomization panel")
    rng = np.random.default_rng(PERM_SEED)
    values = np.empty(repeats)
    for i in range(repeats):
        # Both classes retain the observed count. Scores and their ties are fixed.
        positive = rng.permutation(y).astype(bool)
        values[i] = (ranks[positive].sum() - n * (n + 1) / 2) / (n * m)
    return values


def rank_correlation(x, y):
    """A constant score has no defined Spearman rank correlation."""
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(spearmanr(x, y).statistic)


def point(y, z, mass, initial):
    """Compare ranking, correctness and proper losses, retaining score scale and sign."""
    m = independent_metrics(y, z, 1.0)
    return {
        **{k: m[k] for k in ("roc_auc", "accuracy", "nll", "brier")},
        "delta_nll_half": m["nll"] - float(np.log(2)),
        "log_odds_sd": float(z.std()),
        "class_one_fraction": float(np.mean(z >= 0)),
        "mass_spearman": rank_correlation(z, mass),
        "initial_spearman": rank_correlation(z, initial),
    }


def summarize(y, logits, mass, selected, repeats=REPEATS):
    """Use common stratified bootstrap rows and independent fixed-label randomizations."""
    if selected not in STEPS[1:] or len(logits) != len(STEPS) or len(mass) != len(y):
        raise ValueError("Unregistered endpoint or panel")
    values, draws = {}, {}
    for step, pair in zip(STEPS, logits, strict=True):
        z = binary_scores(pair)
        measurement = point(y, z, mass, binary_scores(logits[0]))
        boot = bootstrap(y, z, 1.0, repeats, seed=RESAMPLE_SEED)
        draws[step] = boot["roc_auc"]
        null = fixed_label_reference(y, z, repeats)
        values[str(step)] = {
            **measurement,
            "bootstrap": {
                k: interval(measurement[k], boot[k]) for k in ("roc_auc", "nll", "accuracy")
            },
            "permuted_auc": {
                "mean": float(null.mean()),
                "range95": np.quantile(null, [0.025, 0.975]).tolist(),
            },
        }
    values["selected_minus_final"] = interval(
        values[str(selected)]["roc_auc"] - values[str(STEPS[-1])]["roc_auc"],
        draws[selected] - draws[STEPS[-1]],
    )
    return values
