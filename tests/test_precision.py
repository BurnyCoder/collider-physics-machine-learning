"""Reproduce the rejection arithmetic independently of its efficient sampling path."""

import itertools

import numpy as np
import pytest
from scipy.stats import binom

from collider_ml.evaluation.evidence import independent_metrics
from collider_ml.evaluation.precision import TailScores, endpoint_mc, required_shift, sample_block


@pytest.mark.parametrize("balanced", [True, False])
def test_exhaustive_small_draws_with_ties_and_perfect_separation(balanced):
    # All indexed samples with replacement, including a resample omitting every
    # member of an entire score group. Try a constant predictor as well.
    n, m = 3, 3 if balanced else 2
    labels = np.repeat([1, 0], [n, m])
    scores = np.array([4.0, 3.0, 3.0, 3.0, 5.0, 1.0])[:n + m]
    for z in (scores, scores * 0, labels * 1.0):
        fast = TailScores(z[labels == 1], z[labels == 0])
        for pos, neg in itertools.product(
            itertools.product(range(n), repeat=n), itertools.product(range(m), repeat=m)
        ):
            idx = np.r_[np.array(pos), np.array(neg) + n]
            ref = independent_metrics(labels, z[idx], 1)
            got = fast.rejections(np.bincount(pos, minlength=n), np.bincount(neg, minlength=m))
            np.testing.assert_allclose(got, [ref["r50"], ref["r30"]], atol=1e-12, rtol=0)


def test_paired_block_matches_direct_recalculations():
    rng = np.random.default_rng(2026)
    y = np.arange(49) % 2
    z = rng.integers(0, 6, size=(3, len(y)))
    fast = [TailScores(s[y == 1], s[y == 0]) for s in z]
    res = sample_block(fast, 23, 90)
    rng0 = np.random.default_rng(90)
    p, b = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for row in res:
        ids = np.r_[rng0.choice(p, len(p)), rng0.choice(b, len(b))]
        ref = [independent_metrics(y[ids], s[ids], 1) for s in z]
        values = np.array([[r["r50"], r["r30"]] for r in ref])
        np.testing.assert_allclose(row, values[0] - values[1:], rtol=0, atol=1e-12)


def test_quantile_band_counts_are_one_based():
    # Ranks start at 1. Check both binomial tails and the coverage inequality.
    draws = np.arange(1, 2001)
    for p in (0.025, 0.975):
        low, high = endpoint_mc(draws, p)
        assert low == binom.ppf(0.025, len(draws), p)
        assert high == binom.ppf(0.975, len(draws), p) + 1
        assert binom.cdf(high - 1, len(draws), p) - binom.cdf(low - 1, len(draws), p) >= 0.95
        assert endpoint_mc(draws * 0, p) == [0, 0]


def test_power_increases_with_sample_size_and_level():
    assert required_shift(3, 0.05 / 6) > required_shift(3, 0.05) > required_shift(5, 0.05)


def test_public_draws_match_sklearn_on_real_resamples():
    """Check each endpoint block on both populations with a direct ROC implementation."""
    from sklearn.metrics import roc_curve

    from collider_ml.publication.data import COHORT, RESULTS, read

    r = read("_precision")
    folder = RESULTS / "frozen"
    with np.load(folder / "top.npz", allow_pickle=False) as data:
        keep = data["test_keep"]
        y = data["test_y"]
    scores = []
    for model in r["models"]:
        with np.load(folder / f"{COHORT[model][0]}.npz", allow_pickle=False) as data:
            logits = data["test_logits"].astype(np.float64)
            np.testing.assert_array_equal(y, data["test_targets"])
            scores.append(logits[:, 1] - logits[:, 0])

    # The first threshold reaching target efficiency handles plateaus. Keep
    # every ROC point, including repeated TPRs, for the fractional tie rule.
    # https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_curve.html
    def from_roc(ids, z, backgrounds):
        fpr, tpr, _ = roc_curve(y[ids], z[ids], drop_intermediate=False)
        rates = []
        for target in [0.5, 0.3]:
            end = np.searchsorted(tpr, target)
            value = np.interp(target, tpr[end - 1:end + 1], fpr[end - 1:end + 1])
            rates.append(1 / max(value, 0.5 / backgrounds))
        return rates

    streams = np.random.SeedSequence(r["seed"]).spawn(2)
    with np.load(RESULTS / "_precision_draws.npz", allow_pickle=False) as sims:
        for i, label in enumerate(["full", "filtered"]):
            select = keep if i else np.ones_like(y, dtype=bool)
            signal, bkg = (np.flatnonzero(select & (y == t)) for t in (1, 0))
            blocks = streams[i].spawn(r["blocks"])
            values = sims[label]
            for k in (0, -1):
                rng = np.random.default_rng(blocks[k])
                idx = np.r_[rng.choice(signal, len(signal)), rng.choice(bkg, len(bkg))]
                reference = np.array([from_roc(idx, z, len(bkg)) for z in scores])
                np.testing.assert_allclose(reference[0] - reference[1:], values[k, 0], rtol=0, atol=1e-8)
