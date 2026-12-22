"""Simulation error of paired rejection intervals and idealized paired-test power.

The estimands and stream layout are fixed in reports/reviews/precision-plan.md.
The implementation trades memory for time only by sorting each set of scores once.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom, ncf, t


class TailScores:
    """Map two vectors of resampled row counts into R50 and R30."""

    def __init__(self, signal, background):
        if not len(signal) or not len(background) or not (
            np.isfinite(signal).all() and np.isfinite(background).all()
        ):
            raise ValueError("Both classes need finite scores")
        self.signal = np.argsort(-signal)
        self.background = np.argsort(-background)
        self.a, self.b = -signal[self.signal], -background[self.background]
        self.targets = len(signal) * np.array([0.5, 0.3])

    def rejections(self, pos, neg):
        """Use signal order statistics with fractional acceptance across all ties at a cut."""
        cumulative = np.cumsum(pos[self.signal])
        # These are the first reached efficiencies, including when a ROC plateau follows.
        cut = self.a[np.searchsorted(cumulative, self.targets)]
        left = np.searchsorted(self.a, cut, side="left")
        right = np.searchsorted(self.a, cut, side="right")
        before = np.where(left, cumulative[left - 1], 0)
        fraction = (self.targets - before) / (cumulative[right - 1] - before)
        lo = np.searchsorted(self.b, cut, side="left")
        hi = np.searchsorted(self.b, cut, side="right")
        accepted = np.array([
            neg[self.background[:start]].sum() + f * neg[self.background[start:h]].sum()
            for start, h, f in zip(lo, hi, fraction, strict=True)
        ])
        return len(neg) / np.maximum(0.5, accepted)


def sample_block(scores, size, seed):
    """Reuse the same multiplicities for all models on the same panel."""
    n, m = len(scores[0].a), len(scores[0].b)
    if any((len(s.a), len(s.b)) != (n, m) for s in scores):
        raise ValueError("Inconsistent class counts")
    rng = np.random.default_rng(seed)
    delta = np.empty((size, len(scores) - 1, 2))
    for k in range(size):
        pos = np.bincount(rng.integers(n, size=n), minlength=n)
        neg = np.bincount(rng.integers(m, size=m), minlength=m)
        values = np.stack([s.rejections(pos, neg) for s in scores])
        delta[k] = values[0] - values[1:]
    return delta


def endpoint_mc(draws, p):
    """Binomial interval for one quantile of the fixed bootstrap law, conservative at jumps."""
    # The lower bound is the l-th order statistic, the upper is the (u+1)-th.
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binom.html
    lower, upper = binom.ppf([0.025, 0.975], len(draws), p).astype(int)
    if not 0 < lower <= upper < len(draws):
        raise ValueError("More simulations required for a finite Monte Carlo interval")
    return np.sort(draws)[[lower - 1, upper]].tolist()


def required_shift(pairs, level, target=0.8):
    """Solve exact two-sided paired-t power for mean difference / paired difference SD."""
    # Under normal paired differences the noncentrality equals sqrt(n) times that ratio.
    # https://www.statsmodels.org/stable/generated/statsmodels.stats.power.TTestPower.power.html
    cutoff = t.isf(level / 2, pairs - 1)

    def loss(delta):
        # Square T to combine the two tails, avoiding a nonfinite lower-tail CDF
        # on some SciPy builds. The squared shifted normal has 1 df and nc=n*delta².
        # https://docs.scipy.org/doc/scipy/tutorial/stats/continuous_ncf.html
        power = ncf.sf(cutoff**2, 1, pairs - 1, pairs * delta**2) if delta else level
        return power - target

    return float(brentq(loss, 0, 100))
