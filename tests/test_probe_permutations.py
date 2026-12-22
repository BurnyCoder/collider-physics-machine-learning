"""Check the randomization stream, paired targets and all test score calculations."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from collider_ml.evaluation.probe_permutations import distribution, randomized


def test_repeated_readout_matches_individual_sklearn_refits_and_shared_stream():
    """An independent loop must reproduce the score vector, even with repeated columns."""
    rng = np.random.default_rng(16)
    x, z = [rng.normal(size=(size, 10)) for size in (58, 24)]
    x[:, 1] = x[:, 0]
    z[:, 1] = z[:, 0]
    x[:, 2] = z[:, 2] = 100
    y, actual = x[:, 4:7] + 8, z[:, 4:7] + 8
    fit = StandardScaler().fit(x)
    a, b = fit.transform(x), fit.transform(z)
    order = np.random.default_rng(17)
    archived = Ridge(alpha=1).fit(a, order.permutation(y)).predict(b)
    scores, evidence = randomized(x, z, y, actual, archived, 15, 17, 7, batch=4)
    check = np.random.default_rng(7)
    expected = []
    for _ in range(15):
        target = check.permutation(y)
        pred = Ridge(alpha=1).fit(a, target).predict(b)
        expected.append(r2_score(actual, pred, multioutput="raw_values"))
    np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-12)
    assert evidence["score_error"] < 1e-10
    other, detail = randomized(x, z, y, actual, archived, 15, 17, 7, batch=11)
    assert evidence["orders_sha256"] == detail["orders_sha256"]
    np.testing.assert_allclose(scores, other, rtol=0, atol=1e-12)
    with pytest.raises((AssertionError, ValueError)):
        randomized(x, z, y, actual, archived+1, 15, 17, 7)
    with pytest.raises(ValueError):
        randomized(x, z, y, actual*0, archived, 15, 17, 7)
    with pytest.raises(ValueError):
        randomized(x, z, y, actual, archived, 15, 17, 17)


def test_ties_and_reference_are_not_significance_tests():
    r = np.array([-.3, .25, 0., .2, .2, .4])
    result = distribution(r, .2)
    assert result["at_least_first"] == 4 and result["positive"] == 4
    assert result["max"] == .4 and result["q50"] == .2
    for bad in (np.array([np.inf]), np.array([]), r+1.5):
        with pytest.raises(ValueError):
            distribution(bad, .2)
