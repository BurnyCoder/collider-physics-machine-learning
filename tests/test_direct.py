"""Check paired uncertainty and metric direction on inspectable score arrays."""

import numpy as np
import pytest
from scipy.special import expit
from sklearn.metrics import brier_score_loss

from collider_ml.evaluation.evidence import bootstrap, independent_metrics


@pytest.mark.parametrize("temp", [.6, 1, 2.7])
def test_shared_draws_match_literal_resampled_rows(temp):
    """Include scores tied within and across classes and confidence at bin edges."""
    y = np.array([0, 0, 1, 1, 1, 1, 0, 0, 1, 1])
    z = np.array([0., .4, .4, -.1, 3., 1., -1., -1., .4, 0.])
    a = bootstrap(y, z, temp, 27, seed=18)
    b = bootstrap(y, z, temp, 27, seed=18, calibration=True)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    assert b.keys()-a.keys() == {"brier", "ece_raw", "ece_temp_scaled"}
    rng = np.random.default_rng(18)
    for j in range(27):
        ids = np.concatenate([rng.choice(np.flatnonzero(y == k), (y == k).sum()) for k in [1, 0]])
        raw = independent_metrics(y[ids], z[ids], temp)
        assert b["brier"][j] == pytest.approx(brier_score_loss(y[ids], expit(z[ids])))
        for key in b:
            assert b[key][j] == pytest.approx(raw[key], abs=1e-14)


def test_combining_correlated_contrasts_uses_draws_in_the_right_direction():
    from collider_ml.evaluation.direct import larger

    # Last axes are M2v3 minus (B2, B1, M2v2), then R50 and R30.
    values = np.array([[[[4., -12.], [-3., -71.], [8., -18.]],
                        [[9., -21.], [11., 20.], [5., -15.]]]])
    np.testing.assert_allclose(larger(values, "M2v3", "B2", "r30"), [-12, -21])
    np.testing.assert_allclose(larger(values, "M2v2", "B1", "r50"), [-11, 6])
    np.testing.assert_allclose(larger(values, "M2v2", "B2", "r30"), [6, -6])
    assert larger(values, "M2v2", "C2", "r30") is None
    with pytest.raises(ValueError):
        larger(values, "M2v2", "B2", "accuracy")


@pytest.mark.parametrize("defect", ["key", "panel", "nonfinite", "length", "changed_metric", "reordered"])
def test_verify_direct_rejects_malformed_or_unpaired_draws(defect):
    from collider_ml.evaluation.direct import contrasts, verify_draws

    rng = np.random.default_rng(20)
    a = rng.normal(size=16)
    b = rng.normal(size=16)
    draws = {"a": {"nll": a}, "b": {"nll": b}}
    points = {"a": {"nll": .31}, "b": {"nll": .47}}
    expected = contrasts(points, draws, "a", "b")
    assert expected["nll"]["estimate"] == pytest.approx(-.16)
    assert expected["nll"]["std"] == pytest.approx((a-b).std(ddof=1))
    verify_draws(draws, points, ("nll",), 16, {("a","b"): expected})
    if defect == "key":
        del draws["b"]
    elif defect == "panel":
        draws["wrong"] = draws.pop("a")
    elif defect == "nonfinite":
        draws["b"]["nll"][0] = np.inf
    elif defect == "length":
        draws["b"]["nll"] = b[:8]
    elif defect == "changed_metric":
        draws["b"]["loss"] = draws["b"].pop("nll")
    else:
        draws["b"]["nll"] = b[::-1]
    with pytest.raises((ValueError, AssertionError)):
        verify_draws(draws, points, ("nll",), 16, {("a","b"): expected})
