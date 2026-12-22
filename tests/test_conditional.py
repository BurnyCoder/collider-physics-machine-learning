"""Enumerate every positive–negative pair to check rank ties, signs and covariance."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from collider_ml.evaluation.conditional import adjusted, compare, placements


def test_brute_force_placements_and_paired_variance():
    y = np.array([0, 1, 0, 1, 0, 1, 1, 0, 0])
    scores = {
        "M2v3": np.array([2, 1, 0, 1, 0, 2, 3, 5, 1]),
        "B2": np.array([2, 0, 0, 1, 1, 2, 1, 5, 0]),
    }
    out = compare(y, scores)
    brute = {}
    for key, z in scores.items():
        diff = z[y == 1, None] - z[y == 0]
        brute[key] = (diff > 0) + 0.5 * (diff == 0)
        x, v = placements(y, z)
        np.testing.assert_array_equal(x, brute[key].mean(1))
        np.testing.assert_array_equal(v, brute[key].mean(0))
        assert out[key]["auc"] == pytest.approx(roc_auc_score(y, z))
    paired = brute["M2v3"] - brute["B2"]
    expected = paired.mean(1).var(ddof=1) / 4 + paired.mean(0).var(ddof=1) / 5
    assert out["difference"]["variance"] == pytest.approx(expected)
    assert out["difference"]["auc"] == pytest.approx(paired.mean())


def test_support_case_weights_and_zero_variance():
    # The first eligible stratum has twice as many positives, but fewer negatives.
    y = np.array([1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0])
    z = np.array([1, 1, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 0])
    s = np.repeat([3, 1, 2], [6, 5, 2])
    result = adjusted(y, {"score": z, "bin": s}, s, minimum=2)
    # Zenodo QG labels are stored as floats with exactly the binary values 0 and 1.
    assert result == adjusted(y.astype(float), {"score": z, "bin": s}, s, minimum=2)
    assert result["included"] == [5, 6] and result["excluded"] == [1, 1]
    assert result["strata"] == 2 and result["total_strata"] == 3
    assert result["adjusted"]["score"]["auc"] == pytest.approx(1 / 3)
    v = compare(y[:6], {"score": z[:6]})["score"]["variance"]
    assert result["adjusted"]["score"]["variance"] == pytest.approx(4 * v / 9)
    assert result["pooled"]["score"]["auc"] == pytest.approx(roc_auc_score(y[:-2], z[:-2]))
    assert result["adjusted"]["bin"]["auc"] == 0.5
    assert result["adjusted"]["bin"]["interval"] is None
    with pytest.raises(ValueError):
        adjusted(y, {"score": z}, s, minimum=4)


@pytest.mark.parametrize("bad", [[np.nan, 0, 1, 2], [0, 2, 1], [1, 0, 2, np.inf]])
def test_invalid_panels_fail(bad):
    with pytest.raises(ValueError):
        compare(np.array([1, 0, 1, 0]), {"score": np.array(bad)})
