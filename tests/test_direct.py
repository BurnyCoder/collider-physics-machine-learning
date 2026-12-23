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



def test_full_and_filtered_pairs_keep_points_directions_and_zero_crossings():
    import json

    from collider_ml.publication.attribution import label
    from collider_ml.publication.data import ROOT
    from collider_ml.publication.head_to_head import comparison, direction

    d = json.loads((ROOT / "site/data.json").read_bytes())
    doc = (ROOT / "README.md").read_text(encoding="utf-8")
    report = (ROOT / "reports/reviews/direct-comparisons.md").read_text(encoding="utf-8")
    direct = d["direct"]
    for panel in ("full", "filtered"):
        assert len(direct[panel]) == 7
        for key, metrics in direct[panel].items():
            ours, reference = key.split("-")
            rendered = comparison(d, ours, reference, panel)
            assert label(ours) in rendered and label(reference) in rendered and rendered in report
            if panel == "full":
                assert rendered in doc
            for field, interval in metrics.items():
                a, b = [d["runs"][k][panel][field] for k in (ours, reference)]
                assert interval["estimate"] == pytest.approx(a-b)
                if field in ("nll", "roc_auc", "ece_raw"):
                    assert f"{a:.6f}" in rendered and f"{b:.6f}" in rendered
            assert "ECE(T)" in rendered and "descriptive" in rendered.lower()
    assert direction(-1, 0, "nll") == "Unresolved"
    assert direction(0, .1, "roc_auc") == "Unresolved"
    assert direction(-1, -.2, "nll") == "Ours"
    assert direction(.05, .2, "nll") == "Comparator"
    assert direction(.01, .1, "accuracy") == "Ours"
    assert direction(-.1, -.01, "ece_raw") == "Descriptive"


def test_readme_diagnostics_have_adjacent_references():
    from collider_ml.publication.data import ROOT

    body = (ROOT / "README.md").read_text(encoding="utf-8")
    for marker in ["Ranking without training", "Intact NLL", "Joint FP32", "Untrained AUC", "Constant ½",
                   "Original mass", "Reference score", "Ours first", "95% paired range"]:
        assert marker in body, marker


@pytest.mark.parametrize("x", [-3.74e-7, 3.74e-7, 0.0])
def test_nonzero_endpoints_never_round_to_zero(x):
    """Keep the difference between touching and crossing zero legible."""
    from collider_ml.publication.head_to_head import value

    for k in ("accuracy", "nll", "ece_raw", "r30"):
        parsed = float(value(x, k, True).split()[0])
        assert np.sign(parsed) == np.sign(x)
