"""Numerical invariants of calibration and inference on analytic arrays only."""

import numpy as np
import pytest

from collider_ml.evaluation.metrics import (
    compute_binary_metrics,
    compute_ece,
    compute_multiclass_metrics,
    holm_bonferroni,
    stratified_bootstrap_binary,
)


def test_binary_calibration_tie_is_independent_of_probability_layout():
    # Both binary predictions select class one. The bin contains one correct decision.
    p = np.array([.50, .51])
    for probabilities in (p, p[:, None], np.column_stack((1-p, p))):
        assert compute_ece([0, 1], probabilities) == pytest.approx(.005)


def test_ece_uses_the_same_binary_decisions_as_accuracy_even_after_rounding():
    # Both displayed probabilities round to .5, although the signs are different.
    z = np.array([-1e-20, 1e-20])
    for logits in (z, np.column_stack((np.zeros_like(z), z))):
        result = compute_binary_metrics([0, 1], logits, temperature=10)
        assert result["accuracy"] == 1.
        assert result["ece_raw"] == result["ece_temp_scaled"] == .5


def test_jetclass_calibration_preserves_nonzero_logit_gaps():
    # The true class wins by a tiny amount. All ten softmax entries round to 0.1.
    logits = np.eye(10)*1e-20
    result = compute_multiclass_metrics(np.arange(10), logits, temperature=.25)
    assert result["accuracy"] == 1.
    for field in ("ece_raw", "ece_temp_scaled"):
        assert result[field] == pytest.approx(.9)


@pytest.mark.parametrize("classes", [2, 10])
def test_temperature_scaling_preserves_row_offsets(classes):
    # The 16-unit gap is still representable at this offset before division.
    logits = np.eye(classes)*16.
    target = np.arange(classes)
    metric = compute_binary_metrics if classes == 2 else compute_multiclass_metrics
    expected = metric(target, logits, temperature=3.)
    shifted = metric(target, logits+1e17, temperature=3.)
    for field in ("ece_temp_scaled", "nll_temp_scaled"):
        assert shifted[field] == pytest.approx(expected[field])


@pytest.mark.parametrize("bad", [
    np.ma.array([0., 1.], mask=[False, True]),
    np.array([0., 1.+2.j]),
])
def test_invalid_observations_cannot_be_silently_counted(bad):
    for y, z in (([0, 1], bad), (bad, [0., 1.])):
        with pytest.raises(ValueError):
            compute_binary_metrics(y, z)
        with pytest.raises(ValueError):
            compute_ece(y, z)
        with pytest.raises(ValueError):
            stratified_bootstrap_binary(y, z, n_bootstrap=2)


def test_holm_compares_its_reported_value_to_the_registered_cutoff():
    # Comparing a float16 result to a Python float can round the cutoff down.
    result = holm_bonferroni({"a": np.float16(.025), "b": .8})["a"]
    assert result["reject_null"] == (result["p_holm"] < .05)
