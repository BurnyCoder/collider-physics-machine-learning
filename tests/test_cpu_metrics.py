"""Analytic cases for the standalone CPU verification, with no production imports."""

import numpy as np
import pytest

from scripts.verify_cpu_metrics import (
    Audit,
    difference,
    loss_ci,
    margin,
    measures,
    rejection,
    signs,
)


def test_ties_and_rejection_conventions():
    # Three signals, one tied with a background. At half efficiency take half the tie.
    y = np.array([1, 1, 1, 0, 0])
    z = np.array([3, 2, 1, 2, -1])
    assert rejection(y, z, .5) == 4
    assert rejection(y, z, 1 / 3) == 4  # Zero observed passes, half-event floor
    assert measures(y, z)["roc_auc"] == .75  # 4 wins and one tie in 6 pairs
    # One higher negative plus half of one tied negative lies above the floor.
    assert rejection(np.append(y, 0), np.append(z, 4), .5) == 2
    # Exact plateaus end at the first qualifying threshold, before lower negatives.
    assert rejection(np.array([1, 0, 0, 1]), np.arange(4), .5) == 4


def test_constant_binary_predictions_and_invalid_input():
    y = np.array([1, 0, 0, 0])
    row = measures(y, np.zeros(4))
    assert row["accuracy"] == row["ece_raw"] == row["brier"] == .25
    assert row["roc_auc"] == .5
    assert row["nll"] == pytest.approx(np.log(2))
    assert row["r50"] == 2
    for bad_y, bad_z in ((y + 1, y), (y, y[:-1]), (y, y * np.nan)):
        with pytest.raises(ValueError):
            measures(bad_y, bad_z)


def test_conditional_standard_error_and_sign_test():
    # The first stratum has sample variance 2 and the second has none.
    result = loss_ci(np.array([0, 0, 1, 1]), np.array([0., 2., 4., 4.]))
    assert result["estimate"] == 2.5
    assert result["se"] == pytest.approx(.5)
    assert signs(np.array([-1., -1., -2., 0.])) == .25
    assert signs(np.zeros(4)) == 1


def test_comparison_rejects_nonfinite_and_broadcasted_data():
    check = Audit().check
    with pytest.raises(ValueError):
        check("test", {"auc": 1.}, auc=[1.])
    with pytest.raises(ValueError):
        check("test", {"auc": np.inf}, auc=np.inf)
    with pytest.raises(AssertionError):
        check("test", {"auc": .51}, auc=.5)
    with pytest.raises(KeyError):
        check("test", {}, auc=.5)


def test_margin_uses_double_precision_before_subtraction():
    scores = np.array([[-1., 2**25], [-2., 2**25]], dtype=np.float32)
    # FP32 subtraction alone would remove this one-unit ranking difference.
    np.testing.assert_array_equal(margin(scores), [2**25+1, 2**25+2])


def test_nonadditive_change_is_difference_of_differences():
    # Single removals cost 2 and 3. Joint removal costs 7, leaving an interaction of 2.
    values = {"intact": 10, "x": 12, "y": 13, "x+y": 17}
    assert difference(values, ["x", "y"]) == 2
