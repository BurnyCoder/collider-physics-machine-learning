"""Use analytic examples to test the publication's count and loss comparisons."""

import numpy as np
import pytest

from collider_ml.publication.score_conventions import compare, mass_counts


def test_rounded_tie_and_loss_floor_are_separate():
    logits = np.array([[0., -1e-20], [0., 0.], [0., -1000.]])
    summary, losses = compare(logits, np.array([0, 1, 1]))
    assert tuple(summary) == (3, 1, 0)
    clipped, original, stable, _ = losses
    assert clipped == 1
    assert original == pytest.approx((2*np.log(2)-np.log(1e-12))/3)
    assert stable == pytest.approx((2*np.log(2)+1000)/3)


def test_histogram_endpoint_and_signal_median_tie():
    y = np.array([0, 0, 0, 0, 1, 1])
    mass = np.array([-1., 0., 300., 301., 12., 90.])
    logits = np.column_stack((np.zeros(len(y)), [0., -1., 0., 1., 0., 0.]))
    assert mass_counts(logits, y, mass, 300) == (4, 2, 3, 1)
