"""AUC, loss and predictions at a fixed threshold measure different features."""

import numpy as np
import pytest


def test_ranking_can_survive_with_only_negative_decisions():
    from collider_ml.evaluation.ablation_cuts import classify

    y = np.array([0, 0, 0, 1, 1])
    z = np.c_[np.zeros(5), [-7., -6., -4., -2., -1.]]
    changed = classify(y, z, .6, 1.)
    assert changed["tp"] == changed["fp"] == changed["positive"] == 0
    assert changed["tn"] == 3 and changed["fn"] == 2 and changed["max"] < 0
    # Add a common offset to the score. AUC stays perfect and every label is now correct.
    z[:, 1] += 3
    normal = classify(y, z, 1., 1.)
    assert normal["positive"] == normal["tp"] == 2
    assert normal["fp"] == normal["fn"] == 0
    with pytest.raises(ValueError):
        classify(y, z, .6, 1.)
    with pytest.raises(ValueError):
        classify(y, z, 1., .9)


def test_ties_at_zero_count_as_signal_in_each_class():
    from collider_ml.evaluation.ablation_cuts import classify

    y = np.tile([0, 1], 3)
    z = np.c_[np.arange(6), np.arange(6)]
    out = classify(y, z, .5, .5)
    assert out["tp"] == out["fp"] == 3
    assert out["ties"] == out["positive"] == 6
    for invalid in [z[:-1], z[:, 0], z*np.nan]:
        with pytest.raises(ValueError):
            classify(y, invalid, .5, .5)
    with pytest.raises(ValueError):
        classify(1.5*y, z, .5, .5)
