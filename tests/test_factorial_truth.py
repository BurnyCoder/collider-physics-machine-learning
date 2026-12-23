"""Prevent accidental re-use of a training group or leakage from incomplete seed blocks."""

import numpy as np
import pytest


def test_common_mask_is_stricter_than_matching_the_fitted_sample():
    from collider_ml.evaluation.factorial_truth import exposure

    labels = {"train": np.array([0, 1, 1, 1, 1, 0]), "val": np.array([1, 0, 1, 0, 1, 1, 1, 1])}
    # Training rows 1 and 4 share a key. Validation row 2 matches validation
    # row 0 outside the assessment. Row 4 shares training row 2 and row 6
    # repeats row 5. All three are excluded in both seeds.
    distance = np.array([-1, 0, 0, 0, 3, -1, 0, -1, 2, -1, 8, 0, 1, 0], dtype="i4")
    rows = {"panel": np.arange(1, 8), "order": np.array([[1, 4, 5], [2, 0, 3]])}
    keep, result = exposure(distance, rows, labels, seeds=(9, 8))
    np.testing.assert_array_equal(keep, [True, False, True, False, True, False, True])
    assert result["removed_train"] == 1 and result["removed_val"] == 2
    assert result["kept"] == [2, 2] and result["original"] == [2, 5]
    assert result["seeds"] == [
        {"seed": 9, "train_repeats": 1, "shared": 0}, {"seed": 8, "train_repeats": 0, "shared": 1},
    ]
    broken = distance.copy()
    broken[10] = 10  # background has no truth identity
    with pytest.raises(ValueError):
        exposure(broken, rows, labels, seeds=(9, 8))


def test_no_extra_sign_test_and_no_pooling_unmatched_settings():
    from collider_ml.evaluation.factorial_truth import sensitivity

    keep = np.array([True, True, True, True, False])
    cells = {
        (3, "11"): np.array([1., 1., 1., 1., 0.]),
        (3, "10"): np.array([1., 1., 1., 1., 0.]),
        (3, "00"): np.array([.5, .5, .5, .5, 5.]),
        (3, "01"): np.array([.5, .5, .5, .5, 5.]),
        (2, "11"): np.full(5, 6.),
    }
    out = sensitivity(keep, cells, seeds=(3, 2))
    assert "tests" not in out
    assert len(out["cells"]) == 5
    assert out["contrasts"]["C"]["full"] == pytest.approx([-.6])
    assert out["contrasts"]["C"]["retained"] == pytest.approx([.5])
    assert out["contrasts"]["C"]["changes"] == 1
    assert out["contrasts"]["C"]["changed_mean"]
    assert out["contrasts"]["CP"]["changes"] == 0
    assert out["contrasts"]["joint"]["changed_mean"]
    with pytest.raises(ValueError):
        sensitivity(keep[:-1], cells, seeds=(3, 2))
    pending = sensitivity(keep, {(3, "11"): cells[3, "11"]}, seeds=(3, 2))
    assert not pending["contrasts"]
