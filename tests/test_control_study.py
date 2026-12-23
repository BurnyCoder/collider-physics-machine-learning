"""Falsifiable checks of the training-label intervention and its separate assessment."""

import numpy as np
import pytest
import torch

from collider_ml.evaluation.controls import (
    CELLS,
    assessment_indices,
    fixed_label_reference,
    selection,
    summarize,
    validate_batches,
)


def test_control_design_keeps_the_two_slices_and_clean_assessment_separate():
    assert CELLS == [(42, s) for s in range(1337, 1342)] + [(s, 1337) for s in range(4)]
    keep = np.array([False, True, True, False, True, False, True, True])
    assert np.array_equal(assessment_indices(keep, size=3), [4, 6, 7])
    with pytest.raises(ValueError):
        assessment_indices(keep, size=4)
    with pytest.raises(ValueError):
        assessment_indices(keep.astype(int), size=3)


def test_first_tie_wins_step_zero_never_selected_and_b_is_not_used():
    # The untrained state would win. The states allowed for selection tie on A.
    y = np.array([1, 0, 0, 1])
    panel_a = np.array([[1.0, -1.0, -1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    assert selection(y, panel_a) == 1000
    panel_a[2] = panel_a[0]
    assert selection(y, panel_a) == 2000
    with pytest.raises(ValueError):
        selection(y, panel_a[:2])


def test_assessment_label_null_and_training_label_anomaly_are_distinct():
    y = np.array([0] * 16 + [1] * 16)
    z = np.where(y, 1e-5, -1e-5)
    draws = fixed_label_reference(y, z, repeats=800)
    assert abs(np.mean(draws) - 0.5) < 0.02
    assert np.all(fixed_label_reference(y, z * 0, repeats=20) == 0.5)
    b = np.array([z * 4, z, -z])
    r = summarize(y, b, np.arange(len(y)), selected=1000, repeats=60)
    assert r["1000"]["roc_auc"] == 1.0
    assert r["1000"]["nll"] == pytest.approx(np.log(2.0), abs=1e-5)
    assert r["2000"]["roc_auc"] == 0.0
    assert r["selected_minus_final"]["estimate"] == 1.0
    assert r["selected_minus_final"]["ci95_low"] == 1.0
    assert (
        summarize(y, b, np.arange(len(y)), selected=2000, repeats=60)["selected_minus_final"]["std"]
        == 0.0
    )


def test_consumed_batch_must_contain_only_the_permuted_training_targets():
    expected = np.array([1, 0, 1, 1, 0], dtype=np.int64)
    batch = {"labels": torch.tensor([0, 1]), "indices": torch.tensor([1, 2])}
    assert np.array_equal(validate_batches(batch, expected), [1, 2])
    batch["labels"][0] = 1
    with pytest.raises(ValueError, match="expected target order"):
        validate_batches(batch, expected)


@pytest.mark.parametrize("index,labels", [
    ([[1, 2]], [[0, 1]]),
    ([], []),
    ([False, True, True], [0, 1]),
    ([1, 2], [0., 1.]),
])
def test_training_assignments_require_one_integer_row_id_and_target_per_jet(index, labels):
    source = np.array([1, 0, 1])
    batch = {"labels": torch.tensor(labels), "indices": torch.tensor(index)}
    with pytest.raises(ValueError):
        validate_batches(batch, source)


def test_matching_order_is_required_even_if_the_labels_match(tmp_path):
    from collider_ml.evaluation.control_records import save_arrays

    out = tmp_path / "order.npz"
    order = np.arange(8, dtype=np.uint32)
    save_arrays(out, order=order)
    save_arrays(out, order=order)
    with pytest.raises(ValueError, match="different"):
        save_arrays(out, order=order[::-1])
    np.testing.assert_array_equal(np.load(out)["order"], order)


def test_trace_checks_permutations_and_rejects_repeated_members():
    from collider_ml.evaluation.control_records import trace_statistics

    labels = np.tile([0, 1], 40)
    order = np.arange(16)
    perm = np.random.default_rng(1337).permutation(len(labels))
    stats = trace_statistics(labels, order, perm, 1337, 16)
    assert stats["consumed"]["n"] == 16
    assert stats["full"]["n"] == 80
    assert stats["consumed"]["true_positive_count"] == 8
    with pytest.raises(ValueError):
        trace_statistics(labels, order, perm, 1338, 16)
    with pytest.raises(ValueError):
        trace_statistics(labels, np.repeat(0, 16), perm, 1337, 16)
    with pytest.raises(ValueError):
        trace_statistics(labels, order[:-1], perm, 1337, 16)


def test_validation_exclusion_never_requires_another_split():
    from collider_ml.evaluation.evidence import exclusion_masks

    keys = [np.array([11, 12, 12]), np.array([3, 11, 2, 3])]
    mask, stats = exclusion_masks(keys, splits=("train", "val"))
    np.testing.assert_array_equal(mask[1], [True, False, True, False])
    assert stats["train_val"] == 1
    with pytest.raises(ValueError):
        exclusion_masks(keys)
