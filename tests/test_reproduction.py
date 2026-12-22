"""Counterexamples for label-blind logit reproduction and reference-vector tests."""

import numpy as np
import pytest
import torch

from collider_ml.evaluation.reproduction import compare, drift, ordered_outputs


def test_separate_probability_changes_from_logit_shifts_and_ties():
    x = np.array([[1.0, -1.0], [1.0, 1.0], [3.0, 2.0]])
    y = x + np.array([[10.0], [-4.0], [6.0]])
    report = compare(x, y)
    assert report["same_rows"] == 0
    assert report["changed_decisions"] == 0
    assert report["probability"]["max"] == 0
    assert report["logits"]["max"] == 10
    y[1, 0] += 1e-10
    report = compare(x, y)
    assert report["changed_decisions"] == 1
    assert report["inspect_rows"] == [1]
    result = drift(np.stack([x, y, y, x, x]))
    assert result["any_flips"] == 1
    assert [g["decision_flips"] for g in result["gammas"].values()] == [0, 1, 1, 0, 0]


def test_wrong_shape_or_nonfinite_cannot_pass():
    a = np.zeros((2, 2))
    with pytest.raises(ValueError):
        compare(a, a[1:])
    a[0, 0] = np.nan
    with pytest.raises(ValueError):
        compare(a, a)


def test_no_labels_or_row_numbers_to_the_network():
    class Reader(torch.nn.Module):
        expects_batch_dict = True

        def forward(self, batch, return_features):
            assert "labels" not in batch and "indices" not in batch
            return batch["det_part"]

    batch = {
        "labels": torch.tensor([0, 1]),
        "indices": torch.tensor([1, 0]),
        "det_part": torch.tensor([[2.0, 3.0], [1.0, 2.0]]),
    }
    result = ordered_outputs(Reader().eval(), [batch], 2, torch.device("cpu"))
    np.testing.assert_array_equal(result["logits"], [[1.0, 2.0], [2.0, 3.0]])
    batch["indices"][:] = 1
    with pytest.raises(ValueError):
        ordered_outputs(Reader().eval(), [batch], 2, torch.device("cpu"))


def test_sparse_replay_is_bound_to_the_actual_changed_rows():
    from collider_ml.evaluation.reproduction import restore

    a = np.array([[0, -1.0], [1.0, 0.3], [0.1, 0.0]], dtype=np.float32)
    b = a.copy()
    b[1] = [1.0, 2.0]
    stats = compare(a, b)
    assert np.array_equal(restore(a, np.array([1]), b[[1]], stats), b)
    for indices in ([2], [1, 1], [-1], [3], []):
        with pytest.raises(ValueError):
            restore(a, np.array(indices), b[[1]], stats)
    with pytest.raises(ValueError):
        restore(a, np.array([1]), b[[1]], {**stats, "changed_decisions": 0})
