"""Analytic checks of the CPU validation sample. No checkpoint is opened."""

import numpy as np
import pytest

from collider_ml.evaluation.evidence import digest
from collider_ml.publication import verification
from scripts.check_validation_sample import compare, sample_indices, validation_scores


def test_indices_span_the_archive_without_class_selection():
    """Include both endpoints and use integer division for interior rows."""
    assert sample_indices(16).tolist() == [0, 2, 4, 6, 8, 10, 12, 15]
    with pytest.raises(ValueError):
        sample_indices(7)


def test_logit_and_decision_differences_are_independent():
    """An offset preserves decisions, while a tiny change can cross a tie."""
    ref = np.array([[0, 0], [1, 2], [4, 2]], dtype=float)
    obs = np.array([[0, -1e-9], [2, 3], [4, 2]], dtype=float)
    record = compare(ref, obs)
    assert record["outside_tolerance"] == [False, True, False]
    assert record["changed_decision"] == [True, False, False]
    assert record["exact_rows"] == 1
    assert record["max_abs_probability"] == pytest.approx(2.5e-10, abs=1e-15)
    with pytest.raises(ValueError):
        compare(ref, obs[:1])
    obs[1, 0] = np.nan
    with pytest.raises(ValueError):
        compare(ref, obs)


def test_archive_checks_unsampled_labels_and_ignores_test_members(tmp_path):
    """File integrity alone cannot establish input order."""
    path = tmp_path / "example.npz"
    y = np.arange(16) % 2
    logits = np.arange(32).reshape(16, 2)
    np.savez(path, val_logits=logits, val_targets=y, test_logits=np.array([None]))
    ids = sample_indices(len(y))
    expected = digest(path)
    np.testing.assert_array_equal(validation_scores(path, expected, y, ids), logits[ids])
    with pytest.raises(ValueError):
        validation_scores(path, "incorrect", y, ids)
    y[1] = 0
    with pytest.raises(ValueError):
        validation_scores(path, expected, y, ids)


@pytest.mark.parametrize("field", ["run_id", "predictions_sha256", "exact_rows", "max_abs_probability"])
def test_publisher_rejects_misattributed_or_inconsistent_sample(monkeypatch, field):
    """Keep the original validation logits intact while falsifying one associated claim."""
    read = verification.read
    data = read("_validation_sample")
    data["top"]["models"]["M2v3"][field] = -1
    monkeypatch.setattr(verification, "read", lambda k: data if k == "_validation_sample" else read(k))
    with pytest.raises((ValueError, AssertionError)):
        verification.sample_rows()
