"""Counterexamples for the frozen split and metric audit."""

import numpy as np
import pytest

from collider_ml.evaluation.evidence import (
    bootstrap,
    exclusion_masks,
    fingerprints,
    independent_metrics,
)
from collider_ml.evaluation.metrics import compute_binary_metrics


def test_score_json_matches_repository_bytes_after_rebuild(tmp_path):
    """Hashes should agree after checkout and recomputation, including on Windows."""
    from collider_ml.utils import atomic_write_json

    path = tmp_path / "measurement.json"
    atomic_write_json(path, {"auc": 0.5, "invalid": float("inf")})
    assert path.read_bytes() == b'{\n  "auc": 0.5,\n  "invalid": null\n}'


def test_unordered_rounding_conflicts_and_first_occurrence():
    p = np.array([[1.0, 0.1, 0.0, 0.0], [1.01, 0.0, -0.0, 0.0]])
    a = fingerprints(p, np.array([0, 2]))
    b = fingerprints(p[::-1] + 1e-6, np.array([0, 2]))
    assert a[0][0] != b[0][0]
    assert a[1][0] == b[1][0]
    keys = [np.array(x) for x in ([1, 2], [1, 3, 3], [3, 4, 2, 4, 5])]
    masks, counts = exclusion_masks(keys)
    assert masks[1].tolist() == [False, True, False]
    assert masks[2].tolist() == [False, True, False, False, True]
    assert counts["val_test"] == counts["train_test"] == counts["test_repeats"] == 1


def test_independent_metrics_match_roc_with_interpolated_ties():
    y = np.array([1, 0, 1, 0, 1, 0, 0, 1, 1, 0])
    z = np.array([1, 1, 1, 3, 2, -1, -3, -2, 0, 1])
    expected = compute_binary_metrics(y, z, temperature=1.5)
    assert independent_metrics(y, z, 1.5) == pytest.approx(expected)


def test_unexpected_predictions_fail_closed():
    with pytest.raises(ValueError):
        independent_metrics(np.array([1, 0]), np.array([1.0, np.nan]), 1.0)


def test_weighted_bootstrap_matches_resorting_at_each_draw():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1])
    z = np.array([2, 1, 1, 2, 0, 3, 0, -1, 3, 3, 1])
    draws = bootstrap(y, z, 1.3, 20, 42)
    rng = np.random.default_rng(42)
    for i in range(20):
        ids = np.concatenate([rng.choice(np.flatnonzero(y == k), (y == k).sum()) for k in (1, 0)])
        expected = independent_metrics(y[ids], z[ids], 1.3)
        for key in draws:
            assert draws[key][i] == pytest.approx(expected[key])
