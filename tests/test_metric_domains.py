"""Calibration and rejection must fail on invalid panels before computing a number."""

import json
from pathlib import Path

import numpy as np
import pytest

from collider_ml.evaluation.metrics import (
    background_rejection_at_tpr,
    compute_binary_metrics,
    compute_ece,
    compute_multiclass_metrics,
    fit_temperature_scaling,
    stratified_bootstrap_binary,
)


def test_binary_panels_cannot_turn_one_hot_classes_into_extra_jets():
    # The number of elements matches only if one flattens both class columns.
    labels = np.eye(2)
    scores = [1.0, -1.0, -1.0, 1.0]
    with pytest.raises(ValueError):
        compute_binary_metrics(labels, scores)
    with pytest.raises(ValueError):
        stratified_bootstrap_binary(labels, scores, n_bootstrap=2)
    with pytest.raises(ValueError):
        fit_temperature_scaling(scores, labels)
    assert compute_binary_metrics(labels[:, :1], [1.0, -1.0])["accuracy"] == 1


def test_log_loss_is_invariant_to_a_shared_logit_offset():
    # Identical scores have probability 1/K even if log(sum(exp)) - x cancels.
    y = np.arange(10)
    m = compute_multiclass_metrics(y, np.full((10, 10), 1e17), temperature=0.25)
    for name in ("nll", "nll_temp_scaled"):
        assert m[name] == pytest.approx(np.log(10))


@pytest.mark.parametrize("targets", [[0.1, 1], [1, 2], [0, 1, 1], [1, np.nan]])
def test_fractional_out_of_range_and_misaligned_labels(targets):
    scores = np.array([0.25, 0.75])
    with pytest.raises(ValueError):
        background_rejection_at_tpr(targets, scores, 0.5)
    with pytest.raises(ValueError):
        compute_ece(targets, scores)
    with pytest.raises(ValueError):
        fit_temperature_scaling(scores, targets)


@pytest.mark.parametrize("p", [[2.3, 0.5], [np.nan, 0.5], [[0.1, 0.1], [0.6, 0.4]]])
def test_confidence_bins_cannot_drop_invalid_probabilities(p):
    with pytest.raises(ValueError):
        compute_ece([0, 1], p)


def test_scalar_and_column_probabilities_use_the_same_binary_tie_convention():
    p = np.array([0.1, 0.5, 0.8])
    y = [0, 1, 1]
    expected = (0.1 + 0.5 + 0.2) / 3
    assert compute_ece(y, p) == pytest.approx(expected)
    assert compute_ece(y, p[:, None]) == pytest.approx(expected)
    with pytest.raises(ValueError):
        compute_ece(y, p, n_bins=0)


def test_public_binary_scoring_matches_all_independently_recomputed_scores():
    """Use the archived validation temperature and the independent NumPy reconstruction."""
    results = Path(__file__).resolve().parents[1] / "results"
    runs = json.loads((results / "_score_audit.json").read_text())["runs"]
    assert len(runs) == 8
    for run, outcome in runs.items():
        expected = outcome["full"]
        with np.load(results / "frozen" / f"{run}.npz", allow_pickle=False) as data:
            metrics = compute_binary_metrics(
                data["test_targets"], data["test_logits"], expected["val_temperature"]
            )
        assert metrics == pytest.approx(expected, rel=0, abs=1e-10), run
