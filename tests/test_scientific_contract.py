"""Adversarial checks against the registered equations and experiment identities."""

import numpy as np
import pytest
import torch

from collider_ml.data.datasets import CSRJetDataset, find_train_test_duplicate_mask
from collider_ml.evaluation.metrics import (
    compute_binary_metrics,
    holm_bonferroni,
    multi_seed_comparison,
    stratified_bootstrap_binary,
)
from collider_ml.pipeline import _extract_jet_mass_array
from collider_ml.training.losses import SmoothPartialAUCLoss


def test_duplicate_exclusion_and_mass_follow_source_not_label():
    # Include two energies in one 1e-4 bin straddling a 1e-2 rounding boundary.
    train = CSRJetDataset(np.arange(2), np.array([[1.00499, 0, 0, 0]]), np.array([0]))
    rows = np.array([[1.00501, 0, 0, 0], [3, 0, 0, 0], [4, 0, 0, 0]])
    test = CSRJetDataset(np.arange(4), rows, np.array([0, 0, 1]))
    test.feature_perm = np.array([1, 2, 0])
    assert find_train_test_duplicate_mask(train, test).tolist() == [False, False, True]
    np.testing.assert_allclose(_extract_jet_mass_array(test), [3, 4, 1.00501])


def test_raw_nll_does_not_clip_confident_errors():
    scores = np.array([100, -100])
    got = compute_binary_metrics(np.array([0, 1]), scores, temperature=2)
    assert got["nll"] == pytest.approx(100)
    assert got["nll_temp_scaled"] == pytest.approx(50)


def test_paired_contrast_cannot_silently_change_test_or_accept_invalid_p():
    with pytest.raises(ValueError):
        multi_seed_comparison([1, 2, 3], [1, 2], paired=True)
    with pytest.raises(ValueError):
        holm_bonferroni({"good": 0.1, "invalid": np.nan})
    with pytest.raises(ValueError):
        stratified_bootstrap_binary(np.array([0, 1]), np.array([2, np.nan]), n_bootstrap=2)
    with pytest.raises(ValueError):
        stratified_bootstrap_binary(np.array([0, 1]), np.array([1, 2]), np.array([1, 2, 3]), n_bootstrap=2)


@pytest.mark.parametrize("negative_count", [1, 7, 11, 25, 30])
def test_registered_tail_loss_uses_actual_negatives_and_unscaled_softplus(negative_count):
    z = torch.linspace(-2, 2, 32, requires_grad=True)
    y = (torch.arange(32) >= negative_count).long()
    tail = SmoothPartialAUCLoss(top_q=0.1, tau=0.5)(z, y)
    worst = z[y == 0].topk(int(np.ceil(negative_count * 0.1))).values
    expected = torch.nn.functional.softplus((1 - z[y == 1, None] + worst[None, :]) / 0.5).mean()
    torch.testing.assert_close(tail, expected)
    torch.testing.assert_close(torch.autograd.grad(tail, z)[0], torch.autograd.grad(expected, z)[0])
