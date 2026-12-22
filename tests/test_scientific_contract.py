"""Adversarial checks against the registered equations and experiment identities."""

from pathlib import Path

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


def test_seed_override_and_eval_checkpoint_are_unambiguous(tmp_path):
    from collider_ml.pipeline import resolve_checkpoint, resolve_run_id

    cfg = {"run_id": "toy_s42", "seed": 42}
    assert resolve_run_id(cfg, {"seed": 101}) == "toy_s101"
    assert resolve_run_id(cfg, {"seed": 101, "run_id": "different"}) == "different"
    default, override = tmp_path / "best.pt", tmp_path / "manual.pt"
    default.touch()
    with pytest.raises(FileNotFoundError):
        resolve_checkpoint(default, override)
    override.touch()
    assert resolve_checkpoint(default, override) == override


def test_incomplete_or_repeated_row_mapping_is_rejected():
    from collider_ml.evaluation.evidence import check_indices

    for bad in ([0, 0, 2], [0, 1], [1, 0, 2]):
        with pytest.raises(ValueError):
            check_indices(np.array(bad), 3)
    check_indices(np.arange(3), 3)


def test_paired_contrast_cannot_silently_change_test_or_accept_invalid_p():
    with pytest.raises(ValueError):
        multi_seed_comparison([1, 2, 3], [0, 1, 2], paired=True)
    with pytest.raises(ValueError):
        multi_seed_comparison([1, 2, 3], [1, 2], paired=True)
    with pytest.raises(ValueError):
        holm_bonferroni({"good": 0.1, "invalid": np.nan})
    with pytest.raises(ValueError):
        stratified_bootstrap_binary(np.array([0, 1]), np.array([2, np.nan]), n_bootstrap=2)
    with pytest.raises(ValueError):
        stratified_bootstrap_binary(
            np.array([0, 1]), np.array([1, 2]), np.array([1, 2, 3]), n_bootstrap=2
        )


@pytest.mark.parametrize("paired", [True, False])
def test_roundoff_cannot_supply_between_seed_variation(paired):
    # Decimal inputs can differ in their last bit even under a constant treatment effect.
    if paired:
        a, b = [0.1, 0.2, 0.3], [0.0, 0.1, 0.2]
    else:
        a, b = [0.7, 0.7, np.nextafter(0.7, 1)], [0.65] * 3
    with pytest.raises(ValueError, match="variance"):
        multi_seed_comparison(a, b, paired=paired)


def test_seed_comparisons_against_base_r():
    # See tests/reference_seed_tests.R for the paired and unequal-size Welch design.
    a, b = [0.83, 0.71, 0.76, 0.62, 0.865], [0.64, 0.70, 0.645, 0.59, 0.78]
    reference = np.loadtxt(Path(__file__).with_name("seed_reference.tsv"), skiprows=1, usecols=range(4))
    for paired, row in zip((True, False), reference, strict=True):
        test = multi_seed_comparison(a, b if paired else b + [0.68], paired=paired)
        values = [test[k] for k in ("t_stat", "p_value", "ci95_low", "ci95_high")]
        np.testing.assert_allclose(values, row, rtol=0, atol=1e-11)


def test_paired_t_summary_uses_within_pair_differences():
    # Centering the arms independently would round the contrast to zero.
    b = np.full(5, 1e12)
    a = b + [0.0, 0.0, 0.0, 0.0, 0.000244140625]
    result = multi_seed_comparison(a, b)
    assert result["diff_mean"] == np.mean(a - b) > 0
    assert result["t_stat"] == pytest.approx(1.0)
    assert result["ci95_low"] < 0 < result["ci95_high"]


@pytest.mark.parametrize("value", [-0.1, np.inf, np.nan])
def test_seed_summaries_require_valid_bootstrap_sd(value):
    with pytest.raises(ValueError, match="standard deviation"):
        multi_seed_comparison([0.6, 0.7, 0.8], [0.5] * 3, bootstrap_std_a=value)


def test_holm_boundary_matches_the_registered_strict_cutoff():
    assert not holm_bonferroni({"H1": 0.025, "H2": 1.0})["H1"]["reject_null"]


@pytest.mark.parametrize("negative_count", [1, 7, 11, 25, 30])
def test_registered_tail_loss_uses_actual_negatives_and_unscaled_softplus(negative_count):
    z = torch.linspace(-2, 2, 32, requires_grad=True)
    y = (torch.arange(32) >= negative_count).long()
    tail = SmoothPartialAUCLoss(top_q=0.1, tau=0.5)(z, y)
    worst = z[y == 0].topk(int(np.ceil(negative_count * 0.1))).values
    expected = torch.nn.functional.softplus((1 - z[y == 1, None] + worst[None, :]) / 0.5).mean()
    torch.testing.assert_close(tail, expected)
    torch.testing.assert_close(torch.autograd.grad(tail, z)[0], torch.autograd.grad(expected, z)[0])


def test_bias_and_glu_zero_init_against_actual_installed_upstream():
    """Compare with lgatr itself under matched weights, not just another local wrapper."""
    from collider_ml.data.datasets import JetCollator, build_synthetic_top_dataset
    from collider_ml.models.baselines import UpstreamLGATrSlimWrapper
    from collider_ml.models.coupled_slim import ExtendedLGATrSlim
    from collider_ml.training.trainer import forward_model_batch

    torch.manual_seed(127)
    config = dict(
        in_s_channels=4,
        out_channels=2,
        num_blocks=2,
        hidden_v_channels=8,
        hidden_s_channels=24,
        num_heads=4,
        mlp_ratio=4,
        dropout_prob=0.05,
    )
    upstream = UpstreamLGATrSlimWrapper(**config).eval()
    model = ExtendedLGATrSlim(
        **config,
        use_class_attn=False,
        use_per_grade_norm=False,
        use_coupled_glu=True,
        use_pair_bias=True,
        pair_smooth_floors=True,
    ).eval()
    shared = {
        k.replace("mlp.layers.0.linear.", "mlp.linear_up.").replace(
            "mlp.layers.2.", "mlp.linear_down."
        ): v
        for k, v in upstream.net.state_dict().items()
    }
    missing, extra = model.load_state_dict(shared, strict=False)
    assert not extra
    assert all(
        any(name in k for name in ("bias_gate", "pair_encoder.", "s_to_v_gate", "v_to_s_out"))
        for k in missing
    )
    ds = build_synthetic_top_dataset(n_jets=8, seed=3)
    batch = JetCollator(include_spurions=True)([ds[i] for i in range(8)])
    a = forward_model_batch(upstream, batch, return_features=True)
    b = forward_model_batch(model, batch, return_features=True)
    torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-6)
    b[0].sum().backward()
    assert torch.count_nonzero(model.blocks[0].attention.bias_gate.grad) == 0
    assert torch.count_nonzero(model.pair_encoder.fc_out.weight.grad) > 0


def test_rest_frame_five_features_against_two_body_solution():
    """Use a massive back-to-back pair with total four-vector (10,0,0,0)."""
    from collider_ml.models.lund_bias import compute_rest_frame_lund_features

    p = torch.tensor([[[6.0, 3.0, 0.0, 0.0], [4.0, -3.0, 0.0, 0.0]]], dtype=torch.float64)
    valid = torch.tensor([[True, True]])
    for smooth in (False, True):
        features, _ = compute_rest_frame_lund_features(p, valid, smooth_floors=smooth)
        floor = np.array([1.0, 0.001, 0.001, 0.001, 0.001]) if smooth else np.zeros(5)
        expected = np.log(np.array([100.0, 2.0, 8.0, 0.4, 1.0]) + floor)
        np.testing.assert_allclose(features[0, 0, 1].numpy(), expected, rtol=1e-12, atol=1e-12)
