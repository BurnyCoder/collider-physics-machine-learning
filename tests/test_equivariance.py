"""Finite examples of joint proper Lorentz transformations, lightlike inputs and detector views."""

from __future__ import annotations

import pytest
import torch

from collider_ml.data.datasets import JetCollator, build_synthetic_top_dataset
from collider_ml.data.lorentz import (
    apply_lorentz_transform,
    detector_plane_reflection_views,
    minkowski_metric,
    random_lorentz_transform,
)
from collider_ml.models.coupled_slim import ExtendedLGATrSlim, PerGradeRMSNorm
from collider_ml.models.lund_bias import compute_rest_frame_lund_features
from collider_ml.models.omnilearned_wrapper import OmniLearnedHybrid


def _make_batch(massive: bool = False) -> dict[str, torch.Tensor]:
    ds = build_synthetic_top_dataset(n_jets=8, seed=7, max_constituents=20, min_constituents=10, massive_constituents=massive)
    collator = JetCollator(include_spurions=True, auxiliary_scalars="none", include_detector_features=True)
    return collator([ds[i] for i in range(4)])


def test_lorentz_matrix_preserves_minkowski_metric() -> None:
    """Require absolute metric error below 1e-12 on the sampled proper transformations."""
    gen = torch.Generator().manual_seed(123)
    lam = random_lorentz_transform((6,), gamma=2.5, dtype=torch.float64, generator=gen)
    g = torch.diag(minkowski_metric(dtype=torch.float64))
    lhs = lam.transpose(-1, -2) @ g @ lam
    err = (lhs - g).abs().max().item()
    assert err < 1e-12, f"Minkowski metric preservation error too high: {err}"


@pytest.mark.parametrize("massive", [False, True])
def test_rest_frame_lund_features_sampled_joint_transform(massive: bool) -> None:
    """Bound the maximum absolute feature change by 1e-4 on this FP64 batch."""
    batch = _make_batch(massive=massive)
    p4 = batch["fourmomenta"].double()
    valid_part = batch["mask"] & (~batch["is_spurion"])

    gen = torch.Generator().manual_seed(99)
    lam = random_lorentz_transform((p4.shape[0],), gamma=2.0, dtype=torch.float64, generator=gen)
    p4_boosted = apply_lorentz_transform(p4, lam)

    f1, m1 = compute_rest_frame_lund_features(p4, valid_part)
    f2, m2 = compute_rest_frame_lund_features(p4_boosted, valid_part)

    assert f1.dtype == f2.dtype == torch.float64
    assert torch.equal(m1, m2)
    max_diff = (f1 - f2).abs().max().item()
    assert max_diff < 1e-4, f"Rest-frame Lund feature Lorentz invariance error={max_diff} (massive={massive})"


def test_rest_frame_smooth_floor_on_one_collinear_pair() -> None:
    """Bound the FP32 feature change for one example with a collinear massless pair."""
    # The first two particles in this jet are exactly collinear in real arithmetic.
    p_base = torch.tensor(
        [
            [50.0, 0.0, 0.0, 50.0],
            [25.0, 0.0, 0.0, 25.0],  # strictly collinear with constituent 0
            [40.0, 12.0, 9.0, 37.07],
            [30.0, -8.0, 5.0, 28.48],
        ],
        dtype=torch.float32,
    )
    p4 = p_base.unsqueeze(0)
    mask = torch.ones((1, 4), dtype=torch.bool)
    gen = torch.Generator().manual_seed(77)
    lam = random_lorentz_transform((1,), gamma=3.0, dtype=torch.float64, generator=gen)
    # Cast boosted 4-momenta back to FP32 just like the FP32 boost sweep
    p4_boost_fp32 = apply_lorentz_transform(p4.double(), lam).float()

    f_legacy_a, _ = compute_rest_frame_lund_features(p4, mask, smooth_floors=False)
    f_legacy_b, _ = compute_rest_frame_lund_features(p4_boost_fp32, mask, smooth_floors=False)
    f_smooth_a, _ = compute_rest_frame_lund_features(p4, mask, smooth_floors=True)
    f_smooth_b, _ = compute_rest_frame_lund_features(p4_boost_fp32, mask, smooth_floors=True)

    legacy_err = (f_legacy_a - f_legacy_b).abs().max().item()
    smooth_err = (f_smooth_a - f_smooth_b).abs().max().item()
    assert smooth_err < 2e-2, f"smooth_floors=True still had high collinear FP32 boost error: {smooth_err}"
    assert smooth_err < legacy_err * 0.05 or legacy_err < 2e-2, (
        f"Expected smooth_floors ({smooth_err}) to dramatically improve over legacy ({legacy_err})"
    )


@pytest.mark.parametrize("massive", [False, True])
def test_extended_lgatr_slim_joint_proper_transform_fp64(massive: bool) -> None:
    """Compare logits after jointly transforming particles and reference vectors in FP64."""
    torch.manual_seed(0)
    batch = _make_batch(massive=massive)
    model = ExtendedLGATrSlim(
        in_s_channels=batch["scalars"].shape[-1],
        out_channels=2,
        num_blocks=2,
        hidden_v_channels=8,
        hidden_s_channels=24,
        num_heads=4,
        mlp_ratio=2,
        use_per_grade_norm=True,
        use_coupled_glu=True,
        use_pair_bias=True,
        pair_bias_mode="lund_rest",
        use_class_attn=True,
        num_cls_blocks=1,
        num_cls_tokens=2,
        use_local_knn=True,
        knn_k=5,
    ).double()
    # Exercise nonzero projections without assuming how much each changes the logits.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in ("s_to_v_gate", "v_to_s_out", "fc_out", "local_knn.out_proj")):
                p.normal_(0.0, 0.05)
    model.eval()

    gen = torch.Generator().manual_seed(42)
    lam = random_lorentz_transform((batch["fourmomenta"].shape[0],), gamma=2.0, dtype=torch.float64, generator=gen)
    p4_a = batch["fourmomenta"].double()
    p4_b = apply_lorentz_transform(p4_a, lam)

    with torch.no_grad():
        out_a = model(p4_a, batch["scalars"].double(), batch["mask"], batch["is_spurion"])
        out_b = model(p4_b, batch["scalars"].double(), batch["mask"], batch["is_spurion"])

    # An absolute tolerance on these logits cannot certify a relative error or the whole group.
    max_diff = (out_a - out_b).abs().max().item()
    assert max_diff < 1e-9, f"ExtendedLGATrSlim FP64 Lorentz invariance failed: max_diff={max_diff}"


def test_per_grade_norm_lightlike_inputs() -> None:
    """Check approximate unit gain of the isolated vector normalizer with epsilon_v=1."""
    batch = _make_batch(massive=False)
    norm = PerGradeRMSNorm(v_channels=8, s_channels=24, epsilon_s=0.01, epsilon_v=1.0)
    # Floating-point rounding can move these nominally massless particles off the light cone.
    p4 = batch["part_p4"] / 20.0
    v = p4.unsqueeze(-1).expand(-1, -1, -1, 8).clone()
    s = torch.ones(p4.shape[0], p4.shape[1], 24)
    out_v, out_s = norm(v, s)
    # The test checks approximate equality on this one synthetic batch.
    assert torch.allclose(out_v, v, atol=1e-4)
    assert torch.isfinite(out_v).all() and torch.isfinite(out_s).all()


def test_jetclass_tta_guard_raises() -> None:
    """Reject the four-view scheme on JetClass before attempting to load a model."""
    with pytest.raises(ValueError, match="JetClass"):
        OmniLearnedHybrid(size="small", num_classes=10, dataset="jetclass_10m", pretrained_path=None, use_tta=True)


def test_detector_plane_reflection_views_exact_signs() -> None:
    """Verify 4-fold reflection views flip only (deta, dphi) and leave (log_pt, log_E) untouched."""
    x = torch.randn(2, 10, 4)
    views = detector_plane_reflection_views(x)
    assert len(views) == 4
    signs = ((1, 1), (1, -1), (-1, 1), (-1, -1))
    for v, sign in zip(views, signs, strict=True):
        assert torch.equal(v[..., 2:], x[..., 2:])
        assert torch.equal(v[..., :2], x[..., :2] * x.new_tensor(sign))
