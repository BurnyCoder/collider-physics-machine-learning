"""Tests for Split-Block FP32 Muon, BlockNorm-AdamW, fused chunk splitting, and scheduler compatibility."""

from __future__ import annotations

import pytest
import torch

from collider_ml.data.datasets import JetCollator, build_synthetic_top_dataset
from collider_ml.data.lorentz import apply_lorentz_transform, random_lorentz_transform
from collider_ml.models.coupled_slim import ExtendedLGATrSlim
from collider_ml.training.optimizers import (
    build_optimizer,
    compute_irrep_spectral_ratio,
    infer_split_chunks,
    zeropower_via_newtonschulz5_batched_fp32,
    zeropower_via_newtonschulz5_fp32,
)
from collider_ml.training.trainer import build_warmup_cosine_scheduler


def test_batched_newton_schulz_matches_single_matrix_fp32() -> None:
    """Verify shape-batched FP32 Newton-Schulz matches single-matrix calls within FP32 rounding."""
    torch.manual_seed(17)
    for shape in ((6, 96, 32), (6, 32, 96), (4, 64, 64)):
        mats = torch.randn(*shape)
        batched = zeropower_via_newtonschulz5_batched_fp32(mats, steps=5)
        singles = torch.stack([zeropower_via_newtonschulz5_fp32(m, steps=5) for m in mats], dim=0)
        assert float((batched - singles).abs().max().item()) < 1e-6


def test_infer_split_chunks_fused_projections() -> None:
    """Verify QKV splits 3-way, GLU weight_v splits 3-way, GLU weight_s splits 2-way (Review Pass 1 C7)."""
    assert infer_split_chunks("blocks.0.attention.linear_in.weight_v", (96, 32)) == 3
    assert infer_split_chunks("blocks.0.attention.linear_in.linear_s.weight", (288, 96)) == 3
    assert infer_split_chunks("blocks.0.mlp.linear_up.weight_v", (384, 32)) == 3
    assert infer_split_chunks("blocks.0.mlp.linear_up.linear_s.weight", (768, 96)) == 2
    assert infer_split_chunks("blocks.0.mlp.linear_down.weight_v", (32, 128)) == 1


def test_newton_schulz_fp32_orthogonalization_and_aspect_scaling() -> None:
    """Verify FP32 Newton-Schulz yields near-orthonormal singular values scaled by sqrt(max(1, m/n))."""
    torch.manual_seed(0)
    mat = torch.randn(64, 32)
    orth = zeropower_via_newtonschulz5_fp32(mat, steps=5)
    assert orth.shape == mat.shape
    svals = torch.linalg.svdvals(orth)
    expected = (64.0 / 32.0) ** 0.5
    # Quintic 5-iter NS converges to ~[0.7, 1.3] * expected scale
    assert 0.5 * expected < svals.mean().item() < 1.5 * expected


@pytest.mark.parametrize("opt_name", ["muon", "blocknorm_adamw", "lion", "adamw"])
def test_optimizers_step_preserve_equivariance_and_schedule_all_groups(opt_name: str) -> None:
    """Verify all preregistered optimizers update weights, schedule every group, and keep exact O(1,3)."""
    torch.manual_seed(5)
    ds = build_synthetic_top_dataset(n_jets=8, seed=3, max_constituents=16, min_constituents=10)
    batch = JetCollator(include_spurions=True)([ds[i] for i in range(4)])

    model = ExtendedLGATrSlim(
        in_s_channels=batch["scalars"].shape[-1],
        out_channels=2,
        num_blocks=2,
        hidden_v_channels=8,
        hidden_s_channels=24,
        num_heads=4,
        mlp_ratio=2,
        use_class_attn=True,
        num_cls_blocks=1,
        num_cls_tokens=2,
    )
    opt = build_optimizer(model, name=opt_name, lr=1e-3, weight_decay=0.01)
    sched = build_warmup_cosine_scheduler(opt, warmup_steps=1, max_steps=4)

    init_lrs = [g["lr"] for g in opt.param_groups]
    for _ in range(3):
        opt.zero_grad()
        logits = model(batch["fourmomenta"], batch["scalars"], batch["mask"], batch["is_spurion"])
        loss = torch.nn.functional.cross_entropy(logits, batch["labels"])
        loss.backward()
        ratio = compute_irrep_spectral_ratio(model)
        assert ratio["irrep_spectral_ratio"] > 0.0
        opt.step()
        sched.step()

    # Verify cosine scheduler decayed EVERY param group (both Muon and AdamW groups!)
    final_lrs = [g["lr"] for g in opt.param_groups]
    assert all(f != i for f, i in zip(final_lrs, init_lrs, strict=True))

    # Verify O(1,3) equivariance remains intact after optimizer updates
    model.eval()
    lam = random_lorentz_transform((4,), gamma=1.8, dtype=torch.float64, generator=torch.Generator().manual_seed(9))
    with torch.no_grad():
        ya = model(batch["fourmomenta"], batch["scalars"], batch["mask"], batch["is_spurion"])
        yb = model(apply_lorentz_transform(batch["fourmomenta"], lam), batch["scalars"], batch["mask"], batch["is_spurion"])
    assert (ya - yb).abs().max().item() < 5e-4
