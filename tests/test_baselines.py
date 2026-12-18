"""Tests verifying verbatim upstream baselines (L-GATr-slim, LLoCa, ParT, PFN) forward, backward & features."""

from __future__ import annotations

import torch

from collider_ml.data.datasets import JetCollator, build_synthetic_top_dataset
from collider_ml.models.baselines import (
    PFNBaseline,
    UpstreamLGATrSlimWrapper,
    UpstreamLLoCaWrapper,
    UpstreamParTWrapper,
)
from collider_ml.training.trainer import forward_model_batch


def _make_batch() -> dict[str, torch.Tensor]:
    ds = build_synthetic_top_dataset(n_jets=8, seed=31, max_constituents=18, min_constituents=10)
    collator = JetCollator(include_spurions=True, auxiliary_scalars="none", include_detector_features=True)
    return collator([ds[i] for i in range(4)])


def test_all_upstream_baselines_forward_backward_and_return_features() -> None:
    """Verify T1-B1 (LGATrSlim), T1-B3 (LLoCa), T1-B4 (ParT), and T1-C2 (PFN) run cleanly."""
    batch = _make_batch()
    in_s = batch["scalars"].shape[-1]
    det_dim = batch["det_part"].shape[-1]

    models = [
        UpstreamLGATrSlimWrapper(in_s_channels=in_s, out_channels=2, num_blocks=2, hidden_v_channels=8, hidden_s_channels=24, num_heads=4, mlp_ratio=2),
        UpstreamLLoCaWrapper(in_s_channels=in_s, out_channels=2, num_blocks=2, num_heads=4, attn_reps="4x0n+1x1n", equiv_hidden=16),
        UpstreamParTWrapper(input_dim=det_dim, num_classes=2, embed_dim=32, num_layers=2, num_cls_layers=1, num_heads=4),
        PFNBaseline(input_dim=det_dim, num_classes=2, phi_sizes=(32, 32), f_sizes=(32,)),
    ]

    for m in models:
        m.train()
        logits, feats = forward_model_batch(m, batch, return_features=True)
        assert logits.shape == (4, 2), f"{type(m).__name__} returned unexpected logits shape {logits.shape}"
        assert feats.ndim == 2 and feats.shape[0] == 4
        assert torch.isfinite(logits).all()
        loss = torch.nn.functional.cross_entropy(logits, batch["labels"])
        loss.backward()
        grad_sum = sum(p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None)
        assert grad_sum > 0.0, f"{type(m).__name__} received zero gradients!"
