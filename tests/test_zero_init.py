"""Tests for exact step-0 baseline identity and nonzero gradients (no double-zero saddle points)."""

from __future__ import annotations

import torch

from collider_ml.data.datasets import JetCollator, build_synthetic_top_dataset
from collider_ml.models.coupled_slim import ExtendedLGATrSlim
from collider_ml.models.omnilearned_wrapper import OmniLearnedHybrid


def _sample_batch() -> dict[str, torch.Tensor]:
    ds = build_synthetic_top_dataset(n_jets=8, seed=11, max_constituents=18, min_constituents=10)
    collator = JetCollator(include_spurions=True, auxiliary_scalars="none", include_detector_features=True)
    return collator([ds[i] for i in range(4)])


def test_zero_init_coupled_glu_and_lund_bias_match_baseline_step0() -> None:
    """At step 0, adding CoupledSlimGLU + PairwiseAttentionBias must match base ExtendedLGATrSlim identically."""
    batch = _sample_batch()
    in_s = batch["scalars"].shape[-1]

    torch.manual_seed(42)
    base = ExtendedLGATrSlim(
        in_s_channels=in_s,
        out_channels=2,
        num_blocks=2,
        hidden_v_channels=8,
        hidden_s_channels=24,
        num_heads=4,
        mlp_ratio=2,
        use_per_grade_norm=False,
        use_coupled_glu=False,
        use_pair_bias=False,
        use_class_attn=False,
    )
    ext = ExtendedLGATrSlim(
        in_s_channels=in_s,
        out_channels=2,
        num_blocks=2,
        hidden_v_channels=8,
        hidden_s_channels=24,
        num_heads=4,
        mlp_ratio=2,
        use_per_grade_norm=False,
        use_coupled_glu=True,
        use_pair_bias=True,
        use_class_attn=False,
    )
    # Copy every shared baseline weight into the extended model
    ext.load_state_dict(base.state_dict(), strict=False)
    base.eval()
    ext.eval()

    with torch.no_grad():
        y_base = base(batch["fourmomenta"], batch["scalars"], batch["mask"], batch["is_spurion"])
        y_ext = ext(batch["fourmomenta"], batch["scalars"], batch["mask"], batch["is_spurion"])

    max_diff = (y_base - y_ext).abs().max().item()
    assert max_diff < 1e-6, f"Zero-init baseline identity violated: max_diff={max_diff}"


def test_extended_lgatr_slim_all_trainable_params_receive_nonzero_grads() -> None:
    """Verify coupled cross-projections & bias fc_out get step-0 grads, and ALL trainable params move by step 2."""
    torch.manual_seed(7)
    batch = _sample_batch()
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
        use_class_attn=True,
        num_cls_blocks=1,
        num_cls_tokens=2,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    # Step 0 check: coupled projections and pair_encoder.fc_out MUST have nonzero grad immediately
    opt.zero_grad()
    logits = model(batch["fourmomenta"], batch["scalars"], batch["mask"], batch["is_spurion"])
    loss = torch.nn.functional.cross_entropy(logits, batch["labels"])
    loss.backward()

    assert model.pair_encoder is not None
    assert model.pair_encoder.fc_out.weight.grad is not None
    assert model.pair_encoder.fc_out.weight.grad.abs().sum().item() > 0.0
    assert model.blocks[0].mlp.s_to_v_gate is not None
    assert model.blocks[0].mlp.s_to_v_gate.weight.grad.abs().sum().item() > 0.0
    assert model.blocks[0].mlp.v_to_s_out is not None
    assert model.blocks[0].mlp.v_to_s_out.weight.grad.abs().sum().item() > 0.0
    opt.step()

    # Step 1 check (after fc_out moved off 0): EVERY single trainable parameter has nonzero gradient!
    opt.zero_grad()
    logits = model(batch["fourmomenta"], batch["scalars"], batch["mask"], batch["is_spurion"])
    loss = torch.nn.functional.cross_entropy(logits, batch["labels"])
    loss.backward()

    zero_grad_params = [
        name
        for name, p in model.named_parameters()
        if p.requires_grad and (p.grad is None or p.grad.abs().sum().item() == 0.0)
    ]
    assert not zero_grad_params, f"Trainable parameters stuck at zero grad: {zero_grad_params}"


def test_omnilearned_equiv_adapter_step0_identity_and_nonzero_alpha_grad() -> None:
    """Verify Track-2 equivariant adapter has exact step-0 identity AND nonzero step-0 grad on alpha (C9)."""
    batch = _sample_batch()
    torch.manual_seed(12)
    base = OmniLearnedHybrid(
        size="small",
        num_classes=2,
        dataset="top",
        pretrained_path=None,
        use_tta=False,
        use_equiv_adapter=False,
        activation_checkpointing=False,
    )
    adapted = OmniLearnedHybrid(
        size="small",
        num_classes=2,
        dataset="top",
        pretrained_path=None,
        use_tta=False,
        use_equiv_adapter=True,
        equiv_in_s_channels=batch["scalars"].shape[-1],
        equiv_blocks=1,
        activation_checkpointing=False,
    )
    adapted.pet.load_state_dict(base.pet.state_dict())
    base.eval()
    adapted.eval()

    with torch.no_grad():
        y_base = base(batch)
        y_ad = adapted(batch)
    assert torch.allclose(y_base, y_ad, atol=1e-6), "Track-2 adapter broke step-0 identity!"

    # Now check step-0 gradient on adapter_alpha (MUST be nonzero — no double-zero saddle!)
    adapted.train()
    logits = adapted(batch)
    loss = torch.nn.functional.cross_entropy(logits, batch["labels"])
    loss.backward()
    assert adapted.adapter_alpha is not None and adapted.adapter_alpha.grad is not None
    assert adapted.adapter_alpha.grad.abs().item() > 0.0, "Double-zero saddle point detected on adapter_alpha!"
