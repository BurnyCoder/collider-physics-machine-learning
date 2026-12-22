"""Compare local fine-tuning, attention and reflection code with the pinned OmniLearned package."""

from copy import deepcopy

import pytest
import torch
from omnilearned.attention import Attention
from omnilearned.utils import get_param_groups

from collider_ml.data.datasets import JetCollator, build_synthetic_top_dataset
from collider_ml.models.omnilearned_wrapper import LoRAOmniAttention, OmniLearnedHybrid
from collider_ml.training.optimizers import build_optimizer


@pytest.mark.parametrize("packed", [False, True])
def test_lora_keeps_native_attention_contract(packed):
    """Cover both dense masked cross-attention and packed self-attention, including backend checks."""
    torch.manual_seed(29)
    reference = Attention(8, 2, backend="sdpa", qk_norm=True, bias=True).double()
    wrapped = LoRAOmniAttention(deepcopy(reference), rank=2, alpha=4)
    if packed:
        x = torch.randn(7, 8, dtype=torch.float64)
        args = (x, x, x)
        kwargs = {"offsets": torch.tensor([0, 3, 7])}
    else:
        args = tuple(torch.randn(2, n, 8, dtype=torch.float64) for n in (3, 5, 5))
        kwargs = {
            "key_padding_mask": torch.arange(5).expand(2, -1) == 4,
            "attn_mask": torch.randn(4, 3, 5, dtype=torch.float64),
        }
    y = wrapped(*args, **kwargs)[0]
    torch.testing.assert_close(y, reference(*args, **kwargs)[0], rtol=0, atol=0)
    assert wrapped.base.last_backend == reference.last_backend == "sdpa"
    y.square().sum().backward()
    assert wrapped.base.in_proj_weight.grad is None
    assert wrapped.qkv_lora_b.grad.norm() > 0
    assert wrapped.base.out_proj.lora_b.grad.norm() > 0

    # Compare nonzero low-rank updates against explicit merged weights, including the scale.
    with torch.no_grad():
        proj = wrapped.base.out_proj
        wrapped.qkv_lora_b.normal_()
        proj.lora_b.normal_()
        reference.in_proj_weight.add_(2 * wrapped.qkv_lora_b @ wrapped.qkv_lora_a)
        reference.out_proj.weight.add_(2 * proj.lora_b @ proj.lora_a)
        torch.testing.assert_close(wrapped(*args, **kwargs)[0], reference(*args, **kwargs)[0])
    with pytest.raises(ValueError, match="weights"):
        wrapped(*args, **kwargs, need_weights=True)
    if packed:
        with pytest.raises(ValueError, match="offsets"):
            wrapped(*args)
        wrapped.base.backend = "varlen"
        with pytest.raises(ValueError, match="CUDA"):
            wrapped(*args, **kwargs)


def test_checkpoint_coverage_and_no_tta_vs_tta(tmp_path):
    """Fine-tuning must load every matching backbone and classifier tensor except the new output."""
    torch.manual_seed(12)
    model = OmniLearnedHybrid(activation_checkpointing=False).eval()
    file = tmp_path / "source.pt"
    state = model.pet.state_dict()
    torch.save({"model": state}, file)
    wrapper = OmniLearnedHybrid(pretrained_path=file, activation_checkpointing=False).eval()
    for name, value in wrapper.pet.state_dict().items():
        if not name.startswith("classifier.out."):
            torch.testing.assert_close(state[name], value, atol=0, rtol=0)
    assert not torch.equal(state["classifier.out.weight"], wrapper.pet.classifier.out.weight)

    ds = build_synthetic_top_dataset(n_jets=4, seed=3, max_constituents=17, min_constituents=11)
    batch = JetCollator(include_detector_features=True)([ds[i] for i in range(4)])
    x = batch["det_part"][..., :4]
    with torch.no_grad():
        expected = []
        for deta, dphi in [(1, 1), (-1, 1), (1, -1), (-1, -1)]:
            view = x * x.new_tensor([deta, dphi, 1, 1])
            expected.append(wrapper.pet(view, None, mask=batch["part_mask"].unsqueeze(-1))["y_pred"])
        torch.testing.assert_close(wrapper(batch), expected[0])
        wrapper.use_tta = True
        torch.testing.assert_close(wrapper(batch), torch.stack(expected).mean(0))

    # Upstream allows partial initialization. That flexibility cannot certify a pretrained comparison.
    for source in ({}, {k: v for k, v in state.items() if k != "body.token"}):
        torch.save({"model": source}, file)
        with pytest.raises(ValueError, match="missing"):
            OmniLearnedHybrid(pretrained_path=file)


def test_differential_learning_rates_match_official_pet_groups():
    """Classifier blocks and new input layers have different rates from a naive body/head split."""
    model = OmniLearnedHybrid(use_equiv_adapter=True, equiv_blocks=1)
    groups = get_param_groups(model.pet, 0.02, 1e-5, lr_factor=5, fine_tune=True)
    opt = build_optimizer(model, "lion", lr=5e-5, weight_decay=0.02, body_lr_factor=0.2, betas=(0.95, 0.98))
    actual = {id(p): (g["lr"], g["weight_decay"]) for g in opt.param_groups for p in g["params"]}
    assert len(actual) == sum(len(g["params"]) for g in opt.param_groups)
    assert set(actual) == {id(p) for p in model.parameters() if p.requires_grad}
    for group in groups:
        for param in group["params"]:
            assert actual[id(param)] == pytest.approx((group["lr"], group["weight_decay"]))
    assert actual[id(model.adapter_alpha)] == (5e-5, 0.0)
