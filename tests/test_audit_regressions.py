"""Regression tests for all Critical & Major bugs caught in Review Pass 2 (`reports/reviews/review-02-code.md`)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from collider_ml.dashboard.server import app
from collider_ml.data.datasets import JetCollator, build_synthetic_top_dataset
from collider_ml.data.lorentz import apply_lorentz_transform, random_lorentz_transform
from collider_ml.evaluation.metrics import background_rejection_at_tpr
from collider_ml.models.baselines import UpstreamLLoCaWrapper
from collider_ml.models.omnilearned_wrapper import OmniLearnedHybrid
from collider_ml.training.optimizers import BlockNormAdamW


def _sample_batch() -> dict[str, torch.Tensor]:
    ds = build_synthetic_top_dataset(n_jets=6, seed=77, max_constituents=18, min_constituents=8)
    return JetCollator(include_spurions=True, include_detector_features=True)([ds[i] for i in range(4)])


def test_lloca_exact_fp64_lorentz_equivariance_and_zero_padding_leak() -> None:
    """Verify Review Pass 2 C4: packed sparse LLoCa + `frames.matrices` achieves exact O(1,3) & zero pad leak."""
    torch.manual_seed(0)
    batch = _sample_batch()
    model = UpstreamLLoCaWrapper(
        in_s_channels=batch["scalars"].shape[-1],
        out_channels=2,
        num_blocks=2,
        num_heads=4,
        attn_reps="4x0n+1x1n",
        equiv_hidden=16,
    ).double()
    model.eval()

    p4_a = batch["fourmomenta"].double()
    sc = batch["scalars"].double()
    mask = batch["mask"]
    spur = batch["is_spurion"]

    # Initialize edge_mean/std on original batch first, then compare against boosted & padded batches
    with torch.no_grad():
        y_a = model(p4_a, sc, mask, spur)

        lam = random_lorentz_transform((p4_a.shape[0],), gamma=2.0, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
        p4_b = apply_lorentz_transform(p4_a, lam)
        y_b = model(p4_b, sc, mask, spur)
        err_lorentz = (y_a - y_b).abs().max().item()
        assert err_lorentz < 1e-8, f"LLoCa FP64 Lorentz invariance failed: {err_lorentz}"

        # Append 4 masked-out garbage tokens -> MUST produce identical output
        b = p4_a.shape[0]
        garb_p4 = torch.full((b, 4, 4), 1e4, dtype=torch.float64)
        garb_sc = torch.full((b, 4, sc.shape[-1]), -500.0, dtype=torch.float64)
        false_m = torch.zeros((b, 4), dtype=torch.bool)
        y_pad = model(
            torch.cat([p4_a, garb_p4], dim=1),
            torch.cat([sc, garb_sc], dim=1),
            torch.cat([mask, false_m], dim=1),
            torch.cat([spur, false_m], dim=1),
        )
        err_pad = (y_a - y_pad).abs().max().item()
        assert err_pad < 1e-9, f"LLoCa padding mask leaked: {err_pad}"


def test_omnilearned_cuda_sdpa_k10_numcoord2_and_lora_qkv() -> None:
    """Verify Review Pass 2 C1 (Windows CUDA sdpa), C2 (K=10, num_coord=2), and M4 (LoRA on QKV)."""
    batch = _sample_batch()
    model = OmniLearnedHybrid(
        size="small",
        num_classes=2,
        dataset="top",
        pretrained_path=None,
        use_tta=True,
        use_equiv_adapter=False,
        lora_rank=8,
        activation_checkpointing=False,
    )
    assert model.pet.body.K == 10
    assert model.pet.body.num_coord == 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    batch_dev = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

    model.train()
    logits = model(batch_dev)
    assert logits.shape == (4, 2) and torch.isfinite(logits).all()
    loss = torch.nn.functional.cross_entropy(logits, batch_dev["labels"])
    loss.backward()

    # Verify M4: QKV LoRA parameters inside `Attention` received nonzero gradients!
    qkv_lora_grads = [
        p.grad.abs().sum().item()
        for n, p in model.named_parameters()
        if "qkv_lora_b" in n and p.grad is not None
    ]
    assert len(qkv_lora_grads) > 0 and max(qkv_lora_grads) > 0.0, "LoRA QKV projections received zero grad!"


def test_background_rejection_exact_tpr_plateau() -> None:
    """Verify Review Pass 2 M1: exact TPR plateau picks first (tightest) FPR, not rightmost worst FPR."""
    # 4 positives, 4 negatives: 2 positives score 1.0 (TPR=0.50 at FPR=0.0!), then 4 negatives score 0.5, then 2 pos 0.0
    y = np.array([1, 1, 0, 0, 0, 0, 1, 1], dtype=np.int64)
    s = np.array([1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0], dtype=np.float64)
    # Tightest FPR at TPR=0.50 is 0.0 (capped to min_fpr=0.5/4=0.125 -> R50=8.0), NOT 1.0 (-> R50=1.0)!
    r50 = background_rejection_at_tpr(y, s, 0.50)
    assert r50 == pytest.approx(8.0, rel=1e-6), f"Plateau bug: got R50={r50}, expected 8.0"


def test_blocknorm_adamw_exact_spectral_norm_on_zero_row_sum() -> None:
    """Verify Review Pass 2 M2: zero-row-sum matrix yields exact sigma_max=2.0 instead of eps=1e-7."""
    mat = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    sigma = BlockNormAdamW._spectral_norm(mat)
    assert abs(float(sigma.item()) - 2.0) < 1e-5


def test_dashboard_run_id_security_allowlist() -> None:
    """Verify Review Pass 2 M12: glob wildcards, colons, and path traversal return HTTP 400."""
    client = TestClient(app)
    for bad_id in ("*", "foo%3Fbar", "C:windows", "../secret", "run[0]"):
        resp = client.get(f"/api/runs/{bad_id}")
        assert resp.status_code in (400, 404), f"Unexpected status {resp.status_code} for bad run_id={bad_id}"
        if "/" not in bad_id:
            assert resp.status_code == 400
