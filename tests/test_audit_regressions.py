"""Regression checks for the model wrappers, metrics, persistence, masking and data path."""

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


def test_lloca_fp64_boost_and_padding_tolerances() -> None:
    """Compare LLoCa logits under sampled Lorentz transformations and finite padding."""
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

    # A missing train-time statistic must never be estimated from the evaluation panel.
    with torch.no_grad():
        with pytest.raises(RuntimeError, match="training"):
            model(p4_a, sc, mask, spur)
        edge = model.framesnet.equivectors.block
        assert not bool(edge.edge_inited)
        model.train()
        model(p4_a * 1.5, sc, mask, spur)
        assert bool(edge.edge_inited)
        mean, std = edge.edge_mean.clone(), edge.edge_std.clone()
        model.eval()
        y_a = model(p4_a, sc, mask, spur)
        assert torch.equal(edge.edge_mean, mean) and torch.equal(edge.edge_std, std)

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
    """Check the local K, coordinate count, finite CUDA outputs and a nonzero QKV adapter gradient."""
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
    """At an exact TPR plateau, use its smallest FPR."""
    # 4 positives, 4 negatives: 2 positives score 1.0 (TPR=0.50 at FPR=0.0!), then 4 negatives score 0.5, then 2 pos 0.0
    y = np.array([1, 1, 0, 0, 0, 0, 1, 1], dtype=np.int64)
    s = np.array([1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0], dtype=np.float64)
    # Tightest FPR at TPR=0.50 is 0.0 (capped to min_fpr=0.5/4=0.125 -> R50=8.0), NOT 1.0 (-> R50=1.0)!
    r50 = background_rejection_at_tpr(y, s, 0.50)
    assert r50 == pytest.approx(8.0, rel=1e-6), f"Plateau bug: got R50={r50}, expected 8.0"


def test_blocknorm_adamw_exact_spectral_norm_on_zero_row_sum() -> None:
    """Check a zero-row-sum matrix with analytically known spectral norm two."""
    mat = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    sigma = BlockNormAdamW._spectral_norm(mat)
    assert abs(float(sigma.item()) - 2.0) < 1e-5


def test_dashboard_run_id_security_allowlist() -> None:
    """Invalid monitor identifiers must be rejected or unresolved."""
    client = TestClient(app)
    for bad_id in ("*", "foo%3Fbar", "C:windows", "../secret", "run[0]"):
        resp = client.get(f"/api/runs/{bad_id}")
        assert resp.status_code in (400, 404), f"Unexpected status {resp.status_code} for bad run_id={bad_id}"
        if "/" not in bad_id:
            assert resp.status_code == 400


def test_atomic_write_json_sanitizes_nan_strict_rfc8259(tmp_path) -> None:
    """Nonfinite metrics must serialize as null in the public JSON."""
    import json

    from collider_ml.evaluation.diagnostics import compute_mass_sculpting_audit
    from collider_ml.utils import atomic_write_json

    # Simulate QG_exp with masses strictly < 100 GeV audited on a Top [140, 210] GeV window
    y = np.array([0, 1] * 50, dtype=np.int64)
    logits = np.stack([-y.astype(np.float64), y.astype(np.float64)], axis=-1)
    masses = np.linspace(15.0, 65.0, 100)
    audit = compute_mass_sculpting_audit(y, logits, masses, mass_window=(140.0, 210.0), jsd_range=(0.0, 140.0))
    assert audit["mass_window_r50"] is None
    assert audit["mass_window_r30"] is None

    out = tmp_path / "strict.json"
    atomic_write_json(out, {"bad_nan": float("nan"), "bad_inf": float("inf"), "audit": audit})
    raw_text = out.read_text(encoding="utf-8")
    assert "NaN" not in raw_text and "Infinity" not in raw_text
    parsed = json.loads(raw_text)
    assert parsed["bad_nan"] is None and parsed["bad_inf"] is None


def test_static_pauc_loss_parity_and_cuda_graph_safety() -> None:
    """Compare the static loss to a direct top-q calculation and check graph eligibility."""
    import math

    from collider_ml.models.coupled_slim import ExtendedLGATrSlim
    from collider_ml.training.cuda_graphs import model_supports_cuda_graphs
    from collider_ml.training.losses import CompositeJetLoss, SmoothPartialAUCLoss

    loss_fn = SmoothPartialAUCLoss(top_q=0.10, tau=0.5, margin=1.0)
    torch.manual_seed(7)
    logits = torch.randn(32, 2, requires_grad=True)
    y = torch.tensor([0, 1] * 16, dtype=torch.long)  # Exact balanced 16 pos / 16 neg
    got = loss_fn(logits, y)
    got.backward()
    assert torch.isfinite(got) and logits.grad is not None and torch.isfinite(logits.grad).all()

    # Exact reference on balanced batch (`k_hard = ceil(0.10 * 16) = 2`)
    s = (logits[:, 1] - logits[:, 0]).detach()
    k_hard = max(1, int(math.ceil(0.10 * 16)))
    hard_negs, _ = torch.topk(s[y == 0], k=k_hard, largest=True)
    # The registered formula puts temperature inside softplus only.
    ref = torch.nn.functional.softplus((1.0 - (s[y == 1].unsqueeze(0) - hard_negs.unsqueeze(1))) / 0.5).mean()
    assert abs(float(got.item()) - float(ref.item())) < 1e-6

    # Single-class edge batch must yield exact finite zero and finite zero gradients
    lg_single = torch.randn(16, 2, requires_grad=True)
    z_loss = loss_fn(lg_single, torch.zeros(16, dtype=torch.long))
    z_loss.backward()
    assert float(z_loss.item()) == 0.0 and torch.isfinite(lg_single.grad).all()

    # CUDA graph eligibility now True for CompositeJetLoss(pauc_weight=0.1)
    model = ExtendedLGATrSlim(in_s_channels=4, out_channels=2, num_blocks=1, hidden_v_channels=4, hidden_s_channels=8, num_heads=2, use_class_attn=False)
    comp = CompositeJetLoss(num_classes=2, pauc_weight=0.1)
    assert model_supports_cuda_graphs(model, comp) is True


def test_lhc_pair_bias_smooth_floors_eliminates_collinear_cliff() -> None:
    """Test that the detector-frame log feature calculation honors the smooth offset switch."""
    from collider_ml.models.lund_bias import compute_lhc_detector_pair_features

    # Two collinear massless constituents (deta=dphi=0 -> m_ij^2=0, delta=0)
    p4 = torch.tensor([[[50.0, 50.0, 0.0, 0.0], [50.0, 50.0, 0.0, 0.0], [30.0, 20.0, 15.0, 16.583124]]], dtype=torch.float32)
    mask = torch.ones(1, 3, dtype=torch.bool)
    f_hard, _ = compute_lhc_detector_pair_features(p4, mask, smooth_floors=False)
    f_smooth, _ = compute_lhc_detector_pair_features(p4, mask, smooth_floors=True)
    # Hard clamp sends ln(m^2) -> ln(1e-10) = -23.026; smooth floor holds ln(1 + 0) = 0.0
    assert abs(float(f_hard[0, 0, 1, 0]) - (-23.02585)) < 1e-3
    assert abs(float(f_smooth[0, 0, 1, 0])) < 1e-4
    assert torch.isfinite(f_smooth).all()


def test_omnilearned_equiv_adapter_uses_stage1_c2_defaults() -> None:
    """Check the proposed PET2 adapter's local defaults, without asserting any performance benefit."""
    model = OmniLearnedHybrid(
        size="small",
        num_classes=2,
        dataset="top",
        pretrained_path=None,
        use_equiv_adapter=True,
        equiv_blocks=1,
        activation_checkpointing=False,
    )
    assert model.equiv_branch is not None
    assert model.equiv_branch.use_class_attn is False
    assert model.equiv_branch.pair_encoder is not None
    assert model.equiv_branch.pair_encoder.smooth_floors is True
    assert model.adapter_proj is not None
    assert model.adapter_proj.in_features == 48


def test_csr_dataset_top_pt_truncation_preserves_hardest_particles() -> None:
    """Keep the highest transverse momentum constituents and corresponding metadata together."""
    from collider_ml.data.datasets import CSRJetDataset

    # Create 1 jet with 6 particles where the highest-pT particle sits at index 5 (beyond max_constituents=3)
    pts = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 100.0], dtype=np.float32)
    p4 = np.stack([pts, pts, np.zeros_like(pts), np.zeros_like(pts)], axis=-1)
    extra = np.arange(6, dtype=np.float32)[:, None]
    ds = CSRJetDataset(
        offsets=np.array([0, 6], dtype=np.int64),
        p4_flat=p4,
        labels=np.array([1], dtype=np.int64),
        extra_flat=extra,
        max_constituents=3,
    )
    sample = ds[0]
    assert sample.p4.shape == (3, 4)
    assert np.allclose(sample.p4[:, 1], [100.0, 5.0, 4.0])
    assert sample.extra_scalars is not None and np.allclose(sample.extra_scalars[:, 0], [5.0, 4.0, 3.0])
    assert np.allclose(ds.get_p4_slice(0)[:, 1], [100.0, 5.0, 4.0])

