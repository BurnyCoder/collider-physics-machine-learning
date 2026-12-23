"""Exercise CUDA Graph replay within numeric tolerances and check restoration of RNG states."""

from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader

from collider_ml.data.datasets import (
    JetCollator,
    LengthSortedBatchSampler,
    build_synthetic_top_dataset,
)
from collider_ml.models.baselines import UpstreamLGATrSlimWrapper
from collider_ml.models.coupled_slim import ExtendedLGATrSlim
from collider_ml.training.cuda_graphs import (
    BucketedCUDAGraphEvalRunner,
    BucketedCUDAGraphTrainRunner,
    model_supports_cuda_graphs,
)
from collider_ml.training.losses import CompositeJetLoss
from collider_ml.training.optimizers import build_optimizer
from collider_ml.training.trainer import evaluate_loader


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA Graph tests")
@pytest.mark.parametrize("model_kind", ["extended_lgatr_slim", "lgatr_slim"])
def test_cuda_graph_multistep_training_and_eval_tolerances(model_kind: str) -> None:
    """Compare three Lion steps and an intervening evaluation with eager FP32."""
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    ds = build_synthetic_top_dataset(n_jets=64, seed=42, max_constituents=40, min_constituents=10)
    collator = JetCollator(include_spurions=True, pad_to_multiple_of=8)
    micro_batches = [collator([ds[i] for i in range(k * 8, (k + 1) * 8)]) for k in range(8)]

    def _build() -> torch.nn.Module:
        torch.manual_seed(11)
        if model_kind == "extended_lgatr_slim":
            return ExtendedLGATrSlim(
                in_s_channels=4,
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
            ).to(device)
        return UpstreamLGATrSlimWrapper(
            in_s_channels=4,
            out_channels=2,
            num_blocks=2,
            hidden_v_channels=8,
            hidden_s_channels=24,
            num_heads=4,
            mlp_ratio=2,
        ).to(device)

    m_eager = _build()
    m_graph = _build()
    m_graph.load_state_dict(m_eager.state_dict())

    loss_fn = CompositeJetLoss(num_classes=2, pauc_weight=0.0)
    assert model_supports_cuda_graphs(m_graph, loss_fn)
    opt_e = build_optimizer(m_eager, name="lion", lr=1e-4, weight_decay=0.1)
    opt_g = build_optimizer(m_graph, name="lion", lr=1e-4, weight_decay=0.1)

    train_runner = BucketedCUDAGraphTrainRunner(
        model=m_graph,
        loss_fn=loss_fn,
        batch_size=8,
        grad_accum_steps=2,
        in_s_channels=4,
        device=device,
        buckets=(32, 48, 64),
    )
    eval_runner = BucketedCUDAGraphEvalRunner(
        model=m_graph,
        batch_size=8,
        in_s_channels=4,
        device=device,
        buckets=(32, 48, 64),
    )

    # Run 3 optimizer steps (2 micro-batches each) with an intervening validation pass after step 1
    eval_loader = DataLoader(ds, batch_sampler=LengthSortedBatchSampler(ds.jet_lengths(), 8), collate_fn=collator)
    for step_idx in range(3):
        opt_e.zero_grad(set_to_none=True)
        opt_g.zero_grad(set_to_none=False)
        for micro in range(2):
            b = {k: v.to(device) for k, v in micro_batches[(step_idx * 2 + micro) % len(micro_batches)].items()}
            # Eager step
            lg_e = m_eager(b["fourmomenta"], b["scalars"], b["mask"], b["is_spurion"])
            l_e, _ = loss_fn(lg_e, b["labels"])
            (l_e / 2.0).backward()
            # CUDA Graph replay step
            out_g = train_runner.step_microbatch(b)
            assert out_g is not None
            assert abs(float(out_g[0].item()) - float(l_e.item())) < 1e-5

        torch.nn.utils.clip_grad_norm_(m_eager.parameters(), 1.0)
        torch.nn.utils.clip_grad_norm_(m_graph.parameters(), 1.0)
        opt_e.step()
        opt_g.step()

        if step_idx == 0:
            # Verify intervening eval with CUDA Graph eval runner agrees with eager evaluation to the specified tolerance
            ev_e = evaluate_loader(m_eager, eval_loader, loss_fn, device)
            ev_g = evaluate_loader(m_graph, eval_loader, loss_fn, device, eval_graph_runner=eval_runner)
            assert float(abs(ev_e["logits"] - ev_g["logits"]).max()) < 1e-4

    # Verify parameter weights match tightly after 3 full Lion steps + intervening eval
    max_wdiff = max(
        float((pe.detach() - pg.detach()).abs().max().item())
        for pe, pg in zip(m_eager.parameters(), m_graph.parameters(), strict=True)
        if pe.numel() > 0
    )
    assert max_wdiff < 1e-5, f"Weight divergence between eager and CUDA Graph training: {max_wdiff}"

    train_runner.clear()
    eval_runner.clear()
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA Graph tests")
def test_cuda_graph_multibucket_accumulation_tolerances() -> None:
    """Verify accumulating 4 DIFFERENT length buckets inside ONE macro-batch matches eager FP32."""
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    torch.manual_seed(7)
    m_e = ExtendedLGATrSlim(
        in_s_channels=4, out_channels=2, num_blocks=2, hidden_v_channels=8,
        hidden_s_channels=16, num_heads=4, mlp_ratio=2,
        use_per_grade_norm=True, use_coupled_glu=True, use_pair_bias=True,
        use_class_attn=True, num_cls_blocks=1, num_cls_tokens=2,
    ).to(device)
    m_g = ExtendedLGATrSlim(
        in_s_channels=4, out_channels=2, num_blocks=2, hidden_v_channels=8,
        hidden_s_channels=16, num_heads=4, mlp_ratio=2,
        use_per_grade_norm=True, use_coupled_glu=True, use_pair_bias=True,
        use_class_attn=True, num_cls_blocks=1, num_cls_tokens=2,
    ).to(device)
    m_g.load_state_dict(m_e.state_dict())

    loss_fn = CompositeJetLoss(num_classes=2, pauc_weight=0.0)
    runner = BucketedCUDAGraphTrainRunner(
        model=m_g, loss_fn=loss_fn, batch_size=4, grad_accum_steps=4,
        in_s_channels=4, device=device, buckets=(16, 24, 32, 48), use_amp=False,
    )
    batches = []
    for idx, seq_n in enumerate((12, 20, 28, 42)):
        torch.manual_seed(100 + idx)
        p3 = torch.randn(4, seq_n, 3, device=device) * 10.0
        p3[..., 0] += 50.0
        e = torch.sqrt((p3 * p3).sum(dim=-1, keepdim=True) + 0.5)
        scalars = torch.zeros(4, seq_n, 4, device=device)
        scalars[:, :-3, 0] = 1.0
        scalars[:, -3, 1] = 1.0
        scalars[:, -2, 2] = 1.0
        scalars[:, -1, 3] = 1.0
        is_spur = torch.zeros(4, seq_n, device=device, dtype=torch.bool)
        is_spur[:, -3:] = True
        batches.append({
            "fourmomenta": torch.cat([e, p3], dim=-1),
            "scalars": scalars,
            "mask": torch.ones(4, seq_n, device=device, dtype=torch.bool),
            "is_spurion": is_spur,
            "labels": torch.randint(0, 2, (4,), device=device),
        })

    m_e.zero_grad(set_to_none=True)
    m_g.zero_grad(set_to_none=False)
    for b in batches:
        lg = m_e(b["fourmomenta"], b["scalars"], b["mask"], b["is_spurion"])
        l_e, _ = loss_fn.compute_tensors(lg, b["labels"])
        (l_e / 4.0).backward()
        out_g = runner.step_microbatch(b)
        assert out_g is not None
        assert abs(float(out_g[0].item()) - float(l_e.item())) < 1e-5

    max_gdiff = max(
        float((pe.grad - pg.grad).abs().max().item())
        for pe, pg in zip(m_e.parameters(), m_g.parameters(), strict=True)
        if pe.requires_grad and pe.grad is not None and pg.grad is not None
    )
    assert max_gdiff < 1e-5, f"Multi-bucket CUDA Graph grad mismatch: {max_gdiff}"
    runner.clear()
    torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA RNG resume test")
def test_cuda_checkpoint_rng_restore_roundtrip(tmp_path) -> None:
    """Verify `_capture_rng_states` -> `torch.load(..., map_location='cuda')` -> `_restore_rng_states`."""
    from collider_ml.training.trainer import _capture_rng_states, _restore_rng_states

    ckpt_path = tmp_path / "rng_cuda.pt"
    torch.save({"rng_states": _capture_rng_states()}, ckpt_path)
    loaded = torch.load(ckpt_path, map_location=torch.device("cuda"), weights_only=False)
    _restore_rng_states(loaded["rng_states"])
    # Confirm subsequent CPU & CUDA RNG calls succeed cleanly
    _ = torch.rand(4)
    _ = torch.rand(4, device="cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for CUDA Graph dropout test")
def test_cuda_graph_dropout_fresh_masks_and_eval_determinism() -> None:
    """Check for different training losses across replays and close agreement at evaluation."""
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    torch.manual_seed(17)
    model = ExtendedLGATrSlim(
        in_s_channels=4,
        out_channels=2,
        num_blocks=2,
        hidden_v_channels=8,
        hidden_s_channels=24,
        num_heads=4,
        mlp_ratio=2,
        dropout_prob=0.10,
        use_per_grade_norm=False,
        use_coupled_glu=True,
        use_pair_bias=True,
        pair_smooth_floors=True,
        use_class_attn=False,
    ).to(device)
    ds = build_synthetic_top_dataset(n_jets=16, seed=9, max_constituents=24, min_constituents=10)
    collator = JetCollator(include_spurions=True, pad_to_multiple_of=8)
    batch = {k: v.to(device) for k, v in collator([ds[i] for i in range(8)]).items()}

    loss_fn = CompositeJetLoss(num_classes=2, pauc_weight=0.0)
    train_runner = BucketedCUDAGraphTrainRunner(
        model=model,
        loss_fn=loss_fn,
        batch_size=8,
        grad_accum_steps=1,
        in_s_channels=4,
        device=device,
        buckets=(32,),
    )
    eval_runner = BucketedCUDAGraphEvalRunner(
        model=model,
        batch_size=8,
        in_s_channels=4,
        device=device,
        buckets=(32,),
    )

    # Two back-to-back train replays on identical input must draw distinct Philox dropout masks
    model.zero_grad(set_to_none=False)
    out1 = train_runner.step_microbatch(batch)
    assert out1 is not None
    l1 = float(out1[0].item())
    model.zero_grad(set_to_none=False)
    out2 = train_runner.step_microbatch(batch)
    assert out2 is not None
    l2 = float(out2[0].item())
    assert abs(l1 - l2) > 1e-6, f"Expected distinct stochastic dropout replays, got l1={l1}, l2={l2}"

    # A cold validation cache after resume must leave the next training draw
    # identical to the one obtained with an already captured bucket.
    model.eval()
    with torch.no_grad():
        lg_eager = model(batch["fourmomenta"], batch["scalars"], batch["mask"], batch["is_spurion"])
        before = torch.cuda.get_rng_state()
        lg_graph = eval_runner.forward(batch)
        assert torch.equal(torch.cuda.get_rng_state(), before)
        torch.testing.assert_close(lg_graph, eval_runner.forward(batch), rtol=0, atol=0)
        assert torch.equal(torch.cuda.get_rng_state(), before)
    assert lg_graph is not None
    assert float((lg_eager - lg_graph).abs().max().item()) < 1e-5
    train_runner.clear()
    eval_runner.clear()
    torch.cuda.empty_cache()
