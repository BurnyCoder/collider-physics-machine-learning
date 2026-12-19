"""TDD tests for unbiased within-macrobatch sorting, canonical length-sorted eval, prefetcher, and duplicate audit."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from collider_ml.data.datasets import (
    CSRJetDataset,
    JetCollator,
    LengthSortedBatchSampler,
    ThreadedPrefetchLoader,
    WithinMacroBatchLengthSampler,
    build_synthetic_top_dataset,
    find_train_test_duplicate_mask,
)
from collider_ml.models.baselines import UpstreamLGATrSlimWrapper
from collider_ml.models.coupled_slim import ExtendedLGATrSlim
from collider_ml.training.losses import CompositeJetLoss
from collider_ml.training.trainer import evaluate_loader


def test_within_macrobatch_length_sampler_exact_gradient_equivalence() -> None:
    """Verify within-macrobatch length sorting yields mathematically identical accumulated gradients."""
    ds = build_synthetic_top_dataset(n_jets=64, seed=7, max_constituents=36, min_constituents=8)
    collator = JetCollator(include_spurions=True, pad_to_multiple_of=8)

    torch.manual_seed(123)
    sampler = WithinMacroBatchLengthSampler(ds.jet_lengths(), micro_batch_size=8, grad_accum_steps=4, drop_last=True)
    batches = list(sampler)
    # 64 jets / 32 macro_bs = 2 macro-batches * 4 micro-batches = 8 micro-batches
    assert len(batches) == 8
    flat = [idx for b in batches for idx in b]
    assert sorted(flat) == list(range(64))

    # Each macro-batch of 4 micro-batches must be non-decreasing in constituent count
    lengths = ds.jet_lengths()
    for m in range(2):
        macro_seq = [idx for b in batches[4 * m : 4 * (m + 1)] for idx in b]
        macro_lens = lengths[macro_seq]
        assert np.all(macro_lens[:-1] <= macro_lens[1:])

    # Verify exact gradient match between sorted-within-macrobatch (8x4) and single macro-batch (32x1)
    torch.manual_seed(0)
    model_a = ExtendedLGATrSlim(
        in_s_channels=4,
        out_channels=2,
        num_blocks=2,
        hidden_v_channels=4,
        hidden_s_channels=12,
        num_heads=2,
        mlp_ratio=2,
        use_per_grade_norm=True,
        use_coupled_glu=True,
        use_pair_bias=True,
        use_class_attn=True,
        num_cls_blocks=1,
        num_cls_tokens=2,
    )
    model_b = ExtendedLGATrSlim(
        in_s_channels=4,
        out_channels=2,
        num_blocks=2,
        hidden_v_channels=4,
        hidden_s_channels=12,
        num_heads=2,
        mlp_ratio=2,
        use_per_grade_norm=True,
        use_coupled_glu=True,
        use_pair_bias=True,
        use_class_attn=True,
        num_cls_blocks=1,
        num_cls_tokens=2,
    )
    model_b.load_state_dict(model_a.state_dict())
    loss_fn = CompositeJetLoss(num_classes=2, pauc_weight=0.0)

    # Model A: 4 length-sorted micro-batches of 8 (accumulated)
    model_a.zero_grad()
    for micro_idx in batches[:4]:
        b = collator([ds[i] for i in micro_idx])
        lg = model_a(b["fourmomenta"], b["scalars"], b["mask"], b["is_spurion"])
        loss, _ = loss_fn(lg, b["labels"])
        (loss / 4.0).backward()

    # Model B: single unbucketed random-order macro-batch of the exact same 32 jets
    rng = np.random.default_rng(99)
    macro_32 = [idx for micro in batches[:4] for idx in micro]
    rng.shuffle(macro_32)
    b_full = collator([ds[i] for i in macro_32])
    model_b.zero_grad()
    lg_full = model_b(b_full["fourmomenta"], b_full["scalars"], b_full["mask"], b_full["is_spurion"])
    loss_full, _ = loss_fn(lg_full, b_full["labels"])
    loss_full.backward()

    max_diff = 0.0
    for pa, pb in zip(model_a.parameters(), model_b.parameters(), strict=True):
        if pa.grad is None and pb.grad is None:
            continue
        assert pa.grad is not None and pb.grad is not None
        max_diff = max(max_diff, float((pa.grad - pb.grad).abs().max().item()))
    assert max_diff < 1e-4, f"Accumulated gradient mismatch: {max_diff}"


def test_length_sorted_eval_matches_canonical_order_exactly() -> None:
    """Verify length-sorted evaluation restores exact canonical logits, features, and sample jets."""
    ds = build_synthetic_top_dataset(n_jets=40, seed=17, max_constituents=32, min_constituents=8)
    collator = JetCollator(include_spurions=True, pad_to_multiple_of=8)

    torch.manual_seed(5)
    model = ExtendedLGATrSlim(
        in_s_channels=4,
        out_channels=2,
        num_blocks=2,
        hidden_v_channels=4,
        hidden_s_channels=12,
        num_heads=2,
        mlp_ratio=2,
        use_per_grade_norm=True,
        use_coupled_glu=True,
        use_pair_bias=True,
        use_class_attn=True,
        num_cls_blocks=1,
        num_cls_tokens=2,
    )
    model.eval()
    loss_fn = CompositeJetLoss(num_classes=2, pauc_weight=0.0)

    seq_loader = DataLoader(ds, batch_size=8, shuffle=False, collate_fn=collator)
    sorted_loader = DataLoader(
        ds,
        batch_sampler=LengthSortedBatchSampler(ds.jet_lengths(), batch_size=8),
        collate_fn=collator,
    )

    out_seq = evaluate_loader(
        model, seq_loader, loss_fn, torch.device("cpu"), collect_features=True, max_feature_samples=16
    )
    out_srt = evaluate_loader(
        model, sorted_loader, loss_fn, torch.device("cpu"), collect_features=True, max_feature_samples=16
    )

    assert np.array_equal(out_seq["indices"], np.arange(40))
    assert np.array_equal(out_srt["indices"], np.arange(40))
    assert np.array_equal(out_seq["targets"], out_srt["targets"])
    assert np.max(np.abs(out_seq["logits"] - out_srt["logits"])) < 1e-4
    assert np.max(np.abs(out_seq["features"] - out_srt["features"])) < 1e-4
    assert np.max(np.abs(out_seq["scalar_features"] - out_srt["scalar_features"])) < 1e-4
    # Identical class-balanced canonical sample jets (4 class-0 + 4 class-1) in identical order
    seq_ids = [s["index"] for s in out_seq["samples"]]
    srt_ids = [s["index"] for s in out_srt["samples"]]
    assert seq_ids == srt_ids
    assert len(seq_ids) == 8
    sample_labels = [s["true_label"] for s in out_srt["samples"]]
    assert sample_labels.count(0) == 4 and sample_labels.count(1) == 4


def test_pad_to_multiple_of_8_invariance_on_lgatr_slim_baseline() -> None:
    """Verify sequence-length alignment padding does not alter verbatim LGATrSlim outputs."""
    ds = build_synthetic_top_dataset(n_jets=4, seed=29, max_constituents=15, min_constituents=9)
    b1 = JetCollator(include_spurions=True, pad_to_multiple_of=1)([ds[i] for i in range(4)])
    b8 = JetCollator(include_spurions=True, pad_to_multiple_of=8)([ds[i] for i in range(4)])
    assert b8["fourmomenta"].shape[1] % 8 == 0

    torch.manual_seed(0)
    model = UpstreamLGATrSlimWrapper(
        in_s_channels=4,
        out_channels=2,
        num_blocks=2,
        hidden_v_channels=4,
        hidden_s_channels=12,
        num_heads=2,
        mlp_ratio=2,
    )
    model.eval()
    with torch.no_grad():
        y1 = model(b1["fourmomenta"], b1["scalars"], b1["mask"], b1["is_spurion"])
        y8 = model(b8["fourmomenta"], b8["scalars"], b8["mask"], b8["is_spurion"])
    assert (y1 - y8).abs().max().item() < 1e-4


def test_threaded_prefetch_loader_full_early_break_and_errors() -> None:
    """Verify ThreadedPrefetchLoader yields exact batches, cleans up on break, and raises errors."""
    items = list(range(20))
    pref = ThreadedPrefetchLoader(items, prefetch_count=3)
    assert list(pref) == items

    # Early break must terminate cleanly without hanging
    seen: list[int] = []
    for x in pref:
        seen.append(x)
        if x == 3:
            break
    assert seen == [0, 1, 2, 3]

    # Worker exception must propagate to consumer
    def _failing_iter():
        yield 1
        raise RuntimeError("synthetic worker failure")

    class _FailLoader:
        def __len__(self) -> int:
            return 2

        def __iter__(self):
            return _failing_iter()

    with pytest.raises(RuntimeError, match="synthetic worker failure"):
        list(ThreadedPrefetchLoader(_FailLoader(), prefetch_count=2))


def test_find_train_test_duplicate_mask_detects_permuted_exact_duplicates() -> None:
    """Verify fast vectorized duplicate detector finds permuted copies and zero false positives."""
    tr = build_synthetic_top_dataset(n_jets=32, seed=101)
    te = build_synthetic_top_dataset(n_jets=32, seed=303)
    assert int(find_train_test_duplicate_mask(tr, te).sum()) == 0

    # Inject jet 5 from train into test index 3 with reversed constituent ordering
    s_tr, e_tr = int(tr.offsets[5]), int(tr.offsets[6])
    dup_p4 = tr.p4_flat[s_tr:e_tr][::-1].copy()
    p4_list = [te.get_p4_slice(i) for i in range(len(te))]
    p4_list[3] = dup_p4
    offsets = np.zeros(len(p4_list) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([len(a) for a in p4_list])
    te_dirty = CSRJetDataset(offsets=offsets, p4_flat=np.concatenate(p4_list, axis=0), labels=te.labels)

    mask = find_train_test_duplicate_mask(tr, te_dirty)
    assert int(mask.sum()) == 1
    assert bool(mask[3])
