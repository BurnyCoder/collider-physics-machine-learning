"""Synthetic fingerprint checks, permutation and padding tests, and QG particle encoding."""

from __future__ import annotations

import numpy as np
import torch

from collider_ml.data.datasets import (
    JetCollator,
    build_synthetic_top_dataset,
    compute_jet_fingerprints,
    map_pdgid_to_qg_exp,
)
from collider_ml.models.coupled_slim import ExtendedLGATrSlim


def test_distinct_synthetic_seeds_without_fingerprint_overlap() -> None:
    """These small synthetic sets are disjoint. Real Top splits overlap (results/_split_audit.json)."""
    tr = build_synthetic_top_dataset(n_jets=64, seed=101)
    va = build_synthetic_top_dataset(n_jets=64, seed=202)
    te = build_synthetic_top_dataset(n_jets=64, seed=303)
    fp_tr = compute_jet_fingerprints(tr.offsets, tr.p4_flat)
    fp_va = compute_jet_fingerprints(va.offsets, va.p4_flat)
    fp_te = compute_jet_fingerprints(te.offsets, te.p4_flat)
    assert len(fp_tr & fp_va) == 0
    assert len(fp_tr & fp_te) == 0
    assert len(fp_va & fp_te) == 0


def test_qg_exp_pdgid_strictly_merges_neutral_hadrons() -> None:
    """Verify the neutral-hadron merge and charge signs in the QG encoding."""
    # [photon, pi+, pi-, K0L, neutron, e-, e+, mu-, mu+]
    pids = np.array([22, 211, -211, 130, 2112, 11, -11, 13, -13])
    mapped = map_pdgid_to_qg_exp(pids)
    assert mapped.shape == (9, 6)
    # K0L (idx 3) and neutron (idx 4) MUST produce bit-identical QG_exp features
    assert np.array_equal(mapped[3], mapped[4])
    assert mapped[3, 2] == 1.0 and mapped[3, 5] == 0.0
    # Charge signs: pi+ (+1), pi- (-1), e- (-1), e+ (+1), mu- (-1), mu+ (+1)
    assert mapped[1, 5] == 1.0 and mapped[2, 5] == -1.0
    assert mapped[5, 5] == -1.0 and mapped[6, 5] == 1.0
    assert mapped[7, 5] == -1.0 and mapped[8, 5] == 1.0


def test_extended_lgatr_slim_permutation_and_padding_mask_invariance() -> None:
    """Check permutation and finite padding examples within a numerical tolerance."""
    torch.manual_seed(0)
    ds = build_synthetic_top_dataset(n_jets=4, seed=19, max_constituents=16, min_constituents=10)
    collator = JetCollator(include_spurions=True)
    batch = collator([ds[i] for i in range(4)])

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
    with torch.no_grad():
        for name, p in model.named_parameters():
            if any(k in name for k in ("s_to_v_gate", "v_to_s_out", "fc_out")):
                p.normal_(0.0, 0.05)
    model.eval()

    with torch.no_grad():
        y_orig = model(batch["fourmomenta"], batch["scalars"], batch["mask"], batch["is_spurion"])

        # 1. Permute token order randomly across the sequence dimension
        seq_len = batch["fourmomenta"].shape[1]
        perm = torch.randperm(seq_len)
        y_perm = model(
            batch["fourmomenta"][:, perm],
            batch["scalars"][:, perm],
            batch["mask"][:, perm],
            batch["is_spurion"][:, perm],
        )
        assert (y_orig - y_perm).abs().max().item() < 1e-4

        # 2. Append 5 extra masked-out tokens filled with huge garbage values (must NOT leak!)
        b = batch["fourmomenta"].shape[0]
        garb_p4 = torch.full((b, 5, 4), 1e5)
        garb_s = torch.full((b, 5, batch["scalars"].shape[-1]), -999.0)
        false_m = torch.zeros((b, 5), dtype=torch.bool)
        y_pad = model(
            torch.cat([batch["fourmomenta"], garb_p4], dim=1),
            torch.cat([batch["scalars"], garb_s], dim=1),
            torch.cat([batch["mask"], false_m], dim=1),
            torch.cat([batch["is_spurion"], false_m], dim=1),
        )
        assert (y_orig - y_pad).abs().max().item() < 1e-4
