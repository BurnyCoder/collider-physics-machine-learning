"""Lund-inspired rest-frame pair bias with a double-precision boost and detector ablation.

The local encoder maps all constituent pairs to a shared attention bias. It uses
a boost in FP64, then computes rest-frame pairs in FP32 or FP64. The optional
detector version changes both frame and observables. See docs/architecture.md.

https://arxiv.org/abs/2202.03772 Eq. (3), https://arxiv.org/abs/2505.03258 Eq. (11)
https://arxiv.org/abs/1807.04758 and https://arxiv.org/abs/2508.14898 §2.4
"""

from __future__ import annotations

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from collider_ml.data.lorentz import minkowski_norm_sq, rest_frame_boost_matrix


def compute_rest_frame_lund_features(
    fourmomenta: torch.Tensor,
    valid_particle_mask: torch.Tensor,
    eps: float = 1e-5,
    smooth_floors: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute five rest-frame pair features. Use GeV for dimensional inputs.

    Sum physical constituents in FP64. For a future timelike total the pure boost
    takes it to rest up to numerical safeguards. Use the logged squared pair mass,
    chord between unit three-momenta, minimum rest energy times chord, smaller
    energy share and pair energy divided by jet mass, in that order. The mass
    identity in docs/architecture.md assumes physical constituents. We set
    negative individual squared masses to zero and regularize small arguments.

    For massless pairs before offsets, m² = k_T² (1-z)/z. Smooth floors add 1 GeV²
    to mass squared and 1e-3 in the chosen units to each other feature before
    taking logs. There is no declustering tree.

    Parameters
    ----------
    fourmomenta : torch.Tensor
        Constituent + spurion 4-momenta `(E, px, py, pz)` of shape `(B, N, 4)` (physical scale).
    valid_particle_mask : torch.Tensor
        Boolean mask `(B, N)` that is True ONLY for real non-spurion, non-padded jet constituents.
    eps : float
        Numerical floor preventing log(0) or division by zero.

    Returns
    -------
    features : torch.Tensor
        Shape `(B, N, N, 5)`, FP64 for FP64 inputs and FP32 otherwise. Masked pairs are zero.
    pair_mask : torch.Tensor
        Boolean mask `(B, N, N)` that is True for valid off-diagonal constituent pairs.
    """
    b, n, _ = fourmomenta.shape
    device = fourmomenta.device

    # Promote the boost stage. This cannot recover precision already lost in storage.
    p64 = fourmomenta.to(torch.float64)
    v_mask = valid_particle_mask.to(torch.bool)
    p64_masked = p64 * v_mask.unsqueeze(-1).to(torch.float64)

    # Total jet 4-momentum P and invariant mass M_J over real constituents only
    jet_p4 = p64_masked.sum(dim=1)  # (B, 4)
    jet_m2 = minkowski_norm_sq(jet_p4).clamp(min=eps * eps)
    jet_m = torch.sqrt(jet_m2)  # (B,)

    # A pure boost takes a future timelike total to rest when safeguards are inactive.
    # FP64 reduces cancellation without undoing rounding in stored four-momenta.
    boost = rest_frame_boost_matrix(jet_p4, eps_mass=eps)  # (B, 4, 4)
    p_rest64 = torch.einsum("bij,bnj->bni", boost, p64_masked)  # (B, N, 4)

    # Single-particle rest-frame kinematics in FP64.
    e64 = p_rest64[..., 0].clamp(min=eps)  # (B, N)
    p3_64 = p_rest64[..., 1:]  # (B, N, 3)
    p_abs64 = p3_64.norm(dim=-1)  # (B, N)
    m2_self64 = (p_rest64[..., 0].square() - (p3_64 * p3_64).sum(dim=-1)).clamp(min=0.0)
    u_hat64 = p3_64 / p_abs64.unsqueeze(-1).clamp(min=1e-12)

    # Pairwise O(B*N^2) invariants in input precision (>= FP32; FP64 stays FP64!) using
    # non-negative identities for physical constituents with inactive clamps:
    #   Delta_ij^* = |u_i - u_j|_2 = 2 * sin(theta_ij^* / 2)
    #   m_ij^2     = m_i^2 + m_j^2 + 2 * (m_i^2 p_j^2 + m_j^2 p_i^2 + m_i^2 m_j^2) / (E_i E_j + p_i p_j)
    #                + p_i * p_j * (Delta_ij^*)^2
    work_dtype = torch.float64 if fourmomenta.dtype == torch.float64 else torch.float32
    e_rest = e64.to(work_dtype)
    p_abs = p_abs64.to(work_dtype)
    m2_self = m2_self64.to(work_dtype)
    u_hat = u_hat64.to(work_dtype)
    jet_m_w = jet_m.to(work_dtype)

    # Compute chord distance directly to reduce cancellation for nearby directions.
    nonzero_p3 = (p_abs > 1e-7).unsqueeze(2) & (p_abs > 1e-7).unsqueeze(1)
    delta_raw = torch.cdist(u_hat, u_hat, p=2, compute_mode="donot_use_mm_for_euclid_dist")
    delta_raw = torch.where(nonzero_p3, delta_raw, torch.zeros_like(delta_raw))
    delta_ij = delta_raw.clamp(min=eps)

    e_i = e_rest.unsqueeze(2)
    e_j = e_rest.unsqueeze(1)
    p_i = p_abs.unsqueeze(2)
    p_j = p_abs.unsqueeze(1)
    mi2 = m2_self.unsqueeze(2)
    mj2 = m2_self.unsqueeze(1)
    mass_cross = (mi2 * p_j.square() + mj2 * p_i.square() + mi2 * mj2) / (e_i * e_j + p_i * p_j).clamp(min=1e-12)
    m2_raw = (mi2 + mj2 + 2.0 * mass_cross + p_i * p_j * delta_raw.square()).clamp(min=0.0)

    # Rest-frame energy sharing, Durham-like transverse scale and pair energy fraction.
    e_min = torch.minimum(e_i, e_j)
    e_sum = (e_i + e_j).clamp(min=eps)
    if smooth_floors:
        # Heuristic offsets damp amplification of rounding near collinear configurations.
        m2_ij = m2_raw + 1.0
        delta_ij = delta_raw + 1e-3
        kt_ij = (e_min * delta_raw) + 1e-3
        z_ij = (e_min / e_sum) + 1e-3
        fe_ij = (e_sum / jet_m_w[:, None, None]) + 1e-3
    else:
        m2_ij = m2_raw.clamp(min=eps * eps)
        z_ij = (e_min / e_sum).clamp(min=eps)
        kt_ij = (e_min * delta_ij).clamp(min=eps)
        fe_ij = (e_sum / jet_m_w[:, None, None]).clamp(min=eps)

    # Stack five log-scale features
    feats = torch.stack(
        [
            torch.log(m2_ij),
            torch.log(delta_ij),
            torch.log(kt_ij),
            torch.log(z_ij),
            torch.log(fe_ij),
        ],
        dim=-1,
    )  # (B, N, N, 5)

    # Valid off-diagonal constituent pairs only (zero out diagonal, spurions, class tokens, padding)
    off_diag = ~torch.eye(n, device=device, dtype=torch.bool).unsqueeze(0)
    pair_mask = v_mask.unsqueeze(2) & v_mask.unsqueeze(1) & off_diag
    feats = torch.where(pair_mask.unsqueeze(-1), feats, torch.zeros_like(feats))
    return feats, pair_mask


def compute_lhc_detector_pair_features(
    fourmomenta: torch.Tensor,
    valid_particle_mask: torch.Tensor,
    eps: float = 1e-5,
    smooth_floors: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute a ParT-inspired detector representation in order (ln m², ln Delta, ln kT, ln z, ln fE).

    Follow ParT (https://arxiv.org/abs/2202.03772 Eq. 3) for the first four quantities
    using rapidity and periodic azimuth. The fifth uses the pair energy divided
    by the jet energy in the lab. Matching offsets across variants does not
    isolate the reference frame since the energy and angular definitions change.
    """
    b, n, _ = fourmomenta.shape
    device = fourmomenta.device
    p64 = fourmomenta.to(torch.float64)
    v_mask = valid_particle_mask.to(torch.bool)
    p64_masked = p64 * v_mask.unsqueeze(-1).to(torch.float64)

    # Compute rapidity y = 0.5 * ln((E + pz)/(E - pz)), azimuth phi, and transverse momentum pT
    e = p64_masked[..., 0].clamp(min=eps)
    px, py, pz = p64_masked[..., 1], p64_masked[..., 2], p64_masked[..., 3]
    pt = torch.sqrt((px * px + py * py).clamp(min=eps * eps))
    phi = torch.atan2(py, px)
    rap = 0.5 * torch.log(((e + pz).clamp(min=eps)) / ((e - pz).clamp(min=eps)))

    # Pairwise rapidity difference and periodic-wrapped azimuthal difference in [-pi, pi]
    dy = rap.unsqueeze(2) - rap.unsqueeze(1)
    dphi = torch.remainder(phi.unsqueeze(2) - phi.unsqueeze(1) + torch.pi, 2.0 * torch.pi) - torch.pi
    delta_raw = torch.sqrt((dy * dy + dphi * dphi).clamp(min=0.0))

    pt_min = torch.minimum(pt.unsqueeze(2), pt.unsqueeze(1))
    pt_sum = (pt.unsqueeze(2) + pt.unsqueeze(1)).clamp(min=eps)
    p_sum = p64_masked.unsqueeze(2) + p64_masked.unsqueeze(1)
    m2_raw = minkowski_norm_sq(p_sum).clamp(min=0.0)
    jet_e = (p64_masked[..., 0].sum(dim=1)).clamp(min=eps)
    fe_raw = ((e.unsqueeze(2) + e.unsqueeze(1)) / jet_e[:, None, None]).clamp(min=0.0)

    if smooth_floors:
        m2 = m2_raw + 1.0
        delta = delta_raw + 1e-3
        kt = pt_min * delta_raw + 1e-3
        z = (pt_min / pt_sum) + 1e-3
        fe = fe_raw + 1e-3
    else:
        m2 = m2_raw.clamp(min=eps * eps)
        delta = delta_raw.clamp(min=eps)
        kt = (pt_min * delta).clamp(min=eps)
        z = (pt_min / pt_sum).clamp(min=eps)
        fe = fe_raw.clamp(min=eps)

    feats = torch.stack([torch.log(m2), torch.log(delta), torch.log(kt), torch.log(z), torch.log(fe)], dim=-1)
    off_diag = ~torch.eye(n, device=device, dtype=torch.bool).unsqueeze(0)
    pair_mask = v_mask.unsqueeze(2) & v_mask.unsqueeze(1) & off_diag
    feats = torch.where(pair_mask.unsqueeze(-1), feats, torch.zeros_like(feats))
    out_dtype = torch.float64 if fourmomenta.dtype == torch.float64 else torch.float32
    return feats.to(out_dtype), pair_mask


class PairwiseAttentionBiasEncoder(nn.Module):
    """Encode a shared (B, H, N, N) bias once per forward pass.

    For finite features, zero output weights and bias give zero score correction
    at initialization. Only the final affine layer of this path can receive a data
    gradient then. Its zero weight blocks gradients to the hidden layers and its
    zero output gives zero gate gradients. See tests/test_geometry_domain.py.
    """

    def __init__(
        self,
        num_heads: int,
        mode: str = "lund_rest",
        in_features: int = 5,
        hidden_dim: int = 32,
        checkpoint_mlp: bool = True,
        smooth_floors: bool = False,
    ) -> None:
        super().__init__()
        if mode not in ("lund_rest", "lhc_part"):
            raise ValueError(f"Unsupported pairwise bias mode: {mode}")
        self.num_heads = num_heads
        self.mode = mode
        self.checkpoint_mlp = checkpoint_mlp
        self.smooth_floors = bool(smooth_floors)

        # Compact 3-layer pointwise MLP with LayerNorm & GELU over pairwise features
        self.in_norm = nn.LayerNorm(in_features)
        self.fc1 = nn.Linear(in_features, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.act = nn.GELU()
        self.fc_out = nn.Linear(hidden_dim, num_heads)

        # A zero output layer initially blocks gradients to the encoder trunk and head gates.
        nn.init.zeros_(self.fc_out.weight)
        nn.init.zeros_(self.fc_out.bias)

    def _encode_mlp(self, feats: torch.Tensor) -> torch.Tensor:
        """Apply pointwise 3-layer MLP over `(B, N, N, F)` -> `(B, N, N, H)`."""
        h = self.in_norm(feats)
        h = self.act(self.norm1(self.fc1(h)))
        h = self.act(self.norm2(self.fc2(h)))
        return self.fc_out(h)

    def forward(
        self,
        fourmomenta: torch.Tensor,
        valid_particle_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Return zero-masked shared pairwise attention bias of shape `(B, H, N, N)`."""
        with torch.no_grad():
            if self.mode == "lund_rest":
                feats, pair_mask = compute_rest_frame_lund_features(
                    fourmomenta, valid_particle_mask, smooth_floors=self.smooth_floors
                )
            else:
                feats, pair_mask = compute_lhc_detector_pair_features(
                    fourmomenta, valid_particle_mask, smooth_floors=self.smooth_floors
                )

        # Recompute hidden pair activations in backward when checkpointing is enabled.
        if self.checkpoint_mlp and self.training and torch.is_grad_enabled():
            bias = checkpoint(self._encode_mlp, feats, use_reentrant=False)
        else:
            bias = self._encode_mlp(feats)

        # Enforce exact zero bias on diagonal, spurion, class-token, and padded pairs
        bias = bias * pair_mask.unsqueeze(-1).to(bias.dtype)
        # Permute `(B, N, N, H)` -> `(B, H, N, N)` for scaled_dot_product_attention
        return bias.permute(0, 3, 1, 2).contiguous()


class LorentzKNNLocalEncoder(nn.Module):
    """Optional local aggregation over neighbors ranked by regularized pair mass.

    Inspired by the discussion following https://arxiv.org/abs/2603.08802 Table 4.
    It is a local design. Finite precision, ties in topk and the validity of the rest
    frame limit any permutation or Lorentz symmetry claim.
    """

    def __init__(self, hidden_s_channels: int, k: int = 10, pair_dim: int = 5) -> None:
        super().__init__()
        self.k = k
        self.edge_mlp = nn.Sequential(
            nn.LayerNorm(pair_dim),
            nn.Linear(pair_dim, hidden_s_channels),
            nn.GELU(),
            nn.Linear(hidden_s_channels, hidden_s_channels),
        )
        self.gate_proj = nn.Linear(hidden_s_channels, 1)
        self.out_proj = nn.Linear(hidden_s_channels, hidden_s_channels)
        # Zero-init output so local kNN starts as an identity perturbation
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, fourmomenta: torch.Tensor, valid_particle_mask: torch.Tensor) -> torch.Tensor:
        """Compute a scalar residual of shape `(B, N, C_s)` for each particle."""
        b, n, _ = fourmomenta.shape
        with torch.no_grad():
            feats, pair_mask = compute_rest_frame_lund_features(fourmomenta, valid_particle_mask)
            # Rank neighbors by invariant mass squared (channel 0 = ln m_ij^2), masking invalid pairs
            dist = torch.where(pair_mask, feats[..., 0], torch.full_like(feats[..., 0], 1e9))
            k_eff = min(self.k, max(n - 1, 1))
            _, knn_idx = torch.topk(dist, k=k_eff, dim=-1, largest=False)  # (B, N, k_eff)

        # Gather pairwise invariants and validity mask for the k nearest invariant-mass neighbors
        idx_exp = knn_idx.unsqueeze(-1).expand(b, n, k_eff, feats.shape[-1])
        knn_feats = torch.gather(feats, dim=2, index=idx_exp)  # (B, N, k_eff, 5)
        knn_valid = torch.gather(pair_mask, dim=2, index=knn_idx)  # (B, N, k_eff)

        # Learn softmax weights for valid neighbors. An empty neighborhood contributes zero before projection.
        edge_h = self.edge_mlp(knn_feats)  # (B, N, k_eff, C_s)
        logits = self.gate_proj(edge_h).squeeze(-1)  # (B, N, k_eff)
        logits = logits.masked_fill(~knn_valid, -1e9)
        weights = torch.softmax(logits, dim=-1)
        has_any = knn_valid.any(dim=-1, keepdim=True)
        weights = torch.where(has_any, weights, torch.zeros_like(weights))

        pooled = (edge_h * weights.unsqueeze(-1)).sum(dim=2)  # (B, N, C_s)
        return self.out_proj(pooled) * valid_particle_mask.unsqueeze(-1).to(pooled.dtype)
