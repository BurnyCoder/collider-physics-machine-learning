"""Verbatim upstream baseline wrappers (L-GATr-slim, LLoCa, ParT) and PFN Deep Sets control.

Global context:
    Reuses `heidelberg-hepml/lgatr` and `heidelberg-hepml/lloca` implementations directly
    with zero algorithmic modifications so comparisons against Track-1 extensions are
    scientifically exact and reproducible:
      - `UpstreamLGATrSlimWrapper`: `T1-B1` (2.0M exact baseline) & `T1-B2` (param-matched wider)
      - `UpstreamLLoCaWrapper`: `T1-B3` (`LLoCa-Transformer` + `LearnedPDFrames`)
      - `UpstreamParTWrapper`: `T1-B4` (`weaver-core` Particle Transformer via `lloca.backbone`)
      - `PFNBaseline`: `T1-C2` (Deep Sets / Particle Flow Network, Komiske et al. 2019)

References:
    - Petitjean et al. (2025/2026), L-GATr-slim, arXiv:2512.17011
    - Favaro et al. (2025/2026), LLoCa, arXiv:2508.14898
    - Qu, Li, Qian (2022), Particle Transformer (ParT), arXiv:2202.03772
    - Komiske, Metodiev, Thaler (2019), Energy Flow Networks / PFN, arXiv:1810.05165
"""

from __future__ import annotations

from functools import partial

import torch
from lgatr.nets.slim import LGATrSlim
from lloca.backbone.particletransformer import ParticleTransformer
from lloca.backbone.transformer import Transformer as LLoCaTransformer
from lloca.equivectors.mlp import MLPVectors
from lloca.framesnet.equi_frames import LearnedPDFrames
from lloca.framesnet.nonequi_frames import IdentityFrames
from torch import nn


class UpstreamLGATrSlimWrapper(nn.Module):
    """Verbatim wrapper around official `lgatr.nets.slim.LGATrSlim` (`T1-B1` and wider `T1-B2`).

    Global context:
        Prepends 1 zero-vector global token with scalar flag `1.0`, scales physical constituents
        by `1 / units` (leaving spurions at unit scale), and runs unmodified `LGATrSlim`.
        Note: explicitly sets `mlp_ratio=4` (unlike `lgatr` library default `2`) to match the
        published 2.0M-parameter `L-GATr-slim` Top Tagging baseline (arXiv:2512.17011).
    """

    def __init__(
        self,
        in_s_channels: int,
        out_channels: int,
        num_blocks: int = 12,
        hidden_v_channels: int = 32,
        hidden_s_channels: int = 96,
        num_heads: int = 8,
        mlp_ratio: int = 4,
        dropout_prob: float | None = None,
        units: float = 20.0,
        checkpoint_blocks: bool = False,
    ) -> None:
        super().__init__()
        self.units = units
        self.net = LGATrSlim(
            num_blocks=num_blocks,
            in_v_channels=1,
            out_v_channels=0,
            hidden_v_channels=hidden_v_channels,
            in_s_channels=in_s_channels + 1,  # +1 for global-token indicator flag
            out_s_channels=out_channels,
            hidden_s_channels=hidden_s_channels,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout_prob=dropout_prob,
            checkpoint_blocks=checkpoint_blocks,
        )

    def forward(
        self,
        fourmomenta: torch.Tensor,
        scalars: torch.Tensor,
        mask: torch.Tensor,
        is_spurion: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run verbatim `LGATrSlim` on raw 4-momenta `(B, N, 4)` + scalars `(B, N, C_in)`."""
        b, n, _ = fourmomenta.shape
        device, dtype = fourmomenta.device, fourmomenta.dtype

        scale = torch.where(is_spurion.unsqueeze(-1), 1.0, 1.0 / self.units).to(dtype)
        # Public LGATrSlim API expects vectors shape `(..., items, in_v_channels, 4)`
        vectors = (fourmomenta * scale).unsqueeze(-2)  # (B, N, 1, 4)

        zero_v = torch.zeros(b, 1, 1, 4, device=device, dtype=dtype)
        vectors_in = torch.cat([zero_v, vectors], dim=1)

        scalars_in = torch.zeros(b, n + 1, scalars.shape[-1] + 1, device=device, dtype=dtype)
        scalars_in[:, 1:, :-1] = scalars
        scalars_in[:, 0, -1] = 1.0

        full_mask = torch.cat([torch.ones(b, 1, device=device, dtype=torch.bool), mask], dim=1)
        attn_mask = full_mask[:, None, None, :]

        if not return_features:
            _, out_s = self.net(vectors_in, scalars_in, attn_mask=attn_mask)
            return out_s[:, 0]

        # Capture pre-readout global-token scalar representation `h_s[:, 0]` for linear probing
        captured: dict[str, torch.Tensor] = {}

        def _hook(_mod, inputs, _out):
            captured["h_s"] = inputs[1][:, 0].detach()

        handle = self.net.linear_out.register_forward_hook(_hook)
        try:
            _, out_s = self.net(vectors_in, scalars_in, attn_mask=attn_mask)
        finally:
            handle.remove()
        return out_s[:, 0], captured["h_s"]


class UpstreamLLoCaWrapper(nn.Module):
    """Verbatim wrapper around `lloca` (`LearnedPDFrames` + `LLoCaTransformer`, `T1-B3`).

    Global context:
        Uses `lloca.framesnet.equi_frames.LearnedPDFrames` with `MLPVectors` to predict
        per-particle Lorentz local frames on packed valid tokens, canonicalizes 4-momenta
        into local frames, and runs `lloca.backbone.transformer.Transformer` with
        `attn_reps` preserving exact Lorentz equivariance (Favaro et al. arXiv:2508.14898).
    """

    def __init__(
        self,
        in_s_channels: int,
        out_channels: int,
        num_blocks: int = 8,
        num_heads: int = 8,
        attn_reps: str = "8x0n+2x1n",
        equiv_hidden: int = 64,
        units: float = 20.0,
        checkpoint_blocks: bool = False,
    ) -> None:
        super().__init__()
        self.units = units
        equiv_factory = partial(
            MLPVectors,
            num_scalars=in_s_channels,
            hidden_channels=equiv_hidden,
            num_layers_mlp=2,
            include_edges=True,
        )
        self.framesnet = LearnedPDFrames(
            equivectors=equiv_factory,
            gamma_max=5.0,
            gamma_hardness=1.0,
            mass_reg=1e-3,
        )
        # Local canonicalized 4-momentum (4 dims) + scalar inputs
        self.backbone = LLoCaTransformer(
            in_channels=4 + in_s_channels,
            attn_reps=attn_reps,
            out_channels=128,
            num_blocks=num_blocks,
            num_heads=num_heads,
            checkpoint_blocks=checkpoint_blocks,
            preserve_variance=True,
        )
        self.head_norm = nn.LayerNorm(128)
        self.head = nn.Linear(128, out_channels)

    def forward(
        self,
        fourmomenta: torch.Tensor,
        scalars: torch.Tensor,
        mask: torch.Tensor,
        is_spurion: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run `LearnedPDFrames` + `LLoCaTransformer` with masked mean pooling."""
        scale = torch.where(is_spurion.unsqueeze(-1), 1.0, 1.0 / self.units).to(fourmomenta.dtype)
        p4_scaled = fourmomenta * scale

        # Compute reference jet 4-momentum over real constituents for variance preservation
        valid_part = (mask & (~is_spurion)).unsqueeze(-1).to(p4_scaled.dtype)
        p_ref = (p4_scaled * valid_part).sum(dim=1)  # (B, 4)

        # Ensure padded tokens have safe timelike dummy 4-momentum before framesnet, masked out in attention
        safe_p4 = torch.where(
            mask.unsqueeze(-1),
            p4_scaled,
            torch.tensor([1.0, 0.0, 0.0, 0.0], device=p4_scaled.device, dtype=p4_scaled.dtype),
        )
        # Initialize LLoCa's EquiEdgeConv edge standardization statistics on the first forward batch
        eq_block = getattr(self.framesnet.equivectors, "block", None)
        if eq_block is not None and getattr(eq_block, "include_edges", False) and not bool(eq_block.edge_inited):
            from lloca.equivectors.mlp import get_edge_index_and_batch

            edge_idx, _, _ = get_edge_index_and_batch(safe_p4, ptr=None)
            eq_block.init_standardization(safe_p4, edge_idx)
        frames = self.framesnet(safe_p4, scalars=scalars)
        # Canonicalize particle 4-momenta into their predicted local frames: p_local = L^{-1} p
        p_local = torch.einsum("bnij,bnj->bni", frames.inv, safe_p4)
        inputs = torch.cat([p_local, scalars], dim=-1) * mask.unsqueeze(-1).to(p_local.dtype)

        attn_mask = mask[:, None, None, :]
        h = self.backbone(inputs, frames=frames, p_ref=p_ref, attn_mask=attn_mask)

        # Masked mean pooling over valid tokens
        m_f = mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
        pooled = self.head_norm(pooled)
        logits = self.head(pooled)
        return (logits, pooled) if return_features else logits


class UpstreamParTWrapper(nn.Module):
    """Verbatim wrapper around `weaver-core` Particle Transformer (`T1-B4`, Qu et al. 2022).

    Global context:
        Uses `lloca.backbone.particletransformer.ParticleTransformer` with `IdentityFrames()`
        (exact unmodified non-equivariant ParT with LHC pairwise biases and CaiT class attention).
        NOTE: Converts our `(E, px, py, pz)` 4-momenta to ParT's `(px, py, pz, E)` channel order!
    """

    expects_batch_dict = True

    def __init__(
        self,
        input_dim: int = 7,
        num_classes: int = 2,
        embed_dim: int = 128,
        num_layers: int = 8,
        num_cls_layers: int = 2,
        num_heads: int = 8,
        checkpoint_blocks: bool = False,
    ) -> None:
        super().__init__()
        self.framesnet = IdentityFrames()
        self.part = ParticleTransformer(
            input_dim=input_dim,
            attn_reps=f"{embed_dim // num_heads}x0n",
            num_classes=num_classes,
            pair_input_dim=4,
            pair_input_type="pp",
            embed_dims=[128, 512, embed_dim],
            pair_embed_dims=[64, 64, 64],
            num_heads=num_heads,
            num_layers=num_layers,
            num_cls_layers=num_cls_layers,
            fc_params=[],
            trim=False,
            preserve_variance=False,
            checkpoint_blocks=checkpoint_blocks,
        )

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run verbatim ParT on detector-frame constituent features `(B, N, F)` and `(px, py, pz, E)`."""
        det_part = batch["det_part"]  # (B, N, 7)
        if "part_extra" in batch:
            x_in = torch.cat([det_part, batch["part_extra"]], dim=-1)
        else:
            x_in = det_part
        part_p4 = batch["part_p4"]  # (B, N, 4) in (E, px, py, pz)
        part_mask = batch["part_mask"]  # (B, N) bool

        # Reorder (E, px, py, pz) -> ParT's expected (px, py, pz, E) along dim=1
        v_xyze = part_p4[..., [1, 2, 3, 0]].transpose(1, 2).contiguous()  # (B, 4, N)
        x_ch = x_in.transpose(1, 2).contiguous()  # (B, F, N)
        m_ch = part_mask.unsqueeze(1)  # (B, 1, N)
        frames = self.framesnet(part_p4)

        if not return_features:
            return self.part(x_ch, frames=frames, v=v_xyze, mask=m_ch)

        # Extract pre-classifier aggregated class token via internal methods
        self.part.attention.prepare_frames(frames)
        enc, pad_mask = self.part._forward_encoder(x_ch, v=v_xyze, mask=m_ch)
        x_cls = self.part._forward_aggregator(enc, pad_mask)
        logits = self.part.fc(x_cls) if self.part.fc is not None else x_cls
        return logits, x_cls


class PFNBaseline(nn.Module):
    """Particle Flow Network / Deep Sets fast control baseline (`T1-C2`, Komiske et al. 2019).

    Global context:
        Permutation-invariant per-particle MLP `Phi` + masked sum pooling + jet-level MLP `F`.
        Trains in under 3 minutes on RTX 5070 to establish the classic non-attention lower bound.
    Ref: Komiske, Metodiev, Thaler (2019), arXiv:1810.05165.
    """

    expects_batch_dict = True

    def __init__(
        self,
        input_dim: int = 7,
        num_classes: int = 2,
        phi_sizes: tuple[int, ...] = (100, 100, 128),
        f_sizes: tuple[int, ...] = (100, 100, 100),
    ) -> None:
        super().__init__()
        phi_layers: list[nn.Module] = []
        d_in = input_dim
        for d_out in phi_sizes:
            phi_layers.extend([nn.Linear(d_in, d_out), nn.ReLU()])
            d_in = d_out
        self.phi = nn.Sequential(*phi_layers)

        f_layers: list[nn.Module] = []
        for d_out in f_sizes:
            f_layers.extend([nn.Linear(d_in, d_out), nn.ReLU()])
            d_in = d_out
        self.f_net = nn.Sequential(*f_layers)
        self.head = nn.Linear(d_in, num_classes)

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Compute `F(sum_i mask_i * Phi(x_i))`."""
        x = batch["det_part"]
        if "part_extra" in batch:
            x = torch.cat([x, batch["part_extra"]], dim=-1)
        m = batch["part_mask"].unsqueeze(-1).to(x.dtype)
        h = self.phi(x) * m
        pooled = h.sum(dim=1)
        feat = self.f_net(pooled)
        logits = self.head(feat)
        return (logits, feat) if return_features else logits
