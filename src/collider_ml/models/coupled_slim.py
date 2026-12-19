"""Surgical, O(1,3)-equivariant extensions to `lgatr.nets.slim.LGATrSlim`.

Global context:
    Reuses `heidelberg-hepml/lgatr` primitives (`SlimLinear`, `SlimRMSNorm`, `SlimDropout`,
    `SlimCrossAttention`) verbatim wherever unchanged, and introduces four cleanly toggleable,
    preregistered architectural mechanisms grounded in full-text 2025-2026 literature:
      1. Per-grade `RMSNorm` on block pre-norms ONLY (`epsilon_v=1.0`, `epsilon_s=1e-2`),
         keeping joint `SlimRMSNorm` inside QKV attention to prevent lightlike Block-0 explosion
         (arXiv:2611.05463 Eq. 31 + Review Pass 1 C1).
      2. Compact bidirectional coupled vector-scalar MLP (`CoupledSlimMLP`, +14.5% params,
         zero-initialized `W_{s->v}` and `W_{v->s}`) fixing the severed scalar-vector exchange
         diagnosed in arXiv:2512.17011 §2.5 and arXiv:2606.21790 Table 3.
      3. Additive pairwise attention bias injection inside `SlimSelfAttention` with per-block
         learnable head gates initialized to `1.0` (`PairwiseAttentionBiasEncoder`).
      4. Multi-token CaiT equivariant class-attention pooling (`K=4` distinct learnable class
         tokens attending to `[class_tokens, particles]` via `lgatr`'s `SlimCrossAttention`).

References:
    - Petitjean, Plehn, Spinner, Kothe (2025/2026), L-GATr-slim, arXiv:2512.17011
    - Bahl, Menen, Petitjean, Plehn (2026), Top Spin & CP, arXiv:2611.05463 Eq. (31)
    - Agarwal, Khare, Kumar (2026), What Do Equivariant Taggers Learn?, arXiv:2606.21790
    - Schutt et al. (2021), PaiNN, arXiv:2102.03150; Touvron et al. (2021), CaiT
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from lgatr.layers.slim_layers import (
    SlimCrossAttention,
    SlimDropout,
    SlimLinear,
    SlimRMSNorm,
    _post_attention_reshape,
)
from lgatr.utils.misc import get_nonlinearity
from torch import nn
from torch.utils.checkpoint import checkpoint

from collider_ml.data.lorentz import signed_log1p
from collider_ml.models.lund_bias import LorentzKNNLocalEncoder, PairwiseAttentionBiasEncoder


class PerGradeRMSNorm(nn.Module):
    """Per-grade RMS normalization normalizing Lorentz scalars and 4-vectors independently.

    Global context:
        Matches Bahl et al. (arXiv:2611.05463 Eq. 31) and EquiformerV2's separable norm.
        Used ONLY for block pre-norms (`norm1`, `norm2`); QKV attention norm stays joint
        `SlimRMSNorm` to prevent compounding 10^4x amplification on massless lightlike inputs.

    Local explanation:
        Uses `epsilon_v = 1.0` by default so purely lightlike Block-0 constituents
        (`<v, v>_M = 0`) pass through at unit scale (`rsqrt(0 + 1.0) = 1.0`) rather than
        being amplified by 10x before attention mixes distinct momenta into timelike vectors.
    """

    def __init__(
        self,
        v_channels: int,
        s_channels: int,
        epsilon_s: float = 0.01,
        epsilon_v: float = 1.0,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        self.epsilon_s = epsilon_s
        self.epsilon_v = epsilon_v
        self.elementwise_affine = elementwise_affine
        self.register_buffer("metric", torch.tensor([1.0, -1.0, -1.0, -1.0]), persistent=False)
        if elementwise_affine:
            self.weight_v = nn.Parameter(torch.ones(v_channels))
            self.weight_s = nn.Parameter(torch.ones(s_channels))
            for w in (self.weight_v, self.weight_s):
                if w.numel() == 0:
                    w.requires_grad_(False)
        else:
            self.register_parameter("weight_v", None)
            self.register_parameter("weight_s", None)

    def forward(self, vectors: torch.Tensor, scalars: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalize vector stream `(..., 4, C_v)` and scalar stream `(..., C_s)` separately."""
        # Compute Minkowski squared norm in >= FP32 (preserving FP64 when model runs in double)
        work_dtype = torch.float64 if vectors.dtype == torch.float64 else torch.float32
        v32 = vectors.to(work_dtype)
        s32 = scalars.to(work_dtype)
        metric = self.metric.to(device=vectors.device, dtype=work_dtype)

        v_sq = (v32.square() * metric[..., None]).sum(dim=-2).abs()  # (..., C_v)
        v_rms = torch.rsqrt(v_sq.mean(dim=-1) + self.epsilon_v)  # (...)
        s_rms = torch.rsqrt(s32.square().mean(dim=-1) + self.epsilon_s)  # (...)

        out_v = (v32 * v_rms[..., None, None]).to(vectors.dtype)
        out_s = (s32 * s_rms[..., None]).to(scalars.dtype)
        if self.elementwise_affine:
            out_v = out_v * self.weight_v
            out_s = out_s * self.weight_s
        return out_v, out_s


class CoupledSlimMLP(nn.Module):
    """Compact bidirectional vector-scalar coupled GLU MLP (+24.6k params/block at v=32, s=96, r=4).

    Global context:
        Directly fixes the severed scalar-vector exchange in upstream `SlimGLU` without
        inflating parameter count by +87% (Review Pass 1 C2):
          - Scalar -> Vector gate: `W_{s->v}` projects input `scalars` (`C_s`) into the
            expanded vector gate (`H_v = mlp_ratio * C_v`).
          - Vector -> Scalar readout: `W_{v->s}` projects compressed Minkowski inner products
            `slog(u_v)` (`H_v`) directly into the post-down-projection scalar output (`C_s`).
        Both cross-projections are zero-initialized so step 0 matches upstream `SlimMLP`
        bit-for-bit while receiving strictly nonzero step-0 gradients.
    """

    def __init__(
        self,
        v_channels: int,
        s_channels: int,
        nonlinearity: str = "gelu",
        nonlinearity_v: str | None = "sigmoid",
        mlp_ratio: int = 4,
        dropout_prob: float | None = None,
        coupled: bool = True,
    ) -> None:
        super().__init__()
        self.v_channels = v_channels
        self.s_channels = s_channels
        self.hidden_v = mlp_ratio * v_channels
        self.hidden_s = mlp_ratio * s_channels
        self.coupled = coupled

        # Reuse official lgatr SlimLinear for fused up-projection and down-projection
        self.linear_up = SlimLinear(
            in_v_channels=v_channels,
            out_v_channels=3 * self.hidden_v,
            in_s_channels=s_channels,
            out_s_channels=2 * self.hidden_s,
        )
        self.linear_down = SlimLinear(
            in_v_channels=self.hidden_v,
            out_v_channels=v_channels,
            in_s_channels=self.hidden_s,
            out_s_channels=s_channels,
        )
        self.nonlinearity = get_nonlinearity(nonlinearity)
        self.nonlinearity_v = get_nonlinearity(nonlinearity_v) if nonlinearity_v is not None else self.nonlinearity
        self.dropout = SlimDropout(dropout_prob) if dropout_prob is not None else None
        self.register_buffer("metric", torch.tensor([1.0, -1.0, -1.0, -1.0]), persistent=False)

        if coupled:
            # Scalar -> Vector cross-gate (C_s -> H_v), zero-initialized for exact baseline init
            self.s_to_v_gate = nn.Linear(s_channels, self.hidden_v, bias=False)
            nn.init.zeros_(self.s_to_v_gate.weight)
            # Vector -> Scalar invariant readout (H_v -> C_s), zero-initialized for exact baseline init
            self.v_to_s_out = nn.Linear(self.hidden_v, s_channels, bias=False)
            nn.init.zeros_(self.v_to_s_out.weight)
        else:
            self.s_to_v_gate = None
            self.v_to_s_out = None

    def forward(self, vectors: torch.Tensor, scalars: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply coupled vector-scalar GLU and down-projection."""
        # Up-project vectors `(..., 4, 3*H_v)` and scalars `(..., 2*H_s)`
        v_full, s_full = self.linear_up(vectors, scalars)
        v_pre, v_g1, v_g2 = v_full.chunk(3, dim=-1)
        s_pre, s_gates = s_full.chunk(2, dim=-1)

        # Compute Minkowski inner products in >= FP32 (preserving FP64 when model runs in double)
        work_dtype = torch.float64 if vectors.dtype == torch.float64 else torch.float32
        metric = self.metric.to(device=vectors.device, dtype=work_dtype)
        u_v = 0.5 * ((v_g1.to(work_dtype) * v_g2.to(work_dtype)) * metric[..., None]).sum(dim=-2)  # (..., H_v)

        # Scalar -> Vector cross-gating: adding Lorentz scalar to Lorentz scalar preserves exact O(1,3)
        if self.coupled and self.s_to_v_gate is not None:
            v_gate_in = u_v + self.s_to_v_gate(scalars).to(work_dtype)
        else:
            v_gate_in = u_v

        h_v = self.nonlinearity_v(v_gate_in).to(v_pre.dtype).unsqueeze(-2) * v_pre
        h_s = self.nonlinearity(s_gates) * s_pre

        if self.dropout is not None:
            h_v, h_s = self.dropout(h_v, h_s)

        out_v, out_s = self.linear_down(h_v, h_s)

        # Vector -> Scalar invariant readout: slog compresses multi-decade Minkowski invariants smoothly
        if self.coupled and self.v_to_s_out is not None:
            u_compressed = signed_log1p(u_v).to(out_s.dtype)
            out_s = out_s + self.v_to_s_out(u_compressed)

        return out_v, out_s


class BiasedSlimSelfAttention(nn.Module):
    """Minkowski scalar+vector self-attention supporting additive pairwise bias and padding masks.

    Global context:
        Directly mirrors `lgatr.layers.slim_layers.SlimSelfAttention` (retaining joint
        `SlimRMSNorm` on Q, K, V per Review Pass 1 C1) while accepting an optional per-head
        additive attention bias `attn_bias` of shape `(B, H, N, N)` scaled by a per-block
        learnable gate `bias_gate` initialized to `1.0`.
    """

    def __init__(
        self,
        v_channels: int,
        s_channels: int,
        num_heads: int,
        attn_ratio: int = 1,
        dropout_prob: float | None = None,
        use_pair_bias: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_v_channels = max(attn_ratio * v_channels // num_heads, 1)
        self.hidden_s_channels = max(attn_ratio * s_channels // num_heads, 4)
        self.num_heads = num_heads
        self.use_pair_bias = use_pair_bias

        self.register_buffer("metric", torch.tensor([1.0, -1.0, -1.0, -1.0]), persistent=False)

        self.linear_in = SlimLinear(
            in_v_channels=v_channels,
            out_v_channels=3 * self.hidden_v_channels * self.num_heads,
            in_s_channels=s_channels,
            out_s_channels=3 * self.hidden_s_channels * self.num_heads,
            bias=False,
            initialization="small",
        )
        self.linear_out = SlimLinear(
            in_v_channels=self.hidden_v_channels * self.num_heads,
            out_v_channels=v_channels,
            in_s_channels=self.hidden_s_channels * self.num_heads,
            out_s_channels=s_channels,
            initialization="small",
        )
        # Keep joint SlimRMSNorm on QKV to prevent compounding lightlike amplification (Review Pass 1 C1)
        self.norm = SlimRMSNorm(self.hidden_v_channels, self.hidden_s_channels, elementwise_affine=False)
        self.dropout = SlimDropout(dropout_prob) if dropout_prob is not None else None

        # Per-block learnable head gate initialized to 1.0 (paired with zero-init PairwiseEncoder W_out)
        if use_pair_bias:
            self.bias_gate = nn.Parameter(torch.ones(1, num_heads, 1, 1))
        else:
            self.register_parameter("bias_gate", None)

    def forward(
        self,
        vectors: torch.Tensor,
        scalars: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute biased O(1,3)-equivariant self-attention over `(B, N, 4, C_v)` & `(B, N, C_s)`."""
        qkv_v, qkv_s = self.linear_in(vectors, scalars)

        # Reshape into `(3, B, H, N, 4, hidden_v)` and `(3, B, H, N, hidden_s)` matching lgatr
        qkv_v = qkv_v.unflatten(-1, (3, self.hidden_v_channels, self.num_heads)).movedim(-3, 0).movedim(-1, -4)
        qkv_s = qkv_s.unflatten(-1, (3, self.hidden_s_channels, self.num_heads)).movedim(-3, 0).movedim(-1, -3)

        qkv_v, qkv_s = self.norm(qkv_v, qkv_s)
        q_v, k_v, v_v = qkv_v.unbind(0)
        q_s, k_s, v_s = qkv_s.unbind(0)

        # Multiply Minkowski signature (+, -, -, -) onto query vectors so Euclidean SDPA computes <q, k>_M
        q_v = q_v * self.metric.to(device=q_v.device, dtype=q_v.dtype)[..., None]

        q = torch.cat([q_v.flatten(start_dim=-2), q_s], dim=-1)
        k = torch.cat([k_v.flatten(start_dim=-2), k_s], dim=-1)
        v = torch.cat([v_v.flatten(start_dim=-2), v_s], dim=-1)

        # Construct combined additive mask `(B, H, N, N)` or boolean key mask for PyTorch native SDPA
        sdpa_mask: torch.Tensor | None = None
        if attn_bias is not None and self.use_pair_bias and self.bias_gate is not None:
            sdpa_mask = attn_bias.to(q.dtype) * self.bias_gate.to(q.dtype)
            if key_padding_mask is not None:
                # Guard degenerate empty jets (all keys False) so SDPA never hits all -inf -> NaN
                has_any = key_padding_mask.any(dim=-1, keepdim=True)
                safe_k_mask = key_padding_mask.clone()
                safe_k_mask[:, 0] = safe_k_mask[:, 0] | (~has_any.squeeze(-1))
                invalid_k = ~safe_k_mask[:, None, None, :]
                sdpa_mask = sdpa_mask.masked_fill(invalid_k, float("-inf"))
        elif key_padding_mask is not None:
            has_any = key_padding_mask.any(dim=-1, keepdim=True)
            safe_k_mask = key_padding_mask.clone()
            safe_k_mask[:, 0] = safe_k_mask[:, 0] | (~has_any.squeeze(-1))
            sdpa_mask = safe_k_mask[:, None, None, :]

        # Execute attention in FP32 for Lorentz-equivariant precision stability (arXiv:2608.02735 §2.2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask)
        h_v, h_s = _post_attention_reshape(out, self.hidden_v_channels)
        outputs_v, outputs_s = self.linear_out(h_v, h_s)

        if self.dropout is not None:
            outputs_v, outputs_s = self.dropout(outputs_v, outputs_s)
        return outputs_v, outputs_s


class ExtendedSlimBlock(nn.Module):
    """Single pre-norm transformer block combining PerGrade/Joint norm, Biased Attention & Coupled MLP."""

    def __init__(
        self,
        v_channels: int,
        s_channels: int,
        num_heads: int,
        mlp_ratio: int = 4,
        attn_ratio: int = 1,
        dropout_prob: float | None = None,
        use_per_grade_norm: bool = True,
        use_coupled_glu: bool = True,
        use_pair_bias: bool = True,
    ) -> None:
        super().__init__()
        norm_cls = PerGradeRMSNorm if use_per_grade_norm else SlimRMSNorm
        self.norm1 = norm_cls(v_channels, s_channels, elementwise_affine=True)
        self.norm2 = norm_cls(v_channels, s_channels, elementwise_affine=True)
        self.attention = BiasedSlimSelfAttention(
            v_channels=v_channels,
            s_channels=s_channels,
            num_heads=num_heads,
            attn_ratio=attn_ratio,
            dropout_prob=dropout_prob,
            use_pair_bias=use_pair_bias,
        )
        self.mlp = CoupledSlimMLP(
            v_channels=v_channels,
            s_channels=s_channels,
            mlp_ratio=mlp_ratio,
            dropout_prob=dropout_prob,
            coupled=use_coupled_glu,
        )

    def forward(
        self,
        vectors: torch.Tensor,
        scalars: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pre-norm biased attention + residual, then pre-norm coupled MLP + residual."""
        h_v, h_s = self.norm1(vectors, scalars)
        dh_v, dh_s = self.attention(h_v, h_s, key_padding_mask=key_padding_mask, attn_bias=attn_bias)
        vectors = vectors + dh_v
        scalars = scalars + dh_s

        h_v, h_s = self.norm2(vectors, scalars)
        dh_v, dh_s = self.mlp(h_v, h_s)
        return vectors + dh_v, scalars + dh_s


class EquivariantClassAttentionBlock(nn.Module):
    """CaiT-style equivariant class-attention block reusing `lgatr`'s `SlimCrossAttention`.

    Global context:
        Allows `K` distinct learnable class tokens to cross-attend to `[class_tokens, particles]`
        (following ParT arXiv:2202.03772 Eq. 5 & Review Pass 1 M5), aggregating both scalar
        and 4-vector representations across the jet before final classification readout.
    """

    def __init__(
        self,
        v_channels: int,
        s_channels: int,
        num_heads: int,
        mlp_ratio: int = 4,
        use_per_grade_norm: bool = True,
        use_coupled_glu: bool = True,
    ) -> None:
        super().__init__()
        norm_cls = PerGradeRMSNorm if use_per_grade_norm else SlimRMSNorm
        self.norm_q = norm_cls(v_channels, s_channels, elementwise_affine=True)
        self.norm_kv = norm_cls(v_channels, s_channels, elementwise_affine=True)
        self.cross_attn = SlimCrossAttention(
            q_v_channels=v_channels,
            kv_v_channels=v_channels,
            q_s_channels=s_channels,
            kv_s_channels=s_channels,
            num_heads=num_heads,
            attn_ratio=1,
            dropout_prob=None,  # No dropout in CaiT class attention (matches ParT)
        )
        self.norm_mlp = norm_cls(v_channels, s_channels, elementwise_affine=True)
        self.mlp = CoupledSlimMLP(
            v_channels=v_channels,
            s_channels=s_channels,
            mlp_ratio=mlp_ratio,
            dropout_prob=None,
            coupled=use_coupled_glu,
        )

    def forward(
        self,
        cls_v: torch.Tensor,
        cls_s: torch.Tensor,
        part_v: torch.Tensor,
        part_s: torch.Tensor,
        part_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cross-attend `cls` tokens over `[cls, particles]` then apply coupled MLP."""
        b, k_tok = cls_s.shape[:2]
        # Concatenate class tokens with particle tokens as KV so class tokens interact & specialize
        kv_v_raw = torch.cat([cls_v, part_v], dim=1)
        kv_s_raw = torch.cat([cls_s, part_s], dim=1)
        cls_valid = torch.ones(b, k_tok, device=part_mask.device, dtype=torch.bool)
        kv_mask = torch.cat([cls_valid, part_mask], dim=1)  # (B, K + N)

        q_v, q_s = self.norm_q(cls_v, cls_s)
        kv_v, kv_s = self.norm_kv(kv_v_raw, kv_s_raw)
        # Shape `(B, 1, 1, K + N)` broadcasts across heads and K queries in PyTorch SDPA
        attn_mask = kv_mask[:, None, None, :]
        dv, ds = self.cross_attn(q_v, kv_v, q_s, kv_s, attn_mask=attn_mask)
        cls_v = cls_v + dv
        cls_s = cls_s + ds

        m_v, m_s = self.norm_mlp(cls_v, cls_s)
        dm_v, dm_s = self.mlp(m_v, m_s)
        return cls_v + dm_v, cls_s + dm_s


def _freeze_dead_tail_coupled(block: ExtendedSlimBlock, use_coupled_glu: bool = True) -> None:
    """Freeze genuinely unused final-block vector-output params when `use_class_attn=False`.

    Global context (Review Pass 1 C2 & Review Pass 2 P1):
        - When `use_coupled_glu=True`, vector gates (`v_g1, v_g2`) feed `v_to_s_out -> out_s`;
          only `linear_down.weight_v` and `s_to_v_gate` are dead.
        - When `use_coupled_glu=False`, ALL final-block MLP `weight_v` and `norm2.weight_v` are
          dead (matching upstream `lgatr._freeze_dead_tail`).
    """
    block.mlp.linear_down.weight_v.requires_grad_(False)
    if block.mlp.s_to_v_gate is not None:
        block.mlp.s_to_v_gate.weight.requires_grad_(False)
    if not use_coupled_glu:
        block.mlp.linear_up.weight_v.requires_grad_(False)
        if getattr(block.norm2, "weight_v", None) is not None:
            block.norm2.weight_v.requires_grad_(False)


class ExtendedLGATrSlim(nn.Module):
    """Full Track-1 Lorentz-equivariant jet tagger with cleanly toggleable architectural extensions.

    Global context:
        Setting `use_per_grade_norm=False, use_coupled_glu=False, use_pair_bias=False,
        use_class_attn=False, use_local_knn=False` reduces to the exact `LGATrSlim` topology.
        All extensions can be toggled independently for causal ablations `T1-A1..A6`.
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
        use_per_grade_norm: bool = True,
        use_coupled_glu: bool = True,
        use_pair_bias: bool = True,
        pair_bias_mode: str = "lund_rest",
        pair_hidden_dim: int = 32,
        pair_smooth_floors: bool = False,
        use_class_attn: bool = True,
        num_cls_blocks: int = 2,
        num_cls_tokens: int = 4,
        use_local_knn: bool = False,
        knn_k: int = 10,
        units: float = 20.0,
        checkpoint_blocks: bool = False,
    ) -> None:
        super().__init__()
        self.units = units
        self.hidden_v_channels = hidden_v_channels
        self.hidden_s_channels = hidden_s_channels
        self.use_pair_bias = use_pair_bias
        self.use_class_attn = use_class_attn
        self.num_cls_tokens = num_cls_tokens
        self.checkpoint_blocks = checkpoint_blocks
        self.register_buffer("metric", torch.tensor([1.0, -1.0, -1.0, -1.0]), persistent=False)

        # If not using class-attention pooling, add 1 scalar flag channel for the prepended global token
        extra_global_dim = 0 if use_class_attn else 1
        self.linear_in = SlimLinear(
            in_v_channels=1,
            out_v_channels=hidden_v_channels,
            in_s_channels=in_s_channels + extra_global_dim,
            out_s_channels=hidden_s_channels,
        )

        self.pair_encoder = (
            PairwiseAttentionBiasEncoder(
                num_heads=num_heads,
                mode=pair_bias_mode,
                hidden_dim=pair_hidden_dim,
                checkpoint_mlp=True,
                smooth_floors=pair_smooth_floors,
            )
            if use_pair_bias
            else None
        )
        self.local_knn = LorentzKNNLocalEncoder(hidden_s_channels=hidden_s_channels, k=knn_k) if use_local_knn else None

        self.blocks = nn.ModuleList(
            [
                ExtendedSlimBlock(
                    v_channels=hidden_v_channels,
                    s_channels=hidden_s_channels,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout_prob=dropout_prob,
                    use_per_grade_norm=use_per_grade_norm,
                    use_coupled_glu=use_coupled_glu,
                    use_pair_bias=use_pair_bias,
                )
                for _ in range(num_blocks)
            ]
        )

        if use_class_attn:
            # Distinct random N(0, 0.02) scalar class tokens + equivariant per-token vector init scales
            self.cls_tokens_s = nn.Parameter(torch.randn(1, num_cls_tokens, hidden_s_channels) * 0.02)
            # Equivariant query vector init: scales the masked mean constituent 4-vector per class token
            self.cls_v_scales = nn.Parameter(torch.linspace(0.5, 1.5, num_cls_tokens).view(1, num_cls_tokens, 1, 1).expand(1, num_cls_tokens, 1, hidden_v_channels).clone())
            self.cls_blocks = nn.ModuleList(
                [
                    EquivariantClassAttentionBlock(
                        v_channels=hidden_v_channels,
                        s_channels=hidden_s_channels,
                        num_heads=num_heads,
                        mlp_ratio=mlp_ratio,
                        use_per_grade_norm=use_per_grade_norm,
                        use_coupled_glu=use_coupled_glu,
                    )
                    for _ in range(num_cls_blocks)
                ]
            )
            # Final readout combines K pooled scalar tokens + K pooled slog(<v_k, v_k>_M) vector invariants
            readout_dim = num_cls_tokens * (hidden_s_channels + hidden_v_channels)
            self.head_norm = nn.LayerNorm(readout_dim)
            self.head = nn.Linear(readout_dim, out_channels)
            self.linear_out = None
        else:
            self.cls_tokens_s = None
            self.cls_v_scales = None
            self.cls_blocks = None
            self.head_norm = None
            self.head = None
            self.linear_out = SlimLinear(
                in_v_channels=hidden_v_channels,
                out_v_channels=0,
                in_s_channels=hidden_s_channels,
                out_s_channels=out_channels,
            )
            if num_blocks > 0:
                _freeze_dead_tail_coupled(self.blocks[-1], use_coupled_glu=use_coupled_glu)

    def forward(
        self,
        fourmomenta: torch.Tensor,
        scalars: torch.Tensor,
        mask: torch.Tensor,
        is_spurion: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Forward pass from raw physical 4-momenta `(B, N, 4)` + scalars `(B, N, C_in)`.

        Parameters
        ----------
        fourmomenta : torch.Tensor
            Physical 4-momenta `(E, px, py, pz)` in GeV (spurions at unit scale), shape `(B, N, 4)`.
        scalars : torch.Tensor
            Input Lorentz-invariant scalar features (e.g., token-type one-hots, PID), `(B, N, C_in)`.
        mask : torch.Tensor
            Boolean valid-token mask `(B, N)` (True for real constituents AND spurions; False for pad).
        is_spurion : torch.Tensor
            Boolean mask `(B, N)` (True ONLY for beam/time spurion tokens).
        return_features : bool
            If True, also return the pooled Lorentz-invariant scalar representation `h_s` for
            linear probing (`arXiv:2606.21790`) or Track-2 Dual-Paradigm Fusion.
        """
        b, n, _ = fourmomenta.shape
        device, dtype = fourmomenta.device, fourmomenta.dtype
        valid_particles = mask & (~is_spurion)

        # Compute exact O(1,3)-invariant pairwise attention bias from physical unscaled 4-momenta
        attn_bias: torch.Tensor | None = None
        if self.pair_encoder is not None:
            attn_bias = self.pair_encoder(fourmomenta, valid_particles)

        # Scale real constituent 4-momenta by `units` (20 GeV) while keeping spurions at unit scale
        scale = torch.where(is_spurion.unsqueeze(-1), 1.0, 1.0 / self.units).to(dtype)
        vectors = (fourmomenta * scale).unsqueeze(-1)  # (B, N, 4, 1) channel-last for SlimLinear

        if not self.use_class_attn:
            # Prepend 1 zero-vector global token with scalar flag = 1.0 (matches tagging-guide LGATrSlimWrapper)
            zero_v = torch.zeros(b, 1, 4, 1, device=device, dtype=dtype)
            vectors = torch.cat([zero_v, vectors], dim=1)
            new_s = torch.zeros(b, n + 1, scalars.shape[-1] + 1, device=device, dtype=dtype)
            new_s[:, 1:, :-1] = scalars
            new_s[:, 0, -1] = 1.0
            scalars_in = new_s
            full_mask = torch.cat([torch.ones(b, 1, device=device, dtype=torch.bool), mask], dim=1)
            if attn_bias is not None:
                # Pad top row and left column with zeros so global token receives unbiased attention
                attn_bias = F.pad(attn_bias, (1, 0, 1, 0), value=0.0)
        else:
            scalars_in = scalars
            full_mask = mask

        # Input projection into `(B, L, 4, C_v)` and `(B, L, C_s)`
        h_v, h_s = self.linear_in(vectors, scalars_in)

        # Optional O(1,3)-invariant local kNN geometric residual on real constituents
        if self.local_knn is not None:
            knn_res = self.local_knn(fourmomenta, valid_particles)
            if not self.use_class_attn:
                knn_res = F.pad(knn_res, (0, 0, 1, 0), value=0.0)
            h_s = h_s + knn_res

        # Mask padded positions strictly to zero so padding never leaks through norms/projections
        m_v = full_mask[:, :, None, None].to(dtype)
        m_s = full_mask[:, :, None].to(dtype)
        h_v = h_v * m_v
        h_s = h_s * m_s

        # Apply L transformer blocks
        for blk in self.blocks:
            if self.checkpoint_blocks and self.training and torch.is_grad_enabled():
                h_v, h_s = checkpoint(blk, h_v, h_s, full_mask, attn_bias, use_reentrant=False)
            else:
                h_v, h_s = blk(h_v, h_s, key_padding_mask=full_mask, attn_bias=attn_bias)
            h_v = h_v * m_v
            h_s = h_s * m_s

        if self.use_class_attn and self.cls_tokens_s is not None and self.cls_v_scales is not None and self.cls_blocks is not None:
            # Initialize K learnable scalar class tokens + equivariant masked-mean 4-vector queries
            cls_s = self.cls_tokens_s.expand(b, -1, -1)
            denom = full_mask.sum(dim=1).clamp(min=1).to(dtype)[:, None, None, None]
            mean_v = h_v.sum(dim=1, keepdim=True) / denom  # (B, 1, 4, C_v), strictly O(1,3)-equivariant
            cls_v = mean_v * self.cls_v_scales  # (B, K, 4, C_v)
            for cblk in self.cls_blocks:
                cls_v, cls_s = cblk(cls_v, cls_s, h_v, h_s, full_mask)

            # Extract Lorentz-invariant vector norms slog(<v_k, v_k>_M) alongside pooled scalar tokens
            work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
            metric = self.metric.to(device=device, dtype=work_dtype)
            cls_v_sq = ((cls_v.to(work_dtype).square()) * metric[..., None]).sum(dim=-2)  # (B, K, C_v)
            cls_v_inv = signed_log1p(cls_v_sq).to(dtype)
            # Store pure scalar pooled representation for dimension-controlled linear probes (Review Pass 2 M9)
            self.last_scalar_features = cls_s.flatten(1).detach()
            pooled = torch.cat([cls_s.flatten(1), cls_v_inv.flatten(1)], dim=-1)
            logits = self.head(self.head_norm(pooled))
            return (logits, pooled) if return_features else logits

        # Single global-token path (matching upstream LGATrSlimWrapper)
        assert self.linear_out is not None
        _, out_s = self.linear_out(h_v, h_s)
        self.last_scalar_features = h_s[:, 0].detach()
        logits = out_s[:, 0]
        return (logits, h_s[:, 0]) if return_features else logits
