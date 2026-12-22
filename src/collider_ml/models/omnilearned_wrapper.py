"""Track 2: Pretrained OmniLearned (PET2) wrappers, 4-fold Symmetry TTA, LoRA, and Equivariant Fusion.

Global context:
    Builds directly on official `ViniciusMikuni/OmniLearned` (`PET2`, `checkpoint.load_weights`,
    `get_model_parameters`) to execute Track 2 preregistered experiments (`T2-B1`, `T2-M1..M4`):
      1. Exact upstream pretrain architecture match (`num_coord=2, K=10`, `attention_backend="sdpa"`
         when `triton` is unavailable, plus pretrained `pid_embed` & `add_embed` on `QG_exp`/`JetClass`).
      2. Exact 4-fold detector-plane reflection TTA (`(+-deta, +-dphi)` raw-logit averaging) on
         Top Tagging and `QG_exp` — explicitly GUARDED against `jetclass` (Review Pass 1 M1).
      3. Zero-gated Lorentz-equivariant residual adapter: `h + tanh(alpha) * P_out(h_equiv)`
         where `alpha = 0` and `P_out` uses standard Xavier init (NO double-zero saddle point,
         Review Pass 1 C9!) and runs ONCE per batch even under 4-fold TTA (Review Pass 2 M5).
      4. BF16 rank-16 LoRA injection covering BOTH `Attention.in_proj_weight` (QKV) AND linear
         projections for fine-tuning 423M `OmniLearned-l` inside 8 GB VRAM (Review Pass 2 M4).
      5. Dual-Paradigm Fusion (`T2-M3`) combining frozen Track-1 `ExtendedLGATrSlim` features
         and frozen Track-2 `OmniLearned` features via a gated fusion head vs. val-calibrated
         logistic stacking.

References:
    - Bhimji, Harris, Mikuni, Nachman (2025/2026), OmniLearned, arXiv:2510.24066
    - Hu et al. (2021), LoRA: Low-Rank Adaptation of Large Language Models, arXiv:2106.09685
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from omnilearned import checkpoint as omni_ckpt
from omnilearned.attention import Attention as OmniAttention
from omnilearned.network import PET2
from omnilearned.utils import get_model_parameters
from torch import nn

from collider_ml.data.lorentz import detector_plane_reflection_views
from collider_ml.models.coupled_slim import ExtendedLGATrSlim


class LoRALinear(nn.Module):
    """Minimal low-rank adapter wrapping a frozen `nn.Linear` (`W x + (alpha / r) B A x`).

    Ref: Hu et al. (2021), arXiv:2106.09685.
    """

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / float(rank)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, dtype=base.weight.dtype))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scaling
        return out + delta


class LoRAOmniAttention(nn.Module):
    """LoRA wrapper around `omnilearned.attention.Attention` adapting BOTH QKV `in_proj_weight` and `out_proj`.

    Global context (Review Pass 2 M4):
        `omnilearned.attention.Attention` stores QKV weights as a raw `nn.Parameter`
        (`in_proj_weight`, shape `(3*D, D)`), so standard `nn.Linear` replacement misses all QKV
        projections. This wrapper freezes `in_proj_weight` and applies low-rank updates to Q, K, V
        while preserving `Attention`'s exact `sdpa` / `varlen` / `qk_norm` forward path.
    """

    def __init__(self, base: OmniAttention, rank: int = 16, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        d = base.embed_dim
        self.scaling = alpha / float(rank)
        dtype = base.in_proj_weight.dtype
        self.qkv_lora_a = nn.Parameter(torch.empty(rank, d, dtype=dtype))
        self.qkv_lora_b = nn.Parameter(torch.zeros(3 * d, rank, dtype=dtype))
        nn.init.kaiming_uniform_(self.qkv_lora_a, a=math.sqrt(5))
        # Also adapt `out_proj` via LoRALinear
        self.base.out_proj = LoRALinear(base.out_proj, rank=rank, alpha=alpha)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        need_weights: bool = False,
        offsets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None]:
        """Compute QKV with fused low-rank delta and run SDPA matching `omnilearned.attention.Attention`."""
        packed = query.ndim == 2
        eff_weight = self.base.in_proj_weight + (self.qkv_lora_b @ self.qkv_lora_a) * self.scaling
        if query is key and key is value:
            q, k, v = F.linear(query, eff_weight, self.base.in_proj_bias).chunk(3, -1)
        else:
            biases = (None,) * 3 if self.base.in_proj_bias is None else self.base.in_proj_bias.chunk(3)
            q, k, v = [
                F.linear(x, w, b)
                for x, w, b in zip((query, key, value), eff_weight.chunk(3), biases, strict=False)
            ]

        if packed:
            from omnilearned.packing import padded

            q, k, v = [x.reshape(-1, self.base.num_heads, self.base.head_dim) for x in (q, k, v)]
            q, mask = padded(q, offsets)
            k, _ = padded(k, offsets)
            v, _ = padded(v, offsets)
            q, k, v = [x.transpose(1, 2) for x in (q, k, v)]
            key_padding_mask = ~mask.squeeze(-1)
        else:
            q, k, v = [
                x.reshape(x.shape[0], x.shape[1], self.base.num_heads, self.base.head_dim).transpose(1, 2)
                for x in (q, k, v)
            ]

        if self.base.qk_scale is not None:
            q = F.normalize(q, dim=-1) * self.base.qk_scale.reshape(1, -1, 1, 1).to(q.dtype)
            k = F.normalize(k, dim=-1)
        scale = 1.0 if self.base.qk_scale is not None else None

        bias = attn_mask
        if bias is not None:
            if bias.ndim == 3:
                bias = bias.reshape(q.shape[0], self.base.num_heads, q.shape[2], k.shape[2])
            if bias.dtype == torch.bool:
                bias = torch.zeros_like(bias, dtype=q.dtype).masked_fill(bias, -torch.inf)
            bias = bias.to(q.dtype)
        if key_padding_mask is not None:
            valid = ~key_padding_mask[:, None, None, :]
            bias = valid if bias is None else bias.masked_fill(~valid, -torch.inf)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.0, scale=scale)
        out = out.transpose(1, 2).flatten(-2)
        if packed:
            out = out[mask.squeeze(-1)]
        return self.base.out_proj(out), None


def apply_lora_to_pet2(pet: nn.Module, rank: int = 16, alpha: float = 16.0) -> int:
    """Wrap BOTH `Attention` (QKV + out_proj) and internal MLP `nn.Linear` layers inside `PET2.body` with LoRA."""
    replaced = 0
    for parent_name, parent in list(pet.named_modules()):
        if not parent_name.startswith("body."):
            continue
        for child_name, child in list(parent.named_children()):
            if isinstance(child, OmniAttention):
                setattr(parent, child_name, LoRAOmniAttention(child, rank=rank, alpha=alpha))
                replaced += 1
            elif isinstance(child, nn.Linear) and min(child.in_features, child.out_features) >= rank * 2:
                setattr(parent, child_name, LoRALinear(child, rank=rank, alpha=alpha))
                replaced += 1
    return replaced


def _extract_omnilearned_pid_and_add(
    batch: dict[str, torch.Tensor],
    dataset: str,
    use_pid: bool,
    use_add: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Derive integer PID tokens (`0..8`, `0`=pad) and 4-dim track displacement features from `part_extra`.

    Global context (Review Pass 2 C3):
        Maps experimentally reconstructible species in `part_extra` into `OmniLearned`'s discrete
        `pid_embed` vocabulary (0=pad, 1=ch_had-, 2=mu+, 3=e+, 4=e-, 5=mu-, 6=photon, 7=neu_had,
        8=ch_had+, matching sorted collapsed PDG IDs `[-211, -13, -11, 11, 13, 22, 130, 211]` + 1)
        and forwards `[tanh(d0), d0err, tanh(dz), dzerr]` on JetClass.
    """
    extra = batch.get("part_extra")
    pmask = batch["part_mask"]
    if extra is None:
        return None, None

    pid_out: torch.Tensor | None = None
    add_out: torch.Tensor | None = None
    ds = dataset.lower()

    if use_pid:
        pid = torch.zeros(pmask.shape, device=extra.device, dtype=torch.long)
        if ds == "qg_exp" and extra.shape[-1] >= 6:
            # extra: [is_photon, is_ch_had, is_neu_had, is_elec, is_muon, charge]
            is_ph = extra[..., 0] > 0.5
            is_ch = extra[..., 1] > 0.5
            is_nh = extra[..., 2] > 0.5
            is_el = extra[..., 3] > 0.5
            is_mu = extra[..., 4] > 0.5
            q = extra[..., 5]
        elif ds.startswith("jetclass") and extra.shape[-1] >= 6:
            # extra: [charge, isChHad, isNeuHad, isPhoton, isElectron, isMuon, d0, d0err, dz, dzerr]
            q = extra[..., 0]
            is_ch = extra[..., 1] > 0.5
            is_nh = extra[..., 2] > 0.5
            is_ph = extra[..., 3] > 0.5
            is_el = extra[..., 4] > 0.5
            is_mu = extra[..., 5] > 0.5
        else:
            is_ph = is_ch = is_nh = is_el = is_mu = torch.zeros_like(pmask)
            q = torch.zeros_like(extra[..., 0])

        # Sorted PDG IDs [-211, -13, -11, 11, 13, 22, 130, 211] -> indices 1..8 (0 reserved for padding)
        pid = torch.where(is_ch & (q < 0), 1, pid)
        pid = torch.where(is_mu & (q > 0), 2, pid)
        pid = torch.where(is_el & (q > 0), 3, pid)
        pid = torch.where(is_el & (q < 0), 4, pid)
        pid = torch.where(is_mu & (q < 0), 5, pid)
        pid = torch.where(is_ph, 6, pid)
        pid = torch.where(is_nh, 7, pid)
        pid = torch.where(is_ch & (q > 0), 8, pid)
        pid_out = torch.where(pmask, pid, torch.zeros_like(pid))

    if use_add and ds.startswith("jetclass") and extra.shape[-1] >= 10:
        add_out = extra[..., 6:10] * pmask.unsqueeze(-1).to(extra.dtype)

    return pid_out, add_out


class OmniLearnedHybrid(nn.Module):
    """Official `OmniLearned` (`PET2`) backbone with optional Symmetry TTA, Equivariant Adapter, & LoRA.

    Global context:
        Matches official `OmniLearned` pretrain/finetune hyperparameters (`num_coord=2, K=10`,
        safe `sdpa` fallback without Triton, pretrained `pid_embed`/`add_embed`) and preserves
        exact step-0 output identity when `use_equiv_adapter=True` via `tanh(alpha) * P_out(h_equiv)`
        (`alpha=0`, `P_out` Xavier-initialized) with nonzero step-0 `dL/dalpha`.
    """

    expects_batch_dict = True

    def __init__(
        self,
        size: str = "small",
        num_classes: int = 2,
        dataset: str = "top",
        pretrained_path: str | Path | None = None,
        use_tta: bool = False,
        use_equiv_adapter: bool = False,
        equiv_in_s_channels: int = 4,
        equiv_blocks: int = 3,
        lora_rank: int = 0,
        freeze_backbone: bool = False,
        use_pid: bool | None = None,
        use_add: bool | None = None,
        activation_checkpointing: bool = True,
        equiv_use_per_grade_norm: bool = False,
        equiv_use_class_attn: bool = False,
        equiv_smooth_floors: bool = True,
    ) -> None:
        super().__init__()
        ds_low = dataset.lower()
        if use_tta and ds_low.startswith("jetclass"):
            raise ValueError(
                "4-fold detector-plane reflection TTA is physically invalid on JetClass "
                "(3.8 T B-field & signed impact parameters d0/dz; Review Pass 1 M1)."
            )
        self.size = size
        self.dataset = ds_low
        self.use_tta = use_tta
        self.use_equiv_adapter = use_equiv_adapter
        self.use_pid = (ds_low == "qg_exp" or ds_low.startswith("jetclass")) if use_pid is None else bool(use_pid)
        self.use_add = ds_low.startswith("jetclass") if use_add is None else bool(use_add)

        params = get_model_parameters(size)
        self.base_dim = int(params["base_dim"])
        self.num_tokens = int(params["num_tokens"])

        # Avoid Triton FlexAttention crash on Windows where `triton` is unavailable (Review Pass 2 C1)
        attn_backend = "auto" if importlib.util.find_spec("triton") is not None else "sdpa"

        # Instantiate official OmniLearned PET2 with exact pretrain geometry (`num_coord=2, K=10`, C2)
        self.pet = PET2(
            input_dim=4,  # (deta, dphi, log_pt, log_E) matching OmniLearned pretraining
            use_int=True,
            local_int=True,
            int_type="lhc",
            pid=self.use_pid,
            pid_dim=9,
            add_info=self.use_add,
            add_dim=4,
            mode="classifier",
            num_classes=num_classes,
            K=10,
            num_coord=2,
            dataset=ds_low,
            attention_backend=attn_backend,
            activation_checkpointing=activation_checkpointing,
            **params,
        )

        if pretrained_path is not None:
            ckpt_file = Path(pretrained_path)
            if not ckpt_file.exists():
                raise FileNotFoundError(f"OmniLearned checkpoint not found: {ckpt_file}")
            ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
            omni_ckpt.load_weights(self.pet, ckpt, fine_tune=True, checkpoint_path=ckpt_file)

        if freeze_backbone:
            for p in self.pet.body.parameters():
                p.requires_grad_(False)

        if lora_rank > 0:
            for p in self.pet.body.parameters():
                p.requires_grad_(False)
            apply_lora_to_pet2(self.pet, rank=lora_rank, alpha=float(lora_rank))

        # Optional zero-gated Lorentz-equivariant residual side-branch (Review Pass 1 C9 & Pass 6 C5: C2 defaults)
        cls_feat_dim = self.num_tokens * self.base_dim
        if use_equiv_adapter:
            self.equiv_branch = ExtendedLGATrSlim(
                in_s_channels=equiv_in_s_channels,
                out_channels=num_classes,
                num_blocks=equiv_blocks,
                hidden_v_channels=16,
                hidden_s_channels=48,
                num_heads=4,
                mlp_ratio=2,
                use_per_grade_norm=equiv_use_per_grade_norm,
                use_coupled_glu=True,
                use_pair_bias=True,
                pair_smooth_floors=equiv_smooth_floors,
                use_class_attn=equiv_use_class_attn,
                num_cls_blocks=1,
                num_cls_tokens=2,
                checkpoint_blocks=activation_checkpointing,
            )
            # Freeze unused standalone classifier head on the side-branch (we project pooled `h_eq` directly)
            if self.equiv_branch.head is not None:
                for p in self.equiv_branch.head.parameters():
                    p.requires_grad_(False)
            if self.equiv_branch.head_norm is not None:
                for p in self.equiv_branch.head_norm.parameters():
                    p.requires_grad_(False)
            if self.equiv_branch.linear_out is not None:
                for p in self.equiv_branch.linear_out.parameters():
                    p.requires_grad_(False)
            equiv_feat_dim = 2 * (48 + 16) if equiv_use_class_attn else 48
            # Standard Xavier init (NOT zero!) paired with scalar gate alpha=0 avoids double-zero saddle
            self.adapter_norm = nn.LayerNorm(equiv_feat_dim)
            self.adapter_proj = nn.Linear(equiv_feat_dim, cls_feat_dim)
            nn.init.xavier_uniform_(self.adapter_proj.weight)
            nn.init.zeros_(self.adapter_proj.bias)
            self.adapter_alpha = nn.Parameter(torch.zeros(()))
        else:
            self.equiv_branch = None
            self.adapter_norm = None
            self.adapter_proj = None
            self.register_parameter("adapter_alpha", None)

    def no_weight_decay(self) -> set[str]:
        """Expose non-decayed parameter name tokens matching `PET2`."""
        return {"norm", "token", "cls_v_scales", "bias_gate", "adapter_alpha"}

    def _compute_equiv_delta(self, batch: dict[str, torch.Tensor], device_type: str) -> torch.Tensor | None:
        """Compute O(1,3)-invariant equivariant residual ONCE per batch (shared across TTA views)."""
        if not (self.use_equiv_adapter and self.equiv_branch is not None and self.adapter_proj is not None):
            return None
        with torch.amp.autocast(device_type=device_type, enabled=False):
            _, h_eq = self.equiv_branch(
                fourmomenta=batch["fourmomenta"].float(),
                scalars=batch["scalars"].float(),
                mask=batch["mask"],
                is_spurion=batch["is_spurion"],
                return_features=True,
            )
            return torch.tanh(self.adapter_alpha) * self.adapter_proj(self.adapter_norm(h_eq))

    def _forward_single_view(
        self,
        x_omni: torch.Tensor,
        mask_3d: torch.Tensor,
        pid: torch.Tensor | None,
        add_info: torch.Tensor | None,
        equiv_delta: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run PET2 body + classifier head and add precomputed zero-gated equivariant residual."""
        b = x_omni.shape[0]
        x_body, body_mask = self.pet.body(
            x_omni,
            cond=None,
            pid=pid,
            add_info=add_info,
            time=None,
            mask=mask_3d,
            return_mask=True,
        )
        cls_mask = body_mask[:, self.num_tokens :]
        x_cls = x_body
        for blk in self.pet.classifier.in_blocks:
            x_cls = blk(x_cls, mask=cls_mask)
        cls_repr = self.pet.classifier.fc(x_cls[:, : self.num_tokens].reshape(b, -1))
        if equiv_delta is not None:
            cls_repr = cls_repr + equiv_delta.to(cls_repr.dtype)
        logits = self.pet.classifier.out(cls_repr)
        return logits, cls_repr

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Forward pass using `(deta, dphi, log_pt, log_E)` + optional PID/add_info + 4-fold eval TTA."""
        x_omni = batch["det_part"][..., :4]
        mask_3d = batch["part_mask"].unsqueeze(-1)
        pid, add_info = _extract_omnilearned_pid_and_add(batch, self.dataset, self.use_pid, self.use_add)
        equiv_delta = self._compute_equiv_delta(batch, x_omni.device.type)

        if self.use_tta and not self.training:
            views = detector_plane_reflection_views(x_omni)
            logits_views = []
            feats_views = []
            for v in views:
                lg, ft = self._forward_single_view(v, mask_3d, pid, add_info, equiv_delta)
                logits_views.append(lg)
                feats_views.append(ft)
            logits = torch.stack(logits_views, dim=0).mean(dim=0)
            feats = torch.stack(feats_views, dim=0).mean(dim=0)
            return (logits, feats) if return_features else logits

        logits, feats = self._forward_single_view(x_omni, mask_3d, pid, add_info, equiv_delta)
        return (logits, feats) if return_features else logits


class DualParadigmFusion(nn.Module):
    """Gated Dual-Paradigm Fusion combining frozen Track-1 Equivariant & Track-2 OmniLearned features.

    Global context (`T2-M3`):
        Fuses pre-logit representations `(h_t1, h_t2)` + raw logits `(z_t1, z_t2)` via a compact
        residual gated MLP initialized at the optimal Track-2 identity (`gate = 0`, `proj` Xavier),
        compared directly against a val-calibrated logistic stacking control.
    """

    def __init__(self, dim_t1: int, dim_t2: int, num_classes: int = 2, hidden_dim: int = 256) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim_t1)
        self.norm2 = nn.LayerNorm(dim_t2)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(dim_t1 + dim_t2 + 2 * num_classes, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.out_proj = nn.Linear(hidden_dim, num_classes)
        nn.init.xavier_uniform_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.res_gate = nn.Parameter(torch.zeros(()))

    def forward(
        self,
        h_t1: torch.Tensor,
        h_t2: torch.Tensor,
        logits_t1: torch.Tensor,
        logits_t2: torch.Tensor,
    ) -> torch.Tensor:
        """Compute `logits_t2 + tanh(res_gate) * MLP([norm(h_t1), norm(h_t2), z_t1, z_t2])`."""
        fused = torch.cat([self.norm1(h_t1), self.norm2(h_t2), logits_t1, logits_t2], dim=-1)
        return logits_t2 + torch.tanh(self.res_gate) * self.out_proj(self.fusion_mlp(fused))
