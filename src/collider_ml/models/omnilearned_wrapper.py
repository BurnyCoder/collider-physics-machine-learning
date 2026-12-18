"""Track 2: Pretrained OmniLearned (PET2) wrappers, 4-fold Symmetry TTA, LoRA, and Equivariant Fusion.

Global context:
    Builds directly on official `ViniciusMikuni/OmniLearned` (`PET2`, `checkpoint.load_weights`,
    `get_model_parameters`) to execute Track 2 preregistered experiments (`T2-B1`, `T2-M1..M4`):
      1. Exact 4-fold detector-plane reflection TTA (`(+-deta, +-dphi)` raw-logit averaging) on
         Top Tagging and `QG_exp` — explicitly GUARDED against `jetclass` (Review Pass 1 M1).
      2. Zero-gated Lorentz-equivariant residual adapter: `h + tanh(alpha) * P_out(h_equiv)`
         where `alpha = 0` and `P_out` uses standard Xavier init (NO double-zero saddle point,
         Review Pass 1 C9!).
      3. BF16 rank-16 LoRA injection for fine-tuning 423M `OmniLearned-l` inside 8 GB VRAM.
      4. Dual-Paradigm Fusion (`T2-M3`) combining frozen Track-1 `ExtendedLGATrSlim` features
         and frozen Track-2 `OmniLearned` features via a gated fusion head vs. val-calibrated
         logistic stacking.

References:
    - Mikuni & Nachman (2025), OmniLearned, arXiv:2510.24066
    - Hu et al. (2021), LoRA: Low-Rank Adaptation of Large Language Models, arXiv:2106.09685
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from omnilearned import checkpoint as omni_ckpt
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


def apply_lora_to_pet2(pet: nn.Module, rank: int = 16, alpha: float = 16.0) -> int:
    """Replace internal transformer attention/MLP `nn.Linear` layers inside `PET2` with `LoRALinear`."""
    replaced = 0
    for parent_name, parent in list(pet.named_modules()):
        if not parent_name.startswith("body."):
            continue
        for child_name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and min(child.in_features, child.out_features) >= rank * 2:
                setattr(parent, child_name, LoRALinear(child, rank=rank, alpha=alpha))
                replaced += 1
    return replaced


class OmniLearnedHybrid(nn.Module):
    """Official `OmniLearned` (`PET2`) backbone with optional Symmetry TTA, Equivariant Adapter, & LoRA.

    Global context:
        Preserves step-0 output identity with the official pretrained `OmniLearned` checkpoint
        when `use_equiv_adapter=True` via `tanh(alpha) * adapter_proj(h_equiv)` (`alpha=0`,
        `adapter_proj` Xavier-initialized) so `dL/dalpha != 0` immediately at step 0.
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
        activation_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        if use_tta and dataset.lower().startswith("jetclass"):
            raise ValueError(
                "4-fold detector-plane reflection TTA is physically invalid on JetClass "
                "(3.8 T B-field & signed impact parameters d0/dz; Review Pass 1 M1)."
            )
        self.size = size
        self.dataset = dataset
        self.use_tta = use_tta
        self.use_equiv_adapter = use_equiv_adapter

        params = get_model_parameters(size)
        self.base_dim = int(params["base_dim"])
        self.num_tokens = int(params["num_tokens"])

        # Instantiate official OmniLearned PET2 in classifier mode
        self.pet = PET2(
            input_dim=4,  # (deta, dphi, log_pt, log_E) matching OmniLearned pretraining
            use_int=True,
            local_int=True,
            int_type="lhc",
            mode="classifier",
            num_classes=num_classes,
            K=15,
            dataset=dataset,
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

        # Optional zero-gated Lorentz-equivariant residual side-branch (Review Pass 1 C9)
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
                use_per_grade_norm=True,
                use_coupled_glu=True,
                use_pair_bias=True,
                use_class_attn=True,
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
            equiv_feat_dim = 2 * (48 + 16)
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

    def _forward_single_view(
        self,
        x_omni: torch.Tensor,
        mask_3d: torch.Tensor,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run PET2 body + classifier head and optionally inject zero-gated equivariant residual."""
        b = x_omni.shape[0]
        x_body, body_mask = self.pet.body(
            x_omni,
            cond=None,
            pid=None,
            add_info=None,
            time=None,
            mask=mask_3d,
            return_mask=True,
        )
        # Replicate PET_classifier forward explicitly to access pre-logit representation cleanly
        cls_mask = body_mask[:, self.num_tokens :]
        x_cls = x_body
        for blk in self.pet.classifier.in_blocks:
            x_cls = blk(x_cls, mask=cls_mask)
        cls_repr = self.pet.classifier.fc(x_cls[:, : self.num_tokens].reshape(b, -1))

        if self.use_equiv_adapter and self.equiv_branch is not None and self.adapter_proj is not None:
            # Run equivariant side-branch strictly in FP32 even when outer PET2 uses BF16 AMP
            with torch.amp.autocast(device_type=x_omni.device.type, enabled=False):
                _, h_eq = self.equiv_branch(
                    fourmomenta=batch["fourmomenta"].float(),
                    scalars=batch["scalars"].float(),
                    mask=batch["mask"],
                    is_spurion=batch["is_spurion"],
                    return_features=True,
                )
                delta = torch.tanh(self.adapter_alpha) * self.adapter_proj(self.adapter_norm(h_eq))
            cls_repr = cls_repr + delta.to(cls_repr.dtype)

        logits = self.pet.classifier.out(cls_repr)
        return logits, cls_repr

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        return_features: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Forward pass using `(deta, dphi, log_pt, log_E)` + optional 4-fold eval TTA."""
        # Extract OmniLearned's exact 4 physical features `(deta, dphi, log_pt, log_E)`
        x_omni = batch["det_part"][..., :4]
        mask_3d = batch["part_mask"].unsqueeze(-1)

        if self.use_tta and not self.training:
            views = detector_plane_reflection_views(x_omni)
            logits_views = []
            feats_views = []
            for v in views:
                lg, ft = self._forward_single_view(v, mask_3d, batch)
                logits_views.append(lg)
                feats_views.append(ft)
            logits = torch.stack(logits_views, dim=0).mean(dim=0)
            feats = torch.stack(feats_views, dim=0).mean(dim=0)
            return (logits, feats) if return_features else logits

        logits, feats = self._forward_single_view(x_omni, mask_3d, batch)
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
