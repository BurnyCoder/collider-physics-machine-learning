"""Proposed Track 2 variants of the upstream PET2 classifier.

The frozen input weights, transfer coverage, schedules and data must be specified
separately for a benchmark. Logit averaging is symmetric under sign changes of
the two selected features. The detector and any unchanged side inputs need not
respect those transformations. No Track 2 score or memory fit is inferred here.

https://arxiv.org/abs/2510.24066
https://github.com/ViniciusMikuni/OmniLearned/blob/25a02b94583206f1ee12add7c3f75027d45310e9/src/omnilearned/network.py
https://arxiv.org/abs/2106.09685 and https://github.com/microsoft/LoRA/blob/main/loralib/layers.py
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
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / float(rank)
        self.lora_a = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_b = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scaling
        return out + delta


class LoRAOmniAttention(nn.Module):
    """LoRA wrapper around `omnilearned.attention.Attention` adapting BOTH QKV `in_proj_weight` and `out_proj`.

    Context for PET2:
        `omnilearned.attention.Attention` stores QKV weights as a raw `nn.Parameter`
        (`in_proj_weight`, shape `(3*D, D)`), so standard `nn.Linear` replacement misses all QKV
        projections. This wrapper freezes `in_proj_weight` and applies low-rank updates to Q, K, V
        while preserving `Attention`'s exact `sdpa` / `varlen` / `qk_norm` forward path.
    """

    def __init__(self, base: OmniAttention, rank: int = 16, alpha: float = 16.0) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        d = base.embed_dim
        self.scaling = alpha / float(rank)
        self.qkv_lora_a = nn.Parameter(base.in_proj_weight.new_empty(rank, d))
        self.qkv_lora_b = nn.Parameter(base.in_proj_weight.new_zeros(3 * d, rank))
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
        """Substitute only the adapted projection and leave backend dispatch and masking to PET2."""
        # https://docs.pytorch.org/docs/stable/generated/torch.func.functional_call.html
        # https://github.com/ViniciusMikuni/OmniLearned/blob/25a02b94583206f1ee12add7c3f75027d45310e9/src/omnilearned/attention.py
        weight = self.base.in_proj_weight + (self.qkv_lora_b @ self.qkv_lora_a) * self.scaling
        return torch.func.functional_call(
            self.base,
            {"in_proj_weight": weight},
            (query, key, value),
            {
                "key_padding_mask": key_padding_mask,
                "attn_mask": attn_mask,
                "need_weights": need_weights,
                "offsets": offsets,
            },
        )


def apply_lora_to_pet2(pet: nn.Module, rank: int = 16, alpha: float = 16.0) -> int:
    """Adapt packed attention and linear children of body submodules with both widths at least 2 × rank.

    The width threshold applies only to standalone linear layers. Each wrapped
    attention module also uses a low-rank output projection.
    """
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

    This local vocabulary reserves zero for padding, then numbers the sorted collapsed
    PDG codes [-211, -13, -11, 11, 13, 22, 130, 211] from 1. Its compatibility with the
    released PID embeddings still needs a source fixture before a PID transfer experiment.
    """
    extra = batch.get("part_extra")
    pmask = batch["part_mask"]
    if extra is None:
        if use_add or use_pid:
            raise ValueError("Missing particle information for requested PET2 embeddings")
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
            raise ValueError("Unsupported PID representation for PET2")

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

    if use_add:
        if not ds.startswith("jetclass") or extra.shape[-1] < 10:
            raise ValueError("Missing JetClass track inputs for PET2")
        add_out = extra[..., 6:10] * pmask.unsqueeze(-1).to(extra.dtype)

    return pid_out, add_out


class OmniLearnedHybrid(nn.Module):
    """Official `OmniLearned` (`PET2`) backbone with optional Symmetry TTA, Equivariant Adapter, & LoRA.

    Use the upstream size parameters and transfer loader. A zero scalar gate preserves
    initial logits for finite inputs. A Xavier-initialized projection allows a gradient
    through the gate, whose value depends on the activations and loss.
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
                "JetClass reflection augmentation requires a detector and signed-track transformation."
            )
        if lora_rank < 0:
            raise ValueError("LoRA rank must be nonnegative")
        self.size = size
        self.dataset = ds_low
        self.use_tta = use_tta
        self.use_equiv_adapter = use_equiv_adapter
        self.use_pid = (ds_low == "qg_exp" or ds_low.startswith("jetclass")) if use_pid is None else bool(use_pid)
        self.use_add = ds_low.startswith("jetclass") if use_add is None else bool(use_add)

        params = get_model_parameters(size)
        self.base_dim = int(params["base_dim"])
        self.num_tokens = int(params["num_tokens"])

        # Avoid selecting a Triton attention kernel on installations without Triton.
        attn_backend = "auto" if importlib.util.find_spec("triton") is not None else "sdpa"

        # Construct PET2 with the explicit Top geometry used by this local recipe.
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
            ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=True)
            # The upstream loader permits arbitrary partial transfer. Require our declared
            # body and hidden classifier weights to avoid an accidental scratch baseline.
            # https://github.com/ViniciusMikuni/OmniLearned/blob/25a02b94583206f1ee12add7c3f75027d45310e9/src/omnilearned/checkpoint.py
            status = omni_ckpt.load_weights(self.pet, ckpt, fine_tune=True, checkpoint_path=ckpt_file)
            allowed = {"classifier.out.weight", "classifier.out.bias"}
            if set(status.missing_keys) != allowed or status.unexpected_keys:
                raise ValueError(
                    f"Incomplete PET2 transfer, missing {status.missing_keys}, unexpected {status.unexpected_keys}"
                )

        if freeze_backbone:
            for p in self.pet.body.parameters():
                p.requires_grad_(False)

        if lora_rank > 0:
            for p in self.pet.body.parameters():
                p.requires_grad_(False)
            apply_lora_to_pet2(self.pet, rank=lora_rank, alpha=float(lora_rank))

        # Optional zero-gated scalar features from the Lorentz-equivariant side branch.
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
        """Compute one scalar residual shared across the four detector views."""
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
        residual gated MLP initialized at the Track-2 identity (`gate = 0`, `proj` Xavier).
        Comparison with validation-calibrated logistic stacking is pending.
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
