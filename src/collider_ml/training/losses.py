"""Standard classification losses and preregistered top-q Partial-AUC (pAUC) composite loss.

Global context:
    Implements:
      1. Local cross-entropy / binary cross-entropy. The PET2 reference also applies
         inverse class frequency weighting within a batch. See docs/architecture.md.
      2. Preregistered top-q surrogate (`T1-M3`, `reports/preregistration.md` §2.2 item 6)
         targeting high-scoring background jets via a hard top-q selection and
         pairwise margin softplus (`q = 0.10, m = 1.0, tau = 0.5, lambda in {0.05, 0.1, 0.2}`).

References:
    - Zhu, Li, Wang, Wu, Yang (2022), "When AUC meets DRO: Optimizing Partial AUC for Deep
      Learning with Non-Convex Convergence Guarantee", ICML 2022, arXiv:2203.00176
    - Favaro, Plehn, Qu, Spinner (2026), arXiv:2608.02735 (cross-entropy baseline)
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def logits_to_binary_score(logits: torch.Tensor) -> torch.Tensor:
    """Extract scalar signal log-odds `(B,)` from either 1-logit or 2-logit classifier outputs.

    Local explanation:
        For 2-logit classifiers `[z_bkg, z_sig]`, the exact log-odds is `z_sig - z_bkg`, which
        satisfies `sigmoid(z_sig - z_bkg) == softmax(logits)[:, 1]`.
    """
    if logits.ndim == 1:
        return logits
    if logits.shape[-1] == 1:
        return logits.squeeze(-1)
    if logits.shape[-1] == 2:
        return logits[..., 1] - logits[..., 0]
    raise ValueError(f"Expected 1- or 2-logit binary output, got shape {tuple(logits.shape)}")


class SmoothPartialAUCLoss(nn.Module):
    """Preregistered top-q hard-negative pairwise softplus surrogate for one-way partial AUC (T1-M3).

    Global context (`reports/preregistration.md` §2.2 item 6):
        Selects the hardest top-`q` (`q = 0.10`, `k = max(1, ceil(q * |N|))`) highest-scoring
        background jets in the batch and penalizes pairwise margin violations against all signal
        jets via `mean_{i in P, j in TopQ(N)} softplus((m - (s_i - s_j)) / tau)`.
        This local microbatch surrogate can select just one hard negative.
        The penalty is smooth for fixed pairs. Top-k membership can change at
        ties. This does not optimize rejection at a fixed signal efficiency directly.

    Ref: Zhu, Li, Wang, Wu, Yang (ICML 2022), arXiv:2203.00176.
    """

    def __init__(self, top_q: float = 0.10, tau: float = 0.5, margin: float = 1.0) -> None:
        super().__init__()
        if not (0.0 < top_q <= 1.0):
            raise ValueError(f"top_q must be in (0, 1], got {top_q}")
        if tau <= 0.0:
            raise ValueError(f"tau must be > 0, got {tau}")
        self.top_q = top_q
        self.tau = tau
        self.margin = margin

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute static-shape, CUDA-Graph-safe top-q hard-negative pairwise softplus Partial-AUC loss.

        Reserve space for the all-background case, then mask to ceil(q * actual negatives)
        on device. This keeps static shapes and returns differentiable zero for one-class batches.
        """
        scores = logits_to_binary_score(logits).float()
        y = targets.long().view(-1)
        is_pos = y == 1
        is_neg = y == 0

        b = int(scores.shape[0])
        if b == 0:
            return scores.sum() * 0.0
        k_hard = math.ceil(self.top_q * b)

        # Mask non-background entries to a large negative sentinel so topk selects strictly real negatives first
        sentinel = torch.full_like(scores, -torch.inf)
        neg_masked = torch.where(is_neg, scores, sentinel)
        hard_negs, hard_idx = torch.topk(neg_masked, k=k_hard, largest=True)
        selected = torch.arange(k_hard, device=y.device) < torch.ceil(is_neg.sum().double() * self.top_q)
        hard_is_neg = is_neg[hard_idx] & selected

        # Mask invalid `(hard_neg, pos)` pairs BEFORE softplus so `-1e9` sentinel never affects backward grads
        pair_valid = hard_is_neg.unsqueeze(1) & is_pos.unsqueeze(0)  # (k_hard, B)
        raw_violation = (self.margin - (scores.unsqueeze(0) - hard_negs.unsqueeze(1))) / self.tau
        safe_violation = torch.where(pair_valid, raw_violation, torch.zeros_like(raw_violation))
        loss_mat = torch.where(pair_valid, F.softplus(safe_violation), torch.zeros_like(safe_violation))
        denom = pair_valid.to(scores.dtype).sum().clamp(min=1.0)
        return loss_mat.sum() / denom


class CompositeJetLoss(nn.Module):
    """Unified loss wrapper supporting CE/BCE and `CE + lambda * SmoothPartialAUC`.

    Global context:
        A positive `pauc_weight` adds a ranking penalty for binary tasks. Also check
        microbatch size, accumulation and validation cadence when comparing
        configs/t1_m3_top_pauc.yaml with configs/t1_m1_top.yaml.
    """

    def __init__(
        self,
        num_classes: int = 2,
        pauc_weight: float = 0.0,
        pauc_top_q: float = 0.10,
        pauc_tau: float = 0.5,
        pauc_margin: float = 1.0,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.pauc_weight = pauc_weight
        self.label_smoothing = label_smoothing
        self.pauc = (
            SmoothPartialAUCLoss(top_q=pauc_top_q, tau=pauc_tau, margin=pauc_margin)
            if pauc_weight > 0.0
            else None
        )
        if pauc_weight > 0.0 and num_classes != 2:
            raise ValueError("SmoothPartialAUCLoss is preregistered for binary tasks (num_classes == 2).")

    def compute_tensors(self, logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(total_loss, ce_loss)` strictly as GPU/CPU tensors with ZERO `.item()` CPU syncs."""
        if logits.ndim == 1 or logits.shape[-1] == 1:
            ce = F.binary_cross_entropy_with_logits(logits.view(-1), targets.float().view(-1))
        else:
            ce = F.cross_entropy(logits, targets.long().view(-1), label_smoothing=self.label_smoothing)

        total = ce
        if self.pauc is not None and self.pauc_weight > 0.0:
            total = ce + self.pauc_weight * self.pauc(logits, targets)
        return total, ce

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        """Return `(total_loss, component_dict)` for logging."""
        total, ce = self.compute_tensors(logits, targets)
        parts = {"loss_ce": float(ce.detach().item())}
        if self.pauc is not None and self.pauc_weight > 0.0:
            parts["loss_pauc"] = float(((total - ce) / self.pauc_weight).detach().item())
        parts["loss_total"] = float(total.detach().item())
        return total, parts
