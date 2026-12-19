"""Standard classification losses and preregistered top-q Partial-AUC (pAUC) composite loss.

Global context:
    Implements:
      1. Standard cross-entropy / binary cross-entropy loss matching `tagging-guide` and `OmniLearned`.
      2. Preregistered smooth top-q Partial-AUC composite loss (`T1-M3`, `reports/preregistration.md` §3.5)
         targeting the low-FPR Neyman-Pearson tail (`R_30`, `R_50`) via hard-negative top-q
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
    """Preregistered top-q hard-negative pairwise softplus surrogate for one-way Partial AUC (M6).

    Global context (`reports/preregistration.md` §3.5):
        Selects the hardest top-`q` (`q = 0.10`, `k = max(1, ceil(q * |N|))`) highest-scoring
        background jets in the batch and penalizes pairwise margin violations against all signal
        jets via `mean_{i in P, j in TopQ(N)} softplus((m - (s_i - s_j)) / tau) * tau`.
        Unlike unbounded log-sum-exp over extreme logits, exact top-q selection cannot collapse
        onto a single outlier jet and matches the preregistered formula verbatim.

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
        """Compute top-q hard-negative pairwise softplus Partial-AUC loss."""
        scores = logits_to_binary_score(logits).float()
        y = targets.long().view(-1)
        pos_scores = scores[y == 1]
        neg_scores = scores[y == 0]

        # Guard edge batches containing only one class (differentiable zero)
        if pos_scores.numel() == 0 or neg_scores.numel() == 0:
            return scores.sum() * 0.0

        # Select the top-q hardest (highest-scoring) QCD background jets in the batch
        k_hard = max(1, min(neg_scores.numel(), int(math.ceil(self.top_q * neg_scores.numel()))))
        hard_negs, _ = torch.topk(neg_scores, k=k_hard, largest=True)

        # Pairwise margin violation `(k_hard, N_pos)`: large whenever hard negative approaches positive
        violation = (self.margin - (pos_scores.unsqueeze(0) - hard_negs.unsqueeze(1))) / self.tau
        return F.softplus(violation).mean() * self.tau


class CompositeJetLoss(nn.Module):
    """Unified loss wrapper supporting CE/BCE and `CE + lambda * SmoothPartialAUC`.

    Global context:
        Used across all Track-1 and Track-2 training runs so `T1-M3` (`pauc_weight > 0`) differs
        from `T1-M1` (`pauc_weight == 0.0`) strictly in the objective term.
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
