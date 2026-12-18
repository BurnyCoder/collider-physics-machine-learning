"""Standard classification losses and smooth top-q Partial-AUC (pAUC) composite loss.

Global context:
    Implements:
      1. Standard cross-entropy / binary cross-entropy loss matching `tagging-guide` and `OmniLearned`.
      2. Smooth KL-regularized CVaR Partial-AUC composite loss (`T1-M3`, preregistered H4)
         targeting the low-FPR Neyman-Pearson tail (`R_30`, `R_50`) without sacrificing probability
         calibration or monotonic ROC ordering.

References:
    - Zhu, Li, Wang, Gong, Yang (2022), "When AUC meets DRO: Optimizing Partial AUC for Deep
      Learning with Non-Convex Convergence Guarantee", ICML 2022, arXiv:2203.00176
    - Petitjean et al. (2026), arXiv:2608.02735 (cross-entropy baseline)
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
    """KL-regularized CVaR (DRO) smooth surrogate for one-way Partial AUC over hard negatives.

    Global context:
        Directly concentrates pairwise ranking gradients on the highest-scoring background jets
        (the false-positive tail governing `R_30` and `R_50`) while remaining smooth and low-variance
        on 8 GB micro-batches (`B_micro = 32`).

    Local explanation:
        For positives `P` and negatives `N` in a batch, computes pairwise softplus ranking loss
        `ell_j = mean_{i in P} softplus(beta * (s_j - s_i + margin)) / beta`, then aggregates over
        negatives via temperature-controlled log-sum-exp `tau * log(mean_{j in N} exp(ell_j / tau))`.
        Smaller `tau` focuses harder on the top-q false positives.

    Ref: Zhu et al. (ICML 2022), arXiv:2203.00176 Eq. (6).
    """

    def __init__(self, tau: float = 0.25, margin: float = 0.5, beta: float = 1.0) -> None:
        super().__init__()
        if tau <= 0.0:
            raise ValueError(f"tau must be > 0, got {tau}")
        self.tau = tau
        self.margin = margin
        self.beta = beta

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute smooth top-q Partial-AUC surrogate loss for binary logits and `{0, 1}` targets."""
        scores = logits_to_binary_score(logits).float()
        y = targets.long().view(-1)
        pos_scores = scores[y == 1]
        neg_scores = scores[y == 0]

        # Guard edge batches that happen to contain only one class (differentiable zero)
        if pos_scores.numel() == 0 or neg_scores.numel() == 0:
            return scores.sum() * 0.0

        # Pairwise margin violation matrix `(N_neg, N_pos)`: large when negative scores near/above positive
        diff = neg_scores.unsqueeze(1) - pos_scores.unsqueeze(0) + self.margin
        pair_loss = F.softplus(self.beta * diff) / self.beta
        # Average violation of each negative jet against all positive jets in the batch
        neg_loss = pair_loss.mean(dim=1)  # (N_neg,)

        # Smooth KL-DRO aggregation emphasizes the hardest false-positive tail (low FPR region)
        n_neg = neg_loss.shape[0]
        dro_loss = self.tau * (torch.logsumexp(neg_loss / self.tau, dim=0) - math.log(n_neg))
        return dro_loss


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
        pauc_tau: float = 0.25,
        pauc_margin: float = 0.5,
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.pauc_weight = pauc_weight
        self.label_smoothing = label_smoothing
        self.pauc = SmoothPartialAUCLoss(tau=pauc_tau, margin=pauc_margin) if pauc_weight > 0.0 else None
        if pauc_weight > 0.0 and num_classes != 2:
            raise ValueError("SmoothPartialAUCLoss is preregistered for binary tasks (num_classes == 2).")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        """Return `(total_loss, component_dict)` for logging."""
        if logits.ndim == 1 or logits.shape[-1] == 1:
            # Binary 1-logit formulation via BCEWithLogitsLoss
            ce = F.binary_cross_entropy_with_logits(logits.view(-1), targets.float().view(-1))
        else:
            # Standard multi-class or 2-logit formulation via CrossEntropyLoss
            ce = F.cross_entropy(logits, targets.long().view(-1), label_smoothing=self.label_smoothing)

        total = ce
        parts = {"loss_ce": float(ce.detach().item())}
        if self.pauc is not None and self.pauc_weight > 0.0:
            pauc_val = self.pauc(logits, targets)
            total = ce + self.pauc_weight * pauc_val
            parts["loss_pauc"] = float(pauc_val.detach().item())
        parts["loss_total"] = float(total.detach().item())
        return total, parts
