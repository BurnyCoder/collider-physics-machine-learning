"""Track-1 Lorentz-equivariant models, Track-1 baselines, and Track-2 OmniLearned wrappers."""

from collider_ml.models.coupled_slim import (
    BiasedSlimSelfAttention,
    CoupledSlimMLP,
    EquivariantClassAttentionBlock,
    ExtendedLGATrSlim,
    ExtendedSlimBlock,
    PerGradeRMSNorm,
)
from collider_ml.models.lund_bias import (
    LorentzKNNLocalEncoder,
    PairwiseAttentionBiasEncoder,
    compute_lhc_detector_pair_features,
    compute_rest_frame_lund_features,
)

__all__ = [
    "BiasedSlimSelfAttention",
    "CoupledSlimMLP",
    "EquivariantClassAttentionBlock",
    "ExtendedLGATrSlim",
    "ExtendedSlimBlock",
    "LorentzKNNLocalEncoder",
    "PairwiseAttentionBiasEncoder",
    "PerGradeRMSNorm",
    "compute_lhc_detector_pair_features",
    "compute_rest_frame_lund_features",
]
