"""Exact Minkowski spacetime algebra, Lorentz transformations, and jet-plane symmetries.

Global context:
    Provides exact O(1,3) / SO+(1,3) operations under the particle-physics metric signature
    g = diag(+1, -1, -1, -1) matching `heidelberg-hepml/lgatr` and `heidelberg-hepml/lloca`.
    Used across:
      1. Exact FP64 jet-rest-frame canonicalization inside `lund_bias.py`.
      2. Machine-precision O(1,3) equivariance unit tests (`tests/test_equivariance.py`).
      3. Counterfactual Lorentz-boost stress tests (gamma in {1, 1.5, 2, 3, 5}).
      4. Track-2 exact pp detector-plane reflection TTA ((+-deta, +-dphi)).

References:
    - Spinner et al. (2024), L-GATr, arXiv:2405.14806 / arXiv:2411.00446
    - Favaro et al. (2025/2026), LLoCa, arXiv:2508.14898 Eqs. (22)-(25)
    - Bahl et al. (2026), arXiv:2611.05463 App. B Eq. (54)
"""

from __future__ import annotations

import math

import torch


def minkowski_metric(device: torch.device | str | None = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return the (+, -, -, -) Minkowski metric diagonal vector.

    Local explanation:
        Returns shape `(4,)` tensor `[1, -1, -1, -1]` for elementwise contraction.
    """
    return torch.tensor([1.0, -1.0, -1.0, -1.0], device=device, dtype=dtype)


def minkowski_dot(u: torch.Tensor, v: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
    """Compute the Lorentz inner product <u, v>_M = u0*v0 - u1*v1 - u2*v2 - u3*v3.

    Local explanation:
        Expects the 4-vector spacetime index along the last dimension (`dim=-1`).
    """
    # Multiply energy components positively and spatial components negatively
    return (u[..., 0] * v[..., 0] - (u[..., 1:] * v[..., 1:]).sum(dim=-1)).unsqueeze(-1) if keepdim else (
        u[..., 0] * v[..., 0] - (u[..., 1:] * v[..., 1:]).sum(dim=-1)
    )


def minkowski_norm_sq(v: torch.Tensor, keepdim: bool = False) -> torch.Tensor:
    """Compute squared Minkowski norm <v, v>_M = v0^2 - |vec(v)|^2."""
    return minkowski_dot(v, v, keepdim=keepdim)


def signed_log1p(x: torch.Tensor) -> torch.Tensor:
    """Smooth odd dynamic-range compression sign(x) * log(1 + |x|).

    Global context:
        Compresses multi-decade Minkowski invariants (GeV^2 to TeV^2) while preserving
        exact O(1,3) invariance, timelike/spacelike sign, and unit derivative at zero.
    """
    return torch.sign(x) * torch.log1p(x.abs())


def pure_boost_matrix(beta: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Construct exact Lorentz boost matrix B(beta) mapping lab frame -> frame moving at velocity beta.

    Local explanation:
        Implements standard active/passive pure boost matrix (cf. LLoCa arXiv:2508.14898 Eq. 22):
            B = [[gamma, -gamma*beta^T],
                 [-gamma*beta, I_3 + (gamma - 1) * (beta beta^T) / |beta|^2]]
        Applying B to a 4-vector P = (E, vec(P)) with beta = vec(P) / E sends P -> (M, 0, 0, 0).

    Parameters
    ----------
    beta : torch.Tensor
        3-velocity tensor of shape `(..., 3)` with `|beta| < 1`.
    eps : float
        Numerical stabilizer preventing 0/0 when `|beta| -> 0`.

    Returns
    -------
    torch.Tensor
        Lorentz boost matrices of shape `(..., 4, 4)` satisfying `B^T g B = g`.
    """
    # Compute |beta|^2 clamped strictly below 1 for physical timelike boosts
    beta_sq = (beta * beta).sum(dim=-1).clamp(max=1.0 - eps)
    # Lorentz factor gamma = 1 / sqrt(1 - beta^2)
    gamma = torch.rsqrt((1.0 - beta_sq).clamp(min=eps))
    # Use Taylor-exact form gamma^2 / (gamma + 1) = (gamma - 1) / beta^2 to avoid 0/0 as beta -> 0!
    # Algebraic identity: (gamma - 1)/beta^2 = (gamma - 1)/(1 - 1/gamma^2) = gamma^2 / (gamma + 1)
    coeff = (gamma * gamma) / (gamma + 1.0)

    # Assemble 4x4 boost matrix cleanly in the input dtype (typically float64)
    eye3 = torch.eye(3, device=beta.device, dtype=beta.dtype).expand(*beta.shape[:-1], 3, 3)
    outer = beta.unsqueeze(-1) * beta.unsqueeze(-2)
    spatial = eye3 + coeff.unsqueeze(-1).unsqueeze(-1) * outer

    B = torch.zeros(*beta.shape[:-1], 4, 4, device=beta.device, dtype=beta.dtype)
    B[..., 0, 0] = gamma
    B[..., 0, 1:] = -gamma.unsqueeze(-1) * beta
    B[..., 1:, 0] = -gamma.unsqueeze(-1) * beta
    B[..., 1:, 1:] = spatial
    return B


def rest_frame_boost_matrix(jet_p4: torch.Tensor, eps_mass: float = 1e-5) -> torch.Tensor:
    """Compute exact FP64 Lorentz boost matrix taking a jet 4-momentum P to its rest frame.

    Global context:
        Used in `LorentzLundBias` to compute exact rest-frame opening angles theta_ij^* via
        `atan2(|p_i^* x p_j^*|, p_i^* . p_j^*)` without FP32 collinear cancellation.
    """
    p64 = jet_p4.to(torch.float64)
    # Clamp energy away from zero for pathological empty jets; guard timelike condition |P|^2 > eps
    m2 = minkowski_norm_sq(p64)
    valid = (p64[..., 0] > eps_mass) & (m2 > eps_mass * eps_mass)
    # Safe velocity beta = vec(P) / E (zero velocity -> identity boost for degenerate jets)
    safe_e = torch.where(valid, p64[..., 0], torch.ones_like(p64[..., 0]))
    beta = torch.where(valid.unsqueeze(-1), p64[..., 1:] / safe_e.unsqueeze(-1), torch.zeros_like(p64[..., 1:]))
    # Cap |beta| slightly below 1 for extreme ultra-relativistic jets so gamma stays finite
    beta_norm = beta.norm(dim=-1, keepdim=True)
    max_beta = 1.0 - 1e-11
    beta = torch.where(beta_norm > max_beta, beta * (max_beta / beta_norm.clamp(min=1e-12)), beta)
    return pure_boost_matrix(beta)


def random_rotation_matrix(
    batch_shape: tuple[int, ...],
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample Haar-uniform SO(3) rotation matrices embedded into 4x4 Lorentz matrices.

    Local explanation:
        Uses QR decomposition of standard Gaussian 3x3 matrices with positive-diagonal sign
        correction (Mezzadri 2007) to guarantee uniform Haar measure on SO(3) with det = +1.
    Ref: Mezzadri (2007), 'How to generate random matrices from the classical compact groups', arXiv:math-ph/0609050
    """
    z = torch.randn(*batch_shape, 3, 3, device=device, dtype=dtype, generator=generator)
    q, r = torch.linalg.qr(z)
    # Enforce canonical positive diagonal on R to achieve exact Haar uniformity
    diag_sign = torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    q = q * diag_sign.unsqueeze(-2)
    # Flip first column whenever det(Q) < 0 to stay strictly inside proper SO(3)
    det = torch.linalg.det(q)
    flip = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
    q = q.clone()
    q[..., :, 0] = q[..., :, 0] * flip.unsqueeze(-1)

    rot4 = torch.zeros(*batch_shape, 4, 4, device=device, dtype=dtype)
    rot4[..., 0, 0] = 1.0
    rot4[..., 1:, 1:] = q
    return rot4


def random_lorentz_transform(
    batch_shape: tuple[int, ...],
    gamma: float | None = None,
    max_beta: float = 0.85,
    include_rotation: bool = True,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample proper orthochronous Lorentz transformations Lambda = R @ B in SO+(1,3).

    Global context:
        Used for automated equivariance tests (`tests/test_equivariance.py`) and counterfactual
        boost sweeps at fixed Lorentz factors gamma in {1.0, 1.5, 2.0, 3.0, 5.0}.
    """
    # Sample uniform unit boost directions on S^2
    direction = torch.randn(*batch_shape, 3, device=device, dtype=dtype, generator=generator)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp(min=1e-12)

    if gamma is not None:
        # Convert fixed Lorentz factor gamma >= 1 into exact speed |beta| = sqrt(1 - 1/gamma^2)
        if gamma < 1.0:
            raise ValueError(f"Lorentz factor gamma must be >= 1.0, got {gamma}")
        speed = math.sqrt(max(1.0 - 1.0 / (gamma * gamma), 0.0))
        beta = direction * speed
    else:
        speed = torch.rand(*batch_shape, 1, device=device, dtype=dtype, generator=generator) * max_beta
        beta = direction * speed

    boost = pure_boost_matrix(beta)
    if not include_rotation:
        return boost
    rot = random_rotation_matrix(batch_shape, device=device, dtype=dtype, generator=generator)
    return rot @ boost


def apply_lorentz_transform(vectors: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    """Apply Lorentz matrix `lam` of shape `(B, 4, 4)` to 4-vectors `(B, ..., 4)`."""
    orig_dtype = vectors.dtype
    # Perform contraction in the higher precision of (vectors, lam) then restore vector dtype
    work_dtype = torch.float64 if (vectors.dtype == torch.float64 or lam.dtype == torch.float64) else torch.float32
    v = vectors.to(work_dtype)
    l_mat = lam.to(work_dtype)
    # Broadcast leading batch dim over arbitrary intermediate particle/channel dims
    out = torch.einsum("bij,b...j->b...i", l_mat, v)
    return out.to(orig_dtype)


def build_beam_time_spurions(
    batch_size: int,
    device: torch.device | str,
    dtype: torch.dtype = torch.float32,
    include_beams: bool = True,
    include_time: bool = True,
) -> torch.Tensor:
    """Construct standard collider symmetry-breaking reference 4-vectors (spurions).

    Global context:
        Matches `heidelberg-hepml/tagger-quantization` & `arXiv:2611.05463` App. B Eq. (55):
        two lightlike beams n_+ = (1, 0, 0, +1), n_- = (1, 0, 0, -1) and lab time t = (1, 0, 0, 0).
        Holding these fixed with distinct scalar type tags for n_+ and n_- preserves exact O(2)_z
        transverse rotational/reflection symmetry (while distinct tags allow signed eta decoding via
        <p, n_+- >_M); transforming them jointly with constituent 4-momenta preserves exact O(1,3).
    """
    vecs = []
    if include_beams:
        vecs.append([1.0, 0.0, 0.0, 1.0])
        vecs.append([1.0, 0.0, 0.0, -1.0])
    if include_time:
        vecs.append([1.0, 0.0, 0.0, 0.0])
    if not vecs:
        return torch.zeros(batch_size, 0, 4, device=device, dtype=dtype)
    base = torch.tensor(vecs, device=device, dtype=dtype)
    return base.unsqueeze(0).expand(batch_size, -1, -1).clone()


def detector_plane_reflection_views(x: torch.Tensor) -> list[torch.Tensor]:
    """Generate the 4 exact pp jet-plane reflection views (+-deta, +-dphi) for Track-2 TTA.

    Global context:
        In OmniLearned input format `x = (deta, dphi, log_pt, log_E, ...)`, flipping
        `deta -> -deta` (global z -> -z reflection leaving E = pt*cosh(eta) invariant) and
        `dphi -> -dphi` are exact symmetries of unpolarized Top Tagging and particle-level QG.
        WARNING: Must NOT be applied to JetClass where 3.8 T B-field and signed d0/dz break
        naive coordinate reflections (per Review Pass 1 M1).
    """
    views = []
    for s_eta in (1.0, -1.0):
        for s_phi in (1.0, -1.0):
            v = x.clone()
            v[..., 0] = v[..., 0] * s_eta
            v[..., 1] = v[..., 1] * s_phi
            views.append(v)
    return views
