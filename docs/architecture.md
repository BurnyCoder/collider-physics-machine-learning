# Architecture Documentation

## Track 1: Extended `L-GATr-slim` (Coupled Vector–Scalar + Lund-Plane Pairwise Bias + Equivariant Class Attention)

Built directly atop `heidelberg-hepml/lgatr` (`LGATrSlim`), preserving exact $O(1,3)$ Lorentz equivariance (when spurion reference tokens transform jointly with constituent 4-momenta) and exact $\mathrm{SO}(2)_\phi$ collider symmetry (when beam/time spurions are held fixed):

1. **Input Embedding & Symmetry Breaking**: Exact reuse of `heidelberg-hepml/tagging-guide`'s `embed_tagging_data` (jet rest-frame canonicalization, `20 GeV` momentum scaling, beam + time spurion tokens, auxiliary scalar standardization).
2. **Per-Grade RMSNorm**: Separately normalizes scalar ($G^0$) and 4-vector ($G^1$) streams using $|\langle v_c, v_c \rangle_M|$ for Minkowski vectors ($\epsilon = 10^{-2}$), adopting [Bahl et al. (2026), arXiv:2611.05463](https://arxiv.org/abs/2611.05463) Eq. (31).
3. **Exact $O(1,3)$-Invariant Jet-Rest-Frame Lund-Plane Pairwise Attention Bias**: Computes five non-redundant Lorentz invariants between constituent pairs $(p_i, p_j)$ relative to total jet momentum $P = \sum_k p_k$: $(\ln m_{ij}^2, \ln\Delta_{ij}^*, \ln k_{T,ij}^*, \ln z_{ij}^*, \ln\frac{E_i^*+E_j^*}{M_J})$, embedded once via a shared 3-layer pointwise Conv/LayerNorm/GELU network with zero-initialized output layer and per-block head gates $\gamma_l \in \mathbb{R}^H$ added to `SlimSelfAttention` pre-softmax logits (zero-masked on spurion/class rows & columns).
4. **Bidirectional Coupled Vector–Scalar GLU**: Zero-initialized cross-projections route $\tilde{u}_v = \operatorname{sign}(u_v)\ln(1+|u_v|)$ from vector Minkowski inner products $u_v = \frac{1}{2}\langle v_1, v_2\rangle_M$ into scalar gates/values and route scalar gates into vector gating $\sigma_v(u_v + W_{s\to v} s_{\text{gate}}) \odot v_{\text{pre}}$.
5. **Multi-Token Equivariant Class-Attention Pooling**: 2 CaiT-style blocks reusing `lgatr`'s `SlimCrossAttention` with $K = 4$ learnable scalar class tokens (zero vector slots), concatenating pooled scalars and $\operatorname{slog}(\langle v_k, v_k\rangle_M)$ vector invariants into the classification head.

## Track 2: Pretrained `OmniLearned` Symmetry & Equivariant Hybridization

Wraps official `ViniciusMikuni/OmniLearned` (`PET v2`) checkpoints (`pretrain_s` 33 MB, `pretrain_m` 604 MB, `pretrain_l` 4.45 GB) without mutating pretrained weights:
1. **Exact Detector-Plane Symmetry TTA**: Averages logits over exact $pp$ reflection symmetries $(\pm\Delta\eta, \pm\Delta\phi)$.
2. **Zero-Init Equivariant Residual Adapter & Dual-Paradigm Fusion**: Fuses `PET v2` class tokens with an equivariant geometric side-branch via a zero-initialized $\tanh(\alpha)$ gate; evaluated against an independent logit-ensemble control.
3. **BF16 LoRA for `OmniLearned-L`**: Enables evaluating the 423M-parameter checkpoint inside an 8 GB VRAM ceiling (~4.5–5.2 GB peak).
