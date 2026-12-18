# Architecture Documentation (Rev 1.1 — Post Review Pass 1)

*Minkowski metric convention throughout: $g = \operatorname{diag}(+1, -1, -1, -1)$, inner product $\langle u, v \rangle_M = u^0 v^0 - u^1 v^1 - u^2 v^2 - u^3 v^3$.*

## Track 1: Surgical Extensions to `lgatr.nets.slim.LGATrSlim`

Built directly atop `heidelberg-hepml/lgatr` (`LGATrSlim`), preserving **exact raw-4-momentum $O(1,3)$ Lorentz equivariance** (when beam/time spurions transform jointly with constituent 4-momenta) and **exact $\mathrm{SO}(2)_z \rtimes \{1, R_x(\pi)\} \times \{1, \mathcal{P}\}$ collider symmetry** (when spurions are held fixed and `auxiliary_scalars = None`, per [arXiv:2611.05463](https://arxiv.org/abs/2611.05463) App. B Eq. 54):

1. **Input Embedding & Symmetry Breaking**: Reuses `heidelberg-hepml/tagging-guide`'s `embed_tagging_data` convention with `units = 20.0` GeV, 3 fixed reference spurion tokens ($n_\pm = (1, 0, 0, \pm 1)$ and $t = (1, 0, 0, 0)$), and `auxiliary_scalars = None` on Top Tagging (4-dim token-type one-hot scalars only; `auxiliary_scalars = all` isolated in ablation `T1-A6`).
2. **Per-Grade RMSNorm (Block Pre-Norms Only)**: Normalizes scalar ($G^0$, $\epsilon_s = 10^{-2}$) and 4-vector ($G^1$, $\epsilon_v = 1.0$) streams separately at `block.norm1` and `block.norm2` ([arXiv:2611.05463](https://arxiv.org/abs/2611.05463) Eq. 31), while **retaining joint `SlimRMSNorm` inside `SlimSelfAttention.norm` / `SlimCrossAttention.norm`** so massless lightlike Block-0 constituents ($\langle p_i, p_i\rangle_M = 0$) never undergo compounding $10^4\times$ QKV logit amplification.
3. **Exact FP64 Rest-Frame Lund-Inspired Pairwise Attention Bias**:
   - Computes total jet 4-momentum $P = \sum_{k \in \text{valid, non-spurion}} p_k$ and invariant mass $M_J = \sqrt{\max(\langle P, P\rangle_M, \epsilon_M^2)}$ ($\epsilon_M = 10^{-5}$ GeV) in **FP64**, then boosts valid constituents to the jet rest frame $p_i^* = (E_i^*, \vec{p}_i^*)$.
   - Computes five $O(1,3)$-invariant rest-frame Lund-inspired pairwise log features (4 algebraically independent for massless pairs, plus dimensionless pair energy fraction):
     $$m_{ij}^2 = \max(\langle p_i + p_j, p_i + p_j\rangle_M, \epsilon_m^2), \qquad \theta_{ij}^* = \operatorname{atan2}(\|\vec{p}_i^* \times \vec{p}_j^*\|, \vec{p}_i^* \cdot \vec{p}_j^*), \qquad \Delta_{ij}^* = \max(2\sin(\theta_{ij}^*/2), \epsilon_\Delta),$$
     $$z_{ij}^* = \frac{\min(E_i^*, E_j^*)}{\max(E_i^* + E_j^*, \epsilon_E)}, \qquad k_{T,ij}^* = \max(\min(E_i^*, E_j^*)\,\Delta_{ij}^*, \epsilon_{k_T}), \qquad f_{E,ij}^* = \frac{\max(E_i^* + E_j^*, \epsilon_E)}{M_J}.$$
   - Explicitly zero-masks diagonal ($i=j$), spurion, class-token, and padded pairs; encodes via a compact checkpointed 3-layer pointwise Conv/LayerNorm/GELU network (`5 -> 32 -> 32 -> H`) with **`W_out = 0, b_out = 0`** and per-block learnable head gates initialized to **`gamma_l = 1.0`** (avoiding any double-zero saddle point). Runs with dynamic batch-local sequence cropping to keep VRAM well below 5.2 GB in FP32.
4. **Compact Bidirectional Coupled Vector–Scalar GLU** (+24.6k params/block = +295k total, +14.5%):
   - Scalar $\to$ Vector gate: $g_v = u_v + W_{s\to v} s_{\text{in}}$ ($W_{s\to v} \in \mathbb{R}^{H_v \times C_s}$, zero-init; $u_v = \frac{1}{2}\langle v_1, v_2\rangle_M$).
   - Vector $\to$ Scalar readout: $s_{\text{out}} = \mathrm{Linear}_s^{\text{down}}(\mathrm{GELU}(s_{\text{gate}})\odot s_{\text{pre}}) + W_{v\to s}\tilde{u}_v$ ($W_{v\to s} \in \mathbb{R}^{C_s \times H_v}$, zero-init; $\tilde{u}_v = \operatorname{sign}(u_v)\ln(1+|u_v|)$).
   - Custom `_freeze_dead_tail_coupled()` keeps final-block $v\to s$ parameters trainable while freezing genuinely unused final-block vector-output weights (`v_pre`, `W_{s->v}`, `down.weight_v`).
5. **Multi-Token Equivariant Class-Attention Pooling**: 2 CaiT-style blocks reusing `lgatr`'s `SlimCrossAttention` + coupled MLP with $K = 4$ distinct `N(0, 0.02)` learnable scalar class tokens (zero vector init) attending to `[class_tokens, particle_tokens]` so tokens specialize; classifier reads concatenated 4 token scalars and $\operatorname{slog}(\langle v_k, v_k\rangle_M)$ invariants.
6. **Irrep-Block Optimization (`Muon` / `BlockNorm-AdamW`)**: Splits fused QKV (`3` chunks) and GLU (`3v`/`2s` chunks) before per-block FP32 Newton-Schulz or RMS/Spectral normalization; routes `linear_in`, `linear_out`, biases, gates, and norm gains to AdamW.

## Track 2: Pretrained `OmniLearned` Symmetry & Equivariant Hybridization

Wraps official `ViniciusMikuni/OmniLearned` (`PET v2`) checkpoints (`pretrain_s` 33 MB, `pretrain_m` 604 MB, `pretrain_l` 4.45 GB) without altering pretrained weights:
1. **Exact Detector-Plane Symmetry TTA**: Averages **raw logits** across the 4 exact $pp$ reflections $(\pm\Delta\eta, \pm\Delta\phi)$ on Top Tagging and `QG_exp` (explicitly NOT applied to `JetClass`, where the 3.8 T solenoidal magnetic field and signed $d_0, d_z$ break naive coordinate reflections); reports $4\times$ inference FLOPs cost transparently.
2. **Zero-Init Equivariant Residual Adapter & Dual-Paradigm Fusion**: Combines `PET v2` class tokens with an equivariant geometric side-branch via $\tanh(\alpha)\cdot W_{\text{fuse}} h_{\text{equi}}$ with **$\alpha = 0$ and standard Xavier/Kaiming init on $W_{\text{fuse}}$** (exact pretrained identity at step 0, nonzero $\partial\mathcal{L}/\partial\alpha$ immediately at step 1); evaluated against a val-calibrated logistic stacking control ($w_1\ell_1 + w_2\ell_2 + b$).
3. **BF16 LoRA for `OmniLearned-L`**: Loads `pretrain_l` in BF16 (~850 MB weights) with rank-16 LoRA adapters + equivariant residual branch (~4.5–5.2 GB peak VRAM, 2 epochs $\approx 6\text{ h}$ on RTX 5070 Laptop).
