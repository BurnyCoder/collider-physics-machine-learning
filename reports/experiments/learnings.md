# Cumulative Research & Engineering Learnings

*Chronological record of insights from full-text literature review, SoTA code inspection, errors encountered, root causes, and design decisions.*

## Phase 1–2 Learnings (Full-Text Literature & Upstream Code Audit)

1. **Reading full papers prevented a silent `bfloat16` precision pitfall**:
   - *Initial plan*: Use `bf16` AMP on Track-1 `L-GATr-slim` to save VRAM on the 8 GB RTX 5070.
   - *What we discovered*: Reading [Favaro et al. (Aug 2026), arXiv:2608.02735](https://arxiv.org/abs/2608.02735) §2.2 in full revealed that `bf16` AMP degrades `L-GATr`, `L-GATr-slim`, and `LLoCa` performance enough to be impractical on large datasets, forcing FP32 training.
   - *Fix adopted*: Default Track-1 equivariant training to pure FP32 (using micro-batching + gradient accumulation to stay within ~2.8–4.8 GB VRAM), while keeping `bf16` only as an explicit controlled ablation (`T1-A6`).

2. **Three independent sources converged on `L-GATr-slim`'s severed vector–scalar exchange**:
   - Direct code reading of `heidelberg-hepml/lgatr/lgatr/layers/slim_layers.py` showed `SlimLinear` and `SlimGLU` have zero vector$\to$scalar or scalar$\to$vector cross-talk.
   - [Petitjean et al., arXiv:2512.17011](https://arxiv.org/abs/2512.17011) §2.5 explicitly blamed shallow-depth degradation on *"limited number of operations that exchange information between the scalar and vector channels"*, and Table 3 showed a $-15.8\%$ JetClass $t\to bqq'$ drop vs. full `L-GATr`.
   - [Agarwal et al., arXiv:2606.21790](https://arxiv.org/abs/2606.21790) Table 3 showed linear-probe drops in `L-GATr-slim`'s scalar stream $h_s$ for jet mass ($0.953$ vs. $0.983$), multiplicity ($0.827$ vs. $0.923$), and $\tau_3$ ($0.766$ vs. $0.809$).
   - Meanwhile, [Bahl et al., arXiv:2611.05463](https://arxiv.org/abs/2611.05463) Eq. (31) (same research group) upgraded `SlimRMSNorm` to **per-grade RMSNorm** for stability.

3. **Pairwise attention memory trap avoided**:
   - Reading [arXiv:2505.03258](https://arxiv.org/abs/2505.03258) (`IAFormer`) and [arXiv:2508.14898](https://arxiv.org/abs/2508.14898) (`MIParT-L`) in full revealed that layer-by-layer 32–64 channel pair tensors consume **19.3–53.6 GB VRAM** (impossible on 8 GB VRAM).
   - *Fix adopted*: Compute a ParT-style **shared** exact $O(1,3)$-invariant rest-frame Lund-plane bias once (`(B, H, N, N)`, ~10–25 MB) with lightweight per-layer learnable head gates $\gamma_l \in \mathbb{R}^H$.

4. **Cross-field equivariant optimization discovery (`arXiv:2609.08381`)**:
   - [Manolache & Niepert (NeurIPS 2026), arXiv:2609.08381](https://arxiv.org/abs/2609.08381) proved that parameter sharing across irrep components ($W_v \otimes I_4$ vs. $W_s \otimes I_1$) induces a spectral step-size mismatch under entrywise optimizers, directly linking to `L-GATr-slim`'s cross-seed instability reported in [arXiv:2603.08802](https://arxiv.org/abs/2603.08802). Testing per-irrep-block `Muon` and `BlockNorm-AdamW` on $O(1,3)$ collider transformers is a clean, high-leverage scientific hypothesis ($H_4$).

5. **Real statistical headroom confirmed by `SURF` (`arXiv:2511.15779`)**:
   - Debunked GPT-based $>10\times$ ceiling claims while confirming $1.77\times$ ($N=40$) to $2.72\times$ ($N=128$) genuine $R_{50}$ headroom below the exact Neyman-Pearson limit of `EPiC-FM`.

6. **Avoiding PID & metric traps**:
   - Never mix `QG_exp` (5-class detector PID) with `QG_full` (truth hadron subtypes).
   - Never judge models on single-seed Top $R_{30}$ alone (only ~57–87 bg jets pass out of 200k); always co-report $R_{50}$, AUC, NLL, paired bootstrap 95% CIs, and 3–5 seed spreads.
