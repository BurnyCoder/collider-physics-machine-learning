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
   - Never judge models on single-seed Top $R_{30}$ alone (only ~57–87 bg jets pass out of 200k); always co-report $R_{50}$, AUC, NLL, paired bootstrap 95% CIs, and 5-seed Welch/paired $t$-tests.

## Review Pass 1 Learnings (Adversarial Design Audit, 2026-12-18)

7. **Lightlike Block-0 explosion under per-grade QKV norm (C1)**: On massless Top Tagging inputs ($\langle p_i, p_i\rangle_M = 0$), applying per-grade `RMSNorm` ($\epsilon=0.01$) at both block pre-norm and attention QKV norm would multiply `q_v` and `k_v` by $100\times$ each ($10^4\times$ Minkowski logit blowup). Keeping QKV norm joint + setting $\epsilon_v = 1.0$ eliminates this failure mode completely.
8. **Avoiding hidden +87% parameter bloat & dead-tail gradient bugs (C2)**: Putting cross-projections inside `mlp_ratio=4` expanded dims (`384 x 128`) would add +1.77M params; moving `s->v` to input scalars (`96 -> 128`) and `v->s` to post-GLU scalars (`128 -> 96`) cuts overhead to +14.5% (+295k total) while custom `_freeze_dead_tail_coupled()` preserves final-block $v\to s$ gradients.
9. **Double-zero-init saddle point avoidance (C3, C9)**: Both the Lund bias (`W_out=0, b_out=0` with `gamma_l=1.0`) and the Track-2 adapter (`alpha=0` with Xavier-init side-branch output) must zero-initialize ONLY ONE factor so step-0 output matches baseline while step-0 gradients remain strictly nonzero.
10. **Fused QKV/GLU splitting for `Muon` / `BlockNorm` (C7)**: `SlimSelfAttention.linear_in` and `SlimGLU.linear` fuse multiple semantic maps along `dim=0`; per-block orthogonalization must split them into 3 (QKV/vector-GLU) and 2 (scalar-GLU) chunks and route `linear_in`, `linear_out`, and 1D params to AdamW.

## Phase 3 Engineering, TDD & Hardware Learnings (2026-12-18)

11. **TDD caught `SlimLinear`'s scalar parameter naming (`linear_s.weight` vs. `weight_s`)**:
    - `test_infer_split_chunks_fused_projections` caught that `lgatr`'s `SlimLinear` stores scalar weights under `linear_s.weight` rather than `weight_s`. Fixing this in both `infer_split_chunks` and `compute_irrep_spectral_ratio` ensured 2-way scalar-GLU splitting in `SplitBlockMuon` and genuine vector-vs-scalar spectral-ratio logging.
12. **TDD caught dead Block-0 vector query parameters in CaiT class attention & led to a cleaner equivariant init**:
    - Initializing `cls_v = 0` caused `cls_blocks.0.norm_q.weight_v` and `cls_blocks.0.cross_attn.linear_in_q.weight_v` to receive zero gradient on every step.
    - *Fix adopted*: Initialize `cls_v[:, k] = cls_v_scales[k] * mean_valid(h_v)` using learnable per-token scalar scales multiplying the masked mean constituent 4-vector—strictly $O(1,3)$-equivariant, permutation/mask-invariant, gives nonzero step-0 gradients to every parameter, and enables Minkowski vector queries already in `cls_blocks[0]`.
13. **Scheduler compatibility bug caught in `SplitBlockMuon`**:
    - Storing auxiliary AdamW learning rate in a separate `group["adamw_lr"]` key would have prevented PyTorch's `LambdaLR` cosine scheduler from decaying AdamW parameter groups. Routing all groups through `group["lr"]` fixed cosine decay across every parameter group (verified by `test_optimizers.py`).
14. **13x consumer-GPU speedup on exact rest-frame Lund bias without losing FP64 precision**:
    - Profiling on RTX 5070 Laptop (1:64 FP64:FP32 consumer ratio) revealed that computing $O(BN^2)$ pairwise Lund features in FP64 took `83.3 ms/batch` (35% of total step time).
    - *Fix adopted*: Perform ONLY the $O(BN)$ jet-rest-frame polar boost and single-particle kinematics in FP64 (`< 0.1 ms`), then compute $O(BN^2)$ pairwise features in input precision ($\ge$ FP32, preserving FP64 for FP64 tests) via the strictly non-negative, subtraction-free identity $\Delta_{ij}^* = \|\hat{u}_i - \hat{u}_j\|_2$ (`cdist(..., compute_mode='donot_use_mm_for_euclid_dist')`) and $m_{ij}^2 = m_i^2 + m_j^2 + 2\frac{m_i^2 p_j^2 + m_j^2 p_i^2 + m_i^2 m_j^2}{E_i E_j + p_i p_j} + p_i p_j (\Delta_{ij}^*)^2$. Cut GPU time from `83.3 ms -> 6.47 ms` while matching exact FP64 reference to `1.64e-14` on massive jets.
15. **Windows compatibility notes**:
    - `omnilearned.dataloader` imports POSIX-only `fcntl`; our unified CSR pipeline imports ONLY `omnilearned.network`, `omnilearned.checkpoint`, and `omnilearned.utils`, running natively on Windows with `torch==2.11.0+cu128` (Blackwell RTX 5070) and matching `T1-B2` (`hidden_v=32, hidden_s=112`: `2.672M` params vs. `T1-M1`: `2.717M`, `-1.66%`).
    - Benchmarking verified `T1-M1` runs in pure FP32 at `B_micro=64, grad_accum=2` (`checkpoint_blocks=False`) in only **2.04 GiB peak VRAM** (3.3x faster than `B=32` with checkpointing).
