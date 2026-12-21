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

## Review Pass 2 Learnings (Independent Code, Math & Upstream Audit, 2026-12-18)

16. **`OmniLearned` Windows CUDA & pretrain geometry alignment (C1–C3, M4–M5)**:
    - `PET2` defaults to `attention_backend="auto"` (invoking Triton `flex_attention` on CUDA, which crashes on Windows without `triton`) and `K=15, num_coord=3` (whereas official `omnilearned/cli.py` pretraining uses `K=10, num_coord=2` 2D angular kNN). Passing `attention_backend="sdpa"`, `K=10, num_coord=2`, auto-enabling pretrained `pid_embed`/`add_embed`, adding `LoRAOmniAttention` around `Attention.in_proj_weight`, and matching official differential Lion (`lr_body=1e-5, lr_head=5e-5, wd=0, betas=(0.95, 0.98)`) resolved every Track-2 fidelity gap.
17. **Packed sparse frames & `frames.matrices` for exact $O(1,3)$ `LLoCa` (C4)**:
    - Using `frames.inv` instead of `frames.matrices`, padding into `EquiEdgeConv`, and setting lab-frame `gamma_max=5.0, mass_reg=1e-3` broke `LLoCa`'s $O(1,3)$ equivariance (`1.016` error). Packing strictly valid tokens via `ptr`, transforming with `TensorRepsTransform(TensorReps("1x1n"))`, unpacking via `to_dense_batch`'s `dense_mask`, and keeping `gamma_max=None, mass_reg=None` achieved `< 1e-8` FP64 Lorentz equivariance and `< 1e-9` padding isolation.
18. **Upstream Zenodo `2603256` exact full-split duplicate-jet discovery (`1.1700%` train–test overlap!)**:
    - Our exact vectorized + SHA-256 permutation-invariant audit across the **entire** official MD5-verified Kasieczka et al. (2019) Top Tagging splits (`train=1,211,000`, `val=403,000`, `test=404,000`, verified row-for-row in raw `train.h5`/`test.h5`, e.g. `test[672] == train[629567]`, 52 bit-for-bit identical constituents) uncovered:
      - `train x test`: **`4,727` exact duplicates (`1.1700%` of official test, `Top frac = 0.4967`, median `N = 49.0`)**
      - `train x val`: **`4,692` exact duplicates (`1.1643%` of official val)**
      - `val x test`: **`1,569` exact duplicates (`0.3884%` of official test)**
    - At high-rejection operating points ($R_{30} \approx 2200\text{–}3500$, where only ~60–90 QCD jets pass out of 202k), `1.17%` exact train–test leakage is a critical confounder for any memorizing model. We keep the official 404k test split untouched for exact literature comparability AND automatically co-report `test_metrics_dedup` (`399,273` strictly disjoint test jets) in every evaluation run (`find_train_test_duplicate_mask`).
19. **Exact ROC plateau handling (`M1`) & unbiased block U-statistic DCorr (`M10`)**:
    - Using `searchsorted(tpr, target_tpr, side="left")` prevents `np.interp` from picking the worst rightmost FPR on exact grid plateaus; averaging block U-statistics `dcov2_{xy,xx,yy}` before taking `sqrt` eliminates positive Jensen bias near $\text{DCorr}=0$.

## Phase 5 Early-Run Engineering & Physics Learnings (2026-12-19)

20. **Live empirical confirmation of vector-vs-scalar irrep gradient mismatch (`arXiv:2609.08381`)**:
    - During `T1-M1` early warmup (`steps 100 -> 800`), the live logged irrep spectral ratio $R = \sigma_{v,\text{med}} / \sigma_{s,\text{med}}$ collapsed from `1.80 -> 0.025–0.058` (a **$20\text{–}40\times$ spectral imbalance** between 4-vector and scalar weight gradients) before recovering to `0.19–0.75` as scalar loss dropped (`1.10 -> 0.22`), providing direct live physical evidence motivating $H_4$ (`T1-M2`: `SplitBlockMuon` / `BlockNorm-AdamW`).
21. **Mathematically unbiased throughput optimization without class-ratio confounding**:
    - Measuring Top Tagging multiplicity showed `Top mean N = 54.8 > QCD mean N = 43.3`. Naive cross-step length bucketing (`Bucket x 4..32`) yields `2.0x–3.0x` $O(N^2)$ FLOPs speedup **but inflates per-step `sig_frac` std from `0.062 -> 0.224` (`p5=0.00, p95=0.73`)**, introducing a severe class-imbalance gradient confounder.
    - *Unbiased solution implemented (`WithinMacroBatchLengthSampler` + `LengthSortedBatchSampler` + `ThreadedPrefetchLoader` + `pad_to_multiple_of=8`)*:
      1. Draw a 100% IID random macro-batch of `B_eff = 128` jets, length-sort **strictly inside** that macro-batch into `4` micro-batches of `32`, cutting $O(N^2)$ padding FLOPs by **`2.08x`** and peak VRAM by ~45% with **exact `< 1e-4` mathematical gradient identity** to unbucketed IID `B_eff=128` (verified in `test_within_macrobatch_length_sampler_exact_gradient_equivalence`; automatically disabled for pairwise batch loss `T1-M3`).
      2. Sort `val`/`test` evaluation batches by constituent length (**`3.34x`** speedup!) over the exact canonical prefix `[0, max_items)` and restore ascending canonical `indices` order before saving logits, probe features, and class-balanced canonical sample jets (4 QCD + 4 Top) so all models compare on the exact same 8 test jets!
      3. Run `JetCollator` in a single daemon background thread (`ThreadedPrefetchLoader`) with zero Windows process-spawn RAM duplication to push RTX 5070 utilization from `~65% -> ~95%`.
22. **Empirical TF32 failure (`300x` worse $O(1,3)$ equivariance) & shared-pool CUDA Graphs (`3x–8.6x` exact IEEE FP32 speedup on Windows WDDM)**:
    - Controlled RTX 5070 benchmarking on real Top Tagging jets showed that enabling TF32 matmul (`allow_tf32=True`) yielded only ~8% throughput gain while inflating $\gamma=2$ $O(1,3)$ boost invariance error by **300×** (`1.18e-4 -> 3.85e-2`). We therefore enforce `allow_tf32=False` programmatically for all Track-1 FP32 runs.
    - Profiling eager micro-batches (`B=16/32/64`) revealed near-constant ~290–330 ms/micro-batch with `Self CPU time = 256 ms` (~95% Windows WDDM driver launch overhead across ~4,500 PyTorch ops!).
    - *Fix adopted (`BucketedCUDAGraphTrainRunner` & `BucketedCUDAGraphEvalRunner` in `src/collider_ml/training/cuda_graphs.py`)*: Pre-capturing shared-pool (`torch.cuda.graph_pool_handle()`) CUDA Graphs across bucketed lengths `N in {48, 64, 80, 96, 112, 136}` with `set_to_none=False` and `B_micro=32 x 4 = 128` achieved **`31.9 ms` (`N=48`, 8.64× speedup)** to **`71.2 ms` (`N=96`, 4.46× speedup)** with **`max_gdiff = 0.00e+00`** bit-for-bit identical IEEE FP32 gradients and **`2.78 GiB`** shared VRAM (slashing full 200k-step `T1-M1` runtime from ~34 h down to ~11 h and 64k validation from 5 min to ~15 s!). Also fixed `eval_batch_size: 128 -> 64` after observing unbucketed `B=128` eval pushing total VRAM to `7,529/8,151 MiB` (WDDM paging).
23. **Stage-1 causal screening discovered two genuine negative results ($H_{1b}, H_3$) and three additive positive breakthroughs ($H_{1a}, H_2, H_4$)**:
    - See full table in [t1_stage1_screening/experiment.md](t1_stage1_screening/experiment.md) and [t1_stage1_screening/learnings.md](t1_stage1_screening/learnings.md).
    - Pausing `T1-M1` cleanly at step `50,000` (`val_loss=0.1647, AUC=0.98245, R50=260.4`) and running 14 controlled 2.5k–5k causal probes proved: (i) `PerGradeRMSNorm` hurt vs. joint `SlimRMSNorm` even at exact Bahl et al. `eps_v=0.01` (`+0.0050` NLL, and `+0.0368` at `eps_v=1.0`), (ii) removing the 12-block prepended global token for end-only `ClassAttn` hurt by `+0.0086` NLL under `aux=none`, (iii) shape-batched `torch.bmm` FP32 `SplitBlockMuon` (PR #10, `4.7 st/s`, `3.57×` faster than per-chunk eager) cut `-0.0135` NLL over `Lion` on verbatim `LGATrSlim` and `-0.0292` NLL over `AdamW`, and (iv) combining `SlimRMSNorm + CoupledSlimMLP + RestFrameLundBias + GlobalToken` (`2.33M`) with `SplitBlockMuon(lr=5e-4)` hit **`val_loss=0.15974, acc=93.52%, AUC=0.98345`** at step 5,000 (`0.53` epochs, pure `aux=none`).
24. **Multi-epoch regularization scaling law for `SplitBlockMuon` & `BytesIO` atomic checkpointing (`T1-M2v2`)**:
    - See [t1_m2_c2_top_muon_s42/learnings.md](t1_m2_c2_top_muon_s42/learnings.md). Under `wd=0.01, dropout=null` (per-step decay $\eta\lambda = 5\times 10^{-6}$, `12×` weaker than `Lion wd=2.0`), `T1-M2v2` peaked at Epoch 8 (`step 75k`: official 404k test **`Acc=94.20%, AUC=0.98674, R50=487.7, R30=1999.1, val-T-scaled NLL=0.14512, ECE=0.00255`**; dedup `AUC=0.98673, R50=485.5`) while `lr` was still `3.5e-4`, then overfitted by Epoch 11 (`mean_tr=0.101, val=0.1646`). Matching Moonlight (`arXiv:2502.16982`) `wd=0.12–0.15` + `dropout=0.05` + 100k-step cosine schedule is the exact next hillclimbing lever (`T1-M2v3`).
    - Serializing checkpoints to `io.BytesIO()` + `os.fsync` retry + `os.replace` (PR #12) cut checkpoint write latency `55s → 1s` and eliminated external-drive (`D:\`) `ios_base::badbit` errors completely.
25. **Review Pass 3 FP32 collinear tower mass cliff & `log1p(m^2)` physics floor (`lund_bias.py`)**:
    - On exact collinear Delphes towers ($\Delta_{ij}^*=0$), FP32 rounding perturbs $m_i^2$ by $\pm O(10^{-2})\text{ GeV}^2$ under $\gamma=3$ boosts, creating a `+19.16` jump against the `1e-10` hard clamp in `ln m_ij^2` (even though pure FP64 equivariance on frozen `best.pt` is `9.95e-8`). Replacing hard clamps with opt-in `smooth_floors=True` (`ln(1 + m_ij^2/GeV^2)` hadronization scale + `1e-3` angular/kT floors) cut the collinear FP32 boost error by **`>1,700×`** (`18.52 → 0.0109`), verified by TDD regression test `test_rest_frame_lund_smooth_floors_eliminates_collinear_fp32_cliff`.
26. **Fast Controls (`T1-C1b`, `T1-C1a`, `T1-C2`) — Methodological & Physics Findings**:
    - `T1-C1b` verified exact chance (`AUC = 0.49857 [0.49673, 0.50015]`, `R50 = 1.992`, `DCorr = 0.0`), proving zero evaluation leakage.
    - `T1-C1a` proved a subtle negative-control pitfall: shuffled-label training drove proper scoring rules to exact coin-flip entropy (`NLL = 0.69279 ≈ ln 2`, `Brier = 0.24982 ≈ 0.25`, `p ∈ [0.493, 0.509]`), yet single-seed rank-invariant AUC against unshuffled real labels was `0.373` (step 1k) $\to$ `0.574` (step 2k) because even **untrained step-0** smooth equivariant networks span `AUC ∈ [0.282, 0.724]` across 5 random seeds on the strongly separated Top-vs.-QCD manifold!
    - `T1-C2` (`PFN`, `57k`, 6.3 ep) showed heavy QCD mass sculpting (`DCorr = 0.7975`, windowed `R50 = 17.8`), whereas `T1-M2v2` sculpted *less* (`DCorr = 0.6692`) while delivering `5.37×` higher mass-windowed `R50 = 95.6` and stronger `tau32` substructure encoding (`0.5458 vs. 0.4083`).
27. **Flagship Breakthrough `T1-M2v3` (Moonlight-Scale `Reg-Muon` + `SlimDropout(0.05)` + Smooth `log1p(m^2)` Lund Floors + 100k Cosine)**:
    - Eliminated `T1-M2v2`'s Epoch-8 memorization completely and delivered decisive paired gains on all 404k official Top test jets (`Acc=94.30%`, `AUC=0.98730 [0.98704, 0.98756]`, `R50=573.6 [516.4, 639.0]`, `R30=2347.8 [1941.5, 2969.3]`, dedup `AUC=0.98730 / R50=575.0 / R30=2375.4`, val-$T$-scaled `NLL=0.14189 / ECE=0.00143`; paired vs. `T1-M2v2`: `ΔAUC=+0.00056`, `ΔR50=+84.4`, `P=1.000`).
    - Smooth Lund floors achieved **0/1,024 boost flips across $\gamma \in \{1.0, 1.5, 2.0, 3.0, 5.0\}$** (`38–130×` lower relative logit error, `abs_prob_err_mean <= 1.5e-4`), and 96-dim `h_s` linear probes beat published `L-GATr-slim` across `m_J` (`0.9785`), `N` (`0.9442`), `tau3` (`0.8537`), and `tau21` (`0.5629`), while raising mass-windowed `[140, 210]` GeV rejection to `R50=108.5 / R30=474.5` (`6.10× / 8.75×` above PFN).
    - Next causal test: matched regularized local baselines `T1-B1-Muon-Reg` (`2.03M`) and param-matched `T1-B2-Muon-Reg` (`2.34M`) to separate architectural ($H_{1a}+H_2$) vs. optimizer/regularization ($H_4$) gains cleanly.
