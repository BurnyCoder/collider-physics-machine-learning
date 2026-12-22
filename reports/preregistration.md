> [!IMPORTANT]
> **Reader's note added after the results, 22 December 2026.** The text below preserves the [original registration](https://github.com/BurnyCoder/collider-physics-machine-learning/blob/771a068/reports/preregistration.md) including its assumptions, intended work and decision rules. Its wording is not evidence that a control passed, a split was independent, a method was optimal or a comparison was completed. See [the hypothesis-by-hypothesis review](reviews/independent-review.md), [corrections to geometry and implementation](../docs/architecture.md), [published benchmarks](state-of-the-art-review.md) and [actual runs](runs.md). The registration predates the first checked-in scores. Git order alone cannot establish when all private experiments took place.

# Preregistration: Two-Track Hillclimbing of Collider Physics Jet Taggers

- **Date of Preregistration**: 2026-12-18 (Revision v1.1 after Review Pass 1 design audit; committed and pushed to GitHub **before any training or evaluation results exist**)
- **Author**: Libor "Burny" Burian (Hypercurious Lab, `burian.lib@gmail.com`)
- **Repository**: https://github.com/BurnyCoder/collider-physics-machine-learning
- **Hardware / Compute Budget**: Local NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM), AMD Ryzen 7 260 (8C/16T), 32 GB RAM, \$0 cloud cost.
- **Minkowski Metric Convention**: $g = \operatorname{diag}(+1, -1, -1, -1)$, inner product $\langle u, v \rangle_M = u^0 v^0 - u^1 v^1 - u^2 v^2 - u^3 v^3$, matching `heidelberg-hepml/lgatr`.

---

## 1. Scientific Domain & Research Question

In collider physics at the Large Hadron Collider (LHC), jet tagging classifies hadronic jets (unordered variable-length point clouds of constituent 4-momenta $p_i = (E_i, p_{x,i}, p_{y,i}, p_{z,i})$) by partonic origin—boosted hadronic top quarks ($t \to bqq'$) vs. QCD light-quark/gluon background, quark vs. gluon jets (`QG_exp`), and 10-class heavy-resonance decays (`JetClass`).

As established in our full-text reviews ([reports/literature-review.md](literature-review.md), [reports/state-of-the-art-review.md](state-of-the-art-review.md), [reports/standardized-methods-review.md](standardized-methods-review.md)), two complementary paradigms define the 2026 frontier:
- **Track 1 (From-Scratch Explicit Lorentz Equivariance)**: `L-GATr-slim` ([Petitjean et al., 2025/2026, arXiv:2512.17011](https://arxiv.org/abs/2512.17011); [Favaro et al., 2026, arXiv:2608.02735](https://arxiv.org/abs/2608.02735)) is the #1 from-scratch tagger on Top Tagging ($R_{50} = 546 \pm 7$, $R_{30} = 2264 \pm 93$, AUC $0.9869$) and overall JetClass ($0.866$ Acc, $0.9885$ AUC), yet exhibits four documented deficits: (i) severed scalar–vector exchange in `SlimGLU`, (ii) joint rather than per-grade `RMSNorm`, (iii) absence of pairwise log-scale Minkowski attention bias / local geometric edge processing, and (iv) irrep-block step-size mismatch under entrywise optimizers (`Lion`/`AdamW`).
- **Track 2 (1B-Jet Pretrained Foundation Model)**: `OmniLearned` ([Bhimji et al., Phys. Rev. D 113, 032020, 2026; arXiv:2510.24066](https://arxiv.org/abs/2510.24066)) is the #1 pretrained tagger at $R_{30}$ ($3486 \pm 157$ for `-l`, $3208 \pm 176$ for `-m`, $2637 \pm 128$ for `-s`), yet lacks explicit detector-plane / Lorentz symmetry and has not been combined with explicit equivariant geometric representations ([arXiv:2603.08802](https://arxiv.org/abs/2603.08802)).

Meanwhile, [Pang et al. (2026), arXiv:2511.15779](https://arxiv.org/abs/2511.15779) (*SURF*) prove on a validated continuous flow-matching surrogate (`EPiC-FM`) that kinematics-only `OmniLearn` operates $1.77\times$ ($N_{\max}=40$) to $2.72\times$ ($N_{\max}=128$) below the exact Neyman-Pearson $R_{50}$ ceiling, confirming physically real headroom at full jet multiplicity.

**Central Question**: Can surgical, symmetry-preserving architectural and optimization upgrades to `L-GATr-slim` (Track 1) and symmetry-aware equivariant adaptation/fusion of pretrained `OmniLearned` (Track 2) produce statistically significant, confounder-controlled gains across Top Tagging, Quark–Gluon (`QG_exp`), and JetClass-10M?

---

## 2. Locked Preprocessing, Architectural & Loss Specifications

### 2.1 Locked Track-1 Input & Symmetry-Breaking Config (Top Tagging)
- **Backbone scale**: `num_blocks=12`, `hidden_v_channels=32`, `hidden_s_channels=96`, `num_heads=8`, `mlp_ratio=4`, `attn_ratio=1` (matching `tag_slim.yaml` in [arXiv:2512.17011](https://arxiv.org/abs/2512.17011)).
- **Precision**: **FP32** default for all Track-1 equivariant models per [arXiv:2608.02735](https://arxiv.org/abs/2608.02735) §2.2 (`bf16` tested only as explicit ablation `T1-A6`).
- **Inputs & Spurions**: Constituent 4-momenta scaled by `units = 20.0` GeV (`2411.00446` Table 9), jet rest-frame canonicalization (`canonicalize = None` vs. `rest` verified identically across all Track-1 models; default `units = 20.0`, no lab-frame distortion), 3 fixed spurion tokens $n_\pm = (1, 0, 0, \pm 1)$ and $t = (1, 0, 0, 0)$ (reducing $O(1,3)$ to exact $\mathrm{SO}(2)_z \rtimes \{1, R_x(\pi)\} \times \{1, \mathcal{P}\}$ when fixed and preserving **exact raw-4-momentum $O(1,3)$ equivariance** when particles + spurions transform jointly), and **`auxiliary_scalars = None`** (pure 4-vectors + 4-dim token-type one-hot scalars: constituent, $n_+$, $n_-$, $t$; `auxiliary_scalars = all` tested explicitly in `T1-A6`).

### 2.2 Locked Mathematical Definitions for Track-1 Extensions
1. **Per-Grade `RMSNorm` (Block pre-norms only)**: Applied at `block.norm1` and `block.norm2` with separate scalar ($\epsilon_s = 10^{-2}$) and vector ($\epsilon_v = 1.0$, avoiding $10\times$ scaling on massless lightlike Block-0 inputs) denominators; **`SlimSelfAttention.norm` and `SlimCrossAttention.norm` remain joint `SlimRMSNorm`** to prevent compounding $10^4\times$ lightlike QKV logit blowup.
2. **Compact Coupled Vector–Scalar GLU**: Adds only **+24.6k params/block (+295k total, +14.5%)**:
   - Scalar $\to$ Vector gate: $g_v = u_v + W_{s\to v} s_{\text{in}}$ where $u_v = \frac{1}{2}\langle v_1, v_2\rangle_M \in \mathbb{R}^{H_v}$ ($H_v=128$) and $W_{s\to v} \in \mathbb{R}^{H_v \times C_s}$ ($128\times 96$, zero-init).
   - Vector $\to$ Scalar readout: $\tilde{u}_v = \operatorname{sign}(u_v)\ln(1 + |u_v|) \in \mathbb{R}^{H_v}$, injected into post-GLU scalar output via $s_{\text{out}} = \mathrm{Linear}_s^{\text{down}}(\mathrm{GELU}(s_{\text{gate}}) \odot s_{\text{pre}}) + W_{v\to s}\tilde{u}_v$ where $W_{v\to s} \in \mathbb{R}^{C_s \times H_v}$ ($96\times 128$, zero-init).
   - Custom `_freeze_dead_tail_coupled()` keeps final-block `v_gates_1, v_gates_2, W_{v->s}` trainable while freezing genuinely unused final-block vector-output weights (`v_pre`, `W_{s->v}`, `down.weight_v`).
3. **Exact FP64 Rest-Frame Lund-Inspired Pairwise Attention Bias**:
   Computed in **FP64** strictly over valid non-spurion constituents (`mask & ~is_spurion`), then cast to FP32:
   - Total jet momentum $P = \sum_{k \in \text{valid, non-spurion}} p_k$, $M_J = \sqrt{\max(\langle P, P\rangle_M, \epsilon_M^2)}$ ($\epsilon_M = 10^{-5}$ GeV).
   - Boost valid constituents to jet rest frame via exact polar pure boost $B(P)$ in FP64, yielding rest-frame 4-momenta $p_i^* = (E_i^*, \vec{p}_i^*)$ with $E_i^* = \max(\langle p_i, P\rangle_M / M_J, \epsilon_E)$.
   - Exact massive/massless invariant mass squared: $m_{ij}^2 = \max(\langle p_i + p_j, p_i + p_j\rangle_M, \epsilon_m^2)$ ($\epsilon_m = 10^{-5}$ GeV).
   - Exact rest-frame opening angle (stable for both massless and massive constituents down to $10^{-15}$): $\theta_{ij}^* = \operatorname{atan2}(\|\vec{p}_i^* \times \vec{p}_j^*\|, \vec{p}_i^* \cdot \vec{p}_j^*)$ (zeroed when $|\vec{p}_i^*|$ or $|\vec{p}_j^*| < 10^{-7}$), $\Delta_{ij}^* = \max(2\sin(\theta_{ij}^*/2), \epsilon_\Delta)$.
   - $z_{ij}^* = \frac{\min(E_i^*, E_j^*)}{\max(E_i^* + E_j^*, \epsilon_E)}$, $k_{T,ij}^* = \max(\min(E_i^*, E_j^*)\,\Delta_{ij}^*, \epsilon_{k_T})$, $f_{E,ij}^* = \frac{\max(E_i^* + E_j^*, \epsilon_E)}{M_J}$.
   - Five log features $(\ln m_{ij}^2, \ln\Delta_{ij}^*, \ln k_{T,ij}^*, \ln z_{ij}^*, \ln f_{E,ij}^*)$ (4 algebraically independent for massless pairs, plus dimensionless pair energy fraction), zero-masked on diagonal ($i=j$), spurion, class-token, and padded entries, passed through a compact checkpointed 3-layer pointwise Conv/LayerNorm/GELU network (`5 -> 32 -> 32 -> H`) with **`W_out = 0, b_out = 0`** and per-block learnable head gates initialized to **`gamma_l = 1.0`** (guaranteeing exact zero bias at step 0 with full nonzero multi-layer gradient immediately at step 0).
4. **Multi-Token Equivariant Class-Attention Pooling**: 2 CaiT-style blocks reusing `lgatr`'s `SlimCrossAttention` + coupled MLP with $K=4$ distinct `N(0, 0.02)` scalar class tokens (zero vector init) cross-attending to `[class_tokens, particle_tokens]` so tokens interact and specialize; final classifier reads concatenated 4 token scalars + $\operatorname{slog}(\langle v_k, v_k\rangle_M)$ invariants.
5. **Irrep-Block Optimization (`Muon` & `BlockNorm-AdamW`)**: Splits fused QKV (`3` chunks) and GLU (`3v`/`2s` chunks) along `dim=0`; applies FP32 Newton-Schulz (`5` steps, aspect scaling $\sqrt{\max(1, m/n)}$) or per-block RMS/Spectral normalization separately to each 2D hidden matrix $W_v, W_s$; routes `linear_in`, `linear_out`, biases, gates, and norm gains to AdamW. Each optimizer gets a matched val-only 4-LR × 15k-step calibration probe (`wd ∈ {0, 0.01}`).
6. **Smooth Partial-AUC / Hard-Negative Loss ($H_5$)**:
   $$\mathcal{L}_{\text{tail}} = \mathcal{L}_{\text{CE}} + \lambda \cdot \frac{1}{|S^+|\,|S^-_{\text{top-}q}|} \sum_{i \in S^+} \sum_{j \in S^-_{\text{top-}q}} \operatorname{softplus}\!\left(\frac{m - (\ell_i - \ell_j)}{\tau}\right),$$
   where $S^-_{\text{top-}q}$ are the top $q = 10\%$ highest-scoring background jets in each batch (targeting the high-rejection upper tail), margin $m = 1.0$, temperature $\tau = 0.5$, and $\lambda \in \{0.05, 0.1, 0.2\}$ selected strictly on `val`.
7. **Track-2 Adapter & TTA ($H_6$)**:
   - Symmetry TTA averages **raw logits** over the 4 exact $pp$ reflections $(\pm\Delta\eta, \pm\Delta\phi)$ on Top Tagging and `QG_exp` ONLY (explicitly NOT applied to `JetClass` where the 3.8 T solenoidal B-field and signed $d_0/d_z$ break naive coordinate reflections).
   - Zero-init equivariant adapter sets gate $\alpha = 0$ ($\tanh(0)=0$) with standard Xavier/Kaiming init on the side-branch output projection (preventing double-zero saddle point).

---

## 3. Pre-Specified Hypotheses & Falsification Criteria (Aligned 1-to-1 with `runs.md`)

**Two-Stage Evidence Protocol**:
- **Stage 1 (Causal Screening, single seed `42`)**: Screens individual ablations (`T1-A1..A6`, `T2-A1`) on identical seed `42` using paired bootstrap 95% CIs + cross-seed noise floor check ($|\Delta R_{50}| > 2\sigma_{\text{seed}}$).
- **Stage 2 (Confirmatory Inference, $n = 5$ independent seeds in `T1-S1`; $n = 3$ in `T2-S1`)**: Formal hypothesis testing on pre-specified co-primary metrics via two-sided Welch/paired $t$-test with Holm–Bonferroni correction across the 6 primary tests ($\alpha = 0.05$), reporting all individual seed values, 95% $t$-intervals, and combined uncertainty $\sigma = \sqrt{\sigma_{\text{seed}}^2 + \sigma_{\text{boot}}^2}$.

| ID | Hypothesis | Exact Comparison (`runs.md`) | Co-Primary Metric(s) | Exact Falsification Criterion |
| :---: | :--- | :--- | :--- | :--- |
| **$H_{1a}$** | **Coupled Vector–Scalar GLU** improves `L-GATr-slim` beyond parameter count and restores $h_s$ jet-invariant accessibility. | `T1-S1` (5 seeds: Full Track-1 vs. 5-seed param-matched wider `T1-B2` & verbatim `T1-B1`) + Stage-1 ablation `T1-A1` (`-CoupledGLU`). Mechanistic diagnostic: $h_s$ linear probe $R^2$ on $m_J, \tau_3$. | Top Tagging **test NLL** and **$R_{50}$** (secondary: $R_{30}$, AUC). | Falsified if 5-seed Welch $t$-test fails to beat param-matched `T1-B2` on both test NLL and $R_{50}$ (Holm-adjusted $p \ge 0.05$ or wrong sign), OR if `T1-A1` (`-CoupledGLU`) matches/beats `T1-M1`. |
| **$H_{1b}$** | **Per-Grade `RMSNorm`** (block pre-norms only) improves stability & discrimination over joint `SlimRMSNorm`. | Stage-1 ablation `T1-A2` (`-PerGradeNorm`) vs. `T1-M1` (promoted to 5-seed check if Stage-1 passes). | Top Tagging **test NLL** and **$R_{50}$**. | Falsified if `T1-A2` matches or beats `T1-M1` on test NLL and $R_{50}$. |
| **$H_2$** | **Exact $O(1,3)$ Rest-Frame Lund-Inspired Pairwise Bias** improves tagging while maintaining exact raw-4-momentum boost invariance (unlike LHC detector-frame bias). | Stage-1 `T1-A3` (`-LundBias`) & `T1-A4` (`LHC-Bias`) vs. `T1-M1`; generalization `T1-M4a/b` vs. `T1-B5a/b` (`QG_exp`, `JetClass-10M` full 20M test); boost sweep $\gamma \in \{1, 1.5, 2, 3, 5\}$. | Top **test NLL** & **$R_{50}$**; boost logit error $|\ell(\Lambda x)-\ell(x)|/(|\ell(x)|+10^{-8})$. | Falsified if `T1-A3` (`-LundBias`) matches or beats `T1-M1` on Top NLL and $R_{50}$, OR if `O(1,3)-Lund` fails to improve boost invariance over `T1-A4` (`LHC-Bias`). |
| **$H_3$** | **Multi-Token CaiT Equivariant Class-Attention Pooling** outperforms single global-token aggregation. | Stage-1 `T1-A5a` (`-ClassAttn`, single global token) vs. `T1-M1` (with `T1-A5b` testing optional `+LocalKNN`). | Top **test NLL** and **$R_{50}$**. | Falsified if `T1-A5a` matches or exceeds `T1-M1` on test NLL and $R_{50}$. |
| **$H_4$** | **Irrep-Block Optimization (`Muon` / `BlockNorm-AdamW`)** improves convergence over upstream `Lion` on identical Track-1 architecture. | Val-selected best of `Muon`/`BlockNorm-AdamW` vs. `Lion` across **$n=5$ seeds** (`T1-S1`, paired initializations); `AdamW` as secondary control. Secondary diagnostic: cross-seed std & irrep spectral ratio $R$. | Top **test NLL** and **$R_{50}$**. | Falsified if the val-selected irrep-block optimizer fails to beat `Lion` on 5-seed paired $t$-test (Holm-adjusted $p \ge 0.05$ or wrong sign) on test NLL and $R_{50}$. |
| **$H_5$** | **Smooth Partial-AUC Tail Calibration Loss** improves $R_{30}$ without degrading $R_{50}$, calibrated ECE, or background mass sculpting. | `T1-M3` (`CE + PartialAUC`) vs. `T1-M1` (pure `CE`), same architecture & seed(s). | Top **$R_{30}$** (primary); guardrails: $R_{50}$, val-temp-scaled ECE, QCD DCorr$(s, m_J)$, $\varepsilon_S=0.50$ JSD, mass-windowed ($[140, 210]$ GeV) $R_{50}$. | Falsified if paired bootstrap 95% CI on $\Delta R_{30}$ includes $\le 0$, OR $R_{50}$ drops beyond bootstrap CI, OR temp-scaled ECE worsens $>20\%$ relative, OR QCD DCorr increases $>10\%$ relative. |
| **$H_{6a/b}$** | **Track 2 (`OmniLearned` + Symmetry TTA & Equivariant Fusion)**: (a) 4-fold $(\pm\Delta\eta, \pm\Delta\phi)$ logit-averaging TTA improves `OmniLearned-s/m/l`; (b) Dual-Paradigm Fusion beats both standalone models AND a **val-calibrated logistic stacking ensemble** ($w_1\ell_1 + w_2\ell_2 + b$) of the same two models. | `T2-B1`, `T2-M1`, `T2-M2`, `T2-M3` (Fusion vs. val-calibrated stacking control), `T2-M4` (BF16 LoRA `OmniLearned-l`), `T2-S1` (3-seed confirmation). | Top **test NLL**, **$R_{50}$**, **$R_{30}$** (secondary: `QG_exp`). | (a) Falsified if Symmetry-TTA paired bootstrap 95% CI on $\Delta R_{50}$ and $\Delta \text{NLL}$ includes 0. (b) Falsified if representation fusion fails to exceed val-calibrated logistic stacking within paired bootstrap 95% CI & 3-seed mean. |

---

## 4. Controls, Anti-Leakage & Pre-Hoc Discipline

1. **Negative & Invariance Controls (`T1-C1` & Unit Tests)**:
   - *Label-shuffle training control*: Train on randomly permuted labels $\implies$ must yield test $\text{AUC} = 0.50 \pm 0.01$.
   - *Across-jet feature-shuffle control*: Randomly permute particle features across jets at eval $\implies$ must collapse to $\text{AUC} = 0.50 \pm 0.01$.
   - *Deterministic invariance unit tests*: Exact $0.0$ diff under constituent order permutation and appending zero-padded particles; $< 10^{-4}$ (FP32) / $< 10^{-9}$ (FP64) relative logit diff under random $\mathrm{SO}^+(1,3)$ Lorentz transforms.
2. **Confounder Controls**:
   - *Capacity*: 5-seed parameter-matched wider verbatim `L-GATr-slim` (`T1-B2`, within $\pm 3\%$ of `T1-M1` params).
   - *Precision*: FP32 across Track 1; explicit `bf16` ablation (`T1-A6`).
   - *PID*: `QG_exp` strictly separated from `QG_full`.
   - *Ensembling*: Val-calibrated logistic stacking control for `T2-M3`.
3. **Zero Test Leakage**: Hash-verified disjoint train/val/test splits (`JetClass` locked to `part0 10M train / fixed stratified 500k val / FULL 20M official test`); all tuning/checkpointing on `val` only; `test` evaluated once per frozen model.
4. **Pre-Hoc vs. Post-Hoc Tracking**: Any deviation or follow-up exploration not specified above will be explicitly tagged `[POST-HOC / EXPLORATORY]` in `reports/experiments/` and `paper/main.tex`.
5. **Single-Source Numbers**: All numbers in `README.md`, `reports/`, `site/`, and `paper/main.tex` are generated strictly from `results/*.json` via `uv run python scripts/regenerate_all.py`.
