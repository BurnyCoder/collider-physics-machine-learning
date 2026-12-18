# Literature Review: Collider Physics Machine Learning, Lorentz-Equivariant Transformers, and Foundation Models

*Prepared via full-text reading of primary arXiv papers (2022–2026) and direct inspection of official repositories (`heidelberg-hepml/lgatr`, `heidelberg-hepml/lloca`, `heidelberg-hepml/tagging-guide`, `ViniciusMikuni/OmniLearned`).*

---

## 1. Evolution of Jet Tagging Representations in Collider Physics

Hadronic jets—collimated sprays of stable particles produced by the showering and hadronization of high-energy quarks and gluons—are the canonical objects of collider physics machine learning at the Large Hadron Collider (LHC). Community reviews ([Butter et al., 2019, arXiv:1902.09914](https://arxiv.org/abs/1902.09914); [Nachman et al., 2022, arXiv:2203.07462](https://arxiv.org/abs/2203.07462); [Plehn et al., 2022, arXiv:2211.01421](https://arxiv.org/abs/2211.01421); [HEPML Living Review](https://iml-wg.github.io/HEPML-LivingReview/)) document four successive paradigms:

1. **Physics-Engineered Observables & BDTs**: Hand-crafted substructure variables such as $N$-subjettiness $\tau_N$ ([Thaler & Van Tilburg, 2011, arXiv:1011.2268](https://arxiv.org/abs/1011.2268)) and Energy Flow Polynomials fed to BDTs/MLPs ($R_{30} \approx 90\text{–}867$ on Top Tagging).
2. **Jet Images & Ordered Sequences**: Discretized $(\eta, \phi)$ calorimeter images processed by CNNs ([Cogan et al., 2015, arXiv:1407.5675](https://arxiv.org/abs/1407.5675); [de Oliveira et al., 2016, arXiv:1511.05190](https://arxiv.org/abs/1511.05190); ResNeXt-50) or QCD clustering trees ([Louppe et al., 2019, arXiv:1702.00748](https://arxiv.org/abs/1702.00748)).
3. **Permutation-Invariant Particle Clouds & Graph Networks**: Treating jets as unordered variable-length sets of 4-momenta—Deep Sets / Energy Flow Networks (EFN, IRC-safe) and Particle Flow Networks (PFN) ([Komiske et al., 2019, arXiv:1810.05165](https://arxiv.org/abs/1810.05165)), and dynamic kNN EdgeConv graphs (**ParticleNet**, [Qu & Gouskos, 2020, arXiv:1902.08570](https://arxiv.org/abs/1902.08570), reaching $R_{30} = 1615 \pm 93$).
4. **Interaction-Biased Transformers, Lorentz-Equivariant Transformers & Foundation Models (2022–2026)**: Scalable attention backbones combining pairwise QCD kinematics, explicit spacetime symmetry ($O(1,3)$ / $\mathrm{SO}^+(1,3)$), and multi-hundred-million to billion-jet pretraining.

---

## 2. Pairwise Interaction Transformers (`ParT`, `MIParT`, `IAFormer`, `PET v2`)

### 2.1 Particle Transformer (`ParT`) — [Qu, Li & Qian, ICML 2022, arXiv:2202.03772](https://arxiv.org/abs/2202.03772)
- **Core idea**: Introduced the 100M-jet **JetClass** benchmark and **Particle Multi-Head Attention (P-MHA)**, injecting a 4-layer pointwise 1D-conv embedding $\mathbf{U} \in \mathbb{R}^{N \times N \times H}$ of four $\mathrm{SO}(2) \times \mathrm{SO}^+(1,1)$-invariant pairwise features directly into pre-softmax attention logits:
  $$\Delta = \sqrt{(y_a - y_b)^2 + (\phi_a - \phi_b)^2}, \quad k_T = \min(p_{T,a}, p_{T,b})\Delta, \quad z = \frac{\min(p_{T,a}, p_{T,b})}{p_{T,a} + p_{T,b}}, \quad m^2 = (E_a + E_b)^2 - \|\mathbf{p}_a + \mathbf{p}_b\|^2,$$
  logged as $(\ln \Delta, \ln k_T, \ln z, \ln m^2)$ (note rapidity $y$, not pseudorapidity $\eta$), followed by 8 NormFormer particle-attention blocks and 2 CaiT **Class-Attention Blocks** (no dropout).
- **Key empirical finding**: Removing P-MHA (`ParT` vs. `ParT plain`) cuts JetClass $t \to bqq'$ rejection nearly in half (`32,787` $\to$ `17,699`) and drops accuracy by 1.2% (`0.861` $\to$ `0.849`), even though the 4 pairwise inputs are deterministic functions of the constituent 4-momenta already supplied to the nodes.
- **Limitation**: On the smaller 1.2M Top Tagging dataset trained from scratch, `ParT` (`R30 = 1602 ± 81`) merely matches `ParticleNet` and trails Lorentz-equivariant networks until pretrained on 100M JetClass (`ParT-f.t.`, `R50 = 691 ± 15, R30 = 2766 ± 130`). However, [Petitjean et al., arXiv:2512.17011](https://arxiv.org/abs/2512.17011) showed that upgrading `ParT`'s training recipe to Lion + longer cosine schedule (`ParT longer`) boosts scratch performance to `R50 = 485 ± 15, R30 = 1808 ± 33`.

### 2.2 More-Interaction Particle Transformer (`MIParT`) — [Wu et al., Chin. Phys. C 2025, arXiv:2407.08682](https://arxiv.org/abs/2407.08682)
- **Core idea**: Replaces $Q, K$ in the first $K = 5$ layers with **More-Interaction Attention (MIA)**, $\mathrm{MIA}(\mathbf{U}_1, V) = \mathrm{SoftMax}(\mathbf{U}_1)V$ using 64-channel pairwise embeddings $\mathbf{U}_1 \in \mathbb{R}^{N\times N\times 64}$, followed by a $64 \to 8$ pointwise reduction into $L = 5$ standard P-MHA blocks and 2 Class-Attention blocks.
- **Key findings & negative results**: Improves scratch Top Tagging (`R30 = 2010 ± 97`, `R50 = 505 ± 8`) with 721k params (`34%` of ParT), and `MIParT-L f.t.` reaches `R30 = 2789 ± 133` (but lower `R50 = 640 ± 10` than `ParT-f.t.`'s `691 ± 15`). Crucially, placing MIA blocks **after** or **alternating** with P-MHA degrades performance *worse than ParT*. On 100M JetClass, `MIParT-L` saturates to `ParT` (`0.861 / 0.9878`) while consuming **53.6 GB** training VRAM ([arXiv:2508.14898](https://arxiv.org/abs/2508.14898), Table 4).

### 2.3 Interaction-Aware Transformer (`IAFormer`) — [Esmail, Hammad & Nojiri, SciPost Phys. 2026, arXiv:2505.03258](https://arxiv.org/abs/2505.03258)
- **Core idea**: Eliminates $Q, K$ entirely, adds normalized pair sums $(p_{T,a}+p_{T,b})/p_{T,j}$ and $(E_a+E_b)/E_j$ to ParT's 4 pairwise features (6 pairwise features total), refines $\mathcal{I}_{ij}$ across all layers via Conv2D + skip connections, and introduces **Differential Attention**: $\alpha_{ij} = \mathrm{softmax}(W_1 \mathcal{I}_{ij}) - \beta\,\mathrm{softmax}(W_2 \mathcal{I}_{ij})$ with learnable layerwise $\beta \in [0, 1]$ and masked average pooling.
- **Key findings & caveats**: Hits `R50 = 510 ± 6, R30 = 2012 ± 30` on Top Tagging with only `211k` params, and slashes across-seed $R_{30}$ fluctuation range from `550` (ParT-like) / `350` ($\beta=0$) down to **`150`**. However, updating 32-channel pair matrices per layer consumes **~19.3 GB FP32 VRAM** on Top Tagging (infeasible on 8 GB VRAM), trails `L-GATr(10M)` across all 9 JetClass classes, and requires task-specific depth halving on Quark-Gluon (`12 -> 6` layers).

### 2.4 Trigger- & Experiment-Scale Variants (`UParT`, `GloParT`, `JetFormer`, `PHAT-JeT`, `SAL-T`)
- CMS production models **UParT** (`CMS-DP-2024-066` / `2025-081`) and **GloParT v1–v3** (`CMS-DP-2026-104`) scale `ParT` to multi-task heavy-flavor tagging, mass regression, and adversarial mass decorrelation.
- Sub-microsecond trigger models (**JetFormer**, [arXiv:2601.17215](https://arxiv.org/abs/2601.17215); **PHAT-JeT**, 2025/2026; **SAL-T**, [arXiv:2510.23641](https://arxiv.org/abs/2510.23641)) trade quadratic attention for hierarchical/linear/patch attention under FPGA latency caps rather than pushing peak offline background rejection.

---

## 3. Lorentz-Equivariant Architectures (`LorentzNet`, `PELICAN`, `L-GATr`, `L-GATr-slim`, `LLoCa`)

### 3.1 Graph & Bilinear Foundations (`LorentzNet`, `PELICAN`, `CGENN`)
- **LorentzNet** ([Gong et al., JHEP 2022, arXiv:2201.08187](https://arxiv.org/abs/2201.08187)), **PELICAN** ([Bogatskiy et al., JHEP 2024, arXiv:2211.00454](https://arxiv.org/abs/2211.00454) / [arXiv:2307.16506](https://arxiv.org/abs/2307.16506)), and **CGENN** ([Ruhe et al., NeurIPS 2023, arXiv:2305.11141](https://arxiv.org/abs/2305.11141)) established that explicit Lorentz equivariance lifts scratch Top Tagging from $R_{30} \approx 1600$ to $R_{30} \approx 2170\text{–}2250$ with ~200k parameters, and `PELICAN` leads scratch `QG_full` (`AUC 0.9252, R30 = 149.8 ± 2.4`).
- **Scaling failure**: [Favaro et al., arXiv:2508.14898](https://arxiv.org/abs/2508.14898) showed that on 100M-jet **JetClass** and **TopTagXL**, GNNs (`LorentzNet`, `PELICAN-lite`, `ParticleNet`) scale poorly, consume 20–27 GB VRAM / 64–97 h H100 time, and **perform worse than a plain non-equivariant Transformer on TopTagXL** (`R80 = 1014` vs. `1510`).

### 3.2 Lorentz-Equivariant Geometric Algebra Transformer (`L-GATr`) — [Spinner et al., NeurIPS 2024, arXiv:2405.14806](https://arxiv.org/abs/2405.14806); [Brehmer et al., SciPost Phys. 2025, arXiv:2411.00446](https://arxiv.org/abs/2411.00446)
- Embeds particles into 16D spacetime Clifford algebra $\mathbb{G}_{1,3}$ (grades 0–4: scalar, vector, bivector, trivector, pseudoscalar) with equivariant linear layers, scalar-gated GELU, geometric product $\mathrm{GP}(x, y) = xy$, per-grade RMSNorm ($\epsilon=10^{-2}$), and Minkowski inner-product attention compatible with FlashAttention.
- **Critical symmetry-breaking ablation (`2411.00446` Table 3)**: Unbroken $\mathrm{SO}^+(1,3)$ `L-GATr` collapses on Top Tagging (`R30 = 1494 ± 62`, worse than ParticleNet) because detector cuts break full Lorentz invariance. Adding beam + time reference **spurion tokens** (`x_0^V = 1, x_3^V = ±1` or `x_12^B = 1, x_0^V = 1`) recovers `R30 = 2240–2293` while preserving exact equivariance when spurions transform jointly with particles. Over-breaking with all 3 spatial planes degrades performance (`2076`).
- **Limitation**: 16D multivector linear and geometric-product ops cost **166 h on H100** and **2060M FLOPs** on JetClass (`6×` slower than `LLoCa`/`L-GATr-slim`).

### 3.3 `L-GATr-slim` — [Petitjean, Plehn, Spinner & Köthe, arXiv:2512.17011](https://arxiv.org/abs/2512.17011) (Jan 2026)
- Drops grades 2, 3, 4 and the geometric outer product, keeping only **scalars ($G^0$) and 4-vectors ($G^1$)**:
  - `SlimLinear(s, v) = (w_s s + b_s, w_v v)` (no mixing).
  - `SlimGLU(s, v) = (GELU(L_{s,1} s) * L_{s,2} s,  sigma_v(0.5 <L_{v,1} v, L_{v,2} v>_M) * L_{v,3} v)` (**zero vector$\leftrightarrow$scalar exchange**).
  - `SlimRMSNorm`: joint RMS over scalars and $|\langle v, v \rangle_M|$.
  - `SlimSelfAttention`: Minkowski query-key dot product + scalar query-key dot product, **no pairwise attention bias**.
- **Breakthrough & Hidden Bottlenecks**: Matches `L-GATr` on Top Tagging (`R50 = 546 ± 7, R30 = 2264 ± 93`) and JetClass overall Acc/AUC (`0.866 / 0.9885`) at **$6\times$ lower training time (`27 h` $\to$ `16 h` compiled) and $2.3\times$ lower VRAM (`8.1 GB`)**. **However**, full-text reading uncovered three concrete deficits:
  1. **JetClass per-class drop (`2512.17011` Table 3)**: Drops **15.8%** in $t \to bqq'$ rejection (`40,113` vs. `47,619` for `L-GATr`) and **6.7%** in $H \to b\bar{b}$ (`12,121` vs. `12,987`).
  2. **Severed scalar–vector channel exchange (`2512.17011` Sec. 2.5)**: Authors explicitly note that at reduced depth, *"L-GATr-slim falls behind the other networks, because of the limited number of operations that exchange information between the scalar and vector channels."*
  3. **Per-grade norm improvement (`Bahl et al., arXiv:2611.05463`, Nov 2026, Eq. 31)**: The same research group later replaced `SlimRMSNorm`'s joint norm with **per-grade RMSNorm** (normalizing $s$ and $v$ separately) for numerical stability, and introduced 4-vector determinant `PseudoProjection` for $\mathcal{CP}$-odd tasks (noting parity-odd channels are unneeded for $\mathcal{CP}$-even top tagging).

### 3.4 Lorentz Local Canonicalization (`LLoCa`) — [Favaro et al., arXiv:2508.14898](https://arxiv.org/abs/2508.14898) (Nov 2026; extends [arXiv:2505.20280](https://arxiv.org/abs/2505.20280))
- Predicts per-particle local Lorentz frames $L_i = R_i B_i$ via an equivariant `Frames-Net` + polar decomposition, applies any standard Transformer/ParT/ParticleNet backbone in invariant local frames, and performs tensorial message passing via frame transitions $L_i L_j^{-1}$ (stabilized by variance-preserving $L_i / \gamma_i$ scaling in [arXiv:2608.02735](https://arxiv.org/abs/2608.02735) App. A).
- **Key findings & limitations**:
  - Scalar-only latent messages catastrophically fail across every task; at least 1–2 vector channels per attention head are mandatory.
  - Under `LLoCa`, adding `ParT`'s pairwise bias (`LLoCa-ParT`) adds **zero** gain over `LLoCa-Transformer` (`0.864 / 0.9882`) because `Frames-Net` already processes $O(N^2)$ Minkowski pair features.
  - On Top Tagging (1.2M jets), `LLoCa-Transformer` (`R50 = 492 ± 15, R30 = 2150 ± 130`) trails `L-GATr-slim` (`546 ± 7, 2264 ± 93`) and suffers larger numerical equivariance error (`~13%` vs. `<0.5%` under random boosts in [arXiv:2606.21790](https://arxiv.org/abs/2606.21790)) and `Frames-Net` overfitting in smaller datasets.

### 3.5 Scaling Laws, Precision & Mechanistic Interpretability (2026)
- **Virtues and Vices of Equivariant Transformers** ([Favaro, Plehn, Qu & Spinner, arXiv:2608.02735](https://arxiv.org/abs/2608.02735), Aug 2026): Unified scaling benchmark (`heidelberg-hepml/tagging-guide`) over 3 orders of magnitude in parameters ($42\text{k}\text{–}48\text{M}$) across `ATLASTop`, `JetClass`, and `JetSet`. Confirms **`L-GATr-slim` dominates the Pareto frontier** whenever 4-momentum geometry matters (`ATLASTop`, `JetClass`), reaches $R_{50} = 693 \pm 17, R_{30} = 3062 \pm 84$ when pretrained at 48M params on JetClass, and crucially finds that **`bfloat16` AMP degrades Lorentz-equivariant networks unacceptably on large datasets—requiring FP32 training**.
- **What Do Lorentz-Equivariant Jet Taggers Learn?** ([Agarwal, Khare & Kumar, arXiv:2606.21790](https://arxiv.org/abs/2606.21790), Jun 2026):
  - Linear probes show equivariant models suppress frame-dependent $\eta$ to $R^2 \approx 0.000$ (vs. `0.287` for `ParT`, `0.151` for `Vanilla-T`).
  - Grade ablations confirm **bivectors ($G^2$) are negligible** ($\Delta\mathrm{AUC} = 0.001$) and parity-odd grades ($G^3, G^4$) are non-load-bearing for Top Tagging.
  - **Smoking-gun diagnosis of `L-GATr-slim` (Table 3 & Sec. 5.2)**: `L-GATr-slim`'s scalar stream $h_s$ shows **markedly weaker** linear accessibility to collective jet invariants than full `L-GATr` and `LLoCa-T` (jet mass $R^2$: `0.953` vs. `0.983`/`0.993`; multiplicity: `0.827` vs. `0.923`/`0.971`; $\tau_3$: `0.766` vs. `0.809`/`0.885`), while geometric inner products of vector channels carry higher substructure signal ($\tau_{21}$ $R^2 = 0.648$ vs. `0.494` in $h_s$).
- **Neural Scaling Laws for Boosted Jet Tagging** ([Vigl, Hartman, Kagan & Heinrich, arXiv:2602.15781](https://arxiv.org/abs/2602.15781), Feb 2026): Establishes Chinchilla-style power laws for jet tagging, generator-dependent ceilings (Pythia vs. Herwig), and propagation of cross-entropy scaling into downstream background rejection.

---

## 4. Collider Foundation Models & Explicit vs. Implicit Physics (`OmniLearned`, `Sophon`, `Explicit or Implicit?`, `SURF`)

- **OmniLearned** ([Bhimji, Harris, Mikuni & Nachman, Phys. Rev. D 113, 032020, 2026; arXiv:2510.24066](https://arxiv.org/abs/2510.24066); `ViniciusMikuni/OmniLearned`):
  - Pretrains **PET v2**—combining local kNN attention ($k = 10$ with $\log m, \log\Delta R, \log k_T$ edge features), global attention with the same 3 pairwise biases, **DynamicTanh** normalization ([Zhu et al., CVPR 2025](https://arxiv.org/abs/2503.10622)), 4–5 learnable class tokens (`TokenAttBlock`), and joint classification + flow-matching generation losses—on **1.058 billion jets** across 7 open datasets (JetClass, JetClass-II, Aspen Open Jets, ATLAS Top, H1 DIS, CMS QCD, CMS BSM; 210 classes; Lion optimizer $\beta_1=0.95, \beta_2=0.98$, cosine $10^{-5}\to 10^{-6}$).
  - Public checkpoints: `small` (`3M`, 33 MB), `medium` (`58M`, 604 MB), `large` (`423M`, 4.45 GB) live on NERSC. Sets overall Top Tagging $R_{30}$ record (`3486 ± 157` for `-l`, `3208 ± 176` for `-m`, `2637 ± 128` for `-s`) and `QG_exp` record (`R30 = 111.2 ± 1.5` for `-m`).
  - **Architectural blind spots**: Uses raw non-equivariant $(\Delta\eta, \Delta\phi, \log p_T, \log E)$ inputs (breaking exact jet-axis parity reflections $\Delta\eta \to -\Delta\eta, \Delta\phi \to -\Delta\phi$, azimuthal rotation, and Lorentz invariance), omits $\ln z_{ij}$ and massive $m_{ij}^2$ in pairwise bias, and uses standard unweighted CE for fine-tuning.
- **Sophon & JetClass-II** ([Li et al., arXiv:2405.12972](https://arxiv.org/abs/2405.12972); `jet-universe/sophon`): Pretrains `ParT` across 188 resonant/QCD classes for mass-decorrelated heavy-resonance searches.
- **Explicit or Implicit? Encoding Physics at the Precision Frontier** ([Bresó-Pla et al., arXiv:2603.08802](https://arxiv.org/abs/2603.08802), Jul 2026):
  - Compares explicit `L-GATr`/`L-GATr-slim` vs. implicit `OmniLearn` across OmniFold unfolding, H1 DIS likelihood-ratio estimation, and LHCO anomaly detection.
  - **Two critical negative results**: (1) On H1 DIS, pure global-attention `L-GATr` **underperforms even scratch `PET`** (`AUC 0.5603` vs. `0.5691`) because `L-GATr` lacks **local geometric edge processing**; (2) `L-GATr-slim` exhibits **high cross-seed instability** on unfolding and strong dependence on scalar inputs/hyperparameters. Explicitly notes that **combining explicit equivariance with foundation pretraining remains untested**.
- **SURF: Probing the Fundamental Limit of Jet Tagging** ([Pang, Faroughy, Shih, Das & Kasieczka, Phys. Rev. D, arXiv:2511.15779](https://arxiv.org/abs/2511.15779), Nov 2026):
  - Debunks prior claims of a $>10\times$ Neyman-Pearson gap derived from tokenized GPT jets (proving GPT memorization inflates separation $7.6\times$ above the true NP ceiling of a surrogate reference).
  - Crucially establishes on a validated continuous flow-matching surrogate (**EPiC-FM**) that current kinematics-only taggers (`OmniLearn`) still trail the exact NP limit by **$1.77\times$ in $R_{50}$ at $N_{\max}=40$** (`209.6` vs. `370.4`) and **$2.72\times$ at $N_{\max}=128$** (`305.8` vs. `833.3`)—confirming substantial, physically real headroom remains at full jet multiplicity!

---

## 5. Cross-Field Transferable Insights (3D Equivariant ML, Optimization & Kaggle/CERN)

1. **Bidirectional Vector–Scalar Mixing (`PaiNN`, `ViSNet`, `GotenNet`, `EquiformerV2`)**:
   - In 3D Euclidean $O(3)$ equivariant modeling—the direct spatial analog of $O(1,3)$ particle clouds—**PaiNN** ([Schütt et al., ICML 2021, arXiv:2102.03150](https://arxiv.org/abs/2102.03150)), **ViSNet** ([Wang et al., Nature Commun. 2024](https://www.nature.com/articles/s41467-023-43720-2)), and **GotenNet** ([Aykent & Xia, ICLR 2025](https://openreview.net/forum?id=5ek2m03iJ7)) explicitly couple scalar and vector streams inside every update block via inner products $\langle U v, V v \rangle$ feeding scalar features and scalar-conditioned gates modulating vectors, avoiding expensive Clebsch-Gordan / Clifford outer products.
   - **EquiformerV2** ([Liao et al., ICLR 2024, arXiv:2306.12059](https://arxiv.org/abs/2306.12059)) showed **separable normalization** (normalizing $L=0$ scalars and $L>0$ vectors independently) stabilizes deep equivariant transformers—independently corroborated in HEP by [Bahl et al., arXiv:2611.05463](https://arxiv.org/abs/2611.05463).
2. **Equivariant Optimization Breakthrough (`Equivariance Breaks the Learning Rate`)** — [Manolache & Niepert, NeurIPS 2026 Workshop, arXiv:2609.08381](https://arxiv.org/abs/2609.08381):
   - Proves that because equivariant layers share channel-mixing matrices $W_l$ across irrep components ($W_l \otimes I_{2l+1}$; in `L-GATr-slim`, $W_v \otimes I_4$ vs. $W_s \otimes I_1$), entrywise optimizers (`Adam`) suffer a **width-growing spectral step-size mismatch** between irrep blocks.
   - Applying **Muon** ([Jordan et al., 2024](https://kellerjordan.github.io/posts/muon/)) per irrep block or **Spectral / RMS Block Normalization** on Adam updates eliminates the mismatch without relaxing equivariance, improving error by 10–35% across `NequIP` and `GotenNet` on rMD17, MD22, QM9, and particle dynamics. **Not yet tested on Lorentz-equivariant collider transformers.**
3. **Partial-AUC / Tail-Rejection Surrogate Losses**:
   - Standard cross-entropy weights the entire ROC curve uniformly, whereas collider analyses operate at $\text{FPR} \sim 3\times 10^{-4}\text{–}2\times 10^{-3}$ ($\varepsilon_S = 0.3, 0.5$). Scalable partial-AUC / DRO surrogate objectives ([Zhu et al., ICML 2022, arXiv:2203.00176](https://arxiv.org/abs/2203.00176); [Yang & Ying, TPAMI 2023](https://arxiv.org/abs/2203.15046)) focus gradients directly on hard background jets near the top of the score distribution, though calibration and $R_{50}$ vs. $R_{30}$ tradeoffs must be audited strictly.
4. **Kaggle / CERN Competition Lessons** (Higgs Boson ML Challenge, Flavours of Physics, TrackML):
   - Marrying exact physical invariants with neural architectures beats brute-force black-box scaling; heterogeneous structural diversity (combining complementary inductive biases, e.g., explicit Lorentz geometry + implicit large-scale pretraining) consistently outperforms homogeneous ensembles; strict out-of-fold / agreement-test validation prevents distribution-shift overclaiming.
