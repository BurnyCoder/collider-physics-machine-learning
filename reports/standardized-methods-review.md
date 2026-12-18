# Standardized Methods Review: Collider Physics ML Research & Code Reuse Protocol

---

## 1. Standardized Benchmark Datasets, Splits & Feature Conventions

| Benchmark | Source / DOI | Exact Splits | Physics Cuts & Inputs | Canonical Preprocessing |
| :--- | :--- | :--- | :--- | :--- |
| **Top Tagging Reference** | [Kasieczka et al., 2019](https://arxiv.org/abs/1902.09914), Zenodo [`2603256`](https://doi.org/10.5281/zenodo.2603256) / `OmniLearned` `top` | 1.2M train / 400k val / 400k test | Pythia8 + Delphes ATLAS, anti-$k_T$ $R=0.8$, $p_T\in[550,650]$ GeV, $|\eta|<2$, up to 200 constituents (4-momenta only, massless). | Equivariant models: 4-momenta scaled by `20 GeV`, 3 beam+time spurion tokens ($n_\pm=(1,0,0,\pm 1), t=(1,0,0,0)$), `auxiliary_scalars=None` (preserving true raw-input $O(1,3)$ equivariance; `all` tested in `T1-A6`). `OmniLearned`: $(\Delta\eta, \Delta\phi, \log p_T, \log E)$ unstandardized. |
| **Quark–Gluon Tagging** | [Komiske et al., 2019](https://arxiv.org/abs/1810.05165), Zenodo [`3164691`](https://doi.org/10.5281/zenodo.3164691) / `OmniLearned` `qg` | 1.6M train / 200k val / 200k test | Pythia8 $Z(\nu\bar{\nu})+q/g$, anti-$k_T$ $R=0.4$, $p_T\in[500,550]$ GeV, $|y|<1.7$. | Report **`QG_exp`** (5-class experimentally accessible PID + charge, matching `OmniLearned` & `ParT_exp`) explicitly separated from **`QG_full`** (truth hadron subtypes). |
| **JetClass (10M Subset)** | [Qu et al., 2022](https://arxiv.org/abs/2202.03772), Zenodo [`6619768`](https://zenodo.org/records/6619768) | `part0` 10M train (1M/class) / fixed stratified 500k val / **FULL 20M official test** | MadGraph + Pythia8 + Delphes CMS, anti-$k_T$ $R=0.8$, $p_T\in[500,1000]$ GeV, $|\eta|<2$, 10 classes, 17 features (7 kin + 6 PID + 4 impact params). | Exact Weaver/`tagging-guide` standardization (`AUXILIARY_SCALARS_PREPROCESSING`), 4-momenta scaled by `20 GeV`; PID & impact params embedded as scalars. |

---

## 2. Standardized Evaluation Metrics, Statistical Rigor & HEP Diagnostics

### 2.1 Primary & Secondary Metrics
- **Binary Tagging (Top & QG)**:
  - **Background rejection** $R_{30} = 1/\varepsilon_B(\varepsilon_S = 0.30)$ and $R_{50} = 1/\varepsilon_B(\varepsilon_S = 0.50)$ (primary HEP discovery metrics).
  - **ROC AUC** and **Test Cross-Entropy (NLL)** (low-variance global ranking and proper scoring metrics).
  - **Accuracy** at threshold $0.5$.
  - **Calibration**: Expected Calibration Error (ECE) and Brier score (mandatory whenever testing non-CE losses such as partial-AUC surrogates).
- **Multi-Class Tagging (JetClass 10-class)**:
  - Overall Accuracy, macro One-vs-One ROC AUC (`roc_auc_score(..., average='macro', multi_class='ovo')`), and per-class $1/\varepsilon_B$ against $q/g$ using $s_{S\text{vs}B} = \frac{p_S}{p_S + p_B}$ at $\varepsilon_S = 50\%$ (default), $99\%$ ($H\to\ell\nu qq'$), and $99.5\%$ ($t\to b\ell\nu$) per [arXiv:2202.03772](https://arxiv.org/abs/2202.03772) Eqs. (1)–(2).

### 2.2 Finite-Sample Uncertainty & Statistical Testing Standards
- **Finite-sample $R_{30}$ warning** ([arXiv:2608.02735](https://arxiv.org/abs/2608.02735) Sec. 5): On Top Tagging's 400k test set (~200k background jets), at $R_{30} \approx 2300\text{–}3500$, only **57–87 background jets** pass the working point. Therefore:
  1. Never claim a breakthrough from a single seed on $R_{30}$ alone.
  2. Report **both** $R_{50}$ (~300–400 surviving bg jets) and $R_{30}$, **plus** test NLL and AUC.
  3. Compute **paired stratified bootstrap 95% CIs** ($B = 2000$ resamples on identical test events) for paired model differences $\Delta R_{50}, \Delta R_{30}, \Delta\text{AUC}, \Delta\text{NLL}$, AND **multi-seed mean $\pm$ std** ($n = 5$ independent seeds for Track-1 headline tests) with two-sided Welch/paired $t$-tests (Holm–Bonferroni adjusted across the 6 primary tests), reporting all individual seed values and combined uncertainty $\sqrt{\sigma_{\text{seed}}^2 + \sigma_{\text{boot}}^2}$.
  4. Strict **test-set hygiene**: All hyperparameter selection, threshold checks, and checkpoint selection happen exclusively on `val`; `test` is evaluated once per frozen model.

### 2.3 Physics-Specific Diagnostics (HEP Best Practices)
Following [HEPML-LivingReview](https://iml-wg.github.io/HEPML-LivingReview/), [arXiv:2606.21790](https://arxiv.org/abs/2606.21790), and [arXiv:2608.02735](https://arxiv.org/abs/2608.02735):
1. **Exact Symmetry / Equivariance Verification**: Relative logit deviation $|\ell(\Lambda x) - \ell(x)| / (|\ell(x)| + 10^{-8})$ across random $\mathrm{SO}^+(1,3)$ boosts ($\gamma \in \{1.0, 1.5, 2.0, 3.0, 5.0\}$) and rotations (both covariant spurion-transformed check and fixed-spurion detector check).
2. **Linear Representation Probes** ([arXiv:2606.21790](https://arxiv.org/abs/2606.21790)): Ridge regression probes on final-layer scalar embeddings $h_s$ for jet mass $m_J$, multiplicity $N$, $N$-subjettiness ($\tau_1, \tau_2, \tau_3, \tau_{21}, \tau_{32}$), and frame-dependent particle $\eta$ (verifying whether coupled vector–scalar updates close `L-GATr-slim`'s probe gap!).
3. **Mass Sculpting / Correlation Audit**: Measure Jensen–Shannon divergence (JSD) and Distance Correlation (DCorr) between background jet mass distribution before vs. after tagging cuts at $\varepsilon_S = 0.5, 0.3$ (verifying improvements are genuine 3-prong substructure gains, not mass-cut artifacts).
4. **Numerical Precision & Compute Reporting**: Follow [arXiv:2608.02735](https://arxiv.org/abs/2608.02735) Sec. 2.2—train Track-1 equivariant models in **FP32** (never blindly apply `bf16` AMP to Lorentz-equivariant networks, and ablate `bf16` explicitly if tested), and report parameter counts, FLOPs, peak VRAM, GPU utilization, wall-clock time, and energy/cost (\$0 local).
5. **General ML Scholarship Discipline**: Follow [Lones (2021), arXiv:2108.02497](https://arxiv.org/abs/2108.02497), [Lipton & Steinhardt (2018), arXiv:1807.03341](https://arxiv.org/abs/1807.03341), [NeurIPS Paper Checklist](https://neurips.cc/public/guides/PaperChecklist), and [Neel Nanda's research methodology](https://www.lesswrong.com/s/5GT3yoYM9gRmMEKqL): pre-register hypotheses & falsification criteria before running experiments, run matched-capacity & negative controls, track pre-hoc vs. post-hoc analyses, and report negative results transparently.

---

## 3. Code Reuse vs. Modification Decision Table

Adhering strictly to the principle *"reuse original upstream code directly unless there is a clear, evidence-backed reason to modify it"*:

| Component | Upstream Source | Decision | Exact Scientific Justification |
| :--- | :--- | :--- | :--- |
| **`LGATrSlim` baseline** | [`heidelberg-hepml/lgatr`](https://github.com/heidelberg-hepml/lgatr) (`pip install lgatr`) | **Reuse verbatim** | Exact #1 from-scratch SoTA baseline; avoid reimplementation drift. |
| **`LLoCa-Transformer` & `ParT` baselines** | [`heidelberg-hepml/lloca`](https://github.com/heidelberg-hepml/lloca) & [`heidelberg-hepml/tagging-guide`](https://github.com/heidelberg-hepml/tagging-guide) | **Reuse verbatim** | Includes variance-preserving $L/\gamma$ fix (`2608.02735` App. A) and verified Weaver/ParT reference. |
| **Data preprocessing, spurions & rest-frame canonicalization** | [`heidelberg-hepml/tagging-guide`](https://github.com/heidelberg-hepml/tagging-guide) (`experiments/tagging/embedding.py`) | **Reuse verbatim** | Guarantees exact feature/spurion/unit (`20 GeV`) parity with published leaderboards. |
| **`OmniLearned` (`PET v2` + checkpoints + dataloader)** | [`ViniciusMikuni/OmniLearned`](https://github.com/ViniciusMikuni/OmniLearned) | **Reuse verbatim** for baseline & data loading | Direct download of `top`/`qg` HDF5 datasets and official NERSC `pretrain_s/m/l` weights. |
| **Coupled Vector–Scalar GLU + Per-Grade RMSNorm** | Subclass / extend `lgatr.layers.slim_layers` | **Surgical modification** | Directly closes the documented scalar–vector exchange gap ([2512.17011](https://arxiv.org/abs/2512.17011) §2.5, [2606.21790](https://arxiv.org/abs/2606.21790) Tab. 3) via compact +14.5% zero-init cross-projections + adopts block pre-norm per-grade norm ([2611.05463](https://arxiv.org/abs/2611.05463) Eq. 31, keeping QKV norm joint). |
| **Lorentz-Invariant Rest-Frame Lund-Inspired Pairwise Bias & Optional Local kNN** | New modular layer injected into `SlimSelfAttention` | **Surgical modification** | Tests whether exact FP64 $O(1,3)$-invariant rest-frame pairwise bias (`W_out=0, b_out=0, gamma_l=1`, ~17 MB bias tensor + checkpointed 32-ch pair MLP) fixes `L-GATr`'s local-edge deficit ([2603.08802](https://arxiv.org/abs/2603.08802)) and JetClass $t\to bqq'$ gap (-15.8%). |
| **Multi-Token Equivariant Class-Attention Pooling** | Reuses `lgatr`'s `SlimCrossAttention` directly | **Surgical composition** | Replaces single zero-vector global token with 2 CaiT-style cross-attention blocks ($K=4$ distinct `N(0,0.02)` tokens attending to `[class_tokens, particles]`) reading scalar + Minkowski vector-norm readouts. |
| **Irrep-Block-Normalized Optimizer / Muon** | Standard `Muon` + block-norm wrapper from [arXiv:2609.08381](https://arxiv.org/abs/2609.08381) | **New optimizer test** | Splits fused QKV/GLU matrices per irrep sub-block, runs FP32 Newton-Schulz or RMS/Spectral norm on hidden 2D matrices (AdamW for input/output/1D params), with matched val-only LR/WD search against upstream `Lion`. |
| **Track-2 `OmniLearned` Symmetry TTA & Equivariant Adapter / Fusion** | Wraps `OmniLearned`'s `PET2` without altering pretrained weights | **Surgical wrapper** | Zero-init gate ($\alpha=0$) with Xavier-init equivariant side-branch (avoiding double-zero saddle) + exact $(\pm\Delta\eta, \pm\Delta\phi)$ logit-averaging TTA on Top/`QG_exp` + BF16 LoRA for 4.45 GB `pretrain_l` in 8 GB VRAM. |
