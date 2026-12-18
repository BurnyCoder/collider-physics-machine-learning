# State-of-the-Art (SoTA) Review: Collider Physics Jet Tagging (Dec 2026)

*All numerical values below are quoted verbatim from primary published tables (`arXiv:2202.03772`, `2407.08682`, `2411.00446`, `2505.03258`, `2508.14898`, `2510.24066`, `2511.15779`, `2512.17011`, `2606.21790`, `2608.02735`).*

---

## 1. Benchmark Leaderboard 1: Community Top Tagging Reference Dataset

Dataset: [Kasieczka et al., SciPost Phys. 7, 014 (2019), arXiv:1902.09914](https://arxiv.org/abs/1902.09914) (Zenodo `2603256`; 1.2M train / 400k val / 400k test; Pythia8 + Delphes ATLAS, $R=0.8$, $p_T \in [550, 650]\text{ GeV}$, $|\eta|<2$, 4-momenta only). Asterisk (`*`) indicates explicit Lorentz equivariance.

### 1.1 Trained From Scratch (1.2M Jets Only)

| Model | Year | Acc | AUC | $R_{50}$ ($1/\varepsilon_B$ at $\varepsilon_S=0.5$) | $R_{30}$ ($1/\varepsilon_B$ at $\varepsilon_S=0.3$) | Params | Source |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| BDT / TopoDNN / LoLa | 2017 | 0.916–0.929 | 0.972–0.980 | — | $90\text{–}722$ | — | [1902.09914](https://arxiv.org/abs/1902.09914) |
| PFN | 2018 | 0.932 | 0.9819 | $247 \pm 3$ | $888 \pm 17$ | 86k | [1810.05165](https://arxiv.org/abs/1810.05165) |
| ParticleNet | 2019 | 0.940 | 0.9858 | $397 \pm 7$ | $1615 \pm 93$ | 370k | [1902.08570](https://arxiv.org/abs/1902.08570) |
| ParT (orig.) | 2022 | 0.940 | 0.9858 | $413 \pm 16$ | $1602 \pm 81$ | 2.14M | [2202.03772](https://arxiv.org/abs/2202.03772) |
| ParT (Lion, longer) | 2025 | 0.9416 | 0.9865 | $485 \pm 15$ | $1808 \pm 33$ | 2.14M | [2512.17011](https://arxiv.org/abs/2512.17011) |
| Transformer (baseline) | 2025 | 0.9393 | 0.9855 | $389 \pm 6$ | $1613 \pm 118$ | 2.0M | [2508.14898](https://arxiv.org/abs/2508.14898) |
| MIParT | 2024 | 0.942 | 0.9868 | $505 \pm 8$ | $2010 \pm 97$ | 721k | [2407.08682](https://arxiv.org/abs/2407.08682) |
| IAFormer | 2025 | 0.942 | 0.9870 | $510 \pm 6$ | $2012 \pm 30$ | 211k | [2505.03258](https://arxiv.org/abs/2505.03258) |
| PET v2-s (scratch) | 2025 | 0.9427 | 0.987 | $505 \pm 14$ | $2167 \pm 153$ | 3.0M | [2510.24066](https://arxiv.org/abs/2510.24066) |
| LorentzNet\* | 2022 | 0.942 | 0.9868 | $498 \pm 18$ | $2195 \pm 173$ | 224k | [2201.08187](https://arxiv.org/abs/2201.08187) |
| CGENN\* | 2023 | 0.942 | 0.9869 | $500$ | $2172$ | 300k | [2305.11141](https://arxiv.org/abs/2305.11141) |
| LLoCa-Transformer\* | 2025 | 0.9416 | 0.9866 | $492 \pm 15$ | $2150 \pm 130$ | 1.6M *(2.0M rounded in `2512.17011`)* | [2508.14898](https://arxiv.org/abs/2508.14898) |
| PELICAN\* | 2022 | **0.9426** | **0.9870** | — | $2250 \pm 75$ | 208k | [2307.16506](https://arxiv.org/abs/2307.16506) |
| L-GATr\* | 2024 | 0.9423 | **0.9870** | $540 \pm 20$ | $2240 \pm 70$ | 1.1M | [2411.00446](https://arxiv.org/abs/2411.00446) |
| **L-GATr-slim\*** *(From-Scratch SoTA)* | 2025 | 0.9420 | 0.9869 | **$546 \pm 7$** | **$2264 \pm 93$** | **2.0M** | [2512.17011](https://arxiv.org/abs/2512.17011) |

### 1.2 Pretrained & Fine-Tuned on Top Tagging

| Model | Pretrain Data | Acc | AUC | $R_{50}$ | $R_{30}$ | Params | Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| ParticleNet-f.t. | JetClass (100M) | 0.942 | 0.9866 | $487 \pm 9$ | $1771 \pm 80$ | 370k | [2202.03772](https://arxiv.org/abs/2202.03772) |
| OmniLearn | JetClass (100M) | 0.942 | 0.9872 | $568 \pm 9$ | $2647 \pm 192$ | 2.0M | [2404.16091](https://arxiv.org/abs/2404.16091) |
| OmniLearned-s | 1.058B jets | 0.944 | 0.9875 | $565 \pm 12$ | $2637 \pm 128$ | 3M | [2510.24066](https://arxiv.org/abs/2510.24066) |
| ParT-f.t. | JetClass (100M) | 0.944 | 0.9877 | $691 \pm 15$ | $2766 \pm 130$ | 2.14M | [2202.03772](https://arxiv.org/abs/2202.03772) |
| MIParT-L-f.t. | JetClass (100M) | 0.944 | 0.9878 | $640 \pm 10$ | $2789 \pm 133$ | 2.38M | [2407.08682](https://arxiv.org/abs/2407.08682) |
| L-GATr-f.t.\* | JetClass (100M) | **0.9446** | 0.98793 | $651 \pm 11$ | $2894 \pm 84$ | 1.1M | [2411.00446](https://arxiv.org/abs/2411.00446) |
| L-GATr-slim-f.t.\* (2M) | JetClass (100M) | 0.9442 | 0.9879 | $655 \pm 5$ | $2927 \pm 70$ | 2.0M | [2512.17011](https://arxiv.org/abs/2512.17011) |
| **L-GATr-slim-f.t.\* (48M)** *($R_{50}$ SoTA)* | JetClass (100M) | **0.9446** | **0.9880** | **$693 \pm 17$** | $3062 \pm 84$ | 48M | [2608.02735](https://arxiv.org/abs/2608.02735) |
| OmniLearned-m | 1.058B jets | 0.944 | **0.9880** | $656 \pm 12$ | $3208 \pm 176$ | 58M | [2510.24066](https://arxiv.org/abs/2510.24066) |
| **OmniLearned-l** *($R_{30}$ SoTA)* | 1.058B jets | 0.944 | **0.9880** | $688 \pm 9$ | **$3486 \pm 157$** | 423M | [2510.24066](https://arxiv.org/abs/2510.24066) |

---

## 2. Benchmark Leaderboard 2: Quark–Gluon Tagging (`QG_exp` vs. `QG_full`)

Dataset: [Komiske et al., JHEP 01, 121 (2019), arXiv:1810.05165](https://arxiv.org/abs/1810.05165) (1.6M train / 200k val / 200k test; Pythia8 $Z(\nu\bar{\nu})+q/g$, $R=0.4$, $p_T \in [500, 550]\text{ GeV}$).

> [!WARNING]
> **Critical PID Convention Split**: `QG_exp` uses experimentally reconstructible 5-class PID + charge (`OmniLearned`, `ParT_exp`, `IAFormer`), whereas `QG_full` distinguishes truth-level $\pi^\pm/K^\pm/p$ and $K_L/n$ (`PELICAN`, `ParT_full`, `MIParT_full`). The two settings differ by $\sim 0.008$ AUC and $\sim 30$ in $R_{30}$ and must NEVER be mixed in one table.

| Regime | Model | Acc | AUC | $R_{50}$ | $R_{30}$ | Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `QG_exp` (scratch) | ParticleNet | 0.840 | 0.9116 | $39.8 \pm 0.2$ | $98.6 \pm 1.3$ | [2202.03772](https://arxiv.org/abs/2202.03772) |
| `QG_exp` (scratch) | ParT | 0.840 | 0.9121 | $41.3 \pm 0.3$ | $101.2 \pm 1.1$ | [2202.03772](https://arxiv.org/abs/2202.03772) |
| `QG_exp` (scratch) | IAFormer | 0.844 | **0.9172** | $42.0 \pm 0.3$ | $101.0 \pm 1.1$ | [2505.03258](https://arxiv.org/abs/2505.03258) |
| `QG_exp` (scratch) | PET v2-s | 0.842 | 0.9137 | $41.7 \pm 0.4$ | $104.4 \pm 1.3$ | [2510.24066](https://arxiv.org/abs/2510.24066) |
| `QG_exp` (f.t.) | ParT-f.t. | 0.843 | 0.9151 | $42.4 \pm 0.2$ | $107.9 \pm 0.5$ | [2202.03772](https://arxiv.org/abs/2202.03772) |
| `QG_exp` (f.t.) | OmniLearn | 0.844 | 0.9159 | **$43.7 \pm 0.3$** | $107.7 \pm 1.5$ | [2510.24066](https://arxiv.org/abs/2510.24066) |
| `QG_exp` (f.t.) | OmniLearned-s | 0.844 | 0.9153 | $42.9 \pm 0.2$ | $108.0 \pm 0.5$ | [2510.24066](https://arxiv.org/abs/2510.24066) |
| `QG_exp` (f.t.) | **OmniLearned-m** | **0.845** | 0.9162 | $43.2 \pm 0.1$ | **$111.2 \pm 1.5$** | [2510.24066](https://arxiv.org/abs/2510.24066) |
| `QG_full` (scratch) | ParT / MIParT | 0.849 / 0.851 | 0.9203 / 0.9215 | 47.9 / 49.3 | 129.5 / 133.9 | [2407.08682](https://arxiv.org/abs/2407.08682) |
| `QG_full` (scratch) | **PELICAN\*** | **0.8551** | **0.9252** | **$52.3 \pm 0.3$** | **$149.8 \pm 2.4$** | [2307.16506](https://arxiv.org/abs/2307.16506) |
| `QG_full` (f.t.) | MIParT-L-f.t. | 0.853 | 0.9237 | $51.9 \pm 0.5$ | $141.4 \pm 1.5$ | [2407.08682](https://arxiv.org/abs/2407.08682) |

---

## 3. Benchmark Leaderboard 3: JetClass (10-Class, 10M Subset & 100M Full)

### 3.1 JetClass 10M Training Subset (Direct Reference for Our Local RTX 5070 Runs!)

| Model (10M Train) | Acc | Macro OvO AUC | $H\to b\bar{b}$ ($R_{50}$) | $H\to c\bar{c}$ ($R_{50}$) | $H\to 4q$ ($R_{50}$) | $t\to bqq'$ ($R_{50}$) | $W\to qq'$ ($R_{50}$) | $Z\to q\bar{q}$ ($R_{50}$) | Source |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| ParticleNet (10M) | 0.837 | 0.9837 | 5,848 | 2,070 | 770 | 5,495 | 307 | 253 | [2202.03772](https://arxiv.org/abs/2202.03772) |
| ParT (10M) | 0.850 | 0.9860 | 8,734 | 3,040 | 1,274 | 12,579 | 431 | 324 | [2202.03772](https://arxiv.org/abs/2202.03772) |
| MIParT-L (10M) | 0.850 | 0.9861 | 8,000 | 3,003 | 1,281 | 16,529 | 440 | 336 | [2407.08682](https://arxiv.org/abs/2407.08682) |
| IAFormer-L (10M) | — | — | 8,264 | 2,968 | 1,280 | 14,314 | 423 | 345 | [2505.03258](https://arxiv.org/abs/2505.03258) |
| **L-GATr\* (10M)** | **0.859** | **0.9875** | **9,804** | **3,883** | **1,791** | **24,691** | **506** | **373** | [2411.00446](https://arxiv.org/abs/2411.00446) |

### 3.2 JetClass 100M Full + Cost Profile ([arXiv:2512.17011](https://arxiv.org/abs/2512.17011) Tables 2–3 & [arXiv:2608.02735](https://arxiv.org/abs/2608.02735) Table 2)

| Model (100M) | Acc | AUC | $H\to b\bar{b}$ | $t\to bqq'$ | H100 Time (compiled) | FLOPs | FP32 Peak Mem ($B=512$) | Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Transformer | 0.855 | 0.9867 | 10,753 | 24,390 | 15h $\to$ 9h | 210M | 2.3 GB | 1.98M |
| ParT (orig. [2202.03772](https://arxiv.org/abs/2202.03772) / opt. [2608.02735](https://arxiv.org/abs/2608.02735)) | 0.861 | 0.9877 *(0.9878 retrain)* | 10,638 *(11,104)* | 32,787 *(30,762)* | 33h $\to$ 19h | 211M | 13.3 $\to$ 7.2 GB | 2.14M |
| MIParT-L | 0.861 | 0.9878 | 10,753 | 31,250 | 43h | 225M | 53.6 GB | 2.38M |
| LLoCa-Transformer\* | 0.864 | 0.9882 | 11,628 | 39,216 | 28h $\to$ 12h | 219M | 4.1 GB | 1.98M |
| LLoCa-ParT\* | 0.864 | 0.9882 | 11,561 | 41,667 | 66h | 315M | 19.9 GB | 2.16M |
| L-GATr\* (`sparse`, [2608.02735](https://arxiv.org/abs/2608.02735)) | 0.865 *(0.866 [2411.00446])* | **0.9885** | **12,987** | **47,619** | 166h $\to$ 63h | 2060M $\to$ 352M | 19.0 $\to$ 16.8 GB | 1.08M |
| L-GATr\* (`dense`, [2608.02735](https://arxiv.org/abs/2608.02735)) | 0.865 | **0.9885** | **12,987** | **47,619** | 166h $\to$ 57h | 2060M $\to$ 1999M | 19.0 $\to$ 14.3 GB | 1.08M |
| **L-GATr-slim\*** | **0.866** | **0.9885** | **12,121** | **40,113** | **27h $\to$ 16h** | **329M** | **8.1 GB** | **2.03M** |

---

## 4. Quantitative Synthesis of Open SoTA Bottlenecks & Headroom

1. **Proven Statistical Headroom**: [Pang et al., arXiv:2511.15779](https://arxiv.org/abs/2511.15779) (*SURF*) prove that while tokenized GPT ceilings are inflated artifacts, kinematics-only SOTA taggers still sit **$1.77\times$ ($N=40$) to $2.72\times$ ($N=128$) below the exact Neyman-Pearson $R_{50}$ ceiling** of the EPiC-FM surrogate (and real JetClass is even richer than EPiC-FM).
2. **Exact Code-Level Bottlenecks in `L-GATr-slim`**:
   - **Zero vector$\leftrightarrow$scalar exchange inside `SlimGLU`/`SlimLinear`** (explicitly diagnosed in [arXiv:2512.17011](https://arxiv.org/abs/2512.17011) Sec. 2.5, empirically confirmed by linear probe drops in [arXiv:2606.21790](https://arxiv.org/abs/2606.21790) Table 3, and visible in the **-15.8%** JetClass $t\to bqq'$ drop vs. full `L-GATr`).
   - **No explicit pairwise log-scale Minkowski attention bias or local kNN edge embedding** (explaining why pure global-attention `L-GATr` loses to local-edge `PET` on H1 DIS in [arXiv:2603.08802](https://arxiv.org/abs/2603.08802)).
   - **Joint vs. per-grade `RMSNorm`** (upgraded to per-grade norm by the authors themselves in [arXiv:2611.05463](https://arxiv.org/abs/2611.05463) Eq. 31, not yet backported to `LGATrSlim` tagging benchmarks).
   - **Irrep-block step-size mismatch & seed variance**: `SlimLinear` pairs `W_v` (shared across 4 Lorentz components) with `W_s` (1 component) under entrywise optimizers (`Lion`/`AdamW`), exhibiting high cross-seed variance ([arXiv:2603.08802](https://arxiv.org/abs/2603.08802)); irrep-block-normalized optimization / `Muon` ([arXiv:2609.08381](https://arxiv.org/abs/2609.08381)) has never been tested on Lorentz-equivariant transformers.
3. **Exact Code-Level Bottlenecks in `OmniLearned`**:
   - Non-equivariant $(\Delta\eta, \Delta\phi, \log p_T, \log E)$ inputs break exact detector-plane reflections $(\pm\Delta\eta, \pm\Delta\phi)$, azimuthal rotation, and Lorentz symmetry; pairwise bias omits $\ln z_{ij}$ and exact massive $m_{ij}^2$.
   - Combining **implicit 1B-jet pretraining (`OmniLearned`)** with **explicit Lorentz-equivariant geometry (`L-GATr-slim` extensions)** remains untested ([arXiv:2603.08802](https://arxiv.org/abs/2603.08802)).
