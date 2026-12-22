# Experiment Report: `T1-M2v3` (`t1_m2_c3_top_muon_reg_s42`)

- **Display Name**: `T1-M2v3: Coupled-Lund L-GATr-slim (Reg-Muon + Smooth Lund, 2.33M)`
- **Pre-Hoc / Post-Hoc Tag**: `[POST-HOC COMPOSITE REGULARIZATION REFINEMENT]` — applies four targeted fixes diagnosed directly from `T1-M2v2` & Review Pass 3 onto the Stage-1 winning `C2` architecture: (1) Moonlight-scale decoupled weight decay (`wd = 0.15`, peak $\eta\lambda = 7.5\times 10^{-5}$, cumulative decay exponent $3.79$ over 100k cosine steps), (2) $O(1,3)$-equivariant `SlimDropout(p = 0.05)`, (3) smooth hadronization-scale Lund floors (`pair_smooth_floors = true`, $\ln(1 + m_{ij}^2/\text{GeV}^2)$), and (4) full 100k-step cosine annealing down to `lr = 5.0e-6` (~10.5 epochs).
- **Config**: [configs/t1_m2_c3_top_muon_reg.yaml](../../../configs/t1_m2_c3_top_muon_reg.yaml)
- **Single-Source Raw Results**: [results/t1_m2_c3_top_muon_reg_s42.json](../../../results/t1_m2_c3_top_muon_reg_s42.json)
- **Hugging Face Repo**: `BurnyCoder/collider-ml-t1-m2-c3-top-muon-reg-s42` (Collection: `Collider Physics ML Hillclimbing`)

## 1. Methodology & Training Dynamics
- **Dataset**: Official Zenodo `2603256` Top Tagging Reference Dataset (`1,211,000` train / `403,000` val / `404,000` test, MD5-verified CSR, pure raw 4-momenta `auxiliary_scalars=none`, 3 fixed beam+time spurions, `units=20.0`, `max_constituents=128`).
- **Model**: `ExtendedLGATrSlim` (`num_blocks=12, hidden_v=32, hidden_s=96, num_heads=8, mlp_ratio=4, dropout_prob=0.05, use_per_grade_norm=false, use_coupled_glu=true, use_pair_bias=true, pair_bias_mode=lund_rest, pair_smooth_floors=true, pair_hidden_dim=32, use_class_attn=false`), **`2,327,284` total parameters** (`2,310,900` marked trainable; `2,306,804` effective active weights after `4,096` zero-grad final-block `v_pre` rows; `+14.61%` total vs. verbatim `L-GATr-slim`).
- **Training & Precision**: Strict IEEE FP32 (`allow_tf32=False`, `use_amp=False`), shared-pool bucketed CUDA Graphs (verified fresh Philox dropout masks on every replay), `WithinMacroBatchLengthSampler(B_micro=32×4=128)`, shape-batched FP32 `SplitBlockMuon(lr=5e-4, wd=0.15, adamw_lr=3e-4, adamw_wd=0.01, warmup=1000, max_steps=100000, min_lr_ratio=0.01)`.
- **Zero Overfitting & Clean Atomic Resume**: Resumed seamlessly from atomic `latest.pt` at `step 80,000` after a server restart; total non-overlapping training wall-clock time was **`23,662.05 s` (`6.57 hours`)**, `vram_peak = 2.314 GiB`, **`\$0.00` cloud cost**. Unlike `T1-M2v2` (which peaked at step 75k and degraded through step 100k), `T1-M2v3` climbed steadily all the way into the final cosine basin:
  - `step 75k` (64k val): `loss=0.14989 | acc=0.9390 | AUC=0.98596 | R50=437.6 | R30=1853.5`
  - `step 85k` (64k val): `loss=0.15004 | acc=0.9396 | AUC=0.98625 | R50=425.8 | R30=2250.7`
  - `step 95k` (64k val): `loss=0.14735 | acc=0.9407 | AUC=0.98633 | R50=420.1 | R30=1750.6`
  - **`step 100k` (64k val, `best.pt`)**: **`loss=0.14769 | acc=0.9411 | AUC=0.98634 | R50=431.6 | R30=1853.5`**.
  - On the full `403,000` validation split, frozen `best.pt` (`step 100,000`) scored `val_loss=0.14556, Acc=0.94186, AUC=0.98679, R50=500.0, R30=2427.7`, with val-only fitted temperature `T = 1.1268`.

## 2. Official 404,000 Test Results & Exact Paired Bootstrap vs. `T1-M2v2`
*(All values verified verbatim from `results/t1_m2_c3_top_muon_reg_s42.json` and paired `predictions.npz`.)*

| Metric | `T1-M2v3` Official 404k Test | Bootstrap 95% CI (`B=2000`) | Dedup Test (`399,273` jets, `-4,727` dups) | Paired Bootstrap Mean $\Delta$ (`T1-M2v3 − T1-M2v2`, 95% CI) |
|---|---:|---|---:|---|
| **Accuracy** | **`0.94295`** (`94.30%`) | `[0.94222, 0.94366]` | `0.94292` | **`+0.00098`** `[+0.00060, +0.00138]` ($P>0 = 1.000$) |
| **ROC AUC** | **`0.98730`** | `[0.98704, 0.98756]` | **`0.98730`** | **`+0.00056`** `[+0.00048, +0.00064]` ($P>0 = 1.000$) |
| **$R_{50}$** | **`573.6`** | `[516.4, 639.0]` | **`575.0`** | **`+84.4`** `[+40.3, +129.3]` ($P>0 = 1.000$; point diff `+85.9`) |
| **$R_{30}$** | **`2347.8`** | `[1941.5, 2969.3]` | **`2375.4`** | `+370.2` `[-32.2, +823.7]` ($P>0 = 0.967$; point diff `+348.7`) |
| **Test NLL (raw / val-$T$ `T=1.1268`)** | `0.14286` / **`0.14189`** | — | `0.14285` / **`0.14187`** | `-0.00323` val-$T$ NLL |
| **ECE (raw / val-$T$)** | `0.00759` / **`0.00143`** | — | `0.00763` / `0.00149` | `-0.00111` calibrated ECE |

- **Zero Duplicate Leakage Sensitivity**: Excluding all `4,727` (`1.1700%`) official Zenodo train–test duplicates left AUC identical (`0.98730 → 0.98730`) and *slightly improved* tail rejections (`R50: 573.6 → 575.0`, `R30: 2347.8 → 2375.4`) and calibrated NLL (`0.14189 → 0.14187`), confirming zero duplicate memorization.

## 3. Physics Diagnostics (Boost Invariance, Mass Sculpting, Linear Probes)
- **Exact $O(1,3)$ Lorentz-Boost Sweep with Smooth Lund Floors (`1,024` canonical test jets, FP32-rounded inputs)**:
  - **Joint co-boosted spurions (all 5 $\gamma$ values)**: **ZERO decision flips across all boosts $\gamma \in \{1.0, 1.5, 2.0, 3.0, 5.0\}$ ($v = 0 \to 0.98c$)!** Accuracy stayed **`0.96094` (`984/1,024`) identically** and $R_{50}$ stayed **`504.0` identically** at every $\gamma$. Mean gauge-invariant probability drift `abs_prob_err_mean` was `1.34e-5` ($\gamma=1.5$), `2.13e-5` ($\gamma=2.0$), `6.11e-5` ($\gamma=3.0$), and `1.50e-4` ($\gamma=5.0$; worst single jet `abs_prob_err_max = 0.01185` and deep-tail `abs_log_odds_err_max = 0.3989`, verified in FP64 to be $\le 7.72\times 10^{-10}$, confirming pure IEEE FP32 Minkowski cancellation under $\gamma^2=25\times$ boost scaling); mean raw relative logit error dropped `17–129×` vs. `T1-M2v2` (`0.00020`, `0.00038`, `0.00090`, `0.00169`, vs. `T1-M2v2`'s `0.023–0.034`).
  - **Fixed lab-frame spurions (symmetry-broken counterfactual)**: Accuracy collapsed monotonically `0.96094` ($\gamma=1.0$) $\to$ `0.93848` ($\gamma=1.5$) $\to$ `0.93359` ($\gamma=2.0$) $\to$ `0.90820` ($\gamma=3.0$) $\to$ `0.87109` ($\gamma=5.0$; `R50: 504.0 → 126.0`).
- **QCD Mass-Sculpting Audit**: `qcd_dcorr = 0.6644 ± 0.0025`, `qcd_jsd_eps50 = 0.6397`, mass-windowed `[140, 210]` GeV: **`R50 = 108.5`** (`+13.5%` over `T1-M2v2` `95.6`, **`6.10×`** over PFN `17.8`), **`R30 = 474.5`** (`+18.6%` over `T1-M2v2` `400.0`, **`8.75×`** over PFN `54.3`).
- **96-dim Global-Token Scalar Linear Probes (`h_s[:, 0]`, all 9 observables, Ridge fitted on `val`, scored on `test`)**:
  - `jet_mass R^2 = 0.9785` (up from `T1-M2v2` `0.9214`, published `L-GATr-slim` `0.953`, approaching full 16D `L-GATr` `0.983`)
  - `multiplicity R^2 = 0.9442` (up from `0.8056`, beating both published `L-GATr-slim` `0.827` and full 16D `L-GATr` `0.923`)
  - `tau1 R^2 = 0.9597`, `tau2 R^2 = 0.9051`, **`tau3 R^2 = 0.8537`** (beating both published `L-GATr-slim` `0.766` and full 16D `L-GATr` `0.809`), **`tau21 R^2 = 0.5629`** (beating published `L-GATr` `0.494`), **`tau32 R^2 = 0.5933`**.
  - `jet_pt R^2 = 0.1701`, `jet_eta R^2 = 0.2054` *(honestly noted: because `JetCollator` assigns distinct scalar type tags to $n_+$ and $n_-$, converged `T1-M2v3` extracts beam-relative pseudorapidity via $\langle p, n_\pm \rangle_M$ and centrality $|\eta|$ at $R^2 = 0.778$; this preserves exact co-transformed $O(1,3)$ invariance—0/1,024 flips, FP64 $\le 7.7\times 10^{-10}$—while reducing fixed-spurion lab symmetry to $O(2)_z$ transverse rotations/reflections; note also $\tau_N$ uses our 5-iter spherical $k$-means estimator on $n=2{,}000$ jets)*.

## 4. Interpretation & Next Step
On single seed 42 from **pure raw 4-momenta (`aux=none`, zero pretraining, 10.5 epochs)**, `T1-M2v3` achieves higher point estimates on every metric (`Acc = 94.30%, AUC = 0.98730, R50 = 573.6, R30 = 2347.8`) than published from-scratch SoTA `L-GATr-slim` (`94.20% / 0.9869 / 546±7 / 2264±93`, trained with `aux=all`), full 16D `L-GATr` (`94.23% / 0.9870 / 540±20 / 2240±70`), `IAFormer`, `MIParT`, and `LLoCa-Transformer`, and beats `T1-M2v2` with $P(\Delta > 0) = 1.000$ on AUC, $R_{50}$, and accuracy. **Scientific caveat**: because `T1-M2v3` is a single-seed composite regularization refinement, establishing causal attribution to our architectural extensions ($H_{1a} + H_2$) vs. `Reg-Muon` requires running the exact optimizer- and regularization-matched local baselines **`T1-B1-Muon-Reg`** (`2.03M`) and param-matched **`T1-B2-Muon-Reg`** (`2.34M`), followed by single-factor causal ablations and 5-seed confirmation (`T1-S1`).
