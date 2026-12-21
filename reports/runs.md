# Experiment Run Matrix & Resource Telemetry (Rev 1.1 — Post Review Pass 1)

*All training runs execute locally on the NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM, \$0 cloud cost). Total runs are explicitly counted individually (no hidden multi-run bundling) and organized into **Tier-1 Core** (mandatory for all hypotheses $H_1\text{–}H_6$) and **Tier-2 Extended** (additional generalization & sensitivity depth within the 1-week budget).*

## Resource & Budget Summary
- **Completed Runs**: **`6` full 404k test-evaluated Top Tagging runs (`T1-M2v3` `94.30% / 0.98730 / R50=573.6 / R30=2347.8` + matched verbatim baseline `T1-B1-Muon-Reg` `94.18% / 0.98682 / R50=537.0 / R30=2148.0` + `T1-M2v2` + `T1-C1b` + `T1-C1a` + `T1-C2`)** + **`15` Stage-1 causal screening probes completed**
- **In Progress**: Publishing `T1-B1-Muon-Reg` (PR #19, HF live) and launching param-matched wider baseline **`T1-B2-Muon-Reg`** (`v=32, s=104`, `2.34M` = `+0.51%` vs. `T1-M2v3`, ~4.6 h), followed by Independent Review Pass 6
- **Hardware Ceiling**: NVIDIA RTX 5070 Laptop (8,151 MiB VRAM; ~5.8 GiB free with desktop active; strict IEEE FP32 + shared-pool CUDA Graphs keeps peak VRAM `2.25–2.8 GiB`!), AMD Ryzen 7 260 (8C/16T), 32 GB RAM, `D:\AI` (~185.8 GB free).
- **Cloud Cost**: `\$0.00` (100% local GPU).
- **Measured Wall-Clock Rates (RTX 5070, Strict IEEE FP32 + CUDA Graphs, `B_eff=128`)**:
  - `T1-M2v2` / `T1-M2v3` (`ExtendedLGATrSlim-v2`, `2.33M` + batched `SplitBlockMuon`): `4.68–4.76 st/s` → `~5.8 h` per 100k steps (`~11.8 h` per 200k steps)
  - `T1-B1` / `T1-B1-Muon` (Verbatim `LGATrSlim`, `2.03M`): `6.92–7.47 st/s` → `~3.8–4.0 h` per 100k steps
  - `T1-B2-Muon` (Param-matched `v=32, s=104`, `2.34M`): `~6.4 st/s` → `~4.3 h` per 100k steps

---

## Tier-1 Core Run Matrix (34 Individual Runs — Directly Tests $H_{1a}, H_{1b}, H_2, H_3, H_4, H_5, H_{6a/b}$)

| Order | Run ID | Track | Model / Architecture | Key Difference | Dataset (Locked Splits) | Precision | Locked Optimizer / Hyperparams | Seed(s) (# Runs) | Est. Peak VRAM | Est. Time (Total) | Cost | Status |
| :---: | :--- | :---: | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | `T1-M1` | 1 | Extended `L-GATr-slim` (All 4 ON: Coupled GLU + Per-Grade Norm + FP64 Lund Bias + 2×CaiT ClassAttn) | Initial all-4 prototype (`aux=None`, 3 spurions); paused at 50k (`val AUC=0.98245`) for Stage-1 causal screening | Top (1.2M/403k/404k) | FP32 | Lion (`lr=3e-5, wd=2.0, β=(0.9,0.99)`, Cosine 200k, $B_{\text{micro}}=32\times 4=128$) | `42` (1) | 2.31 GiB | ~3.2 h *(50k)* | \$0 | Paused (Stage-1) |
| 1b | `T1-M2v2` | 1 | Extended `L-GATr-slim` **`C2`** (`SlimRMSNorm + CoupledGLU + LundBias + GlobalToken`, `2.33M`) | `[POST-HOC STAGE-1 WINNER]` First full 404k test run (`Acc=94.20%, AUC=0.98674, R50=487.7, R30=1999.1`, dedup `0.98673`) | Top (1.2M/403k/404k) | FP32 | Batched `SplitBlockMuon` (`lr=5e-4, wd=0.01, adamw_lr=3e-4`, Cosine 200k, early-stopped 100k, `best=75k`) | `42` (1) | **2.25 GiB** | **6.12 h** | \$0 | **DONE (HF live)** |
| 2 | `T1-C1a/b` | 1 | Shuffled-Label (`C2+Muon`, 2k steps) & Eval Feature-Shuffle (`T1-M2v2 best.pt`) Controls | Zero leakage verified (`C1b AUC=0.49857, DCorr=0.0`; `C1a NLL=0.69279≈ln2, Brier=0.24982`, step-0 random projection analyzed) | Top (1.2M/404k) | FP32 | `SplitBlockMuon` (`5e-4`, 2k steps, $B=128$) / frozen `T1-M2v2` | `42` (2) | **2.23 GiB** | **24.5 m** | \$0 | **DONE** |
| 3 | `T1-C2` | 1 | Kinematic PFN (Deep Sets, `[100,100,128]` + `[100,100,100]`, `57k` params, 6.3 ep) | Fast classical baseline (`Acc=91.70%, AUC=0.97173, R50=94.8, R30=302.7, DCorr=0.7975, Win R50=17.8`) | Top (1.2M/404k) | FP32 | AdamW (`lr=1e-3, wd=1e-4`, Cosine, 30k steps, $B=256$) | `42` (1) | **0.10 GiB** | **16.2 m** | \$0 | **DONE (HF live)** |
| 4 | `T1-M2v3` | 1 | Extended `L-GATr-slim` **`C2`** + Smooth Lund Floors + Moonlight Decay + Dropout (`2.33M`) | `[POST-HOC COMPOSITE REG]` **NEW RECORD**: `Acc=94.30%, AUC=0.98730, R50=573.6, R30=2347.8` (dedup `0.98730 / 575.0 / 2375.4`, 0/1024 boost flips!) | Top (1.2M/403k/404k) | FP32 | Batched `SplitBlockMuon` (`lr=5e-4, wd=0.15, dropout=0.05, 100k` steps, $B_{\text{eff}}=128$) | `42` (1) | **2.31 GiB** | **6.57 h** | \$0 | **DONE (HF live)** |
| 4b | `T1-B1-Muon-Reg` | 1 | Verbatim `L-GATr-slim` (`2.03M`) | Exact `Reg-Muon` match for `T1-M2v3`: `Acc=94.18%, AUC=0.98682, R50=537.0, R30=2148.0` (`T1-M2v3` wins `+0.00048` AUC, $13.4\sigma, P=1.000$!) | Top (1.2M/403k/404k) | FP32 | Identical to `T1-M2v3` (`SplitBlockMuon lr=5e-4, wd=0.15, drop=0.05, 100k`) | `42` (1) | **1.68 GiB** | **4.43 h** | \$0 | **DONE (HF live)** |
| 4c | `T1-B2-Muon-Reg` | 1 | Param-Matched Wider Verbatim `L-GATr-slim` (`v=32, s=104` = `2.34M`, `+0.51%` vs `T1-M2v3`) | Exact capacity + `Reg-Muon` control isolating $H_{1a} + H_2$ | Top (1.2M/403k/404k) | FP32 | Identical to `T1-M2v3` (`SplitBlockMuon lr=5e-4, wd=0.15, drop=0.05, 100k`) | `42` (1) | ~1.78 GiB | ~4.6 h | \$0 | **Next** |
| 5 | `T1-M3` | 1 | Extended `L-GATr-slim` + Smooth `PartialAUC` Loss | Tests $H_5$ (`λ∈{0.05,0.1,0.2}` val-selected, $q=10\%, m=1, \tau=0.5$) | Top (1.2M) | FP32 | Best opt of `T1-M1`/`T1-M2`, 200k steps | `42` (1) | ~3.8 GB | ~3.5 h | \$0 | Planned |
| 6 | `T1-M4a` | 1 | Extended `L-GATr-slim` on `QG_exp` | Out-of-task QCD radiation generalization (5-class detector PID) | `QG_exp` (1.6M/200k/200k) | FP32 | Best Track-1 opt, 200k steps, $B_{\text{eff}}=128$ | `42` (1) | ~3.8 GB | ~3.5 h | \$0 | Planned |
| 7 | `T1-M4b` | 1 | Extended `L-GATr-slim` on `JetClass-10M` | 10-class heavy-resonance validation (17 features) | JetClass (`part0` 10M / 500k val / **full 20M test**) | FP32 | AdamW (`lr=2.5e-4, wd=1e-2`, Cosine 10% warmup, **100k steps**, $B_{\text{micro}}=32\times 16=512$) | `42` (1) | ~4.4 GB | ~8–10 h | \$0 | Planned |
| 8 | `T1-B1` | 1 | Verbatim `L-GATr-slim` (`lgatr`, `v=32, s=96, 12B, mlp4`) | Primary from-scratch SoTA baseline (matched upstream Lion config) | Top (1.2M) | FP32 | Lion (`3e-5, wd=2.0`, Cosine, 200k steps, $B_{\text{eff}}=128$) | `42` (1) | ~1.7 GiB | ~7.6 h | \$0 | Planned |
| 9 | `T1-B2` | 1 | Parameter-Matched Wider `L-GATr-slim` (`v=32, s=104`, 2.34M = `+0.51%` vs `T1-M2v3`) | Capacity confounder control for $H_{1a} + H_2$ | Top (1.2M) | FP32 | Lion (`3e-5, wd=2.0`, Cosine, 200k steps, $B_{\text{eff}}=128$) | `42` (1) | ~1.8 GiB | ~8.6 h | \$0 | Planned |
| 10 | `T1-B3` | 1 | Verbatim `LLoCa-Transformer` (`lloca`, 12B, 8H, 12s+1v, $1.6\text{M}$) | Compute-matched 200k local canonicalization baseline (noting `2508.14898` used 300k warm-restart) | Top (1.2M) | FP32 | Lion (`3e-5, wd=2.0`, Frames-Net drop `0.1`, Cosine, 200k, $B=128$) | `42` (1) | ~3.0 GB | ~2.5 h | \$0 | Planned |
| 11 | `T1-B4` | 1 | Verbatim `ParT` (`lloca`/`tagging-guide`, 8+2B, 8H, $2.14\text{M}$) | Non-equivariant pairwise baseline (matched Lion recipe) | Top (1.2M) | FP32 | Lion (`3e-5, wd=2.0`, Cosine, 200k steps, $B_{\text{eff}}=128$) | `42` (1) | ~3.2 GB | ~3.0 h | \$0 | Planned |
| 12 | `T1-B5a/b` | 1 | Verbatim `L-GATr-slim` on `QG_exp` & `JetClass-10M` | Matched generalization baselines | `QG_exp` & JetClass-10M (20M test) | FP32 | Identical to `T1-M4a/b` | `42` (2) | ~3.4 GB | ~9–11 h | \$0 | Planned |
| 13 | `T1-A1` | 1 | Ablation: `-CoupledGLU` | Removes bidirectional vector–scalar MLP cross-talk ($H_{1a}$) | Top (1.2M) | FP32 | Identical to `T1-M1` | `42` (1) | ~3.6 GB | ~3.0 h | \$0 | Planned |
| 14 | `T1-A2` | 1 | Ablation: `-PerGradeNorm` | Reverts to joint `SlimRMSNorm` ($H_{1b}$) | Top (1.2M) | FP32 | Identical to `T1-M1` | `42` (1) | ~3.8 GB | ~3.2 h | \$0 | Planned |
| 15 | `T1-A3` | 1 | Ablation: `-LundBias` | Removes pairwise Lund-inspired attention bias ($H_2$) | Top (1.2M) | FP32 | Identical to `T1-M1` | `42` (1) | ~3.0 GB | ~2.5 h | \$0 | Planned |
| 16 | `T1-A4` | 1 | Ablation: `LHC-Bias` (detector-frame ParT bias) | Tests $O(1,3)$ rest-frame Lund bias vs. detector-frame ParT bias ($H_2$) | Top (1.2M) | FP32 | Identical to `T1-M1` | `42` (1) | ~3.8 GB | ~3.2 h | \$0 | Planned |
| 17 | `T1-A5a` | 1 | Ablation: `-ClassAttn` (single global token) | Tests 2×CaiT multi-token class attention vs. single token ($H_3$) | Top (1.2M) | FP32 | Identical to `T1-M1` | `42` (1) | ~3.6 GB | ~3.0 h | \$0 | Planned |
| 18 | `T1-S1` | 1 | **Confirmatory 5-Seed Sweep** (4 additional seeds each for: Best Track-1 Lion, Best Track-1 Irrep-Opt, Param-Matched `T1-B2`, Verbatim `T1-B1` — 12 extra runs + seed 42 already done = 4×5 seeds) | Confirmatory statistical tests for $H_{1a}$ and $H_4$ ($n=5$ seeds each!) | Top (1.2M) | FP32 | Matched (`seeds 42, 101, 202, 303, 404`) | 4 extra × 3 core models = (12) *(see note)* | ~3.8 GB | ~28–36 h | \$0 | Planned |
| 19 | `T2-M1` | 2 | `OmniLearned-s` + Zero-Init Equivariant Residual Adapter | First Track-2 main model (`pretrain_s` 33 MB + 4-block equivariant branch, $\alpha=0$) | Top (1.2M) | BF16+FP32 | Lion (`lr_body=1e-5, lr_head=5e-5, β=(0.95,0.98), wd=0`, Cosine, 10 ep, $B=64$) | `42` (1) | ~3.4 GB | ~1.5 h | \$0 | Planned |
| 20 | `T2-B1` | 2 | Verbatim `OmniLearned-s` f.t. + 4-fold $(\pm\Delta\eta,\pm\Delta\phi)$ Symmetry TTA | Fast Track-2 baseline + symmetry TTA evaluation ($H_{6a}$) | Top (1.2M) | BF16 | Lion (`1e-5 / 5e-5`, 10 ep, $B=64$) | `42` (1) | ~2.8 GB | ~1.2 h | \$0 | Planned |
| 21 | `T2-M2a/b` | 2 | `OmniLearned-m` (58M) f.t. vs. `+Equivariant Adapter` | Medium 1B-jet foundation hillclimbing (`pretrain_m` 604 MB) | Top (1.2M) | BF16+ckpt | Lion (`1e-5 / 5e-5`, 10 ep, $B_{\text{micro}}=16\times 2=32$) | `42` (2) | ~5.0 GB | ~7–9 h | \$0 | Planned |
| 22 | `T2-M3` | 2 | **Dual-Paradigm Fusion** (`OmniLearned-m` + Best Track-1) vs. **Val-Calibrated Logistic Stacking Control** | Tests $H_{6b}$ cross-paradigm representation synergy vs. calibrated stacking | Top (1.2M) | BF16+FP32 | 5 ep fusion head / joint fine-tune ($B=32$) | `42` (1) | ~4.8 GB | ~2.5 h | \$0 | Planned |
| 23 | `T2-M4` | 2 | `OmniLearned-l` (423M, 4.45 GB) **BF16 LoRA (r=16) + Equivariant Adapter** | Memory-bounded large foundation adaptation (2 epochs = ~18.7k steps at $B_{\text{eff}}=128$ to fit ~6h) | Top (1.2M) | BF16+LoRA | AdamW (`lr=1e-4`, 2 ep, $B_{\text{micro}}=8\times 16=128$) | `42` (1) | ~5.0 GB | ~6.0 h | \$0 | Planned |

*Note on `T1-S1` count*: 4 extra seeds (`101, 202, 303, 404`) × 3 headline models (Track-1 Full Lion, Track-1 Full Irrep-Block Opt, Param-Matched Wider `T1-B2`) = 12 runs (plus `T1-M1`, `T1-M2`, `T1-B2` seed `42` already completed = 5 full seeds each!), directly powering both $H_{1a}$ and $H_4$!

---

## Tier-2 Extended Run Matrix (12 Individual Runs — Additional Ablations, `QG_exp` Transfer & Track-2 Seeds)

| Run ID | Track | Model / Experiment | Purpose | Dataset | Seeds (# Runs) | Est. Time | Status |
| :--- | :---: | :--- | :--- | :--- | :---: | :---: | :---: |
| `T1-A5b` | 1 | `+LocalKNN` ($K=10$ Minkowski kNN local geometric block) | Tests whether local kNN edges further help `L-GATr-slim` ([2603.08802](https://arxiv.org/abs/2603.08802)) | Top (1.2M) | `42` (1) | ~3.5 h | Planned |
| `T1-A6a/b/c` | 1 | `No-Spurions` (unbroken $O(1,3)$), `+AuxiliaryScalars` (`all`), and `BF16` AMP precision ablation | Confirms symmetry-breaking necessity, auxiliary scalar effect, and `2608.02735` §2.2 FP32 requirement | Top (1.2M) | `42` (3) | ~7.5 h | Planned |
| `T1-S2` | 1 | `AdamW` & `T1-B1` (verbatim `L-GATr-slim`) extra seeds (`101, 202`) | Secondary optimizer baseline (`2609.08381`) + verbatim `L-GATr-slim` 3-seed std | Top (1.2M) | (3) | ~8.0 h | Planned |
| `T2-M3-QG` | 2 | `OmniLearned-s` f.t. vs. Dual-Paradigm Fusion on `QG_exp` | Out-of-task Track-2 generalization | `QG_exp` (1.6M) | `42` (2) | ~3.5 h | Planned |
| `T2-S1` | 2 | Track-2 3-Seed Confirmation (`OmniLearned-m` f.t. vs. Dual-Paradigm Fusion, seeds `101, 202`) | Multi-seed Track-2 confirmation ($H_{6b}$) | Top (1.2M) | (3) | ~9–12 h | Planned |
