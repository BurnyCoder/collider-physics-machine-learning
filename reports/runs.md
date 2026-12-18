# Experiment Run Matrix & Resource Telemetry

*Status updated continuously throughout the project. All training runs execute locally on the NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM, \$0 cloud cost).*

## Current Status Summary
- **Completed Runs**: `0 / 26` planned runs
- **In Progress**: None (Phase 1–2 setup & preregistration complete; codebase implementation next)
- **Estimated Total Wall-Clock**: ~75–105 local GPU-hours over 4–6 days (within 1-week budget)
- **Cloud Cost**: `\$0.00` (100% local RTX 5070 Laptop GPU)
- **Hardware Ceiling**: 8,151 MiB total VRAM (~5.8 GiB free with desktop active; all runs capped $\le 5.2$ GiB peak VRAM via FP32 micro-batching / BF16+activation checkpointing), 32 GB system RAM, AMD Ryzen 7 260 (8C/16T), `D:\AI` (~194.8 GB free).

---

## Planned Run Matrix (Ordered Strictly Per Protocol)

| Order | Run ID | Track | Model / Architecture | Key Difference vs. Prior / Baseline | Dataset | Precision | Optimizer / Schedule | Seeds | Est. Peak VRAM | Est. RAM / CPU | Est. Time | Cost | Status |
| :---: | :--- | :---: | :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `T1-M1` | 1 | Extended `L-GATr-slim` (Coupled GLU + Per-Grade Norm + Lund Bias + Multi-Token ClassAttn) | Full proposed Track-1 architecture (run FIRST before baselines) | Top (1.2M) | FP32 | Lion (`3e-5`, WD `2`, Cosine, 200k steps, $B_{\text{eff}}=128$) | 1 (`42`) | ~3.8 GB | ~6 GB / 4T | ~3.5 h | \$0 | Planned |
| 2 | `T1-C1` | 1 | Shuffled-Label & Permuted-Feature Controls | Verifies zero leakage / reward hacking (`AUC ~ 0.50`) | Top (1.2M) | FP32 | Lion (short 15k steps) | 1 (`42`) | ~2.5 GB | ~4 GB / 4T | ~15 m | \$0 | Planned |
| 3 | `T1-C2` | 1 | Kinematic PFN (Deep Sets) | Fast classical non-equivariant baseline (<1h batch) | Top (1.2M) | FP32 | AdamW (`1e-3`, Cosine, 20 ep) | 1 (`42`) | ~1.5 GB | ~4 GB / 4T | ~25 m | \$0 | Planned |
| 4 | `T1-M2` | 1 | Extended `L-GATr-slim` + **Muon** | Tests $H_4$ (irrep-block spectral orthogonalization vs. Lion) | Top (1.2M) | FP32 | Per-block Muon + AdamW 1D | 1 (`42`) | ~3.8 GB | ~6 GB / 4T | ~3.5 h | \$0 | Planned |
| 5 | `T1-M3` | 1 | Extended `L-GATr-slim` + Partial-AUC Loss | Tests $H_5$ (tail-rejection calibration objective vs. CE) | Top (1.2M) | FP32 | Best of `T1-M1`/`T1-M2` | 1 (`42`) | ~3.8 GB | ~6 GB / 4T | ~3.5 h | \$0 | Planned |
| 6 | `T1-M4a` | 1 | Extended `L-GATr-slim` (`QG_exp`) | Out-of-task QCD radiation generalization (5-class PID) | QG (1.6M) | FP32 | Lion / best Track-1 opt | 1 (`42`) | ~3.8 GB | ~6 GB / 4T | ~3.5 h | \$0 | Planned |
| 7 | `T1-M4b` | 1 | Extended `L-GATr-slim` (`JetClass-10M`) | 10-class heavy-resonance validation (10M jets) | JetClass-10M | FP32 | AdamW / Lion ($B_{\text{eff}}=512$ accum) | 1 (`42`) | ~4.4 GB | ~8 GB / 6T | ~5–7 h | \$0 | Planned |
| 8 | `T1-B1` | 1 | Verbatim `L-GATr-slim` (`lgatr`) | Primary from-scratch SoTA baseline (exact upstream config) | Top (1.2M) | FP32 | Lion (`3e-5`, WD `2`, Cosine, 200k) | 1 (`42`) | ~3.0 GB | ~6 GB / 4T | ~2.5 h | \$0 | Planned |
| 9 | `T1-B2` | 1 | Parameter-Matched Wider `L-GATr-slim` | Capacity confounder control (matches `T1-M1` params ±3%) | Top (1.2M) | FP32 | Lion (`3e-5`, WD `2`, Cosine, 200k) | 1 (`42`) | ~3.4 GB | ~6 GB / 4T | ~3.0 h | \$0 | Planned |
| 10 | `T1-B3` | 1 | Verbatim `LLoCa-Transformer` (`lloca`) | Local canonicalization equivariant baseline | Top (1.2M) | FP32 | Lion (`3e-5`, WD `2`, Cosine, 200k) | 1 (`42`) | ~3.2 GB | ~6 GB / 4T | ~2.5 h | \$0 | Planned |
| 11 | `T1-B4` | 1 | Verbatim `ParT` (`lloca`/`tagging-guide`) | Non-equivariant pairwise attention baseline (matched Lion recipe) | Top (1.2M) | FP32 | Lion (`3e-5`, WD `2`, Cosine, 200k) | 1 (`42`) | ~3.4 GB | ~6 GB / 4T | ~3.0 h | \$0 | Planned |
| 12 | `T1-B5a/b` | 1 | Verbatim `L-GATr-slim` on `QG_exp` & `JetClass-10M` | Matched generalization baselines | QG / JC-10M | FP32 | Matched to `T1-M4a/b` | 1 each | ~3.5 GB | ~8 GB / 6T | ~7–9 h | \$0 | Planned |
| 13 | `T1-A1` | 1 | Ablation: `-CoupledGLU` | Removes vector$\leftrightarrow$scalar MLP cross-talk (tests $H_1$) | Top (1.2M) | FP32 | Matched to `T1-M1` | 1 (`42`) | ~3.6 GB | ~6 GB / 4T | ~3.0 h | \$0 | Planned |
| 14 | `T1-A2` | 1 | Ablation: `-PerGradeNorm` | Reverts to joint `SlimRMSNorm` (tests $H_1$) | Top (1.2M) | FP32 | Matched to `T1-M1` | 1 (`42`) | ~3.8 GB | ~6 GB / 4T | ~3.2 h | \$0 | Planned |
| 15 | `T1-A3` | 1 | Ablation: `-LundBias` | Removes pairwise Lund attention bias (tests $H_2$) | Top (1.2M) | FP32 | Matched to `T1-M1` | 1 (`42`) | ~3.2 GB | ~6 GB / 4T | ~2.8 h | \$0 | Planned |
| 16 | `T1-A4` | 1 | Ablation: `LHC-Bias` vs. `O(1,3)-Lund` | Replaces exact $O(1,3)$ Lund bias with detector-frame ParT bias | Top (1.2M) | FP32 | Matched to `T1-M1` | 1 (`42`) | ~3.8 GB | ~6 GB / 4T | ~3.2 h | \$0 | Planned |
| 17 | `T1-A5` | 1 | Ablation: `-ClassAttn` & `+LocalKNN` | Single global token vs. 2×CaiT; optional kNN local edge branch | Top (1.2M) | FP32 | Matched to `T1-M1` | 1 (`42`) | ~3.8 GB | ~6 GB / 4T | ~6.0 h | \$0 | Planned |
| 18 | `T1-A6` | 1 | Ablation: `±Spurions` & `BF16` AMP check | Verifies symmetry breaking necessity & FP32 vs. BF16 gap | Top (1.2M) | FP32/BF16 | Matched to `T1-M1` | 1 (`42`) | ~3.0 GB | ~6 GB / 4T | ~4.5 h | \$0 | Planned |
| 19 | `T1-S1` | 1 | Multi-Seed & Optimizer Sensitivity Sweep | 3–5 seeds of best Track-1 vs. `L-GATr-slim` + `BlockNorm-AdamW`/`AdamW`/`Lion`/`Muon` | Top (1.2M) | FP32 | Multi-optimizer sweep | 3–5 | ~3.8 GB | ~6 GB / 4T | ~18–24 h | \$0 | Planned |
| 20 | `T2-M1` | 2 | `OmniLearned-s` + Equivariant Residual Adapter | First Track-2 main model (33 MB `pretrain_s` + zero-init equivariant branch) | Top (1.2M) | BF16+FP32 | Lion (`1e-5`, 5× head LR, 10 ep) | 1 (`42`) | ~3.4 GB | ~6 GB / 4T | ~2.0 h | \$0 | Planned |
| 21 | `T2-B1` | 2 | Verbatim `OmniLearned-s` f.t. + Symmetry TTA | Fast Track-2 baseline + $(\pm\Delta\eta, \pm\Delta\phi)$ symmetry audit ($H_6\text{a}$) | Top (1.2M) | BF16 | Lion (`1e-5`, 5× head LR, 10 ep) | 1 (`42`) | ~2.8 GB | ~6 GB / 4T | ~1.5 h | \$0 | Planned |
| 22 | `T2-M2` | 2 | `OmniLearned-m` (58M) f.t. vs. `+Equivariant Adapter` | Medium 1B-jet foundation hillclimbing (`pretrain_m`, 604 MB) | Top (1.2M) | BF16+ckpt | Lion (`1e-5`, 5× head LR, 10 ep) | 1 each | ~5.0 GB | ~8 GB / 4T | ~7–9 h | \$0 | Planned |
| 23 | `T2-M3` | 2 | Dual-Paradigm Fusion vs. Logit-Ensemble Control | Joint representation fusion vs. independent logit averaging ($H_6\text{b}$) | Top & `QG_exp` | BF16+FP32 | Frozen/joint fine-tune | 1–3 | ~4.6 GB | ~8 GB / 4T | ~4–6 h | \$0 | Planned |
| 24 | `T2-M4` | 2 | `OmniLearned-l` (423M) BF16 LoRA + Equivariant Adapter | Memory-bounded 4.45 GB foundation adaptation in 8 GB VRAM | Top (1.2M) | BF16+LoRA | AdamW / Lion LoRA | 1 (`42`) | ~5.0 GB | ~10 GB / 4T | ~4–6 h | \$0 | Planned |
| 25 | `T2-A1` | 2 | Track-2 Ablations (`-SymmetryTTA`, `-EquiAdapter`, LoRA rank) | Causal isolation of Track-2 gains | Top (1.2M) | BF16 | Matched | 1 (`42`) | ~4.5 GB | ~6 GB / 4T | ~4–6 h | \$0 | Planned |
| 26 | `T2-S1` | 2 | Track-2 Multi-Seed Confirmation | 3-seed significance check on best Track-2 vs. `OmniLearned` baseline | Top (1.2M) | BF16+FP32 | Matched | 3 | ~4.5 GB | ~6 GB / 4T | ~8–12 h | \$0 | Planned |
