# Collider Physics Machine Learning: Two-Track Hillclimbing of SoTA Jet Taggers

> **Project Status (2026-12-22 — Session Wrapped Up Cleanly: Infrastructure/TDD/Reviews 100% [50/50 Tests, 7 Independent Reviews], 8/34 Tier-1 Core Runs [23.5%] / 8/46 Full Matrix [17.4%] + 15 Stage-1 Probes Completed, 7 Models Live on Hugging Face, Interactive Explorer Deployed to GitHub Pages)**:
> - **Interactive Web Explorer (GitHub Pages)**: [https://burnycoder.github.io/collider-physics-machine-learning/](https://burnycoder.github.io/collider-physics-machine-learning/) · **Compiled Paper PDF**: [reports/paper.pdf](reports/paper.pdf) · **Hugging Face Collection (7 Models Live)**: [BurnyCoder/collider-physics-ml-hillclimbing](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb)
> - **Top Tagging Flagship (`T1-M2v3`, pure raw 4-momenta `aux=none`, 2.33M params, 10.5 epochs, `6.57 h` train, `2.31 GiB` VRAM, `\$0` cloud cost)**: Official 404,000-jet Top Tagging test **`Acc = 94.30% [94.22%, 94.37%]`**, **`ROC AUC = 0.98730 [0.98704, 0.98756]`**, **`R50 = 573.6 [516.4, 639.0]`**, **`R30 = 2347.8 [1941.5, 2969.3]`**, val-$T$-scaled **`NLL = 0.14189` / `ECE = 0.00143`**, with **ZERO duplicate memorization (`399,273` dedup test: `AUC = 0.98730, R50 = 575.0, R30 = 2375.4`)** and **`0 / 1,024` decision flips** across Lorentz boosts $\gamma \in \{1.0, 1.5, 2.0, 3.0, 5.0\}$.
> - **Out-of-Task Quark–Gluon Generalization (`T1-M4a` on `QG_exp`, 5-class detector PID, `2.33M`, zero retuning, `5.89 h`, `2.30 GiB` VRAM)**: Official 200,000-jet test **`Acc = 84.30% [84.15%, 84.46%]`**, **`ROC AUC = 0.91453 [0.91331, 0.91574]`**, **`R50 = 41.9 [40.2, 43.8]`**, **`R30 = 105.2 [98.2, 112.2]`**, cal `ECE = 0.00310`, **`0 / 1,024` boost flips** ($\gamma \in [1, 5]$) — higher point estimates than published from-scratch **`ParT_exp`** (`84.0% / 0.9121 / 41.3 / 101.2`) across all four metrics on seed 42 (exceeding `ParT_exp` outside the 95% test bootstrap CI on Acc and AUC while overlapping on $R_{50}$ and $R_{30}$, alongside published from-scratch `PET v2-s` `0.9137` and `IAFormer` `0.9172`).
> - **Scalar-Width Capacity Confounder Strongly Ruled Out on Seed 42 (`T1-M2v3` vs. `T1-B1-Muon-Reg` `2.03M` & Param-Matched `T1-B2-Muon-Reg` `2.34M`, identical `Reg-Muon wd=0.15, dropout=0.05, 100k, aux=none`; 5-seed `T1-S1` deferred)**: Widening unmodified upstream `L-GATr-slim` from `2.03M → 2.34M` (`+0.51%` *larger* than `T1-M2v3`) produced **ZERO gain** (`94.18% / 0.98682 / R50=537.0 → 94.17% / 0.98672 / R50=531.4`). Against param-matched `T1-B2-Muon-Reg`, our `CoupledSlimGLU + RestFrameLundBias` delivered paired test-bootstrap gains ($B=2000$, single seed 42): **`ΔAUC = +0.00058 [+0.00051, +0.00065]` (test-bootstrap $z=15.7, P=1.000$)**, **`ΔAcc = +0.127%` ($z=6.4, P=1.000$)**, **`ΔR50 = +42.7 [0.0, +84.3]` ($z=2.01, P=0.9745$; point diff `+42.3`)**, **`-0.00308` calibrated NLL**, **lower QCD mass sculpting (`DCorr 0.6644 vs. 0.6757`)**, and **`+18.6%` higher windowed `[140, 210]` GeV $R_{30}$ (`474.5 vs. 400.0`)** *(note: `T1-M2v3` uses `+43.2%` more wall-clock per 100k steps, `6.57 h` vs. `4.59 h`, due to $O(BN^2)$ Lund bias; `B1/B2` use zero-shot `Reg-Muon` hyperparameters)*.
> - **Paused Cleanly & Ready to Resume**: Matched `QG_exp` baseline **`T1-B5a`** is atomically checkpointed on `D:\AI` (`latest.pt` at `step 40,000`, `42,600` reached, `best.pt` at `step 35,000` `val AUC=0.91018`; **~2.4 h left** via `uv run python scripts/train.py --config configs/t1_b5a_qg_exp.yaml`), with remaining single-factor ablations (`T1-A1/A3/A4-Reg`), `T1-M3-Reg`, cross-family baselines, 5-seed `T1-S1`, and Track-2 `OmniLearned-s/m/l` runs deferred to a future session. All tables, figures, `site/data.json`, and `reports/paper.pdf` regenerate strictly via `scripts/regenerate_all.py` from raw `results/*.json`.

![Whole-Paper Summary Diagram (X/Twitter Overview)](assets/figures/x_twitter_summary.png)

---

## Layman Summary

When protons collide near the speed of light inside CERN's Large Hadron Collider (LHC), they shatter into narrow sprays of dozens of subatomic particles called **jets**. Telling whether a jet came from a rare, heavy fundamental particle (like a **top quark** or **Higgs boson**) rather than ordinary background collisions (**QCD jets**) is one of the central problems in experimental particle physics—a task called **jet tagging**. Even modest gains in how cleanly an AI filters out background jets directly expand the LHC's reach to discover new physics.

Today, two very different AI philosophies hold the world records on jet tagging. The first builds Einstein's **special relativity** (Lorentz symmetry) directly into the neural network's math—led by [`L-GATr-slim`](https://arxiv.org/abs/2512.17011) (the #1 model trained from scratch). The second trains a massive general-purpose foundation model on over **1 billion simulated jets** without hardcoding relativity—led by [`OmniLearned`](https://arxiv.org/abs/2510.24066) (the #1 pretrained model at strict background rejection).

By reading 13 recent collider-AI papers in full and auditing both official codebases line by line, we uncovered concrete, fixable bottlenecks in both leaders. In `L-GATr-slim`, stripping down the architecture for a $6\times$ speedup severed direct communication between its **vector** (4-momentum direction) and **scalar** (energy/invariant) channels inside every MLP block, omitted **pairwise interaction features** (which encode decay-mass fingerprints like the $W$ boson and top quark), and left its vector and scalar weight matrices updating at mismatched speeds under standard optimizers ([Manolache & Niepert, 2026](https://arxiv.org/abs/2609.08381)). Meanwhile, `OmniLearned` does not respect exact geometric symmetries around the jet axis and has never been fused with explicit Lorentz-equivariant geometry ([Bresó-Pla et al., 2026](https://arxiv.org/abs/2603.08802)).

This repository tests **six preregistered, falsifiable hypotheses** across two tracks—entirely on a single consumer laptop GPU (**NVIDIA RTX 5070 Laptop, 8 GB VRAM, \$0 cloud cost**)—with matched-capacity baselines, negative controls, causal ablations, linear physics probes, Lorentz-boost stress tests, multi-seed significance testing, a real-time training dashboard, an interactive web explorer, Hugging Face model releases, and a scripted arXiv/NeurIPS-style paper.

---

## Highlight Results: What Worked & What Didn't (Positive & Negative Findings)

![Top Tagging Background Rejection Leaderboard (R30 and R50)](assets/figures/leaderboard_comparison.png)

![Validation Loss and QG_exp ROC AUC Learning Curves](assets/figures/training_curves.png)

![Out-of-Task Quark-Gluon (QG_exp) Background Rejection Leaderboard](assets/figures/qg_exp_comparison.png)

### Side-by-Side Comparison on Official 404,000 Top Tagging Test Jets

| Model / Run | Inputs / Setup | Acc | ROC AUC | $R_{50}$ | $R_{30}$ | Windowed `[140, 210]` GeV $R_{50}$ | Boost Flips ($\gamma=1..5$) | Status / Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`T1-M2v3` (Ours, `2.33M`, 1 seed)** | Raw 4-vec (`aux=none`), `C2 + Reg-Muon + Smooth Lund`, 10.5 ep | **94.30%** | **0.98730** | **573.6** *(dedup 575.0)* | **2347.8** *(dedup 2375.4)* | **108.5** *(R30: 474.5)* | **0 / 1,024** *(mean prob drift `≤1.5e-4`, max `0.01185`)* | [T1-M2v3 Report](reports/experiments/t1_m2_c3_top_muon_reg_s42/experiment.md) |
| **`T1-B1-Muon-Reg` (Matched Verbatim `2.03M`)** | Raw 4-vec (`aux=none`), Verbatim `L-GATr-slim` + **identical `Reg-Muon`**, 10.5 ep | 94.18% | 0.98682 | 537.0 *(dedup 537.8)* | 2148.0 *(dedup 2168.9)* | 106.1 *(R30: 417.9)* | **0 / 1,024** *(mean `≤1.4e-4`, max `0.014`)* | [T1-B1-Reg Report](reports/experiments/t1_b1_top_muon_reg_s42/experiment.md) |
| **`T1-B2-Muon-Reg` (Param-Matched `2.34M`)** | Raw 4-vec (`aux=none`), Wider verbatim `v=32, s=104` (`+0.51%` params) + **identical `Reg-Muon`** | 94.17% | 0.98672 | 531.4 *(dedup 533.5)* | 2294.5 *(dedup 2320.2)* | 104.9 *(R30: 400.0)* | **0 / 1,024** *(mean `≤6.3e-4`, max `0.101`)* | [T1-B2-Reg Report](reports/experiments/t1_b2_c2_matched_muon_reg_s42/experiment.md) |
| `T1-M2v2` (Ours, `2.33M`, 1 seed) | Raw 4-vec (`aux=none`), `C2 + Muon (wd=0.01)`, unannealed Ep-8 | 94.20% | 0.98674 | 487.7 | 1999.1 | 95.6 *(R30: 400.0)* | 2 / 1,024 *(hard `1e-10` clamp)* | [T1-M2v2 Report](reports/experiments/t1_m2_c2_top_muon_s42/experiment.md) |
| `T1-C2` (Ours, `PFN`, `57k`, 6.3 ep) | 7 detector features, Deep Sets classical lower bound | 91.70% | 0.97173 | 94.8 | 302.7 | 17.8 *(R30: 54.3)* | N/A *(non-equivariant)* | [T1-C2 Report](reports/experiments/t1_c2_top_pfn_s42/experiment.md) |
| `T1-C1b` / `T1-C1a` (Negative Controls) | Feature-shuffled test (`C1b`) / Shuffled train labels (`C1a`) | 49.89% / 54.35% | 0.49857 / 0.57431* | 2.0 / 2.5 | 3.3 / 4.5 | 2.0 / — | Zero leakage confirmed | [C1b](reports/experiments/t1_c1b_top_featshuffle_s42/experiment.md) · [C1a](reports/experiments/t1_c1a_top_shuffled_s42/experiment.md) |
| `L-GATr-slim` (Published Scratch SoTA) | `aux=all` (7 Weaver scalars), Lion, 2.0M (multi-seed) | 94.20% | 0.9869 | $546 \pm 7$ | $2264 \pm 93$ | — | — | [arXiv:2512.17011](https://arxiv.org/abs/2512.17011) |
| `L-GATr` (Published 16D Clifford) | Full 16D multivector, 1.1M (multi-seed) | 94.23% | 0.9870 | $540 \pm 20$ | $2240 \pm 70$ | — | — | [arXiv:2411.00446](https://arxiv.org/abs/2411.00446) |
| `OmniLearned-s` (Published 1B Pretrain) | Pretrained on 1B jets + fine-tuned, 3M (multi-seed) | 94.4% | 0.9875 | $565 \pm 12$ | $2637 \pm 128$ | — | — | [arXiv:2510.24066](https://arxiv.org/abs/2510.24066) |

*\*On `T1-C1a`, shuffled-label training drove raw test NLL to exact coin-flip entropy (`0.69279 vs. ln 2 = 0.69315`) and Brier to `0.24982` ($p \in [0.493, 0.509]$); single-seed rank-invariant AUC on unshuffled real labels reflects random-feature projection sign (verified by 5 completely untrained step-0 networks spanning `AUC ∈ [0.282, 0.724]`).*

### Key Positive Findings
- **Zero-shot out-of-task Quark–Gluon generalization (`T1-M4a` on `QG_exp`, 5-class detector PID, `2.33M`)**: Without changing any hyperparameter from Top Tagging, `T1-M4a` reached **`Acc = 84.30% [84.15%, 84.46%]`**, **`ROC AUC = 0.91453 [0.91331, 0.91574]`**, **`R50 = 41.9 [40.2, 43.8]`**, **`R30 = 105.2 [98.2, 112.2]`**, cal `ECE = 0.00310`, and **`0 / 1,024` boost flips** ($\gamma \in [1, 5]$) on the official 200k `QG_exp` test set (`0` train–test duplicates) — yielding higher point estimates than published from-scratch **`ParT_exp`** (`84.0% / 0.9121 / 41.3 / 101.2`) across all four metrics on seed 42 (exceeding `ParT_exp` outside the 95% test bootstrap CI on Acc and AUC while overlapping on $R_{50}$ and $R_{30}$, and sitting competitively alongside from-scratch `PET v2-s` `0.9137` and `IAFormer` `0.9172`; [T1-M4a Report](reports/experiments/t1_m4a_qg_exp_muon_reg_s42/experiment.md)). Matched verbatim baseline `T1-B5a` is atomically checkpointed at `step 40,000` (`42,600` reached) for instant resume!
- **Scalar-width capacity confounder strongly ruled out on seed 42 (`T1-M2v3` vs. `T1-B1-Muon-Reg` `2.03M` & param-matched `T1-B2-Muon-Reg` `2.34M`; 5-seed `T1-S1` pending)**: Under 100% identical `Reg-Muon (wd=0.15, dropout=0.05, 100k, aux=none)`, widening unmodified upstream `L-GATr-slim` from `2.03M → 2.34M` (`+0.51%` *larger* than `T1-M2v3`) produced **zero gain** (`94.18% / 0.98682 / R50=537.0 → 94.17% / 0.98672 / R50=531.4`). Directly contrasting `T1-M2v3` against param-matched `T1-B2-Muon-Reg` via paired stratified bootstrap ($B=2000$, same 404k jets, single seed 42) confirms strong architectural gains from `CoupledSlimGLU + RestFrameLundBias`: **$\Delta\text{ROC AUC} = +0.00058$ `[+0.00051, +0.00065]` (test-bootstrap $z=15.7, P=1.000$)** (`+0.00048`, $z=13.4$ vs. `B1`), **$\Delta\text{Acc} = +0.127\%$ ($z=6.4, P=1.000$)**, **$\Delta R_{50} = +42.7$ `[0.0, +84.3]` ($z=2.01, P=0.9745$; point diff `+42.3`)**, **`-0.00308` calibrated NLL**, **`-0.0113` lower QCD mass sculpting (`DCorr 0.6644 vs. 0.6757`)**, and **`+18.6%` higher mass-windowed `[140, 210]` GeV $R_{30}$ (`474.5 vs. 400.0`)** *(disclosing `+43.2%` higher wall-clock for `T1-M2v3` `6.57 h vs. 4.59 h`, scalar-only widening `s=96->104`, and zero-shot `Reg-Muon` hyperparameters on `B1/B2`)*.
- **Strong paired gain from Moonlight-scale regularization + smooth Lund floors (`T1-M2v3` vs. `T1-M2v2`)**: Exact paired stratified bootstrap ($B=2000$, single seed 42) on all 404k test jets shows (paired bootstrap mean $\Delta$) **$\Delta\text{ROC AUC} = +0.00056$ `[+0.00048, +0.00064]` (test-bootstrap $z=14.0, P=1.000$)**, **$\Delta R_{50} = +84.4$ `[+40.3, +129.3]` ($z=3.7, P=1.000$; raw point diff $+85.9$)**, **$\Delta\text{Acc} = +0.098\%$ ($P=1.000$)**, and **$\Delta R_{30} = +370.2$ ($P=0.967$; raw point diff $+348.7$)**, cutting calibrated ECE nearly in half (`0.00255 → 0.00143`) and eliminating Epoch-8 memorization completely.
- **Additive Stage-1 causal gains ($H_{1a}, H_2, H_4$)**: At step 5k (`aux=none`, strict IEEE FP32), `SplitBlockMuon` alone cut verbatim `L-GATr-slim` val NLL `-0.0135` (`0.18139 → 0.16791`), and adding zero-init `CoupledSlimGLU` + `RestFrameLundBias` (`C2`) cut it further to `0.15974` (`AUC = 0.98345`), beating 5k-step upstream `aux=all` `L-GATr-slim` (`0.17359`).
- **Exact $O(1,3)$ boost stability & stronger physical representations**: Smooth hadron-scale Lund floors ($\ln(1 + m_{ij}^2/\text{GeV}^2)$) gave **0 / 1,024 flips** across $\gamma \in \{1.0, 1.5, 2.0, 3.0, 5.0\}$ (`17–129×` lower raw relative logit drift than `T1-M2v2`, `mean prob drift ≤ 1.5e-4`, `max 0.01185` in FP32 vs. `≤ 7.7e-10` in FP64 — restoring parity with unmodified `T1-B1-Muon-Reg`). Final-layer 96-dim `h_s` linear probes beat published `L-GATr-slim` ([arXiv:2606.21790](https://arxiv.org/abs/2606.21790) Table 3) on `m_J` (`0.9785 vs. 0.953`), `multiplicity` (`0.9442 vs. 0.827`), `tau3` (`0.8537 vs. 0.766`), and full 16D `L-GATr` $h_s$ Table 4 on `tau21` (`0.5629 vs. 0.494`), while mass-windowed `[140, 210]` GeV rejection reached `R50 = 108.5 / R30 = 474.5` (`6.1× / 8.7×` above `T1-C2` PFN).
- **Zero train–test duplicate memorization**: Excluding all `4,727` (`1.1700%`) official Zenodo `2603256` train–test duplicate jets kept `T1-M2v3` AUC identical (`0.98730`) and slightly improved $R_{50}$ (`575.0`) and $R_{30}$ (`2375.4`).

### Key Negative Findings & Falsifications (Reported Honestly)
- **$H_{1b}$ falsified in Stage-1 screening (`PerGradeRMSNorm`)**: Lost to joint `SlimRMSNorm` at both `eps_v = 1.0` (`+0.0368` NLL at step 2.5k) and exact [Bahl et al.](https://arxiv.org/abs/2611.05463) `eps_v = 0.01` (`+0.0050` NLL at step 5k).
- **$H_3$ falsified in Stage-1 screening (end-only CaiT `ClassAttn`)**: Replacing the 12-block prepended global token with end-only CaiT class attention degraded val NLL by `+0.0086` at step 5k under `aux=none`.
- **Unregularized `SplitBlockMuon` (`wd = 0.01`) memorized after Epoch 8 (`T1-M2v2`)**: Its per-step decay (`5e-6`, `12×` weaker than upstream `Lion`) caused val loss to degrade `0.1493 → 0.1646` across Epochs 8–11 before cosine annealing completed (fixed in `T1-M2v3` via `wd = 0.15 + dropout = 0.05`).
- **FP32 collinear tower cliff (`T1-M2v2`, Review Pass 3)**: Hard `clamp(min=1e-10)` in `ln(m_ij^2)` amplified FP32 rounding of collinear Delphes towers into a `+19.16` feature jump (`2/1,024` flips at $\gamma=3.0$ despite FP64 exactness `9.95e-8`); eliminated in `T1-M2v3` via `ln(1 + m_ij^2/GeV^2)`.

### Progress, Deferred Queue & Local Hardware Telemetry
- **Honest Progress Decomposition**: **Infrastructure, TDD (`50/50`), Reviews (`1–7`), Scripted Paper, Hugging Face (`7` models), & GitHub Pages Explorer: `100%`** · **Completed Experiment Runs**: **`8 / 34` Tier-1 Core (`23.5%`) | `8 / 46` full matrix (`17.4%`)** (`7` Top 404k + `1` `QG_exp` 200k) + `15` Stage-1 val probes + `T1-B5a` atomically checkpointed at `step 40,000` (`42.6k` reached) — see [reports/progress.md](reports/progress.md) and [reports/runs.md](reports/runs.md).
- **How Deferred Runs Differ from Completed Runs (Ready to Resume Anytime)**:
  - **`T1-B5a` (`QG_exp`, paused at `step 40,000` `latest.pt`, `~2.4 h` remaining on resume)**: Matched verbatim `L-GATr-slim` (`2.03M`) under identical `Reg-Muon` on 5-class detector-PID `QG_exp`, providing the exact paired bootstrap baseline against `T1-M4a` (`84.30% / 0.91453 / R50=41.9 / R30=105.2`).
  - **`T1-A1 / A3 / A4-Reg` (`~4.5–5.5 h` each)**: Single-factor causal ablations on top of `T1-M2v3` removing `CoupledSlimGLU` (`A1`), removing `RestFrameLundBias` (`A3`), or swapping $O(1,3)$ rest-frame Lund bias for smooth detector-frame `LHC-Bias` (`A4`) under identical `Reg-Muon`.
  - **`T1-M3-Reg` (`~6.5 h`) & Cross-Family Baselines (`T1-B1` Lion / `T1-B3` LLoCa / `T1-B4` ParT) & 5-Seed `T1-S1`**: Tests tail-aware static-shape `PartialAUC` ($H_5$), cross-optimizer/cross-family baselines, and 5-seed paired $t$-tests + Holm–Bonferroni.
  - **Track 2 (`T2-M1 / B1 / M2 / M3 / M4 / S1`)**: Official 1B-jet pretrained `OmniLearned-s/m/l` with exact 4-fold $(\pm\Delta\eta, \pm\Delta\phi)$ Symmetry TTA ($H_{6a}$), Stage-1-validated `C2` zero-gated equivariant residual adapters, BF16 rank-16 LoRA (`423M`), and Dual-Paradigm Fusion vs. val-calibrated logistic stacking ($H_{6b}$).
- **Cost & Measured Resource Footprint**: **`\$0.00` cloud cost** (100% local NVIDIA GeForce RTX 5070 Laptop 8 GB GPU): **`90–96%` GPU util**, **`1.68–2.31 GiB` peak VRAM** (FP32 + shared-pool CUDA Graphs; Track-2 BF16 budgeted `<= 5.0 GiB`), **`11–35%` CPU** (Ryzen 7 260 8C/16T), **`23–27 / 31.3 GiB` system RAM**, `~168 GiB` free on `D:\AI`.

### Concrete Test Jet Inputs vs. `T1-M2v3` Predictions

![Concrete Jet Constituent Inputs vs. Predictions](assets/figures/sample_jets_comparison.png)

---

## Architecture & Data Flow

![Two-Track Collider Jet-Tagging Architecture](assets/figures/architecture_diagram.png)

```mermaid
flowchart LR
    RAW["Raw Jet Constituents (E, px, py, pz + optional PID/tracks)"] --> PREP["Canonicalization & Symmetry-Breaking Spurions (tagging-guide)"]
    PREP --> T1["Track 1: Extended L-GATr-slim (FP32, O(1,3)-equivariant)"]
    PREP --> T2["Track 2: Pretrained OmniLearned (1B jets) + Symmetry TTA / Equivariant Fusion"]

    subgraph Track1Detail["Track 1 Surgical Extensions on lgatr.LGATrSlim"]
        direction TB
        LUND["Exact FP64 O(1,3) Rest-Frame Lund-Inspired Pairwise Bias (ln m^2, ln Delta*, ln kT*, ln z*, pair E)"]
        NORM["Joint SlimRMSNorm (C2 active; PerGradeNorm Stage-1 falsified)"]
        ATTN["Biased SlimSelfAttention (FP32 Minkowski QK + W_out=0, gamma_l=1 bias)"]
        VSGLU["Compact Zero-Init Coupled Vector-Scalar GLU (+14.5% GLU / +14.6% total)"]
        CAB["12-Block Global Token Readout (end-only CaiT Stage-1 falsified)"]
        OPT["Irrep-Block Optimizer: Split-Block Muon / BlockNorm-AdamW vs. Lion"]
        LUND --> ATTN
        NORM --> ATTN --> VSGLU --> CAB --> OPT
    end

    T1 --> EVAL["Unified Evaluation: R50, R30, AUC, NLL, Paired Bootstrap CIs, Linear Probes, Boost Stress & Mass Sculpting"]
    T2 --> EVAL
    EVAL --> REGEN["scripts/regenerate_all.py -> Paper PDF, README Tables, Figures & GitHub Pages UI"]
```

---

## Live Experimental Results (Single-Source from `results/*.json`)

*Never hand-typed. Regenerated strictly by `uv run python scripts/regenerate_all.py`.*

<!-- BEGIN_AUTO_TABLES -->
| Run / Model | Track | Dataset | Params (M) | Acc | ROC AUC | R50 | R30 | ECE (cal) | QCD DCorr | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T1-B1-Muon-Reg: Verbatim L-GATr-slim 2.03M (Reg-Muon) | track1 | top | 2.03 | 0.9418 | 0.98682 | 537.0 | 2148.0 | 0.0012 | 0.6723 | 1.68 |
| T1-B2-Muon-Reg: Param-Matched Wider L-GATr-slim 2.34M (Reg-Muon) | track1 | top | 2.34 | 0.9417 | 0.98672 | 531.4 | 2294.5 | 0.0014 | 0.6757 | 1.73 |
| T1-C1a: Shuffled-Label Control (C2+Muon) | track1 | top | 2.33 | 0.5435 | 0.57431 | 2.5 | 4.5 | 0.0048 | 0.0757 | 2.23 |
| T1-C1b: Eval Feature-Shuffle Control (T1-M2v2) | track1 | top | 2.33 | 0.4989 | 0.49857 | 2.0 | 3.3 | 0.4409 | 0.0000 | --- |
| T1-C2: PFN Deep Sets Baseline | track1 | top | 0.06 | 0.9170 | 0.97173 | 94.8 | 302.7 | 0.0013 | 0.7975 | 0.10 |
| T1-M2v2: Coupled-Lund L-GATr-slim (Split-Block Muon, 2.33M) | track1 | top | 2.33 | 0.9420 | 0.98674 | 487.7 | 1999.1 | 0.0025 | 0.6692 | 2.25 |
| T1-M2v3: Coupled-Lund L-GATr-slim (Reg-Muon + Smooth Lund, 2.33M) | track1 | top | 2.33 | 0.9430 | 0.98730 | 573.6 | 2347.8 | 0.0014 | 0.6644 | 2.31 |
| T1-M4a: Coupled-Lund L-GATr-slim QG_exp (Reg-Muon, 2.33M) | track1 | qg_exp | 2.33 | 0.8430 | 0.91453 | 41.9 | 105.2 | 0.0031 | 0.2052 | 2.30 |
| L-GATr-slim (arXiv:2512.17011) | published | top | 2.00 | 0.9420 | 0.98690 | 546.0 | 2264.0 | --- | --- | --- |
| OmniLearned-s (arXiv:2510.24066) | published | top | 3.00 | 0.9440 | 0.98750 | 565.0 | 2637.0 | --- | --- | --- |
| OmniLearned-m (arXiv:2510.24066) | published | top | 58.00 | 0.9440 | 0.98800 | 656.0 | 3208.0 | --- | --- | --- |
| OmniLearned-l (arXiv:2510.24066) | published | top | 423.00 | 0.9440 | 0.98800 | 688.0 | 3486.0 | --- | --- | --- |
| OmniLearned-m QG_exp (arXiv:2510.24066) | published | qg_exp | 58.00 | 0.8450 | 0.91620 | 43.2 | 111.2 | --- | --- | --- |
| IAFormer QG_exp (arXiv:2505.03258) | published | qg_exp | 0.21 | 0.8440 | 0.91720 | 42.0 | 101.0 | --- | --- | --- |
| PET v2-s scratch QG_exp (arXiv:2510.24066) | published | qg_exp | 3.00 | 0.8420 | 0.91370 | 41.7 | 104.4 | --- | --- | --- |
| ParT_exp QG_exp (arXiv:2202.03772) | published | qg_exp | 2.10 | 0.8400 | 0.91210 | 41.3 | 101.2 | --- | --- | --- |
<!-- END_AUTO_TABLES -->

### Live Real-Time Training & Jet Event Display Dashboard

![Live Training & Evaluation Dashboard](assets/figures/dashboard_screenshot.png)

### NeurIPS-Style Conference Poster Overview

![NeurIPS Conference Poster Overview](assets/figures/neurips_poster.png)

---

## Published Baseline Landscape (Pre-Experiment Reference)

*All published benchmark numbers below are verified verbatim from primary sources ([full tables & citations](reports/state-of-the-art-review.md)). Our own live experimental rows appear in the auto-generated table above via `scripts/regenerate_all.py`.*

| Model | Paradigm | Top Acc | Top AUC | Top $R_{50}$ ($\varepsilon_S=0.5$) | Top $R_{30}$ ($\varepsilon_S=0.3$) | Params | Source |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `PFN` | Deep Sets (scratch) | 0.932 | 0.9819 | $247 \pm 3$ | $888 \pm 17$ | 86k | [1810.05165](https://arxiv.org/abs/1810.05165) / [1902.08570](https://arxiv.org/abs/1902.08570) |
| `ParticleNet` | kNN EdgeConv GNN (scratch) | 0.940 | 0.9858 | $397 \pm 7$ | $1615 \pm 93$ | 370k | [arXiv:1902.08570](https://arxiv.org/abs/1902.08570) |
| `ParT` (Lion, longer) | Pairwise Transformer (scratch) | 0.9416 | 0.9865 | $485 \pm 15$ | $1808 \pm 33$ | 2.14M | [arXiv:2512.17011](https://arxiv.org/abs/2512.17011) |
| `MIParT` | 64-ch MIA + ParT (scratch) | 0.942 | 0.9868 | $505 \pm 8$ | $2010 \pm 97$ | 721k | [arXiv:2407.08682](https://arxiv.org/abs/2407.08682) |
| `IAFormer` | Differential Pair Attention (scratch) | 0.942 | 0.9870 | $510 \pm 6$ | $2012 \pm 30$ | 211k | [arXiv:2505.03258](https://arxiv.org/abs/2505.03258) |
| `LLoCa-Transformer*` | Local Canonicalization (scratch) | 0.9416 | 0.9866 | $492 \pm 15$ | $2150 \pm 130$ | 1.6M | [arXiv:2508.14898](https://arxiv.org/abs/2508.14898) |
| `L-GATr*` | 16D Geometric Algebra (scratch) | 0.9423 | 0.9870 | $540 \pm 20$ | $2240 \pm 70$ | 1.1M | [arXiv:2411.00446](https://arxiv.org/abs/2411.00446) |
| **`L-GATr-slim*`** | **Scalar+Vector Equivariant (scratch SoTA)** | 0.9420 | 0.9869 | **$546 \pm 7$** | **$2264 \pm 93$** | **2.0M** | [arXiv:2512.17011](https://arxiv.org/abs/2512.17011) |
| `OmniLearned-s` | PET v2 (1B pretrain) | 0.944 | 0.9875 | $565 \pm 12$ | $2637 \pm 128$ | 3M | [arXiv:2510.24066](https://arxiv.org/abs/2510.24066) |
| `L-GATr-slim-f.t. 48M*` | Equivariant (JetClass pretrain, $R_{50}$ SoTA) | 0.9446 | 0.9880 | **$693 \pm 17$** | $3062 \pm 84$ | 48M | [arXiv:2608.02735](https://arxiv.org/abs/2608.02735) |
| `OmniLearned-m` | PET v2 (1B pretrain) | 0.944 | 0.9880 | $656 \pm 12$ | $3208 \pm 176$ | 58M | [arXiv:2510.24066](https://arxiv.org/abs/2510.24066) |
| **`OmniLearned-l`** | **PET v2 (1B pretrain, $R_{30}$ SoTA)** | 0.944 | **0.9880** | $688 \pm 9$ | **$3486 \pm 157$** | 423M | [arXiv:2510.24066](https://arxiv.org/abs/2510.24066) |

*\*Explicitly Lorentz-equivariant architectures. See [reports/state-of-the-art-review.md](reports/state-of-the-art-review.md) for Quark–Gluon (`QG_exp` vs. `QG_full`) and JetClass (10M / 100M) leaderboards.*

---

## Multi-Level Technical Explanation

### In Layman Terms
Every jet is a snapshot of dozens of flying particles. Heavy particles like top quarks decay in a characteristic three-clump pattern with specific masses (first into a $W$ boson and a bottom quark, then into three sprays), whereas ordinary QCD background sprays branch randomly. Our Track-1 model respects Einstein's relativity exactly while letting its "direction" (vector) and "energy/mass" (scalar) pathways talk directly at every layer and compare every pair of particles using relativity-proof geometric maps. Our Track-2 experiments test whether adding exact geometric symmetry and this physics-native architecture onto a 1-billion-jet foundation model (`OmniLearned`) beats either approach alone.

### In Plain ML Terms
We directly reuse upstream `lgatr`, `lloca`, `tagging-guide`, and `OmniLearned` codebases and test six preregistered hypotheses ([reports/preregistration.md](reports/preregistration.md)):
1. **Compact bidirectional vector–scalar coupling (+14.5% params, zero-initialized, promoted in `C2`)** alongside **per-grade block `RMSNorm`** *(Stage-1 falsified under raw `aux=none`; joint `SlimRMSNorm` retained in `T1-M2v3`/`T1-M4a`)*.
2. **Exact FP64 $O(1,3)$-invariant rest-frame Lund-inspired pairwise attention bias** (~17 MB bias tensor + checkpointed 32-ch pair MLP at $B=32, N=128$; `W_out=0, gamma_l=1`, smooth hadron-scale floors in `T1-M2v3`/`T1-M4a`) plus optional local kNN geometric edges.
3. **Multi-token CaiT equivariant class-attention pooling** ($K=4$ distinct class tokens via `SlimCrossAttention`; *end-only replacement of the 12-block global token was Stage-1 falsified under raw `aux=none`; 12-block global token retained*).
4. **Split-block `Muon` and Spectral/RMS block-normalized `AdamW`** ([arXiv:2609.08381](https://arxiv.org/abs/2609.08381)) splitting fused QKV/GLU matrices per irrep sub-block to fix the step-size mismatch between vector matrices ($W_v \otimes I_4$) and scalar matrices ($W_s \otimes I_1$).
5. **Tail-rejection calibration objective** (composite CE + smooth top-$q$ partial-AUC surrogate audited for raw & temperature-scaled ECE, QCD DCorr, and mass-windowed rejection).
6. **Pretrained `OmniLearned` 4-fold $(\pm\Delta\eta, \pm\Delta\phi)$ logit-averaging TTA (Top & `QG_exp`) and zero-init gated equivariant residual adaptation / dual-paradigm fusion** controlled against val-calibrated logistic stacking.

### In Expert HEP-ML Terms
Building on [arXiv:2512.17011](https://arxiv.org/abs/2512.17011), [arXiv:2606.21790](https://arxiv.org/abs/2606.21790), [arXiv:2608.02735](https://arxiv.org/abs/2608.02735), [arXiv:2611.05463](https://arxiv.org/abs/2611.05463), [arXiv:2510.24066](https://arxiv.org/abs/2510.24066), [arXiv:2511.15779](https://arxiv.org/abs/2511.15779), and [arXiv:2609.08381](https://arxiv.org/abs/2609.08381), all Track-1 equivariant trainings execute in **FP32** (preventing the `bfloat16` equivariant accuracy degradation reported in `2608.02735` §2.2) with metric $g=\operatorname{diag}(+1,-1,-1,-1)$, `20 GeV` momentum scaling, 3 covariant beam+time spurion tokens ($n_\pm=(1,0,0,\pm 1), t=(1,0,0,0)$), and `auxiliary_scalars=None` (guaranteeing exact raw-4-momentum $O(1,3)$ equivariance). Headline claims are tested via 5-seed Welch/paired $t$-tests (Holm–Bonferroni adjusted across the 6 primary tests), paired stratified bootstrap 95% CIs ($B=2000$), mechanistic final-layer $h_s$ Ridge probes ($m_J, N, \tau_{1,2,3}, \tau_{21}, \tau_{32}, \eta$), counterfactual Lorentz-boost sweeps ($\gamma \in \{1, 1.5, 2, 3, 5\}$), and QCD background mass-sculpting audits (DCorr, $\varepsilon_S=0.50$ JSD, and $[140, 210]$ GeV mass-windowed rejection).

---

## Benchmarks, Features & Technology Stack

- **Benchmarks**: Top Tagging Reference (1.2M / 400k / 400k), Quark–Gluon `QG_exp` (1.6M / 200k / 200k, strictly separated from `QG_full`), JetClass-10M (10-class multi-class validation).
- **Upstream Libraries Reused**: `lgatr`, `lloca`, `heidelberg-hepml/tagging-guide`, `ViniciusMikuni/OmniLearned`, PyTorch (CUDA), `scikit-learn`, `scipy`, `h5py`, `pyarrow`, `FastAPI`, `Matplotlib`, `Plotly`, `uv`, `pytest`, `ruff`.
- **Implemented Deliverables**:
  - Atomic resumable training pipeline with live VRAM/CPU/RAM telemetry (`src/collider_ml/`).
  - Real-time local web dashboard monitoring live loss, AUC, $R_{50}$, $R_{30}$, and jet event displays (`src/collider_ml/dashboard/`).
  - Single-command reproducible table, figure, poster, X/Twitter diagram, and LaTeX paper generator (`scripts/regenerate_all.py` $\to$ `reports/paper.pdf`).
  - Interactive GitHub Pages web explorer ([burnycoder.github.io/collider-physics-machine-learning](https://burnycoder.github.io/collider-physics-machine-learning/)) and Hugging Face model collection (`BurnyCoder`, 7 models live).

---

## Installation & Quickstart

```powershell
git clone https://github.com/BurnyCoder/collider-physics-machine-learning.git
cd collider-physics-machine-learning
Copy-Item .env.example .env
uv sync
uv run pytest tests/ -v
# Start live training & jet-prediction dashboard (http://127.0.0.1:8765):
uv run uvicorn collider_ml.dashboard.server:app --port 8765
# Run Track 1 regularized flagship (atomic resumable, FP32):
uv run python scripts/train.py --config configs/t1_m2_c3_top_muon_reg.yaml
# Regenerate all LaTeX tables, figures, site/data.json, and summaries from results/*.json:
uv run python scripts/regenerate_all.py
```

See [docs/reproducibility.md](docs/reproducibility.md) and [reports/runs.md](reports/runs.md) for the complete 46-run matrix (34 Tier-1 Core + 12 Tier-2 Extended), telemetry budgets, and exact commands.

---

## Documentation & Reports Index

- [Literature Review](reports/literature-review.md) | [State-of-the-Art Review](reports/state-of-the-art-review.md) | [Standardized Methods Review](reports/standardized-methods-review.md)
- [Preregistration](reports/preregistration.md) | [Master Plan](reports/plan.md) | [Run Matrix](reports/runs.md) | [Live Progress](reports/progress.md)
- [Experiments Log](reports/experiments/experiments.md) | [Learnings Log](reports/experiments/learnings.md) | [Adversarial Reviews](reports/reviews/)
- [Architecture Docs](docs/architecture.md) | [Datasets Docs](docs/datasets.md) | [Reproducibility Docs](docs/reproducibility.md)

---

## To-Do Roadmap

- [x] Full-text review of 13 primary 2022–2026 collider ML & equivariant optimization papers
- [x] Formal preregistration, run matrix, and repository initialization (pushed pre-results)
- [x] Review Pass 1: NeurIPS-style adversarial audit of hypotheses, math & design ([reports/reviews/review-01-design.md](reports/reviews/review-01-design.md)) — 9 critical, 8 major, and 10 citation fixes resolved prior to implementation
- [x] Core modular codebase (`src/collider_ml/`), TDD test suite (45/45 passing), real-time dashboard & scripted artifact regenerator
- [x] Review Pass 2: Independent adversarial code, math & upstream fidelity audit ([reports/reviews/review-02-code.md](reports/reviews/review-02-code.md)) — 9 critical, 13 major, and 11 polish items fixed & regression-tested prior to training
- [x] Track 1 Stage-1 causal screening (15 val-only probes) + flagship **`T1-M2v2`** (`94.20% / 0.98674 / R50=487.7 / R30=1999.1`) + fast controls (`T1-C1b`, `T1-C1a`, `T1-C2`) + Independent Reviews 3–4 ([reports/reviews/](reports/reviews/))
- [x] Regularized flagship **`T1-M2v3`** (`94.30% / 0.98730 / R50=573.6 / R30=2347.8`, dedup `0.98730 / 575.0 / 2375.4`, `0/1,024` boost flips) + matched regularized baselines **`T1-B1-Muon-Reg`** (`2.03M`, `94.18% / 0.98682`) & param-matched **`T1-B2-Muon-Reg`** (`2.34M`, `94.17% / 0.98672`, single-seed test-bootstrap $z=15.7$ AUC; all live on Hugging Face) + Independent Review Pass 6 (`reports/reviews/review-06-baselines.md`, 50/50 tests passing)
- [x] Out-of-task Quark–Gluon flagship **`T1-M4a`** (`QG_exp`, 5-class detector PID, `84.30% / 0.91453 / R50=41.9 / R30=105.2`, `0/1,024` boost flips, live on Hugging Face) + Independent Review Pass 7 ([reports/reviews/review-07-wrapup.md](reports/reviews/review-07-wrapup.md)) + Live GitHub Pages Deployment ([burnycoder.github.io/collider-physics-machine-learning](https://burnycoder.github.io/collider-physics-machine-learning/))
- [ ] Deferred Track 1 runs (next session): Resume `T1-B5a` (`step 40k` checkpoint, `~2.4 h` left), single-factor causal ablations (`-CoupledGLU`, `-LundBias`, `LHC-Bias`), `T1-M3-Reg` (`PartialAUC`), cross-family baselines (`T1-B1` Lion / `T1-B3` LLoCa / `T1-B4` ParT), `JetClass-10M` & 5-seed sweeps (`T1-S1`)
- [ ] Deferred Track 2 runs (next session): Pretrained `OmniLearned` (`pretrain_s/m/l`) No-TTA vs. 4-Fold Symmetry TTA, `C2` equivariant residual adaptation, dual-paradigm fusion vs. logistic stacking control, ablations & multi-seed sweeps
- [ ] Final post-completion scripted arXiv/NeurIPS paper (`reports/paper.pdf`) & final multi-seed audit after deferred runs finish
