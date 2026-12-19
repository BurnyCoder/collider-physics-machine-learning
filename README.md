# Collider Physics Machine Learning: Two-Track Hillclimbing of SoTA Jet Taggers

> **Project Status (2026-12-19 — 44/44 Tests Passing, 4 Full 404k Test Runs Completed & Live on Hugging Face)**: Full-text literature review (13 primary 2022–2026 papers), State-of-the-Art (SoTA) review, standardized methods review, formal [preregistration](reports/preregistration.md), modular `src/collider_ml/` codebase + 44-test TDD suite + strict IEEE FP32 shared-pool CUDA Graph engine + real-time dashboard, 15 Stage-1 val-only causal screening probes, flagship **`T1-M2v2`** (`Acc=94.20%, AUC=0.98674, R50=487.7, R30=1999.1`, dedup `AUC=0.98673`, `2.25 GiB` peak VRAM), negative controls **`T1-C1b`** (`AUC=0.49857`, zero eval leakage) & **`T1-C1a`** (`raw NLL=0.69279 ≈ ln 2`, zero training leakage), classical **`T1-C2` PFN Deep Sets** (`Acc=91.70%, AUC=0.97173, R50=94.8, DCorr=0.7975` vs. `T1-M2v2`'s lower sculpting `0.6692`), and Independent Reviews 1–3 are complete (`\$0` cloud cost; live on [Hugging Face](https://huggingface.co/collections/BurnyCoder/collider-physics-ml-hillclimbing-6b25bf1f4b1e9e2b626037fb)). Next: Review Pass 4 $\to$ regularized flagship **`T1-M2v3`** (`wd=0.15, dropout=0.05, smooth_floors=true, 100k` steps). All tables, figures, site data, and `reports/paper.pdf` are generated strictly by `scripts/regenerate_all.py` from raw `results/*.json`.

![Whole-Paper Summary Diagram (X/Twitter Overview)](assets/figures/x_twitter_summary.png)

---

## Layman Summary

When protons collide near the speed of light inside CERN's Large Hadron Collider (LHC), they shatter into narrow sprays of dozens of subatomic particles called **jets**. Telling whether a jet came from a rare, heavy fundamental particle (like a **top quark** or **Higgs boson**) rather than ordinary background collisions (**QCD jets**) is one of the central problems in experimental particle physics—a task called **jet tagging**. Even modest gains in how cleanly an AI filters out background jets directly expand the LHC's reach to discover new physics.

Today, two very different AI philosophies hold the world records on jet tagging. The first builds Einstein's **special relativity** (Lorentz symmetry) directly into the neural network's math—led by [`L-GATr-slim`](https://arxiv.org/abs/2512.17011) (the #1 model trained from scratch). The second trains a massive general-purpose foundation model on over **1 billion simulated jets** without hardcoding relativity—led by [`OmniLearned`](https://arxiv.org/abs/2510.24066) (the #1 pretrained model at strict background rejection).

By reading 13 recent collider-AI papers in full and auditing both official codebases line by line, we uncovered concrete, fixable bottlenecks in both leaders. In `L-GATr-slim`, stripping down the architecture for a $6\times$ speedup severed direct communication between its **vector** (4-momentum direction) and **scalar** (energy/invariant) channels inside every MLP block, omitted **pairwise interaction features** (which encode decay-mass fingerprints like the $W$ boson and top quark), and left its vector and scalar weight matrices updating at mismatched speeds under standard optimizers ([Manolache & Niepert, 2026](https://arxiv.org/abs/2609.08381)). Meanwhile, `OmniLearned` does not respect exact geometric symmetries around the jet axis and has never been fused with explicit Lorentz-equivariant geometry ([Bresó-Pla et al., 2026](https://arxiv.org/abs/2603.08802)).

This repository tests **six preregistered, falsifiable hypotheses** across two tracks—entirely on a single consumer laptop GPU (**NVIDIA RTX 5070 Laptop, 8 GB VRAM, \$0 cloud cost**)—with matched-capacity baselines, negative controls, causal ablations, linear physics probes, Lorentz-boost stress tests, multi-seed significance testing, a real-time training dashboard, an interactive web explorer, Hugging Face model releases, and a scripted arXiv/NeurIPS-style paper.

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
| T1-C1a: Shuffled-Label Control (C2+Muon) | track1 | top | 2.33 | 0.5435 | 0.57431 | 2.5 | 4.5 | 0.0048 | 0.0757 | 2.23 |
| T1-C1b: Eval Feature-Shuffle Control (T1-M2v2) | track1 | top | 2.33 | 0.4989 | 0.49857 | 2.0 | 3.3 | 0.4409 | 0.0000 | --- |
| T1-C2: PFN Deep Sets Baseline | track1 | top | 0.06 | 0.9170 | 0.97173 | 94.8 | 302.7 | 0.0013 | 0.7975 | 0.10 |
| T1-M2v2: Coupled-Lund L-GATr-slim (Split-Block Muon, 2.33M) | track1 | top | 2.33 | 0.9420 | 0.98674 | 487.7 | 1999.1 | 0.0025 | 0.6692 | 2.25 |
| L-GATr-slim (arXiv:2512.17011) | published | top | 2.00 | 0.9420 | 0.98690 | 546.0 | 2264.0 | --- | --- | --- |
| OmniLearned-s (arXiv:2510.24066) | published | top | 3.00 | 0.9440 | 0.98750 | 565.0 | 2637.0 | --- | --- | --- |
| OmniLearned-m (arXiv:2510.24066) | published | top | 58.00 | 0.9440 | 0.98800 | 656.0 | 3208.0 | --- | --- | --- |
| OmniLearned-l (arXiv:2510.24066) | published | top | 423.00 | 0.9440 | 0.98800 | 688.0 | 3486.0 | --- | --- | --- |
| OmniLearned-m QG_exp (arXiv:2510.24066) | published | qg_exp | 58.00 | 0.8450 | 0.91620 | 43.2 | 111.2 | --- | --- | --- |
| ParT_exp QG_exp (arXiv:2202.03772) | published | qg_exp | 2.10 | 0.8400 | 0.91210 | 41.3 | 101.2 | --- | --- | --- |
<!-- END_AUTO_TABLES -->

### Live Real-Time Training & Jet Event Display Dashboard

![Live Training & Evaluation Dashboard](assets/figures/dashboard_screenshot.png)

### NeurIPS-Style Conference Poster Overview

![NeurIPS Conference Poster Overview](assets/figures/neurips_poster.png)

---

## Published Baseline Landscape (Pre-Experiment Reference)

*All published benchmark numbers below are verified verbatim from primary sources ([full tables & citations](reports/state-of-the-art-review.md)). Our own experimental rows will populate automatically via `scripts/regenerate_all.py` once runs execute.*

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
1. **Compact bidirectional vector–scalar coupling (+14.5% params, zero-initialized) + per-grade block `RMSNorm`** (preserving joint QKV norm for massless lightlike stability, isolated by ablation `T1-A2`).
2. **Exact FP64 $O(1,3)$-invariant rest-frame Lund-inspired pairwise attention bias** (~17 MB bias tensor + checkpointed 32-ch pair MLP at $B=32, N=128$; `W_out=0, gamma_l=1`) plus optional local kNN geometric edges.
3. **Multi-token CaiT equivariant class-attention pooling** ($K=4$ distinct class tokens attending to `[class_tokens, particles]` via `SlimCrossAttention`).
4. **Split-block `Muon` and Spectral/RMS block-normalized `AdamW`** ([arXiv:2609.08381](https://arxiv.org/abs/2609.08381)) splitting fused QKV/GLU matrices per irrep sub-block to fix the step-size mismatch between vector matrices ($W_v \otimes I_4$) and scalar matrices ($W_s \otimes I_1$).
5. **Tail-rejection calibration objective** (composite CE + smooth top-$q$ partial-AUC surrogate audited for raw & temperature-scaled ECE, QCD DCorr, and mass-windowed rejection).
6. **Pretrained `OmniLearned` 4-fold $(\pm\Delta\eta, \pm\Delta\phi)$ logit-averaging TTA (Top & `QG_exp`) and zero-init gated equivariant residual adaptation / dual-paradigm fusion** controlled against val-calibrated logistic stacking.

### In Expert HEP-ML Terms
Building on [arXiv:2512.17011](https://arxiv.org/abs/2512.17011), [arXiv:2606.21790](https://arxiv.org/abs/2606.21790), [arXiv:2608.02735](https://arxiv.org/abs/2608.02735), [arXiv:2611.05463](https://arxiv.org/abs/2611.05463), [arXiv:2510.24066](https://arxiv.org/abs/2510.24066), [arXiv:2511.15779](https://arxiv.org/abs/2511.15779), and [arXiv:2609.08381](https://arxiv.org/abs/2609.08381), all Track-1 equivariant trainings execute in **FP32** (preventing the `bfloat16` equivariant accuracy degradation reported in `2608.02735` §2.2) with metric $g=\operatorname{diag}(+1,-1,-1,-1)$, `20 GeV` momentum scaling, 3 covariant beam+time spurion tokens ($n_\pm=(1,0,0,\pm 1), t=(1,0,0,0)$), and `auxiliary_scalars=None` (guaranteeing exact raw-4-momentum $O(1,3)$ equivariance). Headline claims are tested via 5-seed Welch/paired $t$-tests (Holm–Bonferroni adjusted across the 6 primary tests), paired stratified bootstrap 95% CIs ($B=2000$), mechanistic final-layer $h_s$ Ridge probes ($m_J, N, \tau_{1,2,3}, \tau_{21}, \tau_{32}, \eta$), counterfactual Lorentz-boost sweeps ($\gamma \in \{1, 1.5, 2, 3, 5\}$), and QCD background mass-sculpting audits (DCorr, $\varepsilon_S=0.50$ JSD, and $[140, 210]$ GeV mass-windowed rejection).

---

## Benchmarks, Features & Technology Stack

- **Benchmarks**: Top Tagging Reference (1.2M / 400k / 400k), Quark–Gluon `QG_exp` (1.6M / 200k / 200k, strictly separated from `QG_full`), JetClass-10M (10-class multi-class validation).
- **Upstream Libraries Reused**: `lgatr`, `lloca`, `heidelberg-hepml/tagging-guide`, `ViniciusMikuni/OmniLearned`, PyTorch (CUDA), `scikit-learn`, `scipy`, `h5py`, `pyarrow`, `FastAPI`, `Matplotlib`, `Plotly`, `uv`, `pytest`, `ruff`.
- **Planned Deliverables**:
  - Atomic resumable training pipeline with live VRAM/CPU/RAM telemetry (`src/collider_ml/`).
  - Real-time local web dashboard monitoring live loss, AUC, $R_{50}$, $R_{30}$, and jet event displays (`src/collider_ml/dashboard/`).
  - Single-command reproducible table, figure, poster, X/Twitter diagram, and LaTeX paper generator (`scripts/regenerate_all.py` $\to$ `reports/paper.pdf`).
  - Interactive GitHub Pages web explorer (`site/`) and Hugging Face model collection (`BurnyCoder`).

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
- [x] Core modular codebase (`src/collider_ml/`), TDD test suite (44/44 passing), real-time dashboard & scripted artifact regenerator
- [x] Review Pass 2: Independent adversarial code, math & upstream fidelity audit ([reports/reviews/review-02-code.md](reports/reviews/review-02-code.md)) — 9 critical, 13 major, and 11 polish items fixed & regression-tested prior to training
- [x] Track 1 Stage-1 causal screening (15 val-only probes) + first full 404k test-evaluated flagship **`T1-M2v2`** (`Acc=94.20%, AUC=0.98674, R50=487.7, R30=1999.1`, uploaded to Hugging Face) + Independent Review Pass 3 ([reports/reviews/review-03-t1-m2v2.md](reports/reviews/review-03-t1-m2v2.md))
- [x] Fast negative controls & classical baseline (`T1-C1b` feature-shuffle `AUC=0.49857`, `T1-C1a` shuffled-label `NLL=0.69279`, `T1-C2` PFN Deep Sets `AUC=0.97173`, uploaded to Hugging Face)
- [ ] Track 1 remaining: Regularized flagship `T1-M2v3`, `T1-M3` (pAUC), generalization (`QG_exp`, `JetClass-10M`), matched baselines (`T1-B1..B5`), causal ablations & 5-seed sweeps
- [ ] Track 2: Pretrained `OmniLearned` (`pretrain_s/m/l`) symmetry TTA, equivariant residual adaptation, dual-paradigm fusion vs. logit-ensemble control, ablations & multi-seed sweeps
- [ ] Final scripted arXiv/NeurIPS paper (`reports/paper.pdf`), live GitHub Pages deployment & complete Hugging Face model collection
