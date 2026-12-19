# Master Research & Engineering Plan

This document mirrors our approved implementation plan and tracks phase-level execution across the project.

## Phases & Status
1. **Phase 1 — Literature, SoTA & Standardized Methods Review**: **DONE**
   - Full-text review of 13 primary papers (`2202.03772`, `2407.08682`, `2411.00446`, `2505.03258`, `2508.14898`, `2510.24066`, `2511.15779`, `2512.17011`, `2603.08802`, `2606.21790`, `2608.02735`, `2609.08381`, `2611.05463`) and direct code audit of `lgatr`, `lloca`, `tagging-guide`, and `OmniLearned`.
   - Written to [reports/literature-review.md](literature-review.md), [reports/state-of-the-art-review.md](state-of-the-art-review.md), and [reports/standardized-methods-review.md](standardized-methods-review.md).
2. **Phase 2 — Preregistration, Repo Setup & Design Audit (Review Pass 1)**: **DONE**
   - GitHub repo created (`BurnyCoder/collider-physics-machine-learning`), `uv` initialized, `.env`/`.gitignore` configured, `reports/preregistration.md`, `reports/runs.md`, `reports/progress.md`, `README.md`, `AGENTS.md`, and `docs/` pushed before any results existed.
   - Independent NeurIPS-style adversarial design review written to `reports/reviews/review-01-design.md` (all 9C/8M/10m fixed).
3. **Phase 3 — Core Codebase, TDD Verification, Real-Time Dashboard & Code Audit (Review Pass 2)**: **DONE**
   - Native Windows CUDA (RTX 5070 Blackwell `sm_120`, strict IEEE FP32 + shared-pool bucketed CUDA Graphs, `2.25 GiB` peak VRAM) verified & locked.
   - Installed/reused upstream `lgatr`, `lloca`, `tagging-guide` utilities, and `OmniLearned`.
   - Implemented `src/collider_ml/`, `scripts/`, `configs/`, `tests/` (`44/44` passing), `dashboard/` (`http://127.0.0.1:8765`), `site/`, and `paper/main.tex` via PRs #1–#14.
   - Independent code & math audit written to `reports/reviews/review-02-code.md` (all 9C/13M/11m fixed).
4. **Phase 4 — Track 1 Execution (From-Scratch Lorentz-Equivariant Hillclimbing)**: **IN PROGRESS**
   - **DONE**: Stage-1 val-only causal screening (15 probes), first full 404k test-evaluated flagship **`T1-M2v2`** (`Acc=94.20%, AUC=0.98674, R50=487.7, R30=1999.1`, dedup `0.98673`, HF collection live), and Independent Review Pass 3 (`reports/reviews/review-03-t1-m2v2.md`, all 4C/6M/4m fixed in PR #14).
   - **NEXT**: `T1-C1b/C1a/C2` (<45 min fast controls & PFN baseline) $\to$ push/HF/Review 4 $\to$ `T1-M2v3` (Moonlight decay + dropout + smooth Lund floors + 100k cosine) / `T1-M3` (pAUC) / `T1-M4a/b` (`QG_exp`, `JetClass-10M`) $\to$ push/HF/Review 5 $\to$ `T1-B1..B5` (verbatim `L-GATr-slim`, param-matched wider control, `LLoCa`, `ParT`, QG/JC baselines) $\to$ push/HF/Review 6 $\to$ `T1-A1..A6` (causal ablations) $\to$ push/HF/Review 7 $\to$ `T1-S1` (5-seed confirmation) $\to$ push/HF/Review 8.
5. **Phase 5 — Track 2 Execution (Pretrained `OmniLearned` Hybrid Hillclimbing)**: **PENDING**
   - Order: `T2-M1` (`OmniLearned-s` + Equivariant Adapter) $\to$ push/HF/review $\to$ `T2-B1` (`OmniLearned-s` + Symmetry TTA) $\to$ push/HF/review $\to$ `T2-M2/M3/M4` (`OmniLearned-m`, Dual-Paradigm Fusion vs. Logit-Ensemble control, `OmniLearned-l` BF16 LoRA+Adapter, `QG_exp`) $\to$ push/HF/review $\to$ `T2-A1/S1` (ablations & 3-seed confirmation) $\to$ push/HF/review.
6. **Phase 6 — Reproducible Scripted Paper, GitHub Pages Interactive UI & Hugging Face Collection**: **PENDING**
   - Single-command `regenerate_all.py` builds all tables, figures, X/Twitter diagram, NeurIPS poster, and `reports/paper.pdf` from raw `results/*.json`.
   - Deploy interactive `site/` to GitHub Pages and verify visually; finalize Hugging Face collection (`BurnyCoder`) with models, cards, and example outputs; run final independent audit.
