# Master Research & Engineering Plan

This document mirrors our approved implementation plan and tracks phase-level execution across the project.

## Phases & Status
1. **Phase 1 — Literature, SoTA & Standardized Methods Review**: **DONE**
   - Full-text review of 13 primary papers (`2202.03772`, `2407.08682`, `2411.00446`, `2505.03258`, `2508.14898`, `2510.24066`, `2511.15779`, `2512.17011`, `2603.08802`, `2606.21790`, `2608.02735`, `2609.08381`, `2611.05463`) and direct code audit of `lgatr`, `lloca`, `tagging-guide`, and `OmniLearned`.
   - Written to [reports/literature-review.md](literature-review.md), [reports/state-of-the-art-review.md](state-of-the-art-review.md), and [reports/standardized-methods-review.md](standardized-methods-review.md).
2. **Phase 2 — Preregistration, Repo Setup & Design Audit (Review Pass 1)**: **IN PROGRESS**
   - GitHub repo created (`BurnyCoder/collider-physics-machine-learning`), `uv` initialized, `.env`/`.gitignore` configured, `reports/preregistration.md`, `reports/runs.md`, `reports/progress.md`, `README.md`, `AGENTS.md`, and `docs/` drafted and pushed before any results exist.
   - Independent NeurIPS-style adversarial design review written to `reports/reviews/review-01-design.md`.
3. **Phase 3 — Core Codebase, TDD Verification, Real-Time Dashboard & Code Audit (Review Pass 2)**: **PENDING**
   - Benchmark native Windows CUDA (RTX 5070 Blackwell `sm_120`) vs. WSL2 Ubuntu and lock optimal backend.
   - Install/reuse upstream `lgatr`, `lloca`, `tagging-guide` utilities, and `OmniLearned`.
   - Implement `src/collider_ml/`, `scripts/`, `configs/`, `tests/`, `dashboard/`, `site/`, and `paper/main.tex` skeleton via feature branches/PRs/merges.
   - Run full TDD suite (exact $O(1,3)$ equivariance, zero-init identity, irrep-block optimizer norms, zero leakage, mask invariance, checkpoint resumability, smoke end-to-end pipeline).
   - Independent code & math audit (`reports/reviews/review-02-code.md`).
4. **Phase 4 — Track 1 Execution (From-Scratch Lorentz-Equivariant Hillclimbing)**: **PENDING**
   - Order: `T1-M1` (first single-seed main model) $\to$ push/HF/review $\to$ `T1-C1/C2` (<1h controls & simple baseline) $\to$ push/HF/review $\to$ `T1-M2/M3/M4` (Muon, Partial-AUC, QG & JetClass-10M) $\to$ push/HF/review $\to$ `T1-B1..B5` (verbatim `L-GATr-slim`, wider param-matched control, `LLoCa-Transformer`, `ParT`, QG/JC baselines) $\to$ push/HF/review $\to$ `T1-A1..A6` (causal ablations, linear probes, boost counterfactuals, mass-sculpting audit) $\to$ push/HF/review $\to$ `T1-S1` (multi-seed & optimizer sensitivity) $\to$ push/HF/review.
5. **Phase 5 — Track 2 Execution (Pretrained `OmniLearned` Hybrid Hillclimbing)**: **PENDING**
   - Order: `T2-M1` (`OmniLearned-s` + Equivariant Adapter) $\to$ push/HF/review $\to$ `T2-B1` (`OmniLearned-s` + Symmetry TTA) $\to$ push/HF/review $\to$ `T2-M2/M3/M4` (`OmniLearned-m`, Dual-Paradigm Fusion vs. Logit-Ensemble control, `OmniLearned-l` BF16 LoRA+Adapter, `QG_exp`) $\to$ push/HF/review $\to$ `T2-A1/S1` (ablations & 3-seed confirmation) $\to$ push/HF/review.
6. **Phase 6 — Reproducible Scripted Paper, GitHub Pages Interactive UI & Hugging Face Collection**: **PENDING**
   - Single-command `regenerate_all.py` builds all tables, figures, X/Twitter diagram, NeurIPS poster, and `reports/paper.pdf` from raw `results/*.json`.
   - Deploy interactive `site/` to GitHub Pages and verify visually; finalize Hugging Face collection (`BurnyCoder`) with models, cards, and example outputs; run final independent audit.
