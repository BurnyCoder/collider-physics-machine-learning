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
   - Native Windows CUDA (RTX 5070 Blackwell `sm_120`, strict IEEE FP32 + shared-pool bucketed CUDA Graphs, `1.68–2.31 GiB` peak VRAM) verified & locked.
   - Installed/reused upstream `lgatr`, `lloca`, `tagging-guide` utilities, and `OmniLearned`.
   - Implemented `src/collider_ml/`, `scripts/`, `configs/`, `tests/` (`50/50` passing), `dashboard/` (`http://127.0.0.1:8765`), `site/` (deployed to GitHub Pages), and `paper/main.tex` via PRs #1–#23.
   - Independent code & math audit written to `reports/reviews/review-02-code.md` (all 9C/13M/11m fixed).
4. **Phase 4 — Track 1 Execution (From-Scratch Lorentz-Equivariant Hillclimbing)**: **PAUSED CLEANLY (DEFERRED BY USER)**
   - **DONE (`8/34` Tier-1 Core = `23.5%` | `8/46` full matrix = `17.4%` + `15` Stage-1 probes)**: `T1-M2v2`, fast controls (`T1-C1b`, `T1-C1a`, `T1-C2`), Top flagship **`T1-M2v3`** (`94.30% / 0.98730 / 573.6 / 2347.8`, dedup `0.98730 / 575.0 / 2375.4`, `0/1,024` boost flips), matched verbatim baseline **`T1-B1-Muon-Reg`** (`2.03M`, `94.18% / 0.98682`), param-matched capacity control **`T1-B2-Muon-Reg`** (`2.34M`, `94.17% / 0.98672`, single-seed paired `ΔAUC=+0.00058`, test-bootstrap `z=15.7`), out-of-task `QG_exp` flagship **`T1-M4a`** (`84.30% / 0.91453 / 41.9 / 105.2`, `0/1,024` boost flips), **7 models live on Hugging Face**, and Independent Reviews 3–7 (`reports/reviews/review-03..07*.md`, all findings remediated).
   - **PAUSED ATOMICALLY (`T1-B5a`)**: Checkpointed at `step 40,000` (`42,600` reached, `val AUC=0.91018`, `~2.4 h` left on resume via `uv run python scripts/train.py --config configs/t1_b5a_qg_exp.yaml`).
   - **DEFERRED**: Complete `T1-B5a` $\to$ single-factor causal ablations (`T1-A1/A3/A4-Reg`) $\to$ `T1-M3-Reg` (`PartialAUC`) $\to$ cross-family baselines (`T1-B1` Lion, `T1-B3` LLoCa, `T1-B4` ParT) $\to$ 5-seed confirmation (`T1-S1`).
5. **Phase 5 — Track 2 Execution (Pretrained `OmniLearned` Hybrid Hillclimbing)**: **DEFERRED (WEIGHTS & CONFIGS READY)**
   - Order: `T2-M1` (`OmniLearned-s` + `C2` Equivariant Adapter + TTA) $\to$ `T2-B1 / B1-TTA` (`OmniLearned-s` No-TTA & 4-Fold Symmetry TTA) $\to$ `T2-M2/M3/M4` (`OmniLearned-m`, Dual-Paradigm Fusion vs. Val-Calibrated Stacking control, `OmniLearned-l` BF16 LoRA+Adapter, `QG_exp`) $\to$ `T2-S1` (3-seed confirmation), each pushed to GitHub + HF + independently reviewed.
6. **Phase 6 — Reproducible Scripted Paper, GitHub Pages Interactive UI & Hugging Face Collection**: **DEPLOYED (UPDATES AUTOMATICALLY AS FUTURE RUNS COMPLETE)**
   - Single-command `regenerate_all.py` builds all tables (`table_main.tex`, `table_qg.tex`, `table_diagnostics.tex`), figures, X/Twitter diagram, NeurIPS poster, and `reports/paper.pdf` from raw `results/*.json`.
   - Interactive `site/` deployed live to GitHub Pages (`https://burnycoder.github.io/collider-physics-machine-learning/`); 7 trained models live in Hugging Face collection (`BurnyCoder`).
