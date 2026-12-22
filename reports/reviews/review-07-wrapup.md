# Independent NeurIPS-Style Wrap-Up Audit (Review Pass 7)

- **Date**: 2026-12-22
- **Auditor Scope**: Completely independent pre-pause wrap-up verification (zero consultation of `reports/reviews/`) against raw `results/*.json`, `results/_paired_comparisons.json`, frozen `T1-M4a` `best.pt`, `logs/`, `paper/`, `README.md`, `site/`, `reports/`, `docs/`, `scripts/`, and `src/`.
- **Summary Verdict**: **2 CRITICAL**, **6 MAJOR**, **3 MINOR**, and **7 VERIFIED** soundness checks — all remediated in wrap-up PR #23 prior to deploying GitHub Pages and pausing remaining training runs.

---

## CRITICAL Findings & Remediation Status

1. **C1 — `paper/main.tex` Abstract Miscounted `QG_exp` Run as a Top Tagging Run**:
   - `\NumCompletedRuns{}` expanded to `8` inside `"Across 8 completed 404k-jet Top Tagging test runs"`, whereas 7 runs are Top 404k and 1 is `QG_exp` 200k (`T1-M4a`).
   - **Remediation (PR #23)**: Emitted `\NumCompletedTopRuns{7}` and `\NumCompletedQGRuns{1}` in `scripts/regenerate_all.py`, updated `paper/main.tex` Abstract with exact split counts and `T1-M4a` summary, and recompiled `reports/paper.pdf`.
2. **C2 — Inflated Completion Percentage (`"~62% of full two-track 46-run matrix"`)**:
   - `reports/progress.md` and `README.md` blended infrastructure completion into the 46-run matrix percentage, whereas executed runs are **`8 / 34` Tier-1 Core (`23.5%`) / `8 / 46` full matrix (`17.4%`)** (+ `15` Stage-1 probes, + `T1-B5a` paused atomically at `step 40k` checkpoint / `42.6k` reached).
   - **Remediation (PR #23)**: Replaced everywhere with explicit, honest decomposition (`Infrastructure/TDD/Reviews: 100%; Completed Runs: 8/34 Tier-1 Core (23.5%) | 8/46 full matrix (17.4%) + 15 Stage-1 probes`).

---

## MAJOR Findings & Remediation Status

1. **M1 — `T1-M4a` (`QG_exp`) CI Overlap & Complete From-Scratch Reference Table**:
   - On `T1-M4a` vs. `ParT_exp`, `Acc` (`84.30% [84.15%, 84.46%]` vs. `84.0%`, $z=3.78$) and `AUC` (`0.91453 [0.91331, 0.91574]` vs. `0.9121`, $z=3.86$) exceed `ParT_exp` outside the 95% test bootstrap CI, whereas `R50` (`41.9 [40.2, 43.8]` vs. `41.3 ± 0.3`) and `R30` (`105.2 [98.2, 112.2]` vs. `101.2 ± 1.1`) overlap inside the 95% CI. Stronger published from-scratch references `PET v2-s` (`0.842 / 0.9137 / 41.7 / 104.4`, `arXiv:2510.24066`) and `IAFormer` (`0.844 / 0.9172 / 42.0 / 101.0`, `arXiv:2505.03258`) were also added to `PUBLISHED_REFS` so `table_qg.tex`, `README.md`, and `site/data.json` are unbiased and complete.
2. **M2 — `table_qg.tex` Error-Bar Provenance Disclosure**: Added explicit single-seed stratified test bootstrap std ($B=2000$) vs. published multi-seed training std caption to `table_qg.tex`.
3. **M3 — `decision_flips` & `n_jets` Persistence in `run_lorentz_boost_sweep()`**: Independent FP32 inference verified **`0 / 1,024` actual flips** on frozen `T1-M4a` `best.pt` at every $\gamma \in \{1, 1.5, 2, 3, 5\}$; added `"decision_flips"` and `"n_jets"` fields directly to `run_lorentz_boost_sweep()` in `src/collider_ml/pipeline.py` for future runs.
4. **M4 — Accurate Wrap-Up State (`T1-B5a` Paused Resumable, `reports/plan.md`, `docs/datasets.md`)**: Updated `README.md`, `reports/progress.md`, `reports/runs.md`, `reports/plan.md`, `reports/experiments/`, and `docs/datasets.md` to record `T1-B5a` paused atomically (`latest.pt` at `step 40,000`, `42,600` reached, `best.pt` at `step 35,000` `val AUC=0.91018`, `~2.4 h` remaining on resume), 7 HF models live, exact Zenodo `2603256` Top splits (`1,211,000 / 403,000 / 404,000`), and the `4,727` (`1.1700%`) train–test duplicate audit.
5. **M5 — Unqualified Single-Seed `σ` Labels in `reports/`**: Qualified all remaining `$13.4\sigma$` / `$15.7\sigma$` / `$6.4\sigma$` / `$2.01\sigma$` strings in `reports/` as `test-bootstrap z (single seed 42; 5-seed T1-S1 pending)`.
6. **M6 — GitHub Pages Pre-Deployment Fixes in `site/index.html` & `scripts/regenerate_all.py`**: Fixed HTML-entity slicing (CSS ellipsis + `210px` label column), added `short_name` to all `PUBLISHED_REFS`, added dynamic dataset subtitle + 4-color legend to Section 2, propagated `trackFilter` to Sections 3–4, and committed `.github/workflows/pages.yml` + `site/index.html` to `main`.

---

## MINOR Findings & Remediation Status

- **m1**: Fixed overfull `\hbox`es at lines 103 & 137 of `paper/main.tex` and added `T1-M4a` `QG_exp` diagnostic bullet in Section 5.
- **m2**: Removed dead `fmtInt`, added `if (!r.ok) throw`, displayed raw `r2` values in probes, and switched sample jet SVGs to isotropic dataset-aware scaling (`0.5` for `qg_exp`, `0.9` for `top`) with class legend.
- **m3**: Renamed `"Planned Deliverables"` $\to$ `"Implemented Deliverables"` in `README.md`, reconciled `reports/runs.md` counts/disk space (`167.7 GiB`), and clarified poster count `Completed runs: 8 (7 Top + 1 QG_exp)`.

---

## VERIFIED Soundness Checks

1. 100% exact verbatim agreement of all `T1-M4a` numbers across `results/t1_m4a_qg_exp_muon_reg_s42.json`, `site/data.json`, `paper/generated/*`, `README.md`, and `logs/`.
2. Independent FP32 checkpoint verification confirmed **`0 / 1,024` decision flips** on `T1-M4a` across $\gamma \in \{1.0, 1.5, 2.0, 3.0, 5.0\}$.
3. All Top Tagging paired bootstrap CIs, $z$-scores, ratios, and deltas match `results/_paired_comparisons.json` verbatim.
4. All 9 `results/*.json` files and `site/data.json` pass strict RFC-8259 JSON (`allow_nan=False`).
5. Published `QG_exp` benchmarks (`ParT_exp`, `PET v2-s`, `IAFormer`, `OmniLearned-m`) verified verbatim against primary papers.
6. Zero AI attribution leaks (AI disclosure appears exclusively at bottom of `paper/main.tex`).
7. Valid `.github/workflows/pages.yml` workflow verified for GitHub Pages deployment.
