# Independent Adversarial Review Pass 3 — `T1-M2v2` (`t1_m2_c2_top_muon_s42`) & Code/Report Audit

- **Date**: 2026-12-19
- **Mode**: Independent NeurIPS-style adversarial review (ignoring all prior audits; directly verified against `results/t1_m2_c2_top_muon_s42.json`, frozen `best.pt`, `predictions.npz`, compiled `reports/paper.pdf`, PNGs, `site/data.json`, configs, logs, and Python modules).
- **Verdict**: **Major Revisions Required (Fixed Immediately in PR #14 before Fast Controls & `T1-M2v3`)**.

## Summary of Verified Clean Items
1. **Zero Test Leakage**: `best.pt` (step 75k) selected strictly on `val`; temperature scaling ($T=1.1793$) fitted strictly on `val`; frozen `best.pt` scored once on `test`; Ridge probes fitted strictly on `val` and scored on `test`.
2. **Zero Duplicate Memorization**: `find_train_test_duplicate_mask` excludes all `4,727` (`1.1700%`) Zenodo duplicates (`dedup AUC=0.98673` vs. `0.98674`, `R50=485.5` vs. `487.7`).
3. **Raw-to-Generated Numerical Parity**: Every shared metric in `results/t1_m2_c2_top_muon_s42.json` matches `site/data.json`, LaTeX tables, `summary.md`, and `README.md`.
4. **Exact Mathematical $O(1,3)$ Equivariance**: Verified on frozen `best.pt` in FP64 under $\gamma=3.0$ boost (`max abs logit diff = 9.95e-8`, `mean = 1.15e-9`).
5. **`SplitBlockMuon` Routing, Batched FP32 NS & CUDA Graph `SlimDropout` Philox RNG**: Verified clean on RTX 5070.

## Critical Findings & Remediation Plan
- **[C1] FP32 Collinear Mass Cliff (`eps^2 = 1e-10`) in `lund_bias.py` & Omission of $\gamma=3.0$ in `experiment.md`**:
  - FP32 rounding on collinear Delphes towers flips $m_i^2 = \pm O(10^{-3})\text{ GeV}^2$ across `0`, causing a `+19.16` jump in $\ln m_{ij}^2$ (`-23.03 → -3.87`) and a `5.51`-logit bias jump under FP32-rounded boosts (`rel_logit_err_mean = 0.023–0.034`, `max = 21.60` via zero-crossing softmax gauge; 2/1024 jets flipped at $\gamma=3.0$, `acc=0.95703`).
  - *Fix*: Report all 5 $\gamma$ values + `rel_logit_err` + FP64 exactness honestly in `experiment.md`; add gauge-invariant `abs_log_odds_err` & `abs_prob_err` to `run_lorentz_boost_sweep`; add opt-in smooth detector-scale floors (`smooth_floors=True`: `ln(m2 + 1e-2)`, `ln(delta + 1e-3)`, `ln(kt + 1e-3)`) in `lund_bias.py` for `T1-M2v3` onward while keeping `smooth_floors=False` backward-compatible for `T1-M2v2`.
- **[C2] Tie-Handling Bug in `stratified_bootstrap_binary` (`metrics.py:298-317`)**:
  - Sorting positive-first `y_boot` without collapsing tied scores returns `AUC = 1.0` on constant/collapsed predictors (breaking `T1-C1a`).
  - *Fix*: Rank raw FP64 log-odds, collapse tied thresholds identically to `sklearn.metrics.roc_curve`, use linear-interpolated `searchsorted(..., side="left")`, and add a constant-logit TDD regression test in `tests/test_metrics.py`.
- **[C3] PDF Table Clipping, Margin Overflow & Stub Sections in `paper/main.tex` / `reports/paper.pdf`**:
  - Tables 1 & 4 clipped off the right edge; §§5–7 were 1-sentence stubs; zero `\includegraphics` figures embedded despite Appendix A claiming auto-insertion; `metrics_macros.tex` lacked metric macros.
  - *Fix*: Wrap generated tables in `\resizebox{\linewidth}{!}{...}`, export scripted `T1-M2v2` LaTeX macros, embed figures, write grounded narrative in §§5–7, fix `\texttt` overflow and `references.bib` entries/bracing, and recompile `reports/paper.pdf`.
- **[C4] Missing `hardware`, `elapsed_sec`, `best_step` Metadata on `eval_only=True`**:
  - *Fix*: Persist `hardware`, `elapsed_sec`, and `global_step` inside checkpoints (`trainer.py`), read them back in `evaluate_and_diagnose_phase` when `train_summary is None`, and script-backfill `results/t1_m2_c2_top_muon_s42.json` from `best.pt` + JSONL logs.

## Major & Minor Findings & Remediation Plan
- **[M1] Stale Docs & Visual/Graph Fixes**: Synchronize `README.md` (42+ tests, current `T1-M2v2` status), `runs.md` (actual statuses & measured rates), `plan.md`; separate 1-seed bootstrap std from published multi-seed std in captions/legends of `table_main.tex` and `leaderboard_comparison.png`; prevent y-axis label truncation and `x_twitter_summary.png` card overflow; update poster badges for Stage-1 falsifications ($H_{1b}, H_3$).
- **[M2] Precision & Honesty in `t1_m2_c2_top_muon_s42/experiment.md`**: Separate step-70k (`val_loss=0.14930`, 64k val) from step-75k (`AUC=0.98593, R50=450.1`, 64k val) and full-403k val (`0.14964 / 0.98626 / 473.0`); fix "monotonic" phrasing; report all linear probes honestly (incl. `multiplicity=0.8056`, `tau21=0.3874`, and the 384d vs. 96d basis width confounder in `t1_stage1_screening`); hedge published comparisons honestly within uncertainty.
- **[M3] Stage-1 Screening Schedule Transparency**: Document exact probe settings (`cosine_horizon=200000`, `max_val_items=32768`, `warmup_steps=1000` vs. `T1-M1`'s `5000`) and qualify $H_{1b}$/$H_3$ as early-horizon (2.5k–5k) val-screening falsifications.
- **[M4] Resume RNG Isolation & JSONL Deduplication**: Isolate `_precapture_all` in `torch.random.fork_rng(devices=[device])` so CUDA Graph capture never clobbers restored dropout RNG; truncate JSONL lines with `step > global_step` on resume.
- **[M5] Moonlight Scaling Citation (`optimizers.py`)**: Cite Keller Jordan (2024) for `sqrt(max(1, m/n))` rather than Moonlight Eq. 2 (`0.2 * sqrt(max(m, n))`).
- **[M6] Align Fast-Control Configs**: Point `configs/t1_c1b_top.yaml` to `t1_m2_c2_top_muon_s42/best.pt` (`C2` architecture) and `configs/t1_c1a_top.yaml` to `C2 + SplitBlockMuon` (`5000` steps) so negative controls validate our actual active flagship pipeline; align `t1_c2_top.yaml` & `runs.md`.
- **[m1–m4] Minor Polish**: Use FP64 log-odds in `compute_binary_metrics` (`roc_auc_score` / `background_rejection_at_tpr`), update `datasets.py` duplicate docstring (`1.1700%`), export `test_metrics_dedup` & `nll_temp_scaled` & CIs to `site/data.json`, and brace-protect acronyms + add `jordan2024muon` / `liu2025moonlight` in `paper/references.bib`.
