# Independent Adversarial Scientific, Statistical, Code & Pre-Flight Audit (Review Pass 6)

- **Date**: 2026-12-22
- **Auditor Scope**: Completely independent, zero-prior-review audit directly against raw `results/*.json`, `D:\AI\...\predictions.npz`, `D:\AI\...\best.pt`, `D:\AI\shared\datasets\collider\qg_exp\csr\*.csr.h5`, `src/collider_ml/`, `configs/`, `scripts/regenerate_all.py`, `paper/`, `README.md`, `reports/`, `docs/`, and `site/`.
- **Summary Verdict**: **5 CRITICAL** (all pre-flight code/config bugs caught before launching `QG_exp`, `T1-M3`, `T1-A4-Reg`, and Track 2), **5 MAJOR**, **4 MINOR**, and **5 VERIFIED** core soundness checks.

---

## CRITICAL Findings & Remediation Status

### C1. `QG_exp` Hardcoded Top Mass Window `[140, 210]` GeV Produced Bare `NaN` JSON (`site/index.html` + FastAPI HTTP 500 Crash)
- **Empirical Proof (`qg_exp/csr/test.csr.h5`, 200k jets)**: `QG_exp` test jet-mass percentiles `[0, 5, 25, 50, 75, 95, 99, 99.9, 100]` are `[0.00, 14.91, 23.70, 34.18, 50.34, 83.10, 103.46, 119.00, 143.20]` GeV; only `3 / 200,000` jets fall inside `[140, 210]` GeV (`0` Quark, `3` Gluon). `compute_mass_sculpting_audit` emitted `float("nan")`, written as bare `NaN` by `atomic_write_json`.
- **Remediation (PR #21)**: Enforced recursive non-finite float sanitization (`NaN`/`±Inf` $\to$ `None`) with `allow_nan=False` in `utils.py` (`atomic_write_json` & `append_jsonl`); made `pipeline.py` & `diagnostics.py` dataset-aware (`qg_exp` uses `jsd_range=(0.0, 140.0)`, `mass_window=(25.0, 55.0)` GeV core IQR band, and anti-$k_T$ radius `r0=0.4`, returning `None` rather than `NaN` on sparse windows).

### C2. `scripts/regenerate_all.py` Mixed `QG_exp` Runs Into Top Tagging LaTeX Tables
- **Issue**: `t1_main` omitted `r["dataset"] == "top"` and `table_diagnostics.tex` omitted a `Dataset` column while hardcoding `[140, 210]` GeV caption.
- **Remediation (PR #21)**: Filtered `table_main.tex` strictly to `dataset == "top"`, added dedicated `paper/generated/table_qg.tex` pairing local `QG_exp` runs with published `QG_exp` references (`OmniLearned-m QG_exp`, `ParT_exp QG_exp`), and added a `Dataset` column + generic mass-window caption to `table_diagnostics.tex`.

### C3. `T1-M3` (`configs/t1_m3_reg_top_pauc.yaml`) Silently Disabled CUDA Graphs (`~30–35 h` Eager Regression) + Length-Sorted Val-Loss Contamination
- **Issue**: Dynamic boolean indexing in `SmoothPartialAUCLoss.forward` (`scores[y == 1]`) forced `model_supports_cuda_graphs` to `False` (`242.6 ms/micro-batch` eager vs. `~50 ms` graphed); `trainer.py:612` passed training `loss_fn` (`pauc_weight=0.1`) into length-sorted validation; `B=32` yielded only `k_hard=2` hard negatives; `* self.tau` scaled effective $\lambda$ by `0.5` relative to `preregistration.md`.
- **Remediation (PR #21)**: Rewrote `SmoothPartialAUCLoss.forward` with static-shape `torch.where` + `torch.topk` (CUDA-Graph-safe, ~5× faster, exact parity on balanced batches), decoupled `eval_graph_runner` + pure-CE `val_loss_fn` in `trainer.py`, updated `t1_m3_reg_top_pauc.yaml` to `batch_size: 64, grad_accum_steps: 2` (`k_hard=4`), and documented the `* tau` margin-unit scaling explicitly.

### C4. `T1-A4-Reg` (`lhc_part`) Silently Ignored `pair_smooth_floors: true`
- **Issue**: `PairwiseAttentionBiasEncoder.forward` called `compute_lhc_detector_pair_features` without passing `smooth_floors=self.smooth_floors`, leaving the hard `1e-10` clamp active.
- **Remediation (PR #21)**: Added `smooth_floors: bool = False` to `compute_lhc_detector_pair_features` and forwarded `smooth_floors=self.smooth_floors` in `lund_bias.py`.

### C5. `OmniLearnedHybrid.equiv_branch` Hardcoded Stage-1-Falsified Modules & `T2-B1` Config Contradicted Its Display Name
- **Issue**: `omnilearned_wrapper.py` hardcoded `use_per_grade_norm=True`, `use_class_attn=True`, and `pair_smooth_floors=False`; `configs/t2_b1_top_omni_s.yaml` said `+ 4-Fold TTA` while setting `use_tta: false`, confounding TTA ($H_{6a}$) vs. Equivariant Adapter (`T2-M1`).
- **Remediation (PR #21)**: Upgraded `OmniLearnedHybrid.equiv_branch` defaults to Stage-1-validated `C2` (`use_per_grade_norm=False, use_class_attn=False, pair_smooth_floors=True`, configurable via kwargs), aligned `t2_b1_top_omni_s.yaml` (`No TTA`), and added `configs/t2_b1_top_omni_s_tta.yaml` for matched zero-retrain 4-fold TTA evaluation.

---

## MAJOR Findings & Remediation Status

- **M1 (Single-Seed Bootstrap `z` Qualification)**: Explicitly labeled all paired test-bootstrap `z` scores (`15.7σ`, `13.4σ`, `6.4σ`, `2.01σ`) as *single-seed (`seed=42`) finite-test-sample bootstrap `z`; 5-seed `T1-S1` confirmation pending* across `README.md`, `paper/main.tex`, `reports/progress.md`, and experiment reports.
- **M2 (Four Matched-Baseline Confounders Disclosed)**: Explicitly disclosed (1) `+43.2%` wall-clock/FLOPs asymmetry (`6.57 h` vs `4.59 h` at matched 100k steps/params), (2) scalar-only widening (`s=96->104`) vs. vector capacity (`v=32`), (3) zero-shot `Reg-Muon` hyperparameter transfer from `C2` to `B1`/`B2`, and (4) `4,096` zero-gradient `v_pre` rows inside fused final-block `linear_up.weight_v` (`2,306,804` effective active trainable params in `T1-M2v3` vs. `2,322,626` in `T1-B2`).
- **M3 (Extreme-Boost FP32 Drift Overclaim)**: Corrected `t1_b2/experiment.md`, `t1_b2/learnings.md`, and `reports/experiments/learnings.md` — smooth Lund floors eliminate the Lund bias's own FP32 collinear cliff and restore stability *to parity* with unmodified `T1-B1` (`1.41e-4` vs `1.50e-4` mean prob drift at $\gamma=5$), while `T1-B2`'s higher FP32 drift (`0.1008`, `FP64 = 2.86e-9`) reflects single-seed trained weight spectral norms (1 jet shifting `R50: 252 -> 168`).
- **M4 (Single-Source Paired Bootstrap & Boost Macros + 7 Rounding Fixes)**: Persisted `results/_paired_comparisons.json` and exported scripted paired/boost macros in `scripts/regenerate_all.py`; fixed all 7 verified rounding/count discrepancies (`8.7×`/`8.75×`, `0.01185`/`0.0118`, `17–129×`, `15` probes, `+14.61%`, `+2.5/+56.7`, `+0.0255`/`-0.00111`).
- **M5 (`QG_exp` Top-$p_T$ Truncation)**: Added `_top_pt_slice` to `CSRJetDataset.__getitem__` and `get_p4_slice` so the `~0.004%` of `QG_exp` jets with `N > 128` strictly retain the 128 highest-$p_T$ constituents instead of arbitrary unsorted prefixes.

---

## MINOR Findings & Remediation Status

- **m1**: Updated stale status lines in `paper/main.tex`, `README.md`, `reports/plan.md`, `reports/runs.md`, `docs/architecture.md`, and `docs/reproducibility.md`; added compact Live Telemetry & Completed-vs-Planned block to `README.md`.
- **m2**: Fixed citation placement for `bahl2026topspin`, `tau21=0.494` attribution in `learnings.md`, `+14.5%` vs `+14.6%` poster label, `det_part` 7-feature count in `t1_c2/learnings.md`, and enriched `paper/main.tex` Abstract with current empirical highlights & falsifications.
- **m3**: Resolved LaTeX `\textbf{\textsc{...}}` font warnings and overfull `\hbox`es in `paper/main.tex`, and added `journal` fields (`arXiv preprint arXiv:...`) to `paper/references.bib` to eliminate BibTeX warnings.
- **m4**: Vectorized `stratified_bootstrap_binary` via pre-sorted rank-bucket `np.bincount` (~20× speedup, bit-exact `< 1e-10` parity) and color-coded Track-1 main vs. baseline/control bars in `leaderboard_comparison.png`.

---

## VERIFIED Soundness Checks

1. Zero data leakage & zero reward hacking across all 7 completed runs (`T1-C1b AUC = 0.49857`, `T1-C1a NLL = 0.69279`, Top dedup `-4,727` dups, and `0 / 200,000` exact train–test duplicates on `QG_exp`).
2. 100% exact single-source match across `results/*.json`, `site/data.json`, `paper/generated/*`, `reports/summary.md`, and `README.md` auto-table.
3. Independent bit-for-bit reproduction (`< 1e-10`) of all 3 paired stratified bootstraps (`B=2000, seed=42`).
4. AI Disclosure Statement strictly isolated to `paper/main.tex` (zero leaks in `README.md`, `site/`, or `reports/`).
5. GPU pre-flight dry-runs passed for `QG_exp` (`T1-M4a`/`T1-B5a`), `T1-A1/A3/A4-Reg`, and `T2-M1`/`T2-B1` (`100.00%` body weight load, finite BF16 forward/backward & 4-fold TTA).
