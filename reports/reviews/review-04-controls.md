# Independent Adversarial Review Pass 4 — Fast Controls (`T1-C1b`, `T1-C1a`, `T1-C2`) & `T1-M2v3` Pre-Flight Audit

- **Date**: 2026-12-19
- **Mode**: Independent NeurIPS-style adversarial review (ignoring all prior reviews in `reports/reviews/`; directly inspecting all 4 result JSONs, `site/data.json`, `site/index.html`, `paper/main.tex`, `reports/paper.pdf`, `scripts/regenerate_all.py`, `src/collider_ml/`, and live-verifying `T1-M2v3` on the RTX 5070).
- **Verdict**: **Pre-flight GO for `T1-M2v3` after applying all 4 Critical fixes (Fixed Immediately in PR #16 before launching `T1-M2v3`)**.

## 1. Verified Clean (Live RTX 5070 Pre-Flight for `T1-M2v3`)
1. **Smooth Lund Floors (`lund_bias.py`, `smooth_floors=True`)**: Exact collinear duplicate towers gave `max |Δlogit| = 3.66e-15` (FP64) and `2.44e-06` (FP32) under a $\gamma=3.0$ pure boost (eliminating the `T1-M2v2` FP32 collinear cliff completely).
2. **`SlimDropout(0.05)` Inside `BucketedCUDAGraphTrainRunner`**: Verified fresh independent Philox dropout masks on every replay (`zero_frac ≈ 0.050`, consecutive overlap `0.0021–0.0031 ≈ 0.05^2`), exact $O(1,3)$ 4-component dropping, exact `eval_runner` determinism (`0.0` diff), and safe 8 GB VRAM (`2.47 GB` train alloc, `4.85 GB` max with all 6 eval buckets).
3. **`SplitBlockMuon(lr=5e-4, wd=0.15)` Parameter Routing**: All 118 hidden 2D matrices (`99.3%` trainable params) route cleanly with exact 1/2/3-way chunking; 107 norms/biases/gates stay `wd=0.0`; cumulative decay exponent `3.79` over 100k cosine steps sits cleanly between `T1-M2v2` (`0.34`) and upstream `Lion` (`6.06`).
4. **`T1-M2v2` & `T1-C1b` JSON Fidelity**: Verified zero evaluation leakage on `T1-C1b` (`AUC=0.49857 [0.49673, 0.50015]`) and clean publication bar/jet figures.

## 2. Critical Findings (All Fixed in PR #16)
- **[C1] Broken `qcd_dcorr_std` Key in `scripts/regenerate_all.py:218`**: `diagnostics.py` writes `qcd_dcorr_se`, causing `\BestTOneDCorrStd` in `paper/main.tex` to render `0.6692 ± ---`. *Fixed*: read `qcd_dcorr_se` (with fallback).
- **[C2] `site/` Exported Shuffled-Label Control Samples & PFN Linear Probes Under `h_s`**: Alphabetical ordering caused `site/data.json` to display `t1_c1a` coin-flip samples and `site/index.html` to plot `t1_c2` (PFN) probes unlabeled. *Fixed*: select best `category == "main"` run for both `samples` and linear probes, display selected model names, and exclude random controls (`r30 < 10`) from the `R30` bar chart.
- **[C3] 8 Hand-Typed Rounding Discrepancies in `reports/experiments/t1_c2_top_pfn_s42/experiment.md`**: Fixed all 8 bounds/values verbatim from `results/t1_c2_top_pfn_s42.json`.
- **[C4] Resume Wall-Clock Truncation in `trainer.py:673`**: `train_model()` returned `time.time() - start_time` instead of `prior_elapsed_sec + (time.time() - start_time)`. *Fixed*.

## 3. Major & Minor Findings (Addressed in PR #16)
- **[M1] `T1-C1a` Post-Hoc Revision & `T=0.0326` Caveat**: Explicitly tagged `[POST-HOC REVISION]` in `paper/main.tex`, disclosing `max(val_auc)` sign selection and `T=0.0326` (`ECE_raw=0.0422` vs `ECE_cal=0.0048`).
- **[M2] Bootstrap `$B$` Caption & `± 0.0` Precision Collapse**: Updated `table_main.tex` caption (`$B=2000$; $B=500$ for negative controls`) and used 2 decimal digits in `_fmt_pm` when `val < 10`.
- **[M3] Published Top PFN Citation & `DCorr` Sigmoid Caveat**: Added `Qu & Gouskos (arXiv:1902.08570)` / `Kasieczka et al. (arXiv:1902.09914)` for Top PFN benchmark numbers alongside `Komiske et al. (arXiv:1810.05165)` (architecture), distinguished `11.6 min train / 16.2 min total`, and anchored `T1-C2` vs. `T1-M2v2` physics contrast on mass-windowed `[140, 210]` GeV rejection + `tau32` probes while noting sigmoid-saturation confounding in `DCorr`.
- **[M4] `T1-M2v3` Composite Refinement & Baseline Parity Plan**: Tagged `T1-M2v3` `[POST-HOC COMPOSITE REGULARIZATION REFINEMENT]`, committed to inspecting the step-5k val checkpoint early (~18 min in), and planned matching `wd=0.15, dropout=0.05, 100k` regularized baselines (`T1-B1/B2-Muon-Reg`).
- **[M5] `CSRJetDataset.get_p4_slice` Respecting `feature_perm`**: Updated `get_p4_slice` in `src/collider_ml/data/datasets.py`.
- **[Minor]**: Added permanent CUDA Graph `dropout_prob > 0` regression test in `tests/test_cuda_graphs.py` (`45/45` tests), updated `architecture_diagram.png` & `README.md` Mermaid/quickstart, fixed `reports/progress.md` stale lines, and corrected `wd=0.15` peak decay arithmetic (`7.5e-5 = 1.25× Lion`).
