# Experiment Report: `T1-C1b` (`t1_c1b_top_featshuffle_s42`)

- **Display Name**: `T1-C1b: Eval Feature-Shuffle Control (T1-M2v2)`
- **Pre-Hoc / Post-Hoc Tag**: `[PREREGISTERED NEGATIVE CONTROL]` (aligned in PR #14 to evaluate the active flagship checkpoint `t1_m2_c2_top_muon_s42/best.pt`).
- **Config**: [configs/t1_c1b_top.yaml](../../../configs/t1_c1b_top.yaml)
- **Single-Source Raw Results**: [results/t1_c1b_top_featshuffle_s42.json](../../../results/t1_c1b_top_featshuffle_s42.json)

## 1. Purpose & Falsification Criterion
Verifies **zero evaluation-stage data leakage, zero label-order memorization, and zero hidden shortcut signals** in `evaluate_and_diagnose_phase` and `CSRJetDataset`. Frozen `T1-M2v2` (`best.pt`, `step 75,000`, `val_temperature = 1.1793` fitted strictly on uncorrupted `val`) is evaluated on the full `404,000` official Top Tagging test set after randomly permuting constituent arrays across test jets (`shuffle_test_features: true`, `control_seed: 1337`).
- **Pass criterion (preregistered)**: Test ROC AUC within `0.50 ± 0.01`, `R50 ≈ 2.0`, `R30 ≈ 3.33`. Any significant deviation above `0.51` would falsify evaluation integrity.

## 2. Results (Full 404,000 Official Test Split)
| Metric | Measured Value | Stratified Bootstrap 95% CI (`B=500`) | Theoretical Chance | Status |
|---|---:|---|---:|:---:|
| **Accuracy** | `0.49889` | `[0.49735, 0.50035]` | `0.50000` | **PASS** |
| **ROC AUC** | `0.49857` | `[0.49673, 0.50015]` | `0.50000` | **PASS** |
| **$R_{50}$** | `1.992` | `[1.979, 2.003]` | `2.000` | **PASS** |
| **$R_{30}$** | `3.324` | `[3.290, 3.356]` | `3.333` | **PASS** |
| **Deduplicated Test AUC (`399,273` jets)** | `0.49857` | — | `0.50000` | **PASS** |
| **QCD Mass-Sculpting `DCorr` / `JSD`** | `0.0000` / `0.00002` | — | `0.0000` | **PASS** |

## 3. Conclusion
Every single 95% stratified bootstrap confidence interval spans exact theoretical chance (`Acc = 0.50`, `AUC = 0.50`, `R50 = 2.0`, `R30 = 3.33`), and background mass-sculpting collapses cleanly to zero (`DCorr = 0.0`, `JSD = 1.55e-5`). The evaluation pipeline has **zero leakage**.
