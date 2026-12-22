# Experiment Report: `T1-B2-Muon-Reg` (`t1_b2_c2_matched_muon_reg_s42`)

- **Display Name**: `T1-B2-Muon-Reg: Param-Matched Wider L-GATr-slim 2.34M (Reg-Muon)`
- **Pre-Hoc / Post-Hoc Tag**: `[PARAMETER- & RECIPE-MATCHED CAPACITY CONTROL]` — unmodified upstream `lgatr.nets.slim.LGATrSlim` widened to `hidden_v_channels=32, hidden_s_channels=104` (**`2,339,042` total parameters = `+0.51%` *more* than `T1-M2v3`'s `2,327,284`**) and trained under the **exact same** `Reg-Muon` recipe (`lr=5e-4, wd=0.15, dropout_prob=0.05, 100k` cosine, `aux=none`, seed `42`) as `T1-M2v3` to definitively rule out parameter-count confounding for $H_{1a} + H_2$.
- **Config**: [configs/t1_b2_c2_matched_muon_reg.yaml](../../../configs/t1_b2_c2_matched_muon_reg.yaml)
- **Single-Source Raw Results**: [results/t1_b2_c2_matched_muon_reg_s42.json](../../../results/t1_b2_c2_matched_muon_reg_s42.json)
- **Hugging Face Repo**: https://huggingface.co/BurnyCoder/collider-ml-t1-b2-c2-matched-muon-reg-s42

## 1. Methodology & Training Summary
- **Model**: Verbatim `UpstreamLGATrSlimWrapper` (`lgatr.nets.slim.LGATrSlim`, `num_blocks=12, v=32, s=104, num_heads=8, mlp_ratio=4`), **`2,339,042` total parameters** (`2,322,626` trainable; `16,416` upstream dead-tail frozen) — **`+11,758` (`+0.51%`) larger than `T1-M2v3`**.
- **Training**: Strict IEEE FP32 (`allow_tf32=False`), shared-pool bucketed CUDA Graphs, `WithinMacroBatchLengthSampler(B_micro=32×4=128)`, `SplitBlockMuon(lr=5e-4, wd=0.15, adamw_lr=3e-4, adamw_wd=0.01, warmup=1000, max_steps=100000)`, `dropout_prob=0.05`, pure raw 4-momenta `aux=none`.
- **Wall-Clock & Hardware**: **`16,519.68 s` (`4.59 h`)** training (`4.75 h` total with full 403k/404k evaluation), **`vram_peak = 1.733 GiB`**, **`\$0.00` cloud cost**. `best.pt` selected strictly on validation at `step 100,000` (64k val: `val_loss=0.1503, AUC=0.98584`; full 403k val: `val_loss=0.14866, Acc=0.94086, AUC=0.98619, R50=440.0, R30=1995.1`; val-only `T = 1.1246`).

## 2. Official 404,000 Test Results & Exact Paired Bootstrap (`T1-M2v3 − T1-B2-Muon-Reg`)
*(All numbers verified verbatim from `results/t1_b2_c2_matched_muon_reg_s42.json`, `results/t1_m2_c3_top_muon_reg_s42.json`, and paired `predictions.npz` on the identical 404,000 test jets.)*

| Metric | `T1-B2-Muon-Reg` (Matched `2.34M`) | Bootstrap 95% CI (`B=2000`) | Dedup (`399,273` jets) | `T1-M2v3` (`C2 2.33M`) | Paired Bootstrap Mean $\Delta$ (`T1-M2v3 − B2`, 95% CI) |
|---|---:|---|---:|---:|---|
| **Accuracy** | `0.94168` (`94.17%`) | `[0.94094, 0.94239]` | `0.94165` | **`0.94295`** (`94.30%`) | **`+0.00127`** `[+0.00087, +0.00166]` (**`6.4σ`**, $P=1.000$) |
| **ROC AUC** | `0.98672` | `[0.98645, 0.98698]` | `0.98673` | **`0.98730`** | **`+0.00058`** `[+0.00051, +0.00065]` (**`15.7σ`**, $P=1.000$) |
| **$R_{50}$** | `531.4` | `[480.7, 588.7]` | `533.5` | **`573.6`** | **`+42.7`** `[0.0, +84.3]` (**`2.01σ`**, $P=0.9745$; point diff `+42.3`) |
| **$R_{30}$** | `2294.5` | `[1887.0, 2843.9]` | `2320.2` | **`2347.8`** | `+72.4` `[-335.9, +507.0]` ($P=0.6065$; point diff `+53.4`) |
| **NLL (raw / val-$T$)** | `0.14595` / `0.14497` | — | `0.14591` / `0.14493` | **`0.14286` / `0.14189`** | **`-0.00308`** calibrated NLL |
| **ECE (raw / val-$T$)** | `0.00743` / **`0.00139`** | — | `0.00745` / `0.00142` | `0.00759` / `0.00143` | `+0.00005` |
| **QCD `DCorr` / `JSD`** | `0.6757 ± 0.0026` / `0.6498` | — | — | **`0.6644` / `0.6397`** | **`-0.0113`** lower mass sculpting |
| **Windowed `[140, 210]` GeV $R_{50}$ / $R_{30}$** | `104.9` / `400.0` | — | — | **`108.5` / `474.5`** | **`+3.7` / `+74.6` (`+18.6%`)** |

## 3. Physics Diagnostics (Identical Routine vs. `T1-M2v3`)
- **104-dim Global-Token Scalar Linear Probes (`h_s[:, 0]`)**: `jet_mass=0.9750` (vs. `T1-M2v3` **`0.9785`**), `multiplicity=0.9493` (vs. `0.9442`), `tau1=0.9608` (vs. `0.9597`), `tau2=0.9014` (vs. **`0.9051`**), `tau3=0.8281` (vs. **`0.8537`** — `+0.0256` stronger 3-prong $\tau_3$ representation in `T1-M2v3`!), `tau21=0.5725` (vs. `0.5629`), `tau32=0.6131` (vs. `0.5933`), `jet_pt=0.1529`, `jet_eta=0.1438`.
- **Exact $O(1,3)$ Boost Sweep ($\gamma \in \{1.0, 1.5, 2.0, 3.0, 5.0\}$, joint spurions)**: **0 / 1,024 decision flips** at every $\gamma$ (`Acc = 0.96484`), yet at $\gamma = 5.0$ FP32 numerical drift widened to `abs_prob_err_mean = 6.33e-4`, `abs_prob_err_max = 0.1008`, `rel_logit_err_mean = 0.0195`, shifting 1,024-jet `R50` from `252.0` to `168.0`. By contrast, `T1-M2v3` with smooth hadron-scale Lund floors had **`4.2×` lower mean / `8.5×` lower max probability drift (`1.50e-4` / `0.0119`)** and **`11.5×` lower mean relative logit error (`0.00169`)** with constant `R50 = 504.0` across every $\gamma$.

## 4. Scientific Conclusion
1. **Capacity confounder decisively ruled out**: Simply adding `+308k` scalar parameters to unmodified upstream `L-GATr-slim` (`2.03M -> 2.34M`) produced **zero improvement** (`AUC: 0.98682 -> 0.98672`, `Acc: 94.18% -> 94.17%`, `R50: 537.0 -> 531.4`, `cal NLL: 0.14447 -> 0.14497`, `Win R30: 417.9 -> 400.0`).
2. **Structural gain confirmed at matched parameter count**: With `11,758` *fewer* parameters (`2.33M vs. 2.34M`), `T1-M2v3` (`CoupledSlimGLU + RestFrameLundBias`) decisively beats `T1-B2-Muon-Reg` by **`+0.00058` ROC AUC (`15.7σ, P=1.000`)**, **`+0.127%` Accuracy (`6.4σ, P=1.000`)**, **`+42.7` paired bootstrap $R_{50}$ (`2.01σ, P=0.9745`)**, **`-0.00308` calibrated NLL**, **`-0.0113` lower QCD mass sculpting (`DCorr`)**, and **`+18.6%` higher mass-windowed `[140, 210]` GeV $R_{30}$ (`474.5 vs. 400.0`)**.
3. **Next steps**: Independent Adversarial Review Pass 6 across `T1-B1-Muon-Reg` and `T1-B2-Muon-Reg`, followed by out-of-task generalization (`T1-M4a` / `T1-B5a` on `QG_exp`), single-factor causal ablations (`T1-A1-Reg` `-CoupledGLU`, `T1-A3-Reg` `-LundBias`, `T1-A4-Reg` `LHC-Bias`), cross-family baselines (`ParT`, `LLoCa`, `Lion`), and 5-seed confirmatory sweeps (`T1-S1`).
