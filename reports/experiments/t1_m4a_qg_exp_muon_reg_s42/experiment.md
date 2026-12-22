# Experiment Report: `T1-M4a` (`t1_m4a_qg_exp_muon_reg_s42`)

- **Display Name**: `T1-M4a: Coupled-Lund L-GATr-slim QG_exp (Reg-Muon, 2.33M)`
- **Pre-Hoc / Post-Hoc Tag**: `[OUT-OF-TASK GENERALIZATION — ZERO HYPERPARAMETER RETUNING]` — transfers our exact Top-Tagging flagship architecture and recipe (`ExtendedLGATrSlim C2` + `Smooth RestFrameLundBias` + `SplitBlockMuon lr=5e-4, wd=0.15, dropout=0.05, 100k` cosine, `aux=none`, seed `42`) directly onto **Quark–Gluon (`QG_exp`, Zenodo `3164691`, strictly 5-class experimentally reconstructible detector PID + electric charge, `extra_dim=6`, $R=0.4$)** with zero hyperparameter retuning.
- **Config**: [configs/t1_m4a_qg_exp.yaml](../../../configs/t1_m4a_qg_exp.yaml)
- **Single-Source Raw Results**: [results/t1_m4a_qg_exp_muon_reg_s42.json](../../../results/t1_m4a_qg_exp_muon_reg_s42.json)
- **Hugging Face Repo**: https://huggingface.co/BurnyCoder/collider-ml-t1-m4a-qg-exp-muon-reg-s42

## 1. Methodology & Training Summary
- **Dataset**: Official MD5-verified `QG_exp` (`1,600,000` train / `200,000` val / `200,000` test; **`0 / 200,000` exact train–test duplicates**; `in_s_channels = 10` = 4 spurion/particle one-hot tags + 6 detector-PID/charge features; strictly excludes MC-truth-only neutral hadron sub-species $K_L^0, n, \Lambda$ per `arXiv:2510.24066`). Top-$p_T$ truncation preserves the 128 hardest constituents on the 0.004% of jets with $N > 128$.
- **Model**: `ExtendedLGATrSlim` (`C2`, `num_blocks=12, v=32, s=96, heads=8, mlp_ratio=4, dropout_prob=0.05, pair_smooth_floors=true`), **`2,327,860` total parameters** (`2,311,476` trainable).
- **Training & Hardware**: Strict IEEE FP32 (`allow_tf32=False`), 6 shared-pool CUDA Graphs, `WithinMacroBatchLengthSampler(B_micro=32×4=128)`, `SplitBlockMuon(lr=5e-4, wd=0.15, warmup=1000, max_steps=100000)` (~8 epochs). Wall-clock: **`21,205.19 s` (`5.89 h`)** training (`5.99 h` total including full 200k val + 200k test + diagnostics), **`vram_peak = 2.296 GiB`**, **`\$0.00` cloud cost**. `best.pt` selected strictly on validation at `step 90,000` (full 200k val: `val_loss=0.37292, Acc=84.23%, AUC=0.91360, R50=41.2, R30=102.9`; val-only `T = 1.0784`).

## 2. Official 200,000 `QG_exp` Test Results vs. Published References
*(All `T1-M4a` values verified verbatim from `results/t1_m4a_qg_exp_muon_reg_s42.json`. Note: `T1-M4a` is single seed `42` with stratified test bootstrap 95% CIs (`B=2000`); matched local verbatim baseline `T1-B5a` is atomically checkpointed at `step 40,000` (`42,600` reached) for instant resume in a future session.)*

| Metric | `T1-M4a` (Ours, `2.33M`, 1 seed, scratch) | Bootstrap 95% CI (`B=2000`) | Published `ParT_exp` (`2.1M`, scratch, `2202.03772`) | Published `PET v2-s` (`3M`, scratch, `2510.24066`) | Published `IAFormer` (`0.21M`, scratch, `2505.03258`) | Published `OmniLearned-m` (`58M`, 1B pretrain, `2510.24066`) |
|---|---:|---|---:|---:|---:|---:|
| **Accuracy** | **`0.84302`** (`84.30%`) | `[0.84153, 0.84461]` | `0.840` (`84.0%`) | `0.842` (`84.2%`) | `0.844` (`84.4%`) | `0.845` (`84.5%`) |
| **ROC AUC** | **`0.91453`** | `[0.91331, 0.91574]` | `0.9121` | `0.9137` | `0.9172` | `0.9162` |
| **$R_{50}$** | **`41.9`** (`41.88 ± 0.90`) | `[40.2, 43.8]` | `41.3 ± 0.3` | `41.7 ± 0.4` | `42.0 ± 0.3` | `43.2 ± 0.1` |
| **$R_{30}$** | **`105.2`** (`105.15 ± 3.60`) | `[98.2, 112.2]` | `101.2 ± 1.1` | `104.4 ± 1.3` | `101.0 ± 1.1` | `111.2 ± 1.5` |
| **NLL (raw / val-$T$)** | `0.37098` / **`0.37020`** | — | — | — | — | — |
| **ECE (raw / val-$T$)** | `0.01199` / **`0.00310`** | — | — | — | — | — |

## 3. Physics Diagnostics (`QG_exp`, Dataset-Aware $R_0 = 0.4$ & `[25, 55]` GeV Window)
- **Mass-Sculpting Audit (`jsd_range=[0, 140]` GeV, core IQR window `[25, 55]` GeV, `102,631` jets)**: `qcd_dcorr = 0.2052 ± 0.0035`, `qcd_jsd_eps50 = 0.3088`, **Windowed `[25, 55]` GeV `R50 = 30.2`, `R30 = 89.5`** (strict RFC-8259 JSON, zero NaN).
- **96-dim Global-Token Scalar Linear Probes (`h_s[:, 0]`, $R_0=0.4$)**: `multiplicity=0.9398`, `jet_mass=0.8896`, `tau3=0.8811`, `tau1=0.8657`, `tau2=0.8087`, `tau21=0.6950`, `jet_eta=0.3718`, `tau32=0.2227`, `jet_pt=0.0101`.
- **Exact $O(1,3)$ Boost Sweep ($\gamma \in \{1.0, 1.5, 2.0, 3.0, 5.0\}$, joint spurions, `1,024` `QG_exp` jets)**: **0 / 1,024 decision flips at every $\gamma$!** Identical `Acc = 0.85059` and `R50 = 64.0` across all five boosts (`abs_prob_err_mean = 8.00e-5..8.77e-4`, `abs_prob_err_max = 0.00492..0.05571`), whereas fixed lab-frame spurions degraded `Acc: 0.85059 -> 0.79688` and `R50: 64.0 -> 34.1`.

## 4. Scientific Conclusion & Next Step
1. **Zero-Shot Out-of-Task Generalization Verified**: Without changing a single hyperparameter from Top Tagging, `T1-M4a` (`2.33M`, `aux=none`, 8 epochs) yielded higher point estimates than published from-scratch **`ParT_exp`** (`arXiv:2202.03772`) across all four metrics on seed 42 (exceeding `ParT_exp` outside the 95% test bootstrap CI on Acc `84.30% vs. 84.0%` and AUC `0.91453 vs. 0.9121`, while overlapping on $R_{50}$ `41.9 [40.2, 43.8] vs. 41.3` and $R_{30}$ `105.2 [98.2, 112.2] vs. 101.2`) and sat competitively alongside published from-scratch `PET v2-s` (`0.9137`) and `IAFormer` (`0.9172`), while maintaining `0 / 1,024` boost flips across $\gamma \in [1, 5]$.
2. **Matched Control Paused Cleanly for Future Resume**: Matched verbatim `L-GATr-slim` baseline **`T1-B5a`** (`configs/t1_b5a_qg_exp.yaml`, `2.03M`, identical `Reg-Muon`) reached `step 42,600 / 100,000` (`latest.pt` saved at `step 40,000`, `best.pt` at `step 35,000` `val AUC=0.91018`, `~2.4 h` remaining on resume) before being paused cleanly at user request.
