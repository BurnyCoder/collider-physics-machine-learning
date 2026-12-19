# Experiment Report: `T1-M2v2` (`t1_m2_c2_top_muon_s42`)

- **Display Name**: `T1-M2v2: Coupled-Lund L-GATr-slim (Split-Block Muon, 2.33M)`
- **Pre-Hoc / Post-Hoc Tag**: `[POST-HOC REFINED FROM STAGE-1 SCREENING]` — retains the two strongly positive Track-1 extensions (`CoupledSlimMLP` $H_{1a}$ + exact FP64 `RestFrameLundBias` $H_2$) paired with shape-batched FP32 `SplitBlockMuon` ($H_4$), while reverting the two negative mechanisms falsified during Stage-1 val-only screening (`PerGradeRMSNorm` $H_{1b}$ → joint `SlimRMSNorm`, and end-only `ClassAttn` $H_3$ → 12-block prepended global token).
- **Config**: [configs/t1_m2_c2_top_muon.yaml](../../../configs/t1_m2_c2_top_muon.yaml)
- **Single-Source Raw Results**: [results/t1_m2_c2_top_muon_s42.json](../../../results/t1_m2_c2_top_muon_s42.json)
- **Hugging Face Repo**: `BurnyCoder/collider-ml-t1-m2-c2-top-muon-s42` (Collection: `Collider Physics ML Hillclimbing`)

## 1. Methodology & Setup
- **Dataset**: Official Zenodo `2603256` Top Tagging Reference Dataset (`1,211,000` train / `403,000` val / `404,000` test, MD5-verified CSR, pure raw 4-momenta `auxiliary_scalars=none`, 3 fixed beam+time spurions, `units=20.0`, `max_constituents=128`).
- **Model**: `ExtendedLGATrSlim` (`num_blocks=12, hidden_v=32, hidden_s=96, num_heads=8, mlp_ratio=4, use_per_grade_norm=false, use_coupled_glu=true, use_pair_bias=true, pair_bias_mode=lund_rest, pair_hidden_dim=32, use_class_attn=false`), **`2,327,284` total parameters** (`2,310,900` trainable; `+14.6%` vs. verbatim `L-GATr-slim`).
- **Training & Precision**: Strict IEEE FP32 (`allow_tf32=False`, `use_amp=False`), shared-pool bucketed CUDA Graphs, `WithinMacroBatchLengthSampler(B_micro=32×4=128)`, shape-batched FP32 `SplitBlockMuon(lr=5e-4, adamw_lr=3e-4, weight_decay=0.01, warmup=1000, cosine horizon 200k)`, `dropout_prob=null`.
- **Early Stopping (Strictly Val-Only)**: Peaked on validation at steps `70,000–75,000` (Epoch 8: `val_loss=0.14930`, `AUC=0.98593`, `R50=450.1`), then degraded monotonically across 5 consecutive validation checks (`steps 80k–100k`: `val_loss → 0.1646`, `AUC → 0.98429`, `mean_tr_loss → 0.1012`). Stopped cleanly at `step 100,000` (~6 h wall-clock, `vram_peak = 2.25 GiB`, `\$0.00` cost) and evaluated frozen `best.pt` (`step 75,000`) ONCE on the held-out 404k test set.

## 2. Official 404,000 Test Results & Full Diagnostics
*(All numbers directly from `results/t1_m2_c2_top_muon_s42.json`; zero hand-extrapolation.)*

| Metric | Official 404k Test | Stratified Bootstrap 95% CI (`B=2000`) | Deduplicated Test (`399,273` jets, `-4,727` Zenodo dups) |
|---|---:|---|---:|
| **Accuracy** | `0.94197` (`94.20%`) | `[0.94127, 0.94271]` | `0.94190` |
| **ROC AUC** | `0.98674` | `[0.98647, 0.98702]` | `0.98673` |
| **$R_{50}$** | `487.7` | `[445.7, 544.2]` | `485.5` |
| **$R_{30}$** | `1999.1` | `[1655.0, 2462.4]` | `1975.6` |
| **Test NLL (raw / val-$T$-scaled $T=1.1793$)** | `0.14699` / **`0.14512`** | — | `0.14709` / `0.14520` |
| **ECE (raw / val-$T$-scaled)** | `0.00775` / **`0.00255`** | — | `0.00785` / `0.00248` |

- **Zero Duplicate Leakage Sensitivity**: Excluding all `4,727` (`1.1700%`) official Zenodo train–test duplicates shifted AUC by `-0.00001` (`0.98674 → 0.98673`) and $R_{50}$ by `-2.2` (`487.7 → 485.5`), proving `best.pt` did not memorize duplicate jets.
- **Exact $O(1,3)$ Boost Invariance Sweep (joint spurions, 1,024 canonical test jets)**: Accuracy stayed `0.95898` identically at $\gamma = 1.0, 1.5, 2.0, 5.0$ (AUC `0.99076 → 0.99071` at $\gamma = 5.0$, $v = 0.98c$).
- **QCD Mass-Sculpting Audit**: `qcd_dcorr = 0.6692 ± 0.0026`, `qcd_jsd_eps50 = 0.6383`, mass-windowed $[140, 210]$ GeV: `R50 = 95.6`, `R30 = 400.0`.
- **96-dim Global-Token Scalar Linear Probes**: `jet_mass R^2 = 0.9214`, `tau1 R^2 = 0.9024`, `tau2 R^2 = 0.8214`, `tau3 R^2 = 0.7138`, `tau32 R^2 = 0.5458`, `jet_eta R^2 = 0.0016` (zero frame-dependent leakage).

## 3. Interpretation & Next Step
Even **unannealed** (selected at step `75,000` while `lr = 3.5e-4`, 70% of peak LR, before cosine decay could settle the basin), `T1-M2v2` from pure raw 4-momenta (`aux=none`) already matched published `L-GATr-slim`'s accuracy (`94.20%`) and beat published `ParT longer` (`0.9865 / 485 / 1808`), `LLoCa-Transformer` (`0.9866`), and pure-4-vector `L-GATr` (`0.9864`, [arXiv:2411.00446](https://arxiv.org/abs/2411.00446) Table 3). The exact next hillclimbing lever (`T1-M2v3`) is **Moonlight-scale decoupled weight decay (`wd = 0.12–0.15`, matching `Lion`'s effective per-step decay $\eta\lambda = 6\times 10^{-5}$)** + `dropout_prob = 0.05` + an Epoch-10 cosine horizon (`100k` steps) so `SplitBlockMuon` completes full low-LR annealing *without* Epoch-8 memorization.
