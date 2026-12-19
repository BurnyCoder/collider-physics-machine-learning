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
- **Early Stopping (Strictly Val-Only)**: On the 64k mid-training validation subset (`max_val_batches=1000`, `eval_batch_size=64`), validation NLL bottomed at step `70,000` (`val_loss=0.14930`, `AUC=0.98588`, `R50=437.6`) and primary validation AUC peaked at step `75,000` (`val_loss=0.15131`, `AUC=0.98593`, `R50=450.1`, saving `best.pt`). Over the next 5 validation checks (`steps 80k–100k`), validation metrics degraded overall (non-monotonically, with minor step-to-step fluctuations at `85k` and `95k`) down to `val_loss=0.16459, AUC=0.98429, R50=342.5` while training NLL dropped to `~0.1012` (clear Epoch-11 memorization). Stopped cleanly at `step 100,400` (`22,015 s` = `6.12 h` non-overlapping training time, `vram_peak = 2.25 GiB`, `\$0.00` cost). On the full `403,000` validation split, frozen `best.pt` (`step 75,000`) scored `val_loss=0.14964, Acc=0.94086, AUC=0.98626, R50=473.0, R30=1865.8`, and was then evaluated ONCE on the held-out 404k test set.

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
- **Exact $O(1,3)$ Boost Invariance Sweep & FP32 Collinear Rounding Audit (1,024 canonical test jets)**:
  - **Pure FP64 mathematical exactness**: Verified directly on frozen `best.pt` under a $\gamma=3.0$ boost: `max |Δlogit| = 9.95e-8`, `mean |Δlogit| = 1.15e-9` (exact $O(1,3)$ invariance).
  - **FP32-rounded boosted inputs (joint spurions, all 5 $\gamma$ values)**: Accuracy was `0.95898` at $\gamma \in \{1.0, 1.5, 2.0, 5.0\}$ and `0.95703` at $\gamma = 3.0$ (`2/1,024` decision-boundary flips); AUC spanned `0.99076` ($\gamma=1.0$) $\to$ `0.99060` ($\gamma=1.5$) $\to$ `0.99065` ($\gamma=2.0$) $\to$ `0.99068` ($\gamma=3.0$) $\to$ `0.99071` ($\gamma=5.0$); mean raw relative logit error `rel_logit_err_mean` was `0.0261` ($\gamma=1.5$), `0.0233` ($\gamma=2.0$), `0.0343` ($\gamma=3.0$), `0.0294` ($\gamma=5.0$) (with `rel_logit_err_max = 3.69–21.60` inflated by zero-crossing raw logits and a `+19.16` jump in $\ln m_{ij}^2$ when FP32 rounding perturbed collinear Delphes towers across $m_i^2 = 0$ against the `1e-10` hard clamp). Fixed for `T1-M2v3` onward via `pair_smooth_floors=True` ($\ln(1 + m_{ij}^2/\text{GeV}^2)$, cutting the collinear FP32 cliff by $>1,700\times$).
  - **Fixed-lab-spurions counterfactual (breaking $O(1,3)$ symmetry)**: Accuracy collapsed monotonically from `0.95898` ($\gamma=1.0$) $\to$ `0.92578` ($\gamma=1.5$) $\to$ `0.89941` ($\gamma=2.0$) $\to$ `0.86230` ($\gamma=3.0$) $\to$ `0.80176` ($\gamma=5.0$, AUC `0.96040`), confirming that the model relies on covariant spurion–jet kinematics.
- **QCD Mass-Sculpting Audit**: `qcd_dcorr = 0.6692 ± 0.0026`, `qcd_jsd_eps50 = 0.6383`, mass-windowed $[140, 210]$ GeV: `R50 = 95.6`, `R30 = 400.0`.
- **96-dim Global-Token Scalar Linear Probes (all 9 observables, Ridge fitted on `val`, scored on `test`)**: `jet_mass R^2 = 0.9214`, `tau1 R^2 = 0.9024`, `tau2 R^2 = 0.8214`, `multiplicity R^2 = 0.8056`, `tau3 R^2 = 0.7138`, `tau32 R^2 = 0.5458`, `tau21 R^2 = 0.3874`, `jet_pt R^2 = 0.0566`, `jet_eta R^2 = 0.0016` (zero frame-dependent $\eta$ leakage).

## 3. Interpretation & Next Step
Even **unannealed** (selected at step `75,000` while `lr = 3.5e-4`, 70% of peak LR, before cosine decay could settle the basin), single-seed `T1-M2v2` from pure raw 4-momenta (`aux=none`) reached `Acc = 94.20%`, `ROC AUC = 0.98674 [0.98647, 0.98702]`, `R50 = 487.7 [445.7, 544.2]`, `R30 = 1999.1 [1655.0, 2462.4]`. These single-seed point estimates sit competitive with published multi-seed scratch baselines (`ParT longer`: `0.9865 / 485±15 / 1808±33`; `LLoCa-Transformer`: `0.9866 / 492±15 / 2150±130`; pure-4-vector `L-GATr`: `0.9864`; published `L-GATr-slim` with `aux=all`: `0.9869 / 546±7 / 2264±93`), though formal significance claims require our matched local baselines (`T1-B1/B2-Muon`) and 5-seed sweeps since single-seed test bootstrap CIs overlap several published references. The next hillclimbing lever (`T1-M2v3`, `[POST-HOC COMPOSITE REGULARIZATION REFINEMENT]`) applies **Moonlight-scale decoupled weight decay (`wd = 0.15`, peak per-step decay $\eta\lambda = 7.5\times 10^{-5} = 1.25\times$ upstream `Lion`'s $6.0\times 10^{-5}$; cumulative decay exponent $3.79$ over 100k cosine steps)** + `dropout_prob = 0.05` + `pair_smooth_floors = true` + an Epoch-10.5 cosine horizon (`100k` steps) so `SplitBlockMuon` completes full low-LR annealing *without* Epoch-8 memorization.
